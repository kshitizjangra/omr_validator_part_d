"""LoRA fine-tune Qwen/Qwen3-VL-2B-Thinking on Part-4 OMR section crops.

Reads:  part4_train.csv  (image, section, pred)
        part4_eval.csv
Writes: checkpoints/qwen3vl-omr-lora/
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model

MODEL_ID = "Qwen/Qwen3-VL-2B-Thinking"
TRAIN_CSV = "part4_train.csv"
EVAL_CSV  = "part4_eval.csv"
OUT_DIR   = "checkpoints/qwen3vl-omr-lora"

SECTION_PROMPT = {
    "registration_no": (
        "Read the handwritten REGISTRATION NUMBER from left to right. "
        "Alphanumeric, may include dashes. Output ONLY the value."
    ),
    "roll_no_written": (
        "Read the handwritten ROLL NUMBER from left to right. "
        "Digits only. Output ONLY the digits."
    ),
    "course_code_written": (
        "Read the handwritten COURSE CODE from left to right. "
        "First char 'U' then digits. Output ONLY the value."
    ),
}


def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("match_status", "success") != "success":
                continue
            if not r["pred"].strip():
                continue
            rows.append(r)
    return rows


class OmrDataset(Dataset):
    def __init__(self, rows, processor):
        self.rows = rows
        self.processor = processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        image = Image.open(r["image"]).convert("RGB")
        prompt = SECTION_PROMPT.get(r["section"], "Read the handwriting.")
        target = r["pred"].strip()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": target}],
            },
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return {"text": text, "image": image}


@dataclass
class Collator:
    processor: object

    def __call__(self, batch):
        texts = [b["text"] for b in batch]
        images = [[b["image"]] for b in batch]
        enc = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        labels = enc["input_ids"].clone()
        # mask pad tokens
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        enc["labels"] = labels
        return enc


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.float16 if device != "cpu" else torch.float32
    print(f"device={device} dtype={dtype}")

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=dtype, trust_remote_code=True
    ).to(device)

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = OmrDataset(load_rows(TRAIN_CSV), processor)
    eval_ds  = OmrDataset(load_rows(EVAL_CSV),  processor)
    print(f"train={len(train_ds)} eval={len(eval_ds)}")

    args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=1e-4,
        logging_steps=10,
        save_steps=200,
        eval_steps=200,
        eval_strategy="steps",
        save_total_limit=2,
        warmup_ratio=0.03,
        bf16=False,
        fp16=False,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Collator(processor),
    )

    trainer.train()
    trainer.save_model(OUT_DIR)
    processor.save_pretrained(OUT_DIR)
    print(f"saved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
