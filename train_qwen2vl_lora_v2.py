"""Continue LoRA fine-tune of Qwen2-VL-2B-Instruct on the new labeled batch.

Loads the existing adapter at checkpoints/qwen2vl-omr-lora/ (NOT a fresh
LoRA) and resumes training against output/finetune_train.jsonl produced
by build_jsonl_from_db.py.

Reads:
    output/finetune_train.jsonl   (80% — sheet-wise split, ~3414 rows)
    output/finetune_eval.jsonl    (20% — held out, evaluated separately)
    checkpoints/qwen2vl-omr-lora/ (existing LoRA adapter to continue from)

Writes:
    checkpoints/qwen2vl-omr-lora-v2/  (new adapter, original kept intact)

The collator masks the prompt + image tokens so loss is computed only on
the assistant answer — same as train_qwen2vl_lora.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
EXISTING_ADAPTER = "checkpoints/qwen2vl-omr-lora"
OUT_DIR          = "checkpoints/qwen2vl-omr-lora-v2"
TRAIN_JSONL      = "output/finetune_train.jsonl"
EVAL_JSONL       = "output/finetune_eval.jsonl"


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class OmrDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        image = Image.open(r["image"]).convert("RGB")
        label = r["messages"][1]["content"]
        return {"image": image, "label": label}


@dataclass
class Collator:
    processor: object

    def __call__(self, batch):
        full_texts   = []
        prompt_texts = []
        images = []
        for b in batch:
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": b["image"]},
                    {"type": "text",  "text": "Read the handwritten value. Output only the value."},
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": b["label"]}]},
            ]
            full = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            prompt_only = self.processor.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
            full_texts.append(full)
            prompt_texts.append(prompt_only)
            images.append([b["image"]])

        enc = self.processor(text=full_texts, images=images, padding=True, return_tensors="pt")
        prompt_enc = self.processor(text=prompt_texts, images=images, padding=False, return_tensors="pt")
        labels = enc["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        for i, p_ids in enumerate(prompt_enc["input_ids"]):
            n = (p_ids != pad_id).sum().item() if pad_id is not None else p_ids.shape[0]
            labels[i, :n] = -100
        if pad_id is not None:
            labels[labels == pad_id] = -100
        enc["labels"] = labels
        return enc


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.float16 if device != "cpu" else torch.float32
    print(f"device={device} dtype={dtype}")

    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID, dtype=dtype, trust_remote_code=True
    )
    # Load existing adapter as TRAINABLE so we keep updating it instead of
    # starting fresh weights.
    model = PeftModel.from_pretrained(base, EXISTING_ADAPTER, is_trainable=True)
    model = model.to(device)
    model.print_trainable_parameters()
    print(f"continued from adapter: {EXISTING_ADAPTER}")

    train_rows = load_jsonl(TRAIN_JSONL)
    eval_rows  = load_jsonl(EVAL_JSONL)
    print(f"train={len(train_rows)}  eval={len(eval_rows)} (eval kept aside, run eval_qwen2vl_lora.py against it after training)")

    train_ds = OmrDataset(train_rows)

    args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=3,
        learning_rate=5e-5,                # lower LR — already partially trained
        logging_steps=10,
        save_steps=200,
        eval_strategy="no",
        save_total_limit=3,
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
        data_collator=Collator(processor),
    )

    trainer.train()
    trainer.save_model(OUT_DIR)
    processor.save_pretrained(OUT_DIR)
    print(f"saved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
