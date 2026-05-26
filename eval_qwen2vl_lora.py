"""Evaluate LoRA-fine-tuned Qwen2-VL-2B-Instruct on 200 unseen rows.

Reads:  output/finetune_dataset.jsonl  (rows 1600..1800 — held-out eval split)
        checkpoints/qwen2vl-omr-lora/  (LoRA adapter)
Writes: output/eval_qwen2vl_lora_200.json
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

BASE_MODEL  = "Qwen/Qwen2-VL-2B-Instruct"
ADAPTER_DIR = "checkpoints/qwen2vl-omr-lora"
JSONL_PATH  = "output/finetune_dataset.jsonl"
OUT_PATH    = Path("output/eval_qwen2vl_lora_200.json")

EVAL_START = 1600
EVAL_END   = 1800

USER_PROMPT = "Read the handwritten value. Output only the value."

_ANSI_RE = re.compile(r"[​-‏﻿]")


def normalize(s: str) -> str:
    return _ANSI_RE.sub("", s).strip()


def section_of(image_path: str) -> str:
    name = Path(image_path).name
    return name.replace(".jpg", "")


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.float16 if device != "cpu" else torch.float32
    print(f"device={device} dtype={dtype}")

    processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        BASE_MODEL, dtype=dtype, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model = model.to(device).eval()
    print(f"loaded base + adapter ({ADAPTER_DIR})")

    rows = []
    with open(JSONL_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    eval_rows = rows[EVAL_START:EVAL_END]
    print(f"eval rows: {len(eval_rows)}")

    results = []
    correct = 0
    per_section = {}  # section -> [correct, total]
    t_start = time.monotonic()

    for i, r in enumerate(eval_rows, 1):
        img = Image.open(r["image"]).convert("RGB")
        label = normalize(r["messages"][1]["content"])
        sec = section_of(r["image"])

        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text",  "text": USER_PROMPT},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[[img]], return_tensors="pt").to(device)

        t0 = time.monotonic()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs, max_new_tokens=64, do_sample=False
            )
        elapsed = time.monotonic() - t0
        new_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        pred_raw = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
        pred = normalize(pred_raw)

        match = (pred == label)
        if match:
            correct += 1
        ps = per_section.setdefault(sec, [0, 0])
        ps[1] += 1
        if match:
            ps[0] += 1

        results.append({
            "image": r["image"],
            "section": sec,
            "label": label,
            "pred": pred,
            "match": match,
            "seconds": round(elapsed, 2),
        })

        if i % 20 == 0 or i == len(eval_rows):
            acc = correct / i * 100
            print(f"  {i}/{len(eval_rows)} | acc={acc:.1f}%  ({correct}/{i})")
            # checkpoint
            OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            OUT_PATH.write_text(json.dumps({
                "base_model": BASE_MODEL,
                "adapter_dir": ADAPTER_DIR,
                "completed": i,
                "total": len(eval_rows),
                "exact_match": correct,
                "exact_match_pct": acc,
                "per_section": {k: {"correct": v[0], "total": v[1],
                                    "pct": (v[0] / v[1] * 100 if v[1] else 0.0)}
                                for k, v in per_section.items()},
                "results": results,
            }, indent=2, ensure_ascii=False))

    runtime = time.monotonic() - t_start
    print(f"\n=== DONE in {runtime:.1f}s ({runtime/60:.1f}min) ===")
    print(f"exact match: {correct}/{len(eval_rows)} = {correct/len(eval_rows)*100:.2f}%")
    for sec, (c, t) in per_section.items():
        print(f"  {sec}: {c}/{t} = {c/t*100:.2f}%")
    print(f"saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
