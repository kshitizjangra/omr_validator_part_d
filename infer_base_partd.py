"""Run base Qwen2-VL-2B-Instruct on extracted Part-D section crops.

Reads:  output/sections/part-d/01_500/<sheet>/{registration_no,roll_no,course_code}.jpg
Writes: output/infer_base_partd_500.json
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

MODEL_ID   = "Qwen/Qwen2-VL-2B-Instruct"
INPUT_DIR  = Path("output/sections/part-d/01_500")
OUT_PATH   = Path("output/infer_base_partd_500.json")

SECTIONS = ["registration_no", "roll_no", "course_code"]

PROMPTS = {
    "registration_no": (
        "Read each image carefully. This is the REGISTRATION NUMBER row of an OMR sheet. "
        "Extract the handwritten value from left to right. Alphanumeric (A-Z, 0-9, may contain dashes '-'). "
        "Output ONLY the final value. No spaces, no explanation, no markdown. "
        "If a box is empty or unclear, leave it blank. Never guess."
    ),
    "roll_no": (
        "Read each image carefully. This is the ROLL NUMBER row of an OMR sheet. "
        "Extract the handwritten digits from left to right. Digits only (0-9). "
        "Output ONLY the digits. No spaces, no explanation. "
        "If a box is empty or unclear, leave it blank. Never guess."
    ),
    "course_code": (
        "Read each image carefully. This is the COURSE CODE row of an OMR sheet. "
        "Extract the handwritten value from left to right. First character is 'U', then digits. "
        "Output ONLY the value. No spaces, no explanation. "
        "If a box is empty or unclear, leave it blank. Never guess."
    ),
}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def clean_answer(text: str) -> str:
    text = _THINK_RE.sub("", text)
    text = text.replace("</think>", "").strip()
    text = text.strip("`'\"")
    # collapse whitespace; take last alphanumeric+dash chunk
    matches = re.findall(r"[A-Za-z0-9\-]+", text)
    return matches[-1] if matches else ""


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.float16 if device != "cpu" else torch.float32
    print(f"device={device} dtype={dtype}")

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=dtype, trust_remote_code=True
    ).to(device).eval()

    sheets = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    print(f"sheets={len(sheets)}")

    results = []
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for i, sheet_dir in enumerate(sheets, 1):
        sheet = sheet_dir.name
        fields = {}
        for sec in SECTIONS:
            img_path = sheet_dir / f"{sec}.jpg"
            if not img_path.exists():
                fields[sec] = {"answer": "", "raw": "", "status": "error",
                               "message": "section image missing", "seconds": 0.0}
                continue

            image = Image.open(img_path).convert("RGB")
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text": PROMPTS[sec]},
                ],
            }]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[[image]], return_tensors="pt").to(device)

            t0 = time.monotonic()
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=0.0,
                )
            elapsed = time.monotonic() - t0
            new_ids = out_ids[0][inputs["input_ids"].shape[1]:]
            raw = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
            answer = clean_answer(raw)

            status = "success" if answer else "error"
            message = "Successfully extracted" if answer else (
                "a box contains multiple overlapping characters or the handwriting is unclear/confusing"
            )
            fields[sec] = {
                "answer": answer,
                "cleaned": answer,
                "raw": raw,
                "status": status,
                "message": message,
                "seconds": round(elapsed, 2),
            }

        results.append({"folder": "01_500", "sheet": sheet, "fields": fields})

        if i % 10 == 0 or i == len(sheets):
            print(f"  {i}/{len(sheets)} done")
            # checkpoint each 10 sheets
            payload = {
                "model": MODEL_ID,
                "adapter_dir": "",
                "input_dir": str(INPUT_DIR),
                "completed": i,
                "total": len(sheets),
                "results": results,
            }
            OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    print(f"saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
