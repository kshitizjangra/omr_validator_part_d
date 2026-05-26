"""Zero-shot Qwen3-VL-2B-Instruct inference on Part-D handwritten crops.

Reads section crops from output/sections/part-d/<folder>/<stem>/ and writes
predictions for registration_no / roll_no / course_code as CSV + JSON.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
SECTIONS_DIR = Path("output/sections/part-d")

SECTION_PROMPT = {
    "registration_no": "Read the handwritten registration number in this image. Reply with the characters only — digits and any letters as written, no spaces, no explanation.",
    "roll_no": "Read the handwritten roll number in this image. Reply with the digits only, no spaces, no explanation.",
    "course_code": "Read the handwritten course code in this image. Reply with the characters only (letter + digits as written, e.g. U12028), no spaces, no explanation.",
}


def load_model(device: str):
    print(f"Loading {MODEL_ID} on {device} ...", flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    dtype = torch.float16 if device == "mps" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=dtype, device_map=device
    )
    model.eval()
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)
    return processor, model


def infer_one(processor, model, image_path: Path, prompt: str, device: str, max_new_tokens: int) -> dict:
    img = Image.open(image_path).convert("RGB")
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(device)

    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    dt = time.time() - t0
    out_ids = gen[0][inputs["input_ids"].shape[1]:]
    raw = processor.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    return {"answer": raw, "seconds": round(dt, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folders", nargs="+", default=["01", "02"], help="Subfolders under sections/part-d/")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out-csv", default="output/infer_qwen3vl.csv")
    ap.add_argument("--out-json", default="output/infer_qwen3vl.json")
    ap.add_argument("--limit", type=int, default=0, help="Cap number of sheets (0=all)")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    sheets = []
    for folder in args.folders:
        fdir = SECTIONS_DIR / folder
        if not fdir.exists():
            print(f"WARN: {fdir} missing", flush=True)
            continue
        for sd in sorted(fdir.iterdir()):
            if sd.is_dir():
                sheets.append(sd)
    if args.limit:
        sheets = sheets[: args.limit]
    print(f"Found {len(sheets)} sheets across folders {args.folders}", flush=True)

    processor, model = load_model(device)

    out_path_csv = Path(args.out_csv)
    out_path_csv.parent.mkdir(parents=True, exist_ok=True)
    out_path_json = Path(args.out_json)

    results = []
    fieldnames = ["folder", "sheet", "registration_no", "roll_no", "course_code", "seconds"]
    with out_path_csv.open("w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()

        t_total = time.time()
        for i, sd in enumerate(sheets, 1):
            folder = sd.parent.name
            stem = sd.name
            row = {"folder": folder, "sheet": stem}
            total_s = 0.0
            field_records = {}
            for sec, prompt in SECTION_PROMPT.items():
                img_p = sd / f"{sec}.jpg"
                if not img_p.exists():
                    row[sec] = ""
                    field_records[sec] = {"answer": "", "seconds": 0, "error": "missing"}
                    continue
                r = infer_one(processor, model, img_p, prompt, device, args.max_new_tokens)
                row[sec] = r["answer"]
                total_s += r["seconds"]
                field_records[sec] = r
            row["seconds"] = round(total_s, 2)
            writer.writerow(row)
            fcsv.flush()
            results.append({"folder": folder, "sheet": stem, "fields": field_records})
            elapsed = time.time() - t_total
            eta = elapsed / i * (len(sheets) - i)
            print(
                f"[{i}/{len(sheets)}] {folder}/{stem}  "
                f"reg={row['registration_no'][:20]}  roll={row['roll_no'][:20]}  "
                f"course={row['course_code'][:20]}  ({row['seconds']}s, ETA {eta/60:.1f}m)",
                flush=True,
            )

    out_path_json.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path_csv}\nWrote {out_path_json}", flush=True)


if __name__ == "__main__":
    main()
