"""Run Qwen2-VL-2B-Instruct + qwen2vl-omr-lora on Part-D section crops.

Reads:  output/sections/part-d/<batch>/<subfolder>/<sheet_stem>/{registration_no,roll_no,course_code}.jpg
Writes: output/partd_new_predictions_for_labeling.csv  (incremental + final)
Also:   output/partd_new_predictions_for_labeling.json (raw outputs per field)

Raw OCR is preserved. No auto-correction. Corrupted/missing sections are
recorded as empty with a status string. Checkpoints every 25 sheets; ETA
printed each checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import timedelta
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from peft import PeftModel
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

BASE_MODEL  = "Qwen/Qwen2-VL-2B-Instruct"
ADAPTER_DIR = "checkpoints/qwen2vl-omr-lora"

SECTIONS = ["registration_no", "roll_no", "course_code"]

USER_PROMPT = "Read the handwritten value. Output only the value."

CSV_HEADER = [
    "subfolder", "sheet",
    "registration_no_pred", "registration_no_status",
    "roll_no_pred", "roll_no_status",
    "course_code_pred", "course_code_status",
]


def collect_sheets(root: Path) -> list[Path]:
    """Sheet folders contain registration_no.jpg / roll_no.jpg / course_code.jpg.

    The extract step produces output/sections/part-d/<batch>/<subfolder>/<stem>/<sections>.jpg,
    so sheets are the leaf directories two levels below root (root/<sub>/<stem>/).
    Sort for deterministic order.
    """
    return sorted(p for p in root.glob("*/*") if p.is_dir())


def fmt_eta(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default="output/sections/part-d/new_data_keshav_2_1500",
                    help="Root of extracted section crops")
    ap.add_argument("--csv-out", default="output/partd_new_predictions_for_labeling.csv")
    ap.add_argument("--json-out", default="output/partd_new_predictions_for_labeling.json")
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--resume", action="store_true",
                    help="Skip sheets already present in CSV checkpoint")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    csv_path  = Path(args.csv_out)
    json_path = Path(args.json_out)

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

    sheets = collect_sheets(input_dir)
    print(f"sheets: {len(sheets)} under {input_dir}")
    if not sheets:
        raise SystemExit("no sheet dirs found; check --input-dir")

    done_keys: set[tuple[str, str]] = set()
    csv_rows: list[dict] = []
    json_results: list[dict] = []

    if args.resume and csv_path.exists():
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for r in reader:
                done_keys.add((r["subfolder"], r["sheet"]))
                csv_rows.append(r)
        print(f"resume: {len(done_keys)} rows already done")
        if json_path.exists():
            try:
                payload = json.loads(json_path.read_text())
                json_results = payload.get("results", [])
            except Exception:
                json_results = []

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        with csv_path.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_HEADER).writeheader()

    t_start = time.monotonic()
    pending = [s for s in sheets if (s.parent.name, s.name) not in done_keys]
    print(f"to infer: {len(pending)}")

    for i, sheet_dir in enumerate(pending, 1):
        subfolder = sheet_dir.parent.name
        sheet     = sheet_dir.name
        row = {"subfolder": subfolder, "sheet": sheet}
        fields_detail: dict[str, dict] = {}

        for sec in SECTIONS:
            img_path = sheet_dir / f"{sec}.jpg"
            if not img_path.exists():
                row[f"{sec}_pred"]   = ""
                row[f"{sec}_status"] = "missing"
                fields_detail[sec] = {"pred": "", "raw": "", "status": "missing", "seconds": 0.0}
                continue

            try:
                image = Image.open(img_path).convert("RGB")
            except (UnidentifiedImageError, OSError) as exc:
                row[f"{sec}_pred"]   = ""
                row[f"{sec}_status"] = f"unreadable: {exc.__class__.__name__}"
                fields_detail[sec] = {"pred": "", "raw": "", "status": "unreadable",
                                       "error": str(exc), "seconds": 0.0}
                continue

            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": USER_PROMPT},
            ]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[[image]], return_tensors="pt").to(device)

            t0 = time.monotonic()
            try:
                with torch.no_grad():
                    out_ids = model.generate(
                        **inputs, max_new_tokens=args.max_new_tokens, do_sample=False
                    )
            except Exception as exc:
                row[f"{sec}_pred"]   = ""
                row[f"{sec}_status"] = f"inference_error: {exc.__class__.__name__}"
                fields_detail[sec] = {"pred": "", "raw": "", "status": "inference_error",
                                       "error": str(exc), "seconds": 0.0}
                continue
            elapsed = time.monotonic() - t0
            new_ids = out_ids[0][inputs["input_ids"].shape[1]:]
            raw = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
            # Preserve raw, no normalization beyond stripping the surrounding whitespace
            # that the chat template adds. (User asked: do NOT auto-correct.)
            pred = raw.strip()

            row[f"{sec}_pred"]   = pred
            row[f"{sec}_status"] = "ok"
            fields_detail[sec] = {"pred": pred, "raw": raw, "status": "ok",
                                   "seconds": round(elapsed, 3)}

        csv_rows.append(row)
        json_results.append({"subfolder": subfolder, "sheet": sheet, "fields": fields_detail})

        # Append to CSV immediately to make the run resumable on Ctrl-C.
        with csv_path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_HEADER).writerow(row)

        if i % args.checkpoint_every == 0 or i == len(pending):
            elapsed_total = time.monotonic() - t_start
            rate = i / elapsed_total if elapsed_total > 0 else 0
            remaining = len(pending) - i
            eta = remaining / rate if rate > 0 else 0
            print(f"  {i}/{len(pending)}  rate={rate:.2f} sheets/s  "
                  f"elapsed={fmt_eta(elapsed_total)}  ETA={fmt_eta(eta)}")
            json_path.write_text(json.dumps({
                "base_model": BASE_MODEL,
                "adapter_dir": ADAPTER_DIR,
                "input_dir": str(input_dir),
                "completed": len(done_keys) + i,
                "total_sheets": len(sheets),
                "results": json_results,
            }, indent=2, ensure_ascii=False))

    runtime = time.monotonic() - t_start
    print(f"\nDONE in {fmt_eta(runtime)}")
    print(f"CSV  -> {csv_path}")
    print(f"JSON -> {json_path}")


if __name__ == "__main__":
    main()
