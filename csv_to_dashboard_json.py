"""Convert part4_predictions.csv into the JSON shape the finetune dashboard reads.

Reads:  part4_predictions.csv  (sheet, section, image, pred, raw, match_status, message)
Writes: output/infer_qwen3vl_part4.json

Section name mapping (CSV -> JSON key):
    registration_no       -> registration_no
    roll_no_written       -> roll_no
    course_code_written   -> course_code
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

CSV_PATH  = Path("part4_predictions.csv")
JSON_PATH = Path("output/infer_qwen3vl_part4.json")
FOLDER    = "part-4"

SECTION_MAP = {
    "registration_no": "registration_no",
    "roll_no_written": "roll_no",
    "course_code_written": "course_code",
}


def main() -> None:
    sheets: dict[str, dict] = {}
    with CSV_PATH.open(newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sheet = r["sheet"]
            key = SECTION_MAP.get(r["section"])
            if key is None:
                continue
            sheets.setdefault(sheet, {"folder": FOLDER, "sheet": sheet, "fields": {}})
            sheets[sheet]["fields"][key] = {
                "answer":  r["pred"],
                "cleaned": r["pred"],
                "raw":     r["raw"],
                "status":  r["match_status"],
                "message": r["message"] or "Successfully extracted",
                "seconds": 0.0,
            }

    results = sorted(sheets.values(), key=lambda x: x["sheet"])
    payload = {
        "model": "Qwen/Qwen3-VL-2B-Thinking",
        "adapter_dir": "checkpoints/qwen3vl-omr-lora",
        "input_dir": "data screen/part-4",
        "completed": len(results),
        "total": len(results),
        "results": results,
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"wrote {len(results)} sheets -> {JSON_PATH}")


if __name__ == "__main__":
    main()
