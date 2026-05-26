"""Build OCR fine-tune JSONL from data3_final_text.csv.

Maps old CSV image paths to local sections/part-4 folder.
Keeps only rows with existing image + non-empty final_text.
Writes JSONL in chat format: {"messages":[{role:user, content:"<image>"},{role:assistant, content:label}]}
Stores image path in a parallel "image" key (chat content alone can't carry the file path).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

CSV_PATH  = Path("data3_final_text.csv")
OUT_PATH  = Path("output/finetune_dataset.jsonl")


def main() -> None:
    kept = 0
    skipped_missing_img  = 0
    skipped_empty_label  = 0
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with CSV_PATH.open(newline="") as f_in, OUT_PATH.open("w") as f_out:
        for r in csv.DictReader(f_in):
            label = (r.get("final_text") or "").strip()
            if not label:
                skipped_empty_label += 1
                continue

            img_path = Path(r["image"])
            if not img_path.is_file() or img_path.stat().st_size == 0:
                skipped_missing_img += 1
                continue

            example = {
                "image": str(img_path),
                "messages": [
                    {"role": "user", "content": "<image>"},
                    {"role": "assistant", "content": label},
                ],
            }
            f_out.write(json.dumps(example, ensure_ascii=False) + "\n")
            kept += 1

    print(f"kept:                 {kept}")
    print(f"skipped (empty):      {skipped_empty_label}")
    print(f"skipped (missing img):{skipped_missing_img}")
    print(f"wrote -> {OUT_PATH}")


if __name__ == "__main__":
    main()
