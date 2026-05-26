"""Build OCR fine-tune JSONL from validator.FinetuneLabel (SQLite).

Reads:  validator_finetunelabel table (only rows with non-empty final_text)
Writes:
    output/finetune_train.jsonl   (80% — for training)
    output/finetune_eval.jsonl    (20% — held out for evaluation)
    output/finetune_split_manifest.json  (which sheet went where)

Each row in DB is one (folder, sheet, section). Sheet looks like
"English-1__0001"; the image lives at
output/sections/part-d/new_data_keshav_2_1500/<sub>/<sheet>/<section>.jpg.

JSONL row format matches train_qwen2vl_lora.py expectation:
    {"image": "<abs path>", "messages": [
        {"role": "user", "content": "<image>"},
        {"role": "assistant", "content": "<final_text>"}
    ]}

Split is by SHEET (not by row), so the same sheet never appears in both
train and eval — a labeler error on one sheet can't leak across the split.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "omr_validator.settings")

import django
django.setup()

from validator.models import FinetuneLabel

SECTIONS_ROOT = Path("output/sections/part-d/new_data_keshav_2_1500")
SHEET_SEP     = "__"
TRAIN_OUT     = Path("output/finetune_train.jsonl")
EVAL_OUT      = Path("output/finetune_eval.jsonl")
MANIFEST_OUT  = Path("output/finetune_split_manifest.json")
SEED          = 2026


def image_path_for(sheet_key: str, section: str) -> Path:
    """sheet_key='English-1__0001', section='roll_no' ->
    output/sections/part-d/new_data_keshav_2_1500/English-1/0001/roll_no.jpg
    """
    if SHEET_SEP not in sheet_key:
        # Old/un-namespaced rows; can't resolve image.
        return Path("")
    sub, sheet = sheet_key.split(SHEET_SEP, 1)
    return SECTIONS_ROOT / sub / sheet / f"{section}.jpg"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-frac", type=float, default=0.8,
                    help="Fraction of sheets for training (default 0.8)")
    ap.add_argument("--require-full-sheet", action="store_true",
                    help="Only include sheets where all 3 sections are labeled")
    args = ap.parse_args()

    # Pull all non-empty labels.
    rows = list(FinetuneLabel.objects.exclude(final_text="").values(
        "folder", "sheet", "section", "final_text"
    ))
    print(f"DB rows with final_text: {len(rows)}")

    # Group by sheet so we split sheet-wise.
    by_sheet: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_sheet[(r["folder"], r["sheet"])].append(r)

    if args.require_full_sheet:
        full = {k: v for k, v in by_sheet.items() if len({x["section"] for x in v}) == 3}
        print(f"sheets with 3/3 sections: {len(full)}/{len(by_sheet)}")
        by_sheet = full

    # Drop any row whose image doesn't exist on disk; report per-cause.
    kept_rows: list[dict] = []
    skipped_missing_img  = 0
    skipped_unresolvable = 0
    kept_by_sheet: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for sheet_id, items in by_sheet.items():
        for r in items:
            img = image_path_for(r["sheet"], r["section"])
            if not img.parts:
                skipped_unresolvable += 1
                continue
            if not img.is_file() or img.stat().st_size == 0:
                skipped_missing_img += 1
                continue
            r["image"] = str(img.resolve())
            kept_rows.append(r)
            kept_by_sheet[sheet_id].append(r)
    print(f"rows with image on disk: {len(kept_rows)}")
    print(f"  skipped (missing img):    {skipped_missing_img}")
    print(f"  skipped (unresolvable):   {skipped_unresolvable}")

    # Sheet-wise shuffle + 80/20 split. Same sheet never crosses the split.
    sheet_ids = sorted(kept_by_sheet.keys())
    rng = random.Random(SEED)
    rng.shuffle(sheet_ids)
    n_train_sheets = int(round(len(sheet_ids) * args.train_frac))
    train_sheets = set(sheet_ids[:n_train_sheets])
    eval_sheets  = set(sheet_ids[n_train_sheets:])
    print(f"sheets:  train={len(train_sheets)}  eval={len(eval_sheets)}")

    train_rows = [r for sid in train_sheets for r in kept_by_sheet[sid]]
    eval_rows  = [r for sid in eval_sheets  for r in kept_by_sheet[sid]]
    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)
    print(f"rows:    train={len(train_rows)}  eval={len(eval_rows)}")

    def dump(rows, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps({
                    "image": r["image"],
                    "messages": [
                        {"role": "user", "content": "<image>"},
                        {"role": "assistant", "content": r["final_text"]},
                    ],
                }, ensure_ascii=False) + "\n")

    dump(train_rows, TRAIN_OUT)
    dump(eval_rows,  EVAL_OUT)
    print(f"wrote -> {TRAIN_OUT}")
    print(f"wrote -> {EVAL_OUT}")

    MANIFEST_OUT.write_text(json.dumps({
        "seed": SEED,
        "train_frac": args.train_frac,
        "require_full_sheet": args.require_full_sheet,
        "train_sheets": [f"{a}/{b}" for a, b in sorted(train_sheets)],
        "eval_sheets":  [f"{a}/{b}" for a, b in sorted(eval_sheets)],
        "n_train_rows": len(train_rows),
        "n_eval_rows":  len(eval_rows),
    }, indent=2))
    print(f"manifest -> {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
