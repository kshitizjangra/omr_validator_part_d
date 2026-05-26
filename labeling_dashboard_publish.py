"""Publish LoRA predictions to the labeling dashboard, split into 5 batches.

Reads:  output/partd_new_predictions_for_labeling.csv
Writes: output/infer_qwen2vl_eval200.json (consumed by /finetune/)

Mode:
  --batches 5   (default)  Shuffle (seeded) the 1500 sheets and split into N
                           equal buckets. Each bucket is exposed as a dashboard
                           "folder" called batch1..batchN, so a reviewer can
                           pick one URL and label only their bucket.
  --batches 1              No split — folder == original subfolder name (used
                           for spot-checks while inference is still running).

Sheet keys are made globally unique by joining original subfolder + sheet
(e.g. "English-1__0001"), since "0001" repeats across 14 subfolders.

Image-path symlinks: output/sections/<folder>/<sheet_key> ->
output/sections/part-d/new_data_keshav_2_1500/<sub>/<sheet>.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

CSV_PATH         = Path("output/partd_new_predictions_for_labeling.csv")
JSON_OUT         = Path("output/infer_qwen2vl_eval200.json")
SECTIONS_SOURCE  = Path("output/sections/part-d/new_data_keshav_2_1500")
SECTIONS_FLAT    = Path("output/sections")
MODEL_LABEL      = "Qwen2-VL-2B + qwen2vl-omr-lora (Part-D labeling, 1500)"
SEED             = 1337
SHEET_SEP        = "__"


def field_record(pred: str, status: str) -> dict:
    is_ok = status == "ok"
    return {
        "answer":  pred,
        "cleaned": pred,
        "raw":     pred,
        "status":  "success" if is_ok else "error",
        "message": "Successfully extracted" if is_ok else status,
        "seconds": 0.0,
    }


def link(folder_dir: Path, sheet_key: str, sub: str, sheet: str) -> None:
    folder_dir.mkdir(parents=True, exist_ok=True)
    target = (SECTIONS_SOURCE / sub / sheet).resolve()
    link = folder_dir / sheet_key
    if link.is_symlink() or link.exists():
        if link.is_symlink() and Path(link).resolve() == target:
            return
        link.unlink()
    link.symlink_to(target)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batches", type=int, default=5,
                    help="Number of equal labeling batches (default 5)")
    args = ap.parse_args()
    n_batches = max(1, args.batches)

    if not CSV_PATH.exists():
        raise SystemExit(f"no CSV at {CSV_PATH}")

    raw_rows: list[dict] = []
    with CSV_PATH.open() as f:
        for r in csv.DictReader(f):
            raw_rows.append(r)
    print(f"loaded {len(raw_rows)} rows from {CSV_PATH}")

    if n_batches == 1:
        # No split — folder == original subfolder.
        sheets_per_folder: list[tuple[str, str, dict]] = []
        for r in raw_rows:
            folder = r["subfolder"]
            sheet_key = r["sheet"]
            fields = {
                "registration_no": field_record(r["registration_no_pred"], r["registration_no_status"]),
                "roll_no":         field_record(r["roll_no_pred"],         r["roll_no_status"]),
                "course_code":     field_record(r["course_code_pred"],     r["course_code_status"]),
            }
            sheets_per_folder.append((folder, sheet_key, fields))

        # No remap of image paths needed: dashboard expects
        # output/sections/<folder>/<sheet>/<section>.jpg. Easier: create a
        # parallel flat tree under output/sections/<original_sub>/<sheet>/
        # but that clashes with existing structure, so we still symlink under
        # a unique batch-style folder named identically to the sub. Skip if
        # collision — keep this path simple by always going through batched
        # mode.
        raise SystemExit("--batches 1 currently unused; default 5 is the right path")

    rng = random.Random(SEED)
    indices = list(range(len(raw_rows)))
    rng.shuffle(indices)
    # Even split: ceil for the first remainder buckets so total adds up exactly.
    base, extra = divmod(len(raw_rows), n_batches)
    sizes = [base + (1 if i < extra else 0) for i in range(n_batches)]
    print(f"batch sizes: {sizes}")

    results: list[dict] = []
    cursor = 0
    for bi in range(n_batches):
        folder = f"batch{bi + 1}"
        folder_dir = SECTIONS_FLAT / folder
        # Wipe pre-existing batch folder so re-runs don't accumulate stale links.
        if folder_dir.exists() or folder_dir.is_symlink():
            for entry in folder_dir.iterdir():
                if entry.is_symlink() or entry.is_file():
                    entry.unlink()
                else:
                    # Shouldn't happen for our symlink layout; bail loudly.
                    raise SystemExit(f"unexpected directory in {folder_dir}: {entry}")

        bucket = indices[cursor:cursor + sizes[bi]]
        cursor += sizes[bi]
        for idx in bucket:
            r = raw_rows[idx]
            sub = r["subfolder"]
            sheet = r["sheet"]
            sheet_key = f"{sub}{SHEET_SEP}{sheet}"
            link(folder_dir, sheet_key, sub, sheet)
            results.append({
                "folder": folder,
                "sheet": sheet_key,
                "fields": {
                    "registration_no": field_record(r["registration_no_pred"], r["registration_no_status"]),
                    "roll_no":         field_record(r["roll_no_pred"],         r["roll_no_status"]),
                    "course_code":     field_record(r["course_code_pred"],     r["course_code_status"]),
                },
            })

    payload = {
        "model":       MODEL_LABEL,
        "adapter_dir": "checkpoints/qwen2vl-omr-lora",
        "input_dir":   str(SECTIONS_SOURCE),
        "completed":   len(results),
        "total":       len(results),
        "results":     sorted(results, key=lambda x: (x["folder"], x["sheet"])),
    }
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"published {len(results)} sheets across {n_batches} batches -> {JSON_OUT}")


if __name__ == "__main__":
    main()
