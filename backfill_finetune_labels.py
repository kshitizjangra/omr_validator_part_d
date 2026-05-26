"""Backfill validator.FinetuneLabel from output/finetune_labels.json.

Idempotent: re-running updates rows in place via update_or_create on the
(folder, sheet, section) unique key. Safe to run after partial labeling.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "omr_validator.settings")

import django
django.setup()

from django.utils.dateparse import parse_datetime
from validator.models import FinetuneLabel

JSON_PATH = Path("output/finetune_labels.json")


def main() -> None:
    if not JSON_PATH.exists():
        print(f"no JSON at {JSON_PATH}; nothing to backfill")
        sys.exit(0)
    data = json.loads(JSON_PATH.read_text())
    created, updated = 0, 0
    for v in data.values():
        defaults = {
            "predicted":         v.get("predicted", ""),
            "final_text":        v.get("final_text", ""),
            "reviewer_notes":    v.get("reviewer_notes", ""),
            "matches_prediction": bool(v.get("matches_prediction", False)),
        }
        obj, was_created = FinetuneLabel.objects.update_or_create(
            folder=v["folder"], sheet=v["sheet"], section=v["section"],
            defaults=defaults,
        )
        # Set the original saved_at if present (update_or_create sets auto_now=True,
        # so override only if JSON has a timestamp we want to preserve).
        ts = parse_datetime(v.get("saved_at", "")) if v.get("saved_at") else None
        if ts is not None:
            FinetuneLabel.objects.filter(pk=obj.pk).update(saved_at=ts)
        if was_created:
            created += 1
        else:
            updated += 1
    print(f"backfill: created={created} updated={updated} total_json={len(data)}")
    print(f"DB rows now: {FinetuneLabel.objects.count()}")


if __name__ == "__main__":
    main()
