"""Sample 1500 Part-D sheets for labeling-prediction pass.

Selection:
  - All of English-1 (300 images).
  - 1200 random (seeded) from the remaining 13 subfolders.

Writes a manifest, then builds a staging directory of symlinks
(converting any .png inputs to .jpg copies so preview_omr's *.jpg
glob picks them up) under output/staging/new_data_keshav_2_1500/.

Run once before preview_omr.py.
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from PIL import Image

SOURCE_DIR = Path("output/sections/part-d/new_data_keshav_2")
STAGING_DIR = Path("output/staging/new_data_keshav_2_1500")
MANIFEST = Path("output/sampled_1500_manifest.txt")

FULL_FOLDER = "English-1"
TARGET_TOTAL = 1500
SEED = 42


def collect(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def stage(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if src.suffix.lower() == ".png":
        with Image.open(src) as im:
            im.convert("RGB").save(dst, "JPEG", quality=95)
    else:
        dst.symlink_to(src.resolve())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reset", action="store_true", help="Wipe existing staging dir first")
    args = ap.parse_args()

    if args.reset and STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)

    full_folder_path = SOURCE_DIR / FULL_FOLDER
    full = collect(full_folder_path)
    print(f"{FULL_FOLDER}: keep all {len(full)}")

    remaining_pool: list[Path] = []
    for sub in sorted(SOURCE_DIR.iterdir()):
        if not sub.is_dir() or sub.name == FULL_FOLDER:
            continue
        remaining_pool.extend(collect(sub))
    print(f"pool (non-{FULL_FOLDER}): {len(remaining_pool)} candidates")

    need = TARGET_TOTAL - len(full)
    if need < 0:
        raise SystemExit(f"{FULL_FOLDER} alone has {len(full)} > target {TARGET_TOTAL}")
    if need > len(remaining_pool):
        raise SystemExit(f"need {need} from pool of {len(remaining_pool)}")

    rng = random.Random(SEED)
    sampled = rng.sample(remaining_pool, need)
    picked = full + sampled
    print(f"total picked: {len(picked)}")

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    manifest_lines: list[str] = []
    for src in picked:
        rel = src.relative_to(SOURCE_DIR)
        dst = STAGING_DIR / rel.with_suffix(".jpg")
        stage(src, dst)
        manifest_lines.append(f"{src}\t{dst}")

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text("\n".join(manifest_lines) + "\n")
    print(f"manifest -> {MANIFEST}")
    print(f"staging  -> {STAGING_DIR}")


if __name__ == "__main__":
    main()
