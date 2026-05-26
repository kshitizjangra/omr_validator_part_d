"""
Extract the 3 handwritten ROI sections from each normalized Part-D preview.

Reads:  output/preview/part-d/**/*.jpg        (normalized 801x1624 previews)
Writes: output/sections/part-d/<subfolders>/<image_stem>/<section>.jpg

For each preview, three regions are cropped and saved as separate files:
    registration_no.jpg   (handwritten registration-number row  -> green box)
    roll_no.jpg           (handwritten roll-number row           -> orange box)
    course_code.jpg       (handwritten course-code row           -> purple box)

The ROI rectangles ARE the highlighted boxes — given here as exact coordinates
in the 801x1624 normalized space (calibrated and verified across scan batches).
Crops are taken by direct pixel slicing: no resizing, no rotation, so the
resolution and orientation are preserved. No OCR.

Usage:
    python extract_handwritten_partd.py
    python extract_handwritten_partd.py --input-dir <preview_root> --output-dir <sections_root>
"""
import argparse
import cv2, glob, os

INPUT_DIR  = "output/preview/part-d/MIC"
OUTPUT_DIR = "output/sections/part-d/MIC"

# Normalized preview size the coordinates below live in.
TARGET_SIZE = (801, 1624)

# section name -> (x1, y1, x2, y2) ROI in TARGET_SIZE space. y1 raised ~35px
# from the printed cell-row so each crop now also includes the section label
# above it (REGISTRATION NO. / ROLL NUMBER / COURSE CODE).
SECTIONS = {
    "registration_no": (48, 289, 545, 376),     # green box  (label + cells)
    "roll_no":         (52, 377, 410, 454),     # orange box (label + cells)
    "course_code":     (218, 848, 525, 920),    # purple box (label + cells)
}


def extract_sections(image_path, out_dir):
    """Crop the 3 ROIs from one preview into out_dir. Returns True on success."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"SKIP: cannot read {image_path}")
        return False

    h, w = img.shape[:2]
    if (w, h) != TARGET_SIZE:                      # previews are already this size
        img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    os.makedirs(out_dir, exist_ok=True)
    for name, (x1, y1, x2, y2) in SECTIONS.items():
        crop = img[y1:y2, x1:x2]                   # direct slice: no resample/rotate
        cv2.imwrite(os.path.join(out_dir, f"{name}.jpg"), crop)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=INPUT_DIR,
                    help="Root of normalized previews (default: %(default)s)")
    ap.add_argument("--output-dir", default=OUTPUT_DIR,
                    help="Root for extracted section crops (default: %(default)s)")
    args = ap.parse_args()

    input_dir, output_dir = args.input_dir, args.output_dir
    # Recurse and mirror subfolders; basenames repeat across them (each folder
    # has 0001.jpg, ...), so every image gets its own <stem>/ folder of crops.
    images = sorted(
        p for p in glob.glob(os.path.join(input_dir, "**", "*.jpg"), recursive=True)
        if not os.path.basename(p).startswith("_")
        and not os.path.basename(p).endswith("_grid.jpg")
    )
    if not images:
        print(f"No .jpg images found under {input_dir}")
        return

    print(f"Found {len(images)} preview sheets under {input_dir}")
    ok = 0
    for img_path in images:
        stem = os.path.splitext(os.path.relpath(img_path, input_dir))[0]  # Home-Science-11/0001
        if extract_sections(img_path, os.path.join(output_dir, stem)):
            ok += 1

    print(f"\nDone. {ok}/{len(images)} sheets x {len(SECTIONS)} crops -> {output_dir}/<subfolder>/<stem>/")


if __name__ == "__main__":
    main()
