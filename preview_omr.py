"""Generate a normalized OMR sheet preview for manual ROI inspection.

This utility ONLY produces a deskewed, normalized preview image (plus an
optional coordinate-grid overlay). It does NOT run OCR, crop fields, or
extract any text — the normalized image is meant for you to eyeball ROI
pixel coordinates yourself, in the same coordinate space as the template's
``pageDimensions``.

Pipeline: read -> crop to timing marks -> normalize to pageDimensions -> save.
"""

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("preview_omr")

# Timing marks repeat every ~67px and the Part-D template spans ~45 rows. The
# bottom row is often under-detected, but the top row + spacing are rock-stable,
# so we anchor scale on this fixed source-pixel span rather than the flaky
# bottom marks. Exact value only sets the coordinate system — it is identical
# for every sheet, which is what keeps content aligned across scan batches.
DEFAULT_TIMING_SPAN = 3015


def detect_timing_marks(gray: np.ndarray) -> np.ndarray | None:
    """Detect the solid dark timing marks along the edges of the OMR sheet.

    Returns an (N, 5) array of (cx, cy, w, h, area) per mark, or None.
    """
    _, binary = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    marks = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, cw, ch = cv2.boundingRect(cnt)
        if area < 200 or area > 10000:          # timing marks are medium-sized
            continue
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area == 0 or area / hull_area < 0.7:   # must be solid/filled
            continue
        if max(cw, ch) / (min(cw, ch) + 1e-5) > 5:     # not a thin sliver
            continue
        marks.append((x + cw / 2, y + ch / 2, cw, ch, area))

    return np.array(marks) if marks else None


def fit_line_ransac(x_coords, y_coords, iterations=3, percentile=70, min_pts=3):
    """Fit y = m*x + c with iterative outlier rejection. Returns (m, c) or None."""
    if len(x_coords) < min_pts:
        return None
    coeffs = np.polyfit(x_coords, y_coords, 1)
    for _ in range(iterations):
        residuals = np.abs(y_coords - np.polyval(coeffs, x_coords))
        inliers = residuals <= np.percentile(residuals, percentile)
        if np.sum(inliers) < 3:
            break
        coeffs = np.polyfit(x_coords[inliers], y_coords[inliers], 1)
    return coeffs


def _load_page_dimensions(template_path: Path) -> tuple[int, int]:
    """Read (width, height) from the template's pageDimensions."""
    with template_path.open() as f:
        template_json = json.load(f)
    width, height = template_json["pageDimensions"]
    return int(width), int(height)


def _intersect(lr_coeffs, tb_coeffs):
    """Intersect a left/right line (x = a*y + b) with a top/bottom line (y = c*x + d)."""
    a, b = lr_coeffs
    c, d = tb_coeffs
    denom = 1 - a * c
    if abs(denom) < 1e-10:
        return None
    x = (a * d + b) / denom
    y = c * x + d
    return (x, y)


def _stable_corners(marks: np.ndarray, span: int = DEFAULT_TIMING_SPAN) -> dict | None:
    """Pick 4 corners anchored on stable timing-mark features.

    The top row and the left/right columns are reliably detected; the bottom
    row often is not. So we fit the left/right column lines and the top-row
    line, take the two TOP corners from their intersections, then drop the
    BOTTOM corners a fixed ``span`` (source pixels) down the column lines
    rather than trusting the flaky bottom marks. Since every scan shares the
    same mark spacing (~67px), this fixed span yields the same crop region —
    and therefore the same content positions — on every sheet.

    Returns a corner dict, or None if the edges can't be fit (caller falls
    back to resizing the original).
    """
    x, y = marks[:, 0], marks[:, 1]
    x_lo, x_hi = x.min(), x.max()
    x_band = (x_hi - x_lo) * 0.15

    left = marks[x < x_lo + x_band]
    right = marks[x > x_hi - x_band]
    # The crop is anchored on the columns, so they must be solid.
    if len(left) < 3 or len(right) < 3:
        return None

    # True top row = the higher of the two COLUMN tops. Anchoring on the columns
    # (not the global topmost mark) ignores a speckle floating above the grid in
    # the middle — it belongs to neither column. For each column we take the
    # first mark that is part of the regular ~67px run (its next neighbour is
    # within ~one gap), which also rejects an isolated speckle above a column
    # edge. Taking the min tolerates one column's top being covered (e.g. by an
    # office stamp) — the other, intact column wins.
    def _col_top(col_ys):
        cys = np.sort(col_ys)
        for i in range(len(cys) - 1):
            if cys[i + 1] - cys[i] <= 100:
                return float(cys[i])
        return float(cys[0])

    top_row_y = min(_col_top(left[:, 1]), _col_top(right[:, 1]))
    # Top-row band: around top_row_y but above the second row (one gap down),
    # so the second row of column marks can't drag the anchor downward.
    top = marks[(y >= top_row_y - 30) & (y <= top_row_y + 50)]

    left_line = fit_line_ransac(left[:, 1], left[:, 0])    # x = a*y + b
    right_line = fit_line_ransac(right[:, 1], right[:, 0])
    if left_line is None or right_line is None:
        return None

    # Top edge: if >=2 top-row marks are present, fit a (possibly tilted) line.
    # Otherwise the top corner was cut off or covered (e.g. by an office stamp);
    # fall back to a HORIZONTAL edge at the topmost detected row. The column
    # lines still carry the page alignment, so this recovers sheets that would
    # otherwise be uncroppable instead of dropping them to a raw resize.
    top_line = fit_line_ransac(top[:, 0], top[:, 1], min_pts=2) if len(top) >= 2 else None
    if top_line is None:
        top_line = (0.0, float(top_row_y))

    tl = _intersect(left_line, top_line)
    tr = _intersect(right_line, top_line)
    if tl is None or tr is None:
        return None

    bl_y, br_y = tl[1] + span, tr[1] + span
    bl = (left_line[0] * bl_y + left_line[1], bl_y)
    br = (right_line[0] * br_y + right_line[1], br_y)

    return {"top_left": tl, "top_right": tr, "bottom_right": br, "bottom_left": bl}


def _four_point_warp(image: np.ndarray, corners: dict, top_margin_frac: float = 0.0) -> np.ndarray:
    """Deskew the quadrilateral defined by 4 corner marks into a flat rect.

    The destination size is the bounding box of the detected corners, so the
    crop keeps roughly native resolution; normalization to the canonical page
    size happens as a separate step.

    ``top_margin_frac`` reserves extra canvas above the top edge (as a fraction
    of the detected grid height) and maps the timing-mark quad below it. The
    content above the top marks — the barcode/header band — is then genuinely
    sampled into that reserved strip instead of being clipped. Because the
    margin scales with each sheet's grid height, the same proportion of canvas
    is reserved on every sheet, so the normalized result stays consistent.
    """
    tl = np.array(corners["top_left"], dtype=np.float32)
    tr = np.array(corners["top_right"], dtype=np.float32)
    br = np.array(corners["bottom_right"], dtype=np.float32)
    bl = np.array(corners["bottom_left"], dtype=np.float32)

    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    top_pad = int(round(height * top_margin_frac))

    src_pts = np.array([tl, tr, br, bl], dtype=np.float32)
    dst_pts = np.array(
        [
            [0, top_pad],
            [width - 1, top_pad],
            [width - 1, top_pad + height - 1],
            [0, top_pad + height - 1],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(image, M, (width, height + top_pad))


def _crop_to_timing_marks(
    image: np.ndarray, top_margin_frac: float = 0.0
) -> tuple[np.ndarray | None, str | None]:
    """Detect the edge timing marks and deskew-crop to them.

    Returns (cropped_image, None) on success, or (None, reason) on failure.
    ``top_margin_frac`` is forwarded to the warp to keep the barcode/header
    band above the top timing marks (see :func:`_four_point_warp`).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)

    marks = detect_timing_marks(gray_blur)
    if marks is None or len(marks) < 10:
        found = 0 if marks is None else len(marks)
        return None, f"not enough timing marks (found {found}, need >= 10)"

    corners = _stable_corners(marks)
    if corners is None:
        return None, "could not fit timing-mark edges (left/right columns + top row)"

    xs = [corners[k][0] for k in corners]
    ys = [corners[k][1] for k in corners]
    if (max(xs) - min(xs) < 100) or (max(ys) - min(ys) < 200):
        return None, "degenerate corners (timing marks on one edge likely missed)"

    return _four_point_warp(image, corners, top_margin_frac), None


def _crop_sheet(image: np.ndarray, top_margin_frac: float = 0.0) -> tuple[np.ndarray, str | None]:
    """Crop to the timing marks. Returns (image, None) on success, or
    (resized_original, reason) if the timing-mark crop failed — the reason is
    what the batch run flags for review."""
    cropped, error = _crop_to_timing_marks(image, top_margin_frac)
    if cropped is None:
        logger.warning("Timing-mark crop failed (%s); resizing original image instead", error)
        return image, error
    logger.info(
        "Timing-mark crop applied: cropped_size=%sx%s",
        cropped.shape[1],
        cropped.shape[0],
    )
    return cropped, None


def _normalize_sheet(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    logger.info(
        "Normalizing sheet to target_size=%sx%s",
        target_size[0],
        target_size[1],
    )
    normalized = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    return normalized


def _draw_grid(image: np.ndarray, minor: int = 50, major: int = 100) -> np.ndarray:
    """Overlay a labeled coordinate grid to help read off ROI pixel coords.

    Minor gridlines every ``minor`` px (light gray); major gridlines every
    ``major`` px (red) with axis labels along the top and left edges.
    """
    out = image.copy()
    h, w = out.shape[:2]
    minor_color = (200, 200, 200)
    major_color = (0, 0, 255)
    label_color = (0, 0, 255)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for x in range(0, w, minor):
        cv2.line(out, (x, 0), (x, h), minor_color, 1)
    for y in range(0, h, minor):
        cv2.line(out, (0, y), (w, y), minor_color, 1)

    for x in range(0, w, major):
        cv2.line(out, (x, 0), (x, h), major_color, 1)
        cv2.putText(out, str(x), (x + 2, 14), font, 0.35, label_color, 1, cv2.LINE_AA)
    for y in range(0, h, major):
        cv2.line(out, (0, y), (w, y), major_color, 1)
        cv2.putText(out, str(y), (2, y + 14), font, 0.35, label_color, 1, cv2.LINE_AA)

    return out


def generate_preview(
    image_path: Path,
    output_dir: Path,
    template_path: Path,
    grid: bool = True,
    top_margin_frac: float = 0.0,
) -> str | None:
    """Produce a normalized preview (and optional grid overlay) for one sheet.

    Returns None on a clean timing-mark crop, or a short reason string if the
    sheet had to fall back to a raw resize (so callers can flag it for review).
    """
    image = cv2.imread(str(image_path))
    if image is None:
        logger.error("Could not read %s", image_path)
        return "could not read image"

    target_size = _load_page_dimensions(template_path)

    cropped, crop_error = _crop_sheet(image, top_margin_frac)
    normalized = _normalize_sheet(cropped, target_size)

    output_dir.mkdir(parents=True, exist_ok=True)
    clean_path = output_dir / f"{image_path.stem}.jpg"
    cv2.imwrite(str(clean_path), normalized)
    logger.info("Saved normalized preview -> %s", clean_path)

    if grid:
        grid_path = output_dir / f"{image_path.stem}_grid.jpg"
        cv2.imwrite(str(grid_path), _draw_grid(normalized))
        logger.info("Saved grid overlay      -> %s", grid_path)

    return crop_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image",
        nargs="?",
        default="data screen/part-d/01/img_0001.jpg",
        help="A single input OMR image, or a folder of .jpg images to batch",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default="output/preview/part-d",
        help="Directory to write the preview image(s) into",
    )
    parser.add_argument(
        "-t", "--template",
        default="template_partd.json",
        help="Template JSON whose pageDimensions define the normalized size",
    )
    grid_group = parser.add_mutually_exclusive_group()
    grid_group.add_argument(
        "--grid", dest="grid", action="store_true", default=None,
        help="Also write the labeled coordinate-grid overlay (default for a "
             "single image; off for a folder batch)",
    )
    grid_group.add_argument(
        "--no-grid", dest="grid", action="store_false", default=None,
        help="Skip the coordinate-grid overlay (clean preview only)",
    )
    parser.add_argument(
        "--top-margin",
        type=float,
        default=0.0,
        help="Extra canvas above the top timing-mark row, as a fraction of the "
             "span (default: 0.0). Not normally needed — the true top row sits "
             "above the barcode, so the barcode is already included.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    input_path = Path(args.image)
    output_dir = Path(args.output_dir)
    template_path = Path(args.template)

    if input_path.is_dir():
        # Folder batch: default to clean previews only (grids are an inspection
        # aid you run on a few sheets, not all of them). Recurse into
        # subfolders and mirror their structure in the output, because
        # basenames repeat across folders (each subfolder has 0001.jpg, ...).
        grid = bool(args.grid)  # None -> False
        images = sorted(
            p for p in input_path.rglob("*.jpg")
            if not p.name.startswith("_") and not p.stem.endswith("_grid")
        )
        logger.info("Batch: %d images under %s (grid=%s)", len(images), input_path, grid)
        logger.setLevel(logging.WARNING)  # quiet per-image info; keep warnings
        flagged: dict[str, str] = {}
        for i, img_path in enumerate(images, 1):
            rel = img_path.relative_to(input_path)               # e.g. Home-Science-11/0001.jpg
            reason = generate_preview(
                img_path, output_dir / rel.parent, template_path, grid, args.top_margin
            )
            if reason is not None:
                flagged[str(rel)] = reason                       # relative path -> unique key
            if i % 50 == 0 or i == len(images):
                print(f"  processed {i}/{len(images)} ...")

        ok = len(images) - len(flagged)
        print(f"Done: {ok}/{len(images)} clean crops, {len(flagged)} flagged for review")
        # Auto-flag report: at any scale this lists exactly the sheets that need
        # a human look, so no filenames ever have to be hardcoded.
        report = output_dir / "_flagged.txt"
        if flagged:
            report.write_text("".join(f"{name}\t{why}\n" for name, why in sorted(flagged.items())))
            print(f"  flagged sheets -> {report}")
        elif report.exists():
            report.unlink()  # clear a stale report from a previous run
    else:
        # Single image: grid on by default.
        grid = True if args.grid is None else args.grid
        reason = generate_preview(input_path, output_dir, template_path, grid, args.top_margin)
        if reason is not None:
            print(f"FLAGGED: {input_path.name} — {reason}")


if __name__ == "__main__":
    main()
