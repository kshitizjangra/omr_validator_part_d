"""End-to-end fine-tuned inference pipeline for newdatakeshav.

Stages:
  1. preview_omr.py    -> normalize raw scans into output/preview/part-d/newdatakeshav/
  2. extract_handwritten_partd.py -> crop 3 ROIs per sheet into output/sections/part-d/newdatakeshav/
  3. fine-tuned inference (qwen3vl-omr-lora-v2.2 LoRA on Qwen3-VL-2B-Thinking)
     -> output/infer_qwen3vl_v22.json  with {answer, status, message, seconds}

Status/message rules:
  - success                   : extraction OK, value passes the per-field regex
  - error / "Unfilled"        : crop has < INK_RATIO_UNFILLED dark pixels
  - error / "Overwritten ..." : crop has > INK_RATIO_OVERWRITTEN dark pixels
  - error / "No valid ..."    : model returned nothing parseable or regex fails

Run from project root:
    .venv/bin/python run_finetune_pipeline.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data screen/part-d/01/newdatakeshav"
PREVIEW_DIR = ROOT / "output/preview/part-d/newdatakeshav"
SECTIONS_DIR = ROOT / "output/sections/part-d/newdatakeshav"
OUT_JSON = ROOT / "output/infer_qwen3vl_v22.json"

BASE_MODEL = "Qwen/Qwen3-VL-2B-Thinking"
ADAPTER_DIR = ROOT / "qwen3vl-omr-lora-v2.2"

PROMPTS = {
    "registration_no": "Read the handwritten registration number. Reply with the characters only (digits and letters as written), no spaces, no explanation.",
    "roll_no":         "Read the handwritten roll number. Reply with the digits only, no spaces, no explanation.",
    "course_code":     "Read the handwritten course code. Reply with the characters only (1 letter + digits, e.g. U12028), no spaces, no explanation.",
}

VALIDATORS = {
    "registration_no": re.compile(r"^[A-Za-z0-9\-]{6,14}$"),
    "roll_no":         re.compile(r"^\d{6,9}$"),
    "course_code":     re.compile(r"^[A-Za-z]\d{3,6}$"),
}

# Ink-ratio thresholds (fraction of dark pixels in the crop).
INK_RATIO_UNFILLED = 0.005
INK_RATIO_OVERWRITTEN = 0.55

MAX_NEW_TOKENS = 96


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- stage 1+2
def run_preview() -> None:
    log("STAGE 1/3: preview_omr.py — normalising sheets")
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(ROOT / "preview_omr.py"),
        str(RAW_DIR),
        "-o", str(PREVIEW_DIR),
        "--no-grid",
    ]
    subprocess.run(cmd, check=True)


def run_extract() -> None:
    log("STAGE 2/3: extract_handwritten_partd.py — cropping 3 ROIs")
    # extract_handwritten_partd.py uses hardcoded INPUT/OUTPUT dirs. Patch via env-free
    # subprocess by overriding sys.argv? It has no CLI. Simpler: run a tiny inline crop
    # so we only process the newdatakeshav subtree, not the whole preview folder.
    import importlib.util
    spec = importlib.util.spec_from_file_location("extract_handwritten_partd", ROOT / "extract_handwritten_partd.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    images = sorted(PREVIEW_DIR.rglob("*.jpg"))
    images = [p for p in images if not p.name.startswith("_") and not p.stem.endswith("_grid")]
    log(f"  found {len(images)} normalised sheets under {PREVIEW_DIR.relative_to(ROOT)}")
    ok = 0
    for i, img_path in enumerate(images, 1):
        stem = img_path.relative_to(PREVIEW_DIR).with_suffix("")
        out_dir = SECTIONS_DIR / stem
        if mod.extract_sections(str(img_path), str(out_dir)):
            ok += 1
        if i % 50 == 0 or i == len(images):
            log(f"  extracted {i}/{len(images)} sheets")
    log(f"  -> {ok}/{len(images)} sheets -> {SECTIONS_DIR.relative_to(ROOT)}/<sub>/<sheet>/")


# ----------------------------------------------------------------- stage 3
def _ink_ratio(image_path: Path) -> float:
    """Fraction of dark pixels in the crop (Otsu threshold)."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return float(np.count_nonzero(binary)) / float(binary.size)


def _clean_answer(raw: str) -> str:
    """Strip thinking preamble, keep the longest alphanumeric chunk."""
    if not raw:
        return ""
    text = raw
    if "</think>" in text:
        text = text.split("</think>")[-1]
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    tail = lines[-1] if lines else text
    chunks = re.findall(r"[A-Za-z0-9\-]+", tail) or re.findall(r"[A-Za-z0-9\-]+", text)
    if not chunks:
        return ""
    with_digits = [c for c in chunks if any(ch.isdigit() for ch in c)]
    return max(with_digits or chunks, key=len)


def _classify(section_type: str, ink: float, cleaned: str) -> tuple[str, str]:
    """Apply the status/message rules."""
    if ink < INK_RATIO_UNFILLED:
        return "error", "Unfilled"
    if ink > INK_RATIO_OVERWRITTEN:
        return "error", "Overwritten or unclear handwriting"
    if not cleaned:
        return "error", "No valid readable text found"
    validator = VALIDATORS.get(section_type)
    if validator is not None and not validator.match(cleaned):
        return "error", "No valid readable text found"
    return "success", "Successfully extracted"


def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    log(f"Loading base {BASE_MODEL} on {device} ...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    dtype = torch.float16 if device == "mps" else torch.float32
    base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=dtype, device_map=device)
    log(f"Attaching LoRA adapter from {ADAPTER_DIR.relative_to(ROOT)} ...")
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    model.eval()
    log(f"  model ready in {time.time()-t0:.1f}s")
    return processor, model, device


def infer_one(processor, model, image_path: Path, prompt: str, device: str) -> tuple[str, float]:
    img = Image.open(image_path).convert("RGB")
    messages = [{
        "role": "user",
        "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(device)
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    out = gen[0][inputs["input_ids"].shape[1]:]
    raw = processor.tokenizer.decode(out, skip_special_tokens=True).strip()
    return raw, time.time() - t0


def run_inference() -> dict:
    log("STAGE 3/3: fine-tuned inference (qwen3vl-omr-lora-v2.2)")
    sheets = []
    for sub in sorted(SECTIONS_DIR.iterdir()):
        if not sub.is_dir():
            continue
        for sd in sorted(sub.iterdir()):
            if sd.is_dir():
                sheets.append(sd)
    log(f"  {len(sheets)} sheets x {len(PROMPTS)} fields = {len(sheets) * len(PROMPTS)} inferences queued")

    processor, model, device = load_model()

    results = []
    field_counts = {k: {"success": 0, "error": 0} for k in PROMPTS}
    overall = {"success": 0, "error": 0}
    t_total = time.time()
    for i, sd in enumerate(sheets, 1):
        sub = sd.parent.name
        stem = sd.name
        fields = {}
        for sec, prompt in PROMPTS.items():
            img_path = sd / f"{sec}.jpg"
            if not img_path.exists():
                fields[sec] = {
                    "answer": "", "cleaned": "", "raw": "",
                    "status": "error", "message": "Crop missing",
                    "ink_ratio": 0.0, "seconds": 0.0,
                }
                field_counts[sec]["error"] += 1
                overall["error"] += 1
                continue
            ink = _ink_ratio(img_path)
            raw, dt = infer_one(processor, model, img_path, prompt, device)
            cleaned = _clean_answer(raw)
            status, message = _classify(sec, ink, cleaned)
            field_counts[sec][status] += 1
            overall[status] += 1
            fields[sec] = {
                "answer": cleaned,
                "cleaned": cleaned,
                "raw": raw,
                "status": status,
                "message": message,
                "ink_ratio": round(ink, 4),
                "seconds": round(dt, 2),
            }
        results.append({"folder": sub, "sheet": stem, "fields": fields})

        elapsed = time.time() - t_total
        eta = elapsed / i * (len(sheets) - i)
        log(
            f"[{i}/{len(sheets)}] {sub}/{stem}  "
            f"reg={fields['registration_no']['cleaned'][:14]:<14}  "
            f"roll={fields['roll_no']['cleaned'][:9]:<9}  "
            f"course={fields['course_code']['cleaned'][:8]:<8}  "
            f"ETA {eta/60:.1f}m"
        )
        # Persist after every sheet so partial progress survives interruption.
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps({
            "model": "qwen3vl-omr-lora-v2.2 (LoRA on Qwen3-VL-2B-Thinking)",
            "adapter_dir": str(ADAPTER_DIR.relative_to(ROOT)),
            "input_dir": str(RAW_DIR.relative_to(ROOT)),
            "completed": i,
            "total": len(sheets),
            "results": results,
        }, indent=2))

    total_fields = sum(overall.values())
    log("=" * 70)
    log(f"DONE in {(time.time()-t_total)/60:.1f}m. Wrote {OUT_JSON.relative_to(ROOT)}")
    log(f"Per-field extraction-success rate (no ground-truth labels available):")
    for sec, c in field_counts.items():
        n = c["success"] + c["error"]
        pct = 100.0 * c["success"] / max(n, 1)
        log(f"  {sec:18s}: {c['success']}/{n} success ({pct:.1f}%)")
    pct = 100.0 * overall["success"] / max(total_fields, 1)
    log(f"  {'OVERALL':18s}: {overall['success']}/{total_fields} success ({pct:.1f}%)")
    log("NOTE: 'accuracy' here = extraction-success rate (pixel rules + per-field regex).")
    log("      True character-level accuracy requires ground-truth labels for these sheets.")

    return {"per_field": field_counts, "overall": overall}


def main() -> None:
    log(f"Pipeline target: {RAW_DIR.relative_to(ROOT)}")
    run_preview()
    run_extract()
    run_inference()


if __name__ == "__main__":
    main()
