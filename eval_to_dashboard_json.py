"""Convert eval_qwen2vl_lora_200.json into the dashboard JSON shape.

Reads:  output/eval_qwen2vl_lora_200.json
Writes: output/infer_qwen2vl_eval200.json   (point FINETUNE_JSON_PATH here)
"""
from __future__ import annotations

import json
from pathlib import Path

SRC = Path("output/eval_qwen2vl_lora_200.json")
DST = Path("output/infer_qwen2vl_eval200.json")
FOLDER = "part-4"  # images live at output/sections/part-4/<sheet>/

# eval file uses "registration_no" / "roll_no" / "course_code" already
# (taken from image filename in eval_qwen2vl_lora.py:section_of()).


def main() -> None:
    src = json.loads(SRC.read_text())

    sheets: dict[str, dict] = {}
    for r in src["results"]:
        sheet = Path(r["image"]).parent.name  # D3_0618
        sec   = r["section"]
        sheets.setdefault(sheet, {"folder": FOLDER, "sheet": sheet, "fields": {}})
        status = "success" if r["match"] else "error"
        if r["match"]:
            message = "Successfully extracted"
        else:
            message = f"mismatch: label={r['label']!r} pred={r['pred']!r}"
        sheets[sheet]["fields"][sec] = {
            "answer":  r["pred"],
            "cleaned": r["pred"],
            "raw":     r["pred"],
            "status":  status,
            "message": message,
            "seconds": r["seconds"],
            "label":   r["label"],
        }

    results = sorted(sheets.values(), key=lambda x: x["sheet"])
    payload = {
        "model": src["base_model"],
        "adapter_dir": src["adapter_dir"],
        "input_dir": "output/sections/part-4 (eval split 1600..1800)",
        "completed": len(results),
        "total": len(results),
        "exact_match": src["exact_match"],
        "exact_match_pct": src["exact_match_pct"],
        "per_section": src["per_section"],
        "results": results,
    }
    DST.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"wrote {len(results)} sheets -> {DST}")


if __name__ == "__main__":
    main()
