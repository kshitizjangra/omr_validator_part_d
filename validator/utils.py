"""Shared helpers: text normalization, consensus, regex validation."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

# Section type -> regex the final text must match.
#   registration_no  : 4 digits, then one of U / B / - (separator),
#                      then more digits. e.g. 2598U00091, 2563B01020, 2598-00091
#   roll_no_written  : digits only.
#   course_code_*    : 'U' followed by digits. e.g. U11006, U170006
# Bare names (no `_written`) are kept for legacy compatibility.
_NUMERIC = re.compile(r"^\d+$")
_REGISTRATION = re.compile(r"^\d{4}[UB-]\d+$")
_COURSE_CODE = re.compile(r"^U\d+$")

SECTION_VALIDATORS = {
    "registration_no":     _REGISTRATION,
    "roll_no":             _NUMERIC,
    "roll_no_written":     _NUMERIC,
    "course_code":         _COURSE_CODE,
    "course_code_written": _COURSE_CODE,
}

# Human-readable description of each rule, used for save-time error messages.
_SECTION_RULES = {
    "registration_no":     "4 digits, then U / B / -, then more digits (e.g. 2598U00091, 2563B01020, 2598-00091)",
    "roll_no":             "digits only",
    "roll_no_written":     "digits only",
    "course_code":         "letter U followed by digits (e.g. U11006)",
    "course_code_written": "letter U followed by digits (e.g. U11006)",
}


def normalize_text(text: str) -> str:
    """Strip whitespace and uppercase. Used for consensus comparison only."""
    if text is None:
        return ""
    return re.sub(r"\s+", "", text).upper()


def validate_section_text(section_type: str, text: str) -> tuple[bool, str]:
    """Return (is_valid, error_message). Unknown section types pass through."""
    pattern = SECTION_VALIDATORS.get(section_type)
    if pattern is None:
        return True, ""
    if not text:
        return False, "Value cannot be empty."
    if not pattern.match(text):
        rule = _SECTION_RULES.get(section_type, "valid characters only")
        return False, f"{section_type} must be {rule}."
    return True, ""


def find_consensus(predictions: Iterable) -> tuple[str | None, list[str]]:
    """If 2+ predictions agree (after normalization), return (consensus_text, agreeing_models).

    consensus_text is the raw text from the first agreeing prediction, so the
    user sees the prediction exactly as one model produced it.
    """
    preds = list(predictions)
    if len(preds) < 2:
        return None, []

    norm_counts = Counter(normalize_text(p.predicted_text) for p in preds if p.predicted_text)
    if not norm_counts:
        return None, []

    winner, count = norm_counts.most_common(1)[0]
    if count < 2 or not winner:
        return None, []

    agreeing = [p for p in preds if normalize_text(p.predicted_text) == winner]
    return agreeing[0].predicted_text, [p.model_name for p in agreeing]
