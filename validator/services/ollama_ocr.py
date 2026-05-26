"""OCR via a remote (or local) Ollama HTTP server.

Flow per section image:

    JPG bytes  ->  base64 string  ->  POST /api/generate  ->  JSON response
                                              |
                                              v
                                    OllamaResponse (pydantic)
                                              |
                                              v
                                    OcrOutput (pydantic)  ->  saved to DB

Talks straight HTTP — no SDK in the middle. Verified by mirroring the
exact request shape that works with ``curl``.

Configure via two env-overridable settings:
    settings.OLLAMA_HOST    e.g. http://192.168.1.26:11434
    settings.OLLAMA_MODEL   e.g. qwen3.5:9b, qwen2.5vl:7b, llava:13b
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

# pyrefly: ignore [missing-import]
from django.conf import settings
from pydantic import BaseModel, Field

from .base import BaseOcrService, OcrResult

logger = logging.getLogger(__name__)


# Section-specific prompts. Each tells the model the EXACT shape of the value
# so it can constrain its output. Falls back to a generic prompt for unknown
# section types.
PROMPTS: dict[str, str] = {
    "registration_no": (
        "Role: You are an expert OCR assistant specializing in OMR handwritten sheets.\n"
        "Context: This image shows the REGISTRATION NUMBER row of an OMR exam form with handwritten characters written inside separate boxes.\n"
        "\n"
        "Task:\n"
        "- Read ONLY the valid handwritten characters present clearly inside the boxes.\n"
        "- Extract the registration number from LEFT to RIGHT.\n"
        "\n"
        "EMPTY / BLANK BOXES (critical):\n"
        "- If the ENTIRE row is blank (no visible handwriting in any box), output EMPTY STRING.\n"
        "- NEVER output a generic placeholder like '1234567890', '0000000000', or any sequence you\n"
        "  did not actually read from the image. Blank means EMPTY, not 'guess a number'.\n"
        "- If only some boxes are blank, output only the boxes you can read.\n"
        "\n"
        "Critical Rules:\n"
        "- Ignore any overwritten, scribbled, crossed, patched, flooded, heavily darkened, double-written, or triple-written characters.\n"
        "- If a box contains multiple overlapping characters or the handwriting is unclear/confusing, DO NOT guess.\n"
        "- If ink patches, flood marks, smudges, corrections, or strike-through marks are present, ignore that box completely.\n"
        "- Leave unclear or invalid boxes BLANK.\n"
        "- Leave empty boxes BLANK.\n"
        "- NEVER hallucinate or predict missing characters.\n"
        "- Output ONLY characters that are confidently readable.\n"
        "Constraints:\n"
        "- The value is ALPHANUMERIC and may contain letters (A-Z), digits (0-9), and dashes (like hyphens '-' or em dashes '—').\n"
        "- Em Dash Handling: If a student has used em dashes (—), en dashes, or hyphens, output them as a standard dash (-) in the final output.\n"
        "- Dash Count: The number of dashes can be 1, 2, 3, or more. Double-check the image to ensure all dashes are captured and included exactly at their correct positions.\n"
        "- Batch Hint (25): If the registration number starts with '25' (indicating the 2025 batch), there is a high probability that the character after the first 4 numbers is 'U' (i.e. 'U' is the 5th character).\n"
        "- Batch Hint (24, 23): If the registration number starts with '24' or '23' (indicating the 2024 or 2023 batch), there is a high probability that the 5th character is the letter 'B'.\n"
        "- Output Format: Output ONLY the final extracted registration number string. Do not include spaces, markdown formatting, or any extra explanation.\n"
        "\n"
        "Character Rules:\n"
        "- The value is ALPHANUMERIC and may contain letters (A-Z), digits (0-9), and dashes (-).\n"
        "- Convert em dash (—) or en dash to normal dash (-).\n"
        "- Preserve all clearly visible dashes in correct positions.\n"
        "\n"
        "Hints:\n"
        "- If the number starts with '25', the 5th character is likely 'U'.\n"
        "- If the number starts with '24' or '23', the 5th character is likely 'B'.\n"
        "- Use these hints ONLY when the character is visually readable.\n"
        "- NEVER force or predict characters using hints.\n"
        "\n"
        "Output Rules:\n"
        "- Output ONLY the final extracted value.\n"
        "- No spaces.\n"
        "- No explanation.\n"
        "- No markdown.\n"
        "- No placeholder text.\n"
        "- If nothing is confidently readable, output EMPTY STRING.\n"
    ),

    "roll_no_written": (
        "Role: You are an expert OCR assistant specializing in OMR handwritten sheets.\n"
        "Context: This image shows the ROLL NUMBER row of an OMR form.\n"
        "\n"
        "Task:\n"
        "- Read ONLY clearly visible handwritten digits from LEFT to RIGHT.\n"
        "\n"
        "EMPTY / BLANK BOXES (critical):\n"
        "- If the ENTIRE row is blank, output EMPTY STRING.\n"
        "- NEVER output a generic placeholder like '1234567' or '0000000'. Blank means EMPTY,\n"
        "  not 'invent digits'.\n"
        "\n"
        "Critical Rules:\n"
        "- ONLY digits (0-9) are allowed.\n"
        "- Ignore overwritten, double-written, triple-written, scribbled, patched, flooded, or unclear digits.\n"
        "- Ignore heavily darkened or corrected boxes.\n"
        "- If a box is unclear or contains overlapping digits, leave it BLANK.\n"
        "- Leave empty boxes BLANK.\n"
        "- NEVER guess or predict missing digits.\n"
        "- Output ONLY confidently readable digits.\n"
        "\n"
        "Output Rules:\n"
        "- Output ONLY the final extracted digits.\n"
        "- No spaces.\n"
        "- No punctuation.\n"
        "- No explanation.\n"
        "- If nothing is readable, output EMPTY STRING.\n"
    ),

    "course_code_written": (
        "Role: You are an expert OCR assistant specializing in OMR handwritten sheets.\n"
        "Context: This image shows the COURSE CODE row of an OMR form.\n"
        "\n"
        "Task:\n"
        "- Read the handwritten course code from LEFT to RIGHT.\n"
        "\n"
        "STRICT FORMAT (this NEVER changes):\n"
        "- The FIRST character is ALWAYS the letter 'U' (uppercase).\n"
        "- ALL remaining characters are ALWAYS DIGITS (0-9). NEVER letters, NEVER alphabetic, NEVER symbols.\n"
        "- Valid examples: U12028, U10074, U22011. Invalid: UA1028, U120O8 (the O is a zero), 12028.\n"
        "- If you see what looks like a letter after the first position, it MUST be re-read as the\n"
        "  closest digit ('O'->'0', 'I'->'1', 'B'->'8', 'S'->'5', 'Z'->'2', 'l'->'1', 'A'->'4', etc).\n"
        "\n"
        "EMPTY / BLANK BOXES (critical):\n"
        "- If the row is fully empty (no handwriting visible in any box), output EMPTY STRING.\n"
        "- If only some boxes are blank, output the readable digits and SKIP the blanks — do NOT fill\n"
        "  them with random digits, do NOT extend a sequence (e.g. never invent '1234567890').\n"
        "- NEVER output a generic placeholder sequence like '1234567890' or '0000000'.\n"
        "\n"
        "Critical Rules:\n"
        "- Ignore overwritten, scribbled, flooded, patched, corrected, double-written, or unclear characters.\n"
        "- If multiple characters overlap inside a box, ignore that box.\n"
        "- Leave unclear boxes BLANK.\n"
        "- Leave empty boxes BLANK.\n"
        "- NEVER hallucinate or guess characters.\n"
        "- Output ONLY clearly readable characters.\n"
        "\n"
        "Output Rules:\n"
        "- Output ONLY the final extracted course code.\n"
        "- No spaces.\n"
        "- No punctuation.\n"
        "- No explanation.\n"
        "- If nothing is confidently readable, output EMPTY STRING.\n"
    ),
}
DEFAULT_PROMPT = "What numbers or text do you see written by hand in this image?"


def get_prompt(section_type: str) -> str:
    return PROMPTS.get(section_type, DEFAULT_PROMPT)


# ----------------------------------------------------------------------
# Pydantic models for the wire response + parsed output
# ----------------------------------------------------------------------
class OllamaResponse(BaseModel):
    """Subset of /api/generate response fields we care about."""

    response: str = ""
    done: bool = False
    total_duration: int = 0  # nanoseconds


class OcrOutput(BaseModel):
    """Parsed OCR result. ``raw`` keeps the model's exact text for debugging
    and re-parsing later."""

    value: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    raw: str = ""
    model: str = ""
    elapsed_ms: int = 0


# ----------------------------------------------------------------------
# Service
# ----------------------------------------------------------------------
class OllamaOcrService(BaseOcrService):
    name = "ollama"

    def __init__(self) -> None:
        super().__init__()
        self._host = ""

    def _load(self) -> None:
        if settings.MOCK_OCR:
            return

        self._host = settings.OLLAMA_HOST.rstrip("/")

        # Ping /api/tags to confirm Ollama is reachable and model is pulled.
        try:
            with urllib.request.urlopen(f"{self._host}/api/tags", timeout=10) as resp:
                tags = json.loads(resp.read())
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Cannot reach Ollama at {self._host}: {exc}"
            ) from exc

        installed = {
            (m.get("name") or m.get("model") or "").split(":")[0]
            for m in tags.get("models", [])
        }
        wanted = settings.OLLAMA_MODEL.split(":")[0]
        if wanted and wanted not in installed:
            raise RuntimeError(
                f"Model '{settings.OLLAMA_MODEL}' not pulled on {self._host}. "
                f"Run on the server: ollama pull {settings.OLLAMA_MODEL}"
            )

    def _predict(self, image_path: str, section_type: str = "") -> OcrResult:
        if settings.MOCK_OCR:
            return _mock_result(image_path, self.name)

        result = self._call_ollama(image_path, section_type)

        if not result.value:
            logger.warning(
                "Ollama empty for %s. raw=%r", Path(image_path).name, result.raw[:200]
            )

        return {
            "text": result.value,
            "confidence": result.confidence,
            "model": self.name,
        }

    # ------------------------------------------------------------------
    # Network call
    # ------------------------------------------------------------------
    def _call_ollama(self, image_path: str, section_type: str = "") -> OcrOutput:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        body = json.dumps(
            {
                "model": settings.OLLAMA_MODEL,
                "prompt": get_prompt(section_type),
                "images": [b64],
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0, "num_predict": 128},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self._host}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )

        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=600) as resp:
            payload = json.loads(resp.read())
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        # Validate the raw response against a pydantic model.
        parsed = OllamaResponse.model_validate(payload)

        value = _clean_value(parsed.response)
        confidence = 0.85 if value else 0.0

        return OcrOutput(
            value=value,
            confidence=confidence,
            raw=parsed.response,
            model=settings.OLLAMA_MODEL,
            elapsed_ms=elapsed_ms,
        )


# ----------------------------------------------------------------------
# Response cleaning
# ----------------------------------------------------------------------
_LABEL_WORDS = {
    "ROLL", "NUMBER", "REGISTRATION", "NO", "COURSE", "CODE",
    "CENTER", "YEAR", "SEM", "SESSION", "EXAM", "TYPE",
    "SITTING", "REGULAR", "FIRST", "SECOND",
}
_DESCRIPTION_WORDS = {
    "THE", "IMAGE", "CONTAINS", "SHOWS", "TEXT", "VALUE", "ANSWER",
    "HANDWRITTEN", "WRITTEN", "DIGITS", "DIGIT", "CHARACTERS", "CHARACTER",
    "LETTERS", "LETTER", "FOLLOWING", "IS", "ARE", "READ", "READING",
    "FROM", "LEFT", "RIGHT", "TO", "AND", "WITH", "AT", "IN", "ON", "OF",
    "BOX", "BOXES", "ROW", "VISIBLE", "APPEARS", "APPEAR", "SEE",
    "NULL", "NONE", "EMPTY", "UNKNOWN", "NA",
}
_SKIP_WORDS = _LABEL_WORDS | _DESCRIPTION_WORDS


def _clean_value(raw: str) -> str:
    """Pull a clean alphanumeric value out of the model's free-text response.

    Strategy:
      1. Find every alphanumeric chunk.
      2. Drop chunks that are printed labels (ROLL, NUMBER, ...) or
         English description words (THE, HANDWRITTEN, ...).
      3. Prefer chunks containing at least one digit.
      4. Among survivors, pick the longest (ties → latest in the string).
    """
    if not raw:
        return ""

    text = raw.strip().strip("`'\"")
    if text.upper() in {"UNKNOWN", "N/A", "NONE", "NULL"}:
        return ""

    matches = [(m.group(0), m.start()) for m in re.finditer(r"[A-Za-z0-9]+", text)]
    keepers = [
        (c, pos)
        for c, pos in matches
        if c.upper() not in _SKIP_WORDS and 1 <= len(c) <= 20
    ]
    if not keepers:
        return ""

    digit_keepers = [(c, pos) for c, pos in keepers if any(ch.isdigit() for ch in c)]
    pool = digit_keepers or keepers
    return max(pool, key=lambda cp: (len(cp[0]), cp[1]))[0]


# ----------------------------------------------------------------------
# Mock mode
# ----------------------------------------------------------------------
def _mock_result(image_path: str, model: str) -> OcrResult:
    digest = hashlib.md5((model + image_path).encode("utf-8")).hexdigest()
    return {"text": digest[:8].upper(), "confidence": 0.5, "model": model}
