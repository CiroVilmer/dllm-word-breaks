"""Answer extractors for MGSM outputs, compared against human labels (design 2026-11-27 §6, E1).

The official score (lm-eval `flexible-extract`, the last number) misreads answers depending on the
model's style (observed 2026-11-25). Two candidates:

- `lenient_answer`: the issue #30 rule, the last `\\boxed{...}` or else the last number.
- `final_answer`: the last `\\boxed{...}`; else, in the last sentence that contains a number, a
  `**bold**` number, else the number after the last `=`, else the first number.

Both cut the text at the first stop-token string first. Hypothesis: `final_answer` misreads less
than the last number; unverified until compared with human labels (`scripts/extractor_eval.py`).
"""

from __future__ import annotations

import math
import re

STOP_STRINGS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>", "<|EOT|>")

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?¡¿])\s+|\n+")


def strip_stop(text: str) -> str:
    """Text before the first stop-token string."""
    cut = len(text)
    for stop in STOP_STRINGS:
        k = text.find(stop)
        if k != -1:
            cut = min(cut, k)
    return text[:cut]


def _to_float(token: str) -> float | None:
    cleaned = token.replace(",", "").replace("$", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _numbers(text: str) -> list[float]:
    out = []
    for m in _NUM_RE.finditer(text):
        raw = m.group(0)
        # A trailing comma group such as "1,2" is rare in MGSM; commas are thousands separators.
        value = _to_float(raw)
        if value is not None:
            out.append(value)
    return out


def _boxed(text: str) -> float | None:
    for m in reversed(list(_BOXED_RE.finditer(text))):
        nums = _numbers(m.group(1))
        if nums:
            return nums[-1]
    return None


def lenient_answer(text: str) -> float | None:
    text = strip_stop(text)
    boxed = _boxed(text)
    if boxed is not None:
        return boxed
    nums = _numbers(text)
    return nums[-1] if nums else None


def final_answer(text: str) -> float | None:
    text = strip_stop(text)
    boxed = _boxed(text)
    if boxed is not None:
        return boxed
    sentences = [s for s in _SENTENCE_SPLIT.split(text) if _numbers(s)]
    if not sentences:
        return None
    last = sentences[-1]
    for m in reversed(list(_BOLD_RE.finditer(last))):
        nums = _numbers(m.group(1))
        if nums:
            return nums[-1]
    if "=" in last:
        nums = _numbers(last.rsplit("=", 1)[1])
        if nums:
            return nums[0]
    return _numbers(last)[0]


def same_number(a: float | None, b: float | None, *, tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)


def wilson_ci(errors: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% by default)."""
    if n == 0:
        return (math.nan, math.nan)
    p = errors / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
