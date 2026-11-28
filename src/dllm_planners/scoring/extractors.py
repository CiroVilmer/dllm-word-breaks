"""Answer extractors for MGSM outputs, compared against human labels (design 2026-11-27 §6, E1).

The official score (lm-eval `flexible-extract`, the last number) misreads answers depending on the
model's style (observed 2026-11-25). Two candidates:

- `lenient_answer`: the issue #30 rule, the last `\\boxed{...}` or else the last number.
- `final_answer`: the last `\\boxed{...}`; else, in the last sentence that contains a number, a
  `**bold**` number, else the number after the last `=`, else the first number.

Both cut the text at the first stop-token string first. Hypothesis: `final_answer` misreads less
than the last number; unverified until compared with human labels (`scripts/extractor_eval.py`).
`final_answer` is the primary MGSM score of the Nemotron analysis (decision 2026-11-28) while it is
still unvalidated against human labels: its numbers are "extractor-dependent", never ground truth.
"""

from __future__ import annotations

import math
import re

STOP_STRINGS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>", "<|EOT|>")

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
# Sentence ends are `. ! ?` followed by white space, or a line break. `¡` and `¿` OPEN Spanish
# sentences, so they are not split points. Numbered-list markers ("1." alone, or "2." closing a
# piece) are not sentences either: `_split_sentences` DROPS them, so a step number is never taken
# for "the last sentence with a number".
_SENTENCE_SPLIT = re.compile(r"((?<=[.!?])\s+|\n+)")
_BARE_MARKER_RE = re.compile(r"\d{1,2}\.")
_TRAILING_MARKER_RE = re.compile(r"(?:^|\s)(\d{1,2})\.$")


def strip_stop(text: str) -> str:
    """Text before the first stop-token string."""
    cut = len(text)
    for stop in STOP_STRINGS:
        k = text.find(stop)
        if k != -1:
            cut = min(cut, k)
    return text[:cut]


def _split_sentences(text: str) -> list[str]:
    """Sentences of `text` (see `_SENTENCE_SPLIT`) with numbered-list markers removed.

    A marker is a bare 1-2 digit number plus a period, followed by more text, that starts a list
    (1) or continues it (previous marker + 1): a whole piece ("1." at the start of the answer or
    of a line), or the end of a piece cut at a space ("First step 2. Second"). At a line break the
    trailing number is kept ("... = 3.\n" ends a sentence). A last piece is a marker only when it
    continues a list ("... 3." after 1 and 2): "The answer is:\n18." keeps 18. Markers are
    dropped, so "3. Total: 18" reads "Total: 18".
    Heuristic, not validated against human labels (E1)."""
    parts = _SENTENCE_SPLIT.split(text)
    pieces = [
        (parts[i], parts[i + 1] if i + 1 < len(parts) else "") for i in range(0, len(parts), 2)
    ]
    pieces = [(p, sep) for p, sep in pieces if p]
    out: list[str] = []
    last_marker: int | None = None
    for i, (piece, sep) in enumerate(pieces):
        has_next = i + 1 < len(pieces)
        if _BARE_MARKER_RE.fullmatch(piece):
            n = int(piece[:-1])
            continues = last_marker is not None and n == last_marker + 1
            # a list start ("1.") needs an item after it; a dangling last marker only continues
            if continues or (has_next and n == 1):
                last_marker = n
                continue
        m = _TRAILING_MARKER_RE.search(piece)
        if (
            has_next
            and "\n" not in sep
            and m
            and last_marker is not None
            and int(m.group(1)) == last_marker + 1
        ):
            last_marker = int(m.group(1))
            piece = piece[: m.start(1)].strip()
        if piece:
            out.append(piece)
    return out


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
    sentences = [s for s in _split_sentences(text) if _numbers(s)]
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
