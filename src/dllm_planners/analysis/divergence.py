"""First divergence between two decodes of the same item (checkpoint 4 mechanism analysis,
preregistration §8; exploratory, not reviewed by a human).

Pure functions over result.json dicts (`tokens[]` with `id`, `reveal_fwd`, `conf`, `char_span`;
`output_text`). Definitions (fixed before looking at the numbers, see
vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md):

- Both outputs are compared on the tokens before the first stop token (`words.cut_at_stop`).
  `d = ar_gate.first_divergence(l2r_ids, pard_ids)`; None means identical.
- If d equals the length of either sequence, one output is a prefix of the other: `length`.
- Otherwise PARD's token at d is classified. It is co-revealed when d > 0 and it shares
  `reveal_fwd` with its left neighbour (with threshold-prefix the chosen set of a step is a prefix
  of the masked positions, so this is "not the leftmost of its step"). Not co-revealed gives
  `not_co_revealed`; a co-revealed token gives `co_<type>`.
- Token type, from the token text (`output_text[char_span]`) and `words.sample_words` pieces, in
  this order: empty text -> `other`; a digit and no letter -> `digit`; a letter and a non-first
  piece of its word -> `word_internal`; a letter and the first piece of its word -> `word_start`;
  a letter but no word piece -> `other`; no letter and no digit -> `punct_space`.
- Same-word co-revealed pairs: consecutive pieces of one word (sample_words pieces) with equal
  `reveal_fwd`.
"""

from __future__ import annotations

import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from dllm_planners.analysis.ar_gate import first_divergence
from dllm_planners.metrics.words import Word, cut_at_stop, cut_result, sample_words

TYPES = ("word_internal", "digit", "word_start", "punct_space", "other")
CATEGORIES = ("length", "not_co_revealed", *(f"co_{t}" for t in TYPES))
CONF_BINS = ((0.0, 0.5, "[0, 0.5)"), (0.5, 0.8, "[0.5, 0.8)"), (0.8, 0.95, "[0.8, 0.95)"))
CONF_LAST = "[0.95, 1]"
CONF_LABELS = (*(label for _, _, label in CONF_BINS), CONF_LAST)


def coreveal_flags(tokens: Sequence[Mapping[str, Any]]) -> list[bool]:
    """True where a token shares `reveal_fwd` with its left neighbour (index 0 is never)."""
    return [
        k > 0 and tokens[k]["reveal_fwd"] == tokens[k - 1]["reveal_fwd"] for k in range(len(tokens))
    ]


def token_type(text: str, role: str | None) -> str:
    """Type of one token from its text and its role in its word (`start`, `internal` or None)."""
    if not text:
        return "other"
    has_letter = any(ch.isalpha() for ch in text)
    has_digit = any(ch.isdigit() for ch in text)
    if has_digit and not has_letter:
        return "digit"
    if has_letter:
        if role == "internal":
            return "word_internal"
        if role == "start":
            return "word_start"
        return "other"
    return "punct_space"


def piece_roles(words: Sequence[Word]) -> dict[int, str]:
    """`pos` -> `start` (first piece of a word) or `internal` (a later piece)."""
    roles: dict[int, str] = {}
    for word in words:
        for j, piece in enumerate(word.pieces):
            roles[int(piece["pos"])] = "start" if j == 0 else "internal"
    return roles


def same_word_pairs(words: Sequence[Word]) -> int:
    """Consecutive pieces of one word revealed in the same forward."""
    return sum(
        a["reveal_fwd"] == b["reveal_fwd"]
        for word in words
        for a, b in zip(word.pieces, word.pieces[1:], strict=False)
    )


@dataclass
class Prepared:
    """One output cut at its first stop token, with per-token co-reveal flags and types."""

    ids: list[int]
    tokens: list[Mapping[str, Any]]
    coreveal: list[bool]
    types: list[str]
    words: list[Word]

    @property
    def n_coreveal(self) -> int:
        return sum(self.coreveal)

    @property
    def n_sameword(self) -> int:
        return same_word_pairs(self.words)


def prepare(
    result: Mapping[str, Any], stop_ids: Collection[int], special_ids: Collection[int]
) -> Prepared:
    tokens, _ = cut_at_stop(result, stop_ids)
    words = sample_words(result, stop_ids=stop_ids, special_ids=special_ids)
    roles = piece_roles(words)
    text = result["output_text"]
    types = [
        token_type(text[t["char_span"][0] : t["char_span"][1]], roles.get(int(t["pos"])))
        for t in tokens
    ]
    return Prepared([int(t["id"]) for t in tokens], tokens, coreveal_flags(tokens), types, words)


@dataclass(frozen=True)
class Divergence:
    identical: bool
    d: int | None
    category: str | None  # None when identical
    pard_conf: float | None  # PARD's conf at d, when PARD has a token there
    l2r_type: str | None  # L2R's token type at d, when L2R has a token there


def classify(l2r: Prepared, pard: Prepared) -> Divergence:
    d = first_divergence(l2r.ids, pard.ids)
    if d is None:
        return Divergence(True, None, None, None, None)
    pard_conf = float(pard.tokens[d]["conf"]) if d < len(pard.ids) else None
    l2r_type = l2r.types[d] if d < len(l2r.ids) else None
    if d >= len(l2r.ids) or d >= len(pard.ids):
        category = "length"
    elif not pard.coreveal[d]:
        category = "not_co_revealed"
    else:
        category = f"co_{pard.types[d]}"
    return Divergence(False, d, category, pard_conf, l2r_type)


def scored_token_count(result: Mapping[str, Any], stop_ids: Collection[int]) -> int:
    """Tokens kept by the FLORES cut (`cut_result(..., newline=True)`)."""
    tokens, _ = cut_result(result, stop_ids, newline=True)
    return len(tokens)


def in_scored_text(d: int, n_scored_a: int, n_scored_b: int) -> bool:
    """The divergence index is a token kept by the scored text of at least one of the outputs.
    When False, both scored texts are made of the shared prefix, so chrF++ cannot differ."""
    return d < max(n_scored_a, n_scored_b)


def conf_bin(conf: float) -> str:
    for low, high, label in CONF_BINS:
        if low <= conf < high:
            return label
    return CONF_LAST


# --- aggregation -------------------------------------------------------------------------------


def overrep(div_counts: np.ndarray, base_counts: np.ndarray) -> np.ndarray:
    """Per type: its share among co-revealed first divergences over its share among all
    co-revealed tokens. Rows are items, columns types. NaN where a share is undefined."""
    div = np.asarray(div_counts, dtype=float).sum(axis=0)
    base = np.asarray(base_counts, dtype=float).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        share_div = div / div.sum() if div.sum() > 0 else np.full_like(div, np.nan)
        share_base = base / base.sum() if base.sum() > 0 else np.full_like(base, np.nan)
        return share_div / share_base


def _percentile_ci(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():  # all-NaN columns (an undefined ratio) give NaN bounds
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanpercentile(draws, 2.5, axis=0)
        hi = np.nanpercentile(draws, 97.5, axis=0)
    return lo, hi


def bootstrap_overrep(
    div_counts: np.ndarray, base_counts: np.ndarray, *, n_resamples: int = 2000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point estimate and 95% percentile CI, resampling items (rows) with replacement."""
    div = np.asarray(div_counts, dtype=float)
    base = np.asarray(base_counts, dtype=float)
    rng = np.random.default_rng(seed)
    n = div.shape[0]
    draws = np.empty((n_resamples, div.shape[1]))
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        draws[b] = overrep(div[idx], base[idx])
    lo, hi = _percentile_ci(draws)
    return overrep(div, base), lo, hi


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """OLS with an intercept: returns [intercept, slopes...] (numpy lstsq)."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    design = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return coef


def bootstrap_ols(
    y: np.ndarray, X: np.ndarray, *, n_resamples: int = 2000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS point estimate and 95% percentile CIs, resampling items (rows) with replacement."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(y), -1)
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = np.empty((n_resamples, X.shape[1] + 1))
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        draws[b] = ols(y[idx], X[idx])
    lo, hi = _percentile_ci(draws)
    return ols(y, X), lo, hi
