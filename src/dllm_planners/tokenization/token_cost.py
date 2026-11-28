"""Per-language token cost: tokens(lang) / tokens(ref_lang) on parallel questions.

For each tokenizer x language: over the pairs (same problem in every language), the mean of the
per-pair ratio tokens(lang) / tokens(en), a percentile bootstrap CI95 over pairs, and the median.
Token count of a text = `len(spec.offsets(text))` (whole text, no special tokens). The
reference language has ratio 1.0 by construction.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from dllm_planners.tokenization.fertility import TokenizerSpec


def token_cost_table(
    questions: Mapping[str, Mapping[str, str]],
    tokenizers: Mapping[str, TokenizerSpec],
    *,
    ref_lang: str = "en",
    n_resamples: int = 2000,
    seed: int = 0,
) -> list[dict]:
    """`questions[lang][pair]`: raw question text. One row per tokenizer x language."""
    if ref_lang not in questions:
        raise ValueError(f"reference language {ref_lang!r} is missing from questions")
    pairs = sorted(questions[ref_lang])
    for lang, by_pair in questions.items():
        if set(by_pair) != set(pairs):
            raise ValueError(f"pair ids of {lang!r} differ from those of {ref_lang!r}")
    rows: list[dict] = []
    for key, spec in tokenizers.items():
        counts = {
            lang: np.array([len(spec.offsets(by_pair[p])) for p in pairs], dtype=np.float64)
            for lang, by_pair in questions.items()
        }
        ref = counts[ref_lang]
        for lang, c in counts.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(ref > 0, c / ref, np.nan)
            ratio = ratio[~np.isnan(ratio)]
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, len(ratio), size=(n_resamples, len(ratio)))
            means = ratio[idx].mean(axis=1)
            rows.append(
                {
                    "tokenizer_id": spec.tokenizer_id or key,
                    "revision": spec.revision,
                    "models": spec.models,
                    "lang": lang,
                    "pairs": int(len(ratio)),
                    "mean_ratio": float(ratio.mean()),
                    "ci_lo": float(np.percentile(means, 2.5)),
                    "ci_hi": float(np.percentile(means, 97.5)),
                    "median_ratio": float(np.median(ratio)),
                    "mean_tokens": float(c.mean()),
                }
            )
    return rows
