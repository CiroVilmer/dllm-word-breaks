"""Tokens per word and share of multi-token words (table 35, T0.1 `flores-devtest-ref` rows).

Pure module: no Hugging Face import. A tokenizer is a callable text -> character offsets.

Definitions (spec-final §2.6, Q0.1):
- word = a `\\p{L}+` run (`WordMap.from_offsets(..., "letters")`); digits and
  punctuation are not words.
- a token belongs to the word of its first letter; a token with no letter belongs to no word. A
  token spanning two words goes to the first, so the second word may get no token
  (`words_without_tokens`).
- `tokens_per_word_all` (primary, the schema's `retok_tokens` / `out_words` basis) = all tokens
  / words, punctuation and space tokens included. `tokens_per_word_assigned` = word-assigned
  tokens / words (the basis of the 1.771 / 1.073 reported by
  vault/10-research/papers/ref-main-idea.md Table 1, not reproduced by us).
- multi-token word = a word with >= 2 assigned tokens.
- CI: percentile bootstrap over sentences (resample sentences with replacement, sum the counts,
  take the ratio), 2.5 / 97.5 percentiles.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from dllm_planners.tokenization.words import NO_WORD, WordMap

TEXT_SOURCE = "flores-devtest-ref"
LANGS = ("es", "en")


@dataclass(frozen=True)
class WordTokenStats:
    words: int
    tokens: int  # all tokens, whatever they cover
    assigned_tokens: int  # tokens whose first letter is inside a word
    multi_token_words: int  # words with >= 2 assigned tokens
    words_without_tokens: int

    def __add__(self, other: WordTokenStats) -> WordTokenStats:
        return WordTokenStats(
            self.words + other.words,
            self.tokens + other.tokens,
            self.assigned_tokens + other.assigned_tokens,
            self.multi_token_words + other.multi_token_words,
            self.words_without_tokens + other.words_without_tokens,
        )


def word_token_stats(text: str, offsets: Sequence[tuple[int, int]]) -> WordTokenStats:
    """Counts for one text; `offsets` are the (start, end) character spans of its tokens."""
    wm = WordMap.from_offsets(text, offsets, "letters")
    per_word = [0] * len(wm.words)
    for w in wm.word_id:
        if w != NO_WORD:
            per_word[w] += 1
    return WordTokenStats(
        words=len(wm.words),
        tokens=len(offsets),
        assigned_tokens=sum(per_word),
        multi_token_words=sum(1 for n in per_word if n >= 2),
        words_without_tokens=sum(1 for n in per_word if n == 0),
    )


@dataclass(frozen=True)
class TokenizerSpec:
    tokenizer_id: str  # T0.1 key, e.g. "qwen2.5"
    revision: str
    models: str
    offsets: Callable[[str], Sequence[tuple[int, int]]]  # whole text, no special tokens


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _bootstrap(
    arr: np.ndarray, col: Mapping[str, int], n_resamples: int, seed: int
) -> dict[str, tuple[float, float]]:
    """arr: (sentences, 4) = words, tokens, multi, assigned. Same resample for every stat."""
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    sums = arr[idx].sum(axis=1)  # (n_resamples, 4)
    stats = {
        "tpw": _ratio(sums[:, col["tokens"]], sums[:, col["words"]]),
        "multi": 100 * _ratio(sums[:, col["multi"]], sums[:, col["words"]]),
    }
    return {
        k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
        for k, v in stats.items()
    }


def fertility_table(
    sentences_by_lang: Mapping[str, Sequence[str]],
    tokenizers: Mapping[str, TokenizerSpec],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> list[dict]:
    """One row per tokenizer x language (T0.1 columns plus the extras of the module doc).
    `pct_multi_token` and its CI are percentages. Languages must include "es" and "en"."""
    col = {"words": 0, "tokens": 1, "multi": 2, "assigned": 3}
    rows: list[dict] = []
    for key, spec in tokenizers.items():
        per_lang: dict[str, dict] = {}
        for lang in LANGS:
            stats = [word_token_stats(s, spec.offsets(s)) for s in sentences_by_lang[lang]]
            arr = np.array(
                [[x.words, x.tokens, x.multi_token_words, x.assigned_tokens] for x in stats],
                dtype=np.int64,
            )
            total = sum(stats, WordTokenStats(0, 0, 0, 0, 0))
            ci = _bootstrap(arr, col, n_resamples, seed)
            w = total.words
            per_lang[lang] = {
                "tokenizer_id": spec.tokenizer_id or key,
                "revision": spec.revision,
                "models": spec.models,
                "text_source": TEXT_SOURCE,
                "lang": lang,
                "sentences": len(stats),
                "words": w,
                "tokens_per_word_all": total.tokens / w if w else float("nan"),
                "tpw_ci_lo": ci["tpw"][0],
                "tpw_ci_hi": ci["tpw"][1],
                "tokens_per_word_assigned": total.assigned_tokens / w if w else float("nan"),
                "pct_multi_token": 100 * total.multi_token_words / w if w else float("nan"),
                "multi_ci_lo": ci["multi"][0],
                "multi_ci_hi": ci["multi"][1],
                "tokens": total.tokens,
                "assigned_tokens": total.assigned_tokens,
                "multi_token_words": total.multi_token_words,
                "words_without_tokens": total.words_without_tokens,
            }
        r_tpw = per_lang["es"]["tokens_per_word_all"] / per_lang["en"]["tokens_per_word_all"]
        r_multi = per_lang["es"]["pct_multi_token"] / per_lang["en"]["pct_multi_token"]
        for lang in LANGS:
            row = per_lang[lang]
            row["es_en_ratio_tpw"] = r_tpw
            row["es_en_ratio_multi"] = r_multi
            row["pair_flag"] = (
                "ok: the pair shares this tokenizer"
                if spec.tokenizer_id == "qwen2.5"
                else "n/a: partner not measured"
            )
            rows.append(row)
    return rows
