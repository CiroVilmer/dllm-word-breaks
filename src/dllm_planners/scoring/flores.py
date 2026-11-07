"""FLORES+ chrF++ scoring of stored outputs (comparison experiment, issue #14).

Protocol (decisions/02 §1.1 and 04 §3, decided): corpus chrF++ = sacrebleu `CHRF(word_order=2)`
with its signature reported; the output is cut at the first stop token (the project rule,
`metrics.words.cut_at_stop`, the same cut `scoring.lm_eval_replay.score_results` makes), then at
the first newline (what lm-eval's FLORES tasks do with `until: ["\\n"]`), then stripped (the
sacrebleu CLI `rstrip`s every line; chrF++ with `space:no` ignores edge whitespace anyway).
References are stripped the same way.

A newline at the very start empties the hypothesis: it is scored as empty and counted
(`FloresScore.n_empty`), never repaired [hypothesis: how often models start with a newline under
a chat template is not measured; stripping leading whitespace before the cut would be a
deviation for the human to decide].

Per sentence: the chrF++ sufficient statistics (`analysis.contrasts.chrf_sentence_stats`, the
layout `contrasts.chrf_metric` sums and recomputes on every bootstrap resample) and the sentence
chrF++ (display only; decisions use corpus chrF++). Research note:
vault/10-research/investigations/2026-11-02-results-rows.md.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

CHRF_WORD_ORDER = 2
NEWLINE = "\n"


def cut_at_newline(text: str) -> tuple[str, int]:
    """Text before the first newline and the number of characters the cut removed."""
    pos = text.find(NEWLINE)
    if pos < 0:
        return text, 0
    return text[:pos], len(text) - pos


@dataclass(frozen=True)
class FloresText:
    hypothesis: str  # cut at the stop token, then at the first newline, stripped
    newline_cut: bool  # the newline cut changed the stripped text
    newline_chars_dropped: int  # characters from the first newline on (0: no newline)
    empty: bool  # nothing left to score


def flores_text(result: Mapping[str, Any], manifest: Mapping[str, Any]) -> FloresText:
    from dllm_planners.metrics.words import cut_at_stop

    _, text = cut_at_stop(result, set(manifest["model"]["stop_ids"]))
    cut, dropped = cut_at_newline(text)
    hypothesis = cut.strip()
    return FloresText(
        hypothesis=hypothesis,
        newline_cut=hypothesis != text.strip(),
        newline_chars_dropped=dropped,
        empty=not hypothesis,
    )


@dataclass(frozen=True)
class FloresRow:
    item_id: str
    chrf_stats: tuple[int, ...]  # 3 * (6 + 2) counts: [hyp, ref, match] per order
    chrf: float  # sentence chrF++ (display only)
    newline_cut: bool | None = None  # None: scored from plain text, no trace
    newline_chars_dropped: int | None = None
    empty: bool = False


@dataclass(frozen=True)
class FloresScore:
    rows: list[FloresRow]
    corpus_chrf: float
    signature: str  # sacrebleu CHRF signature, e.g. "nrefs:1|case:mixed|...|version:2.6.0"
    n_newline_cut: int
    n_empty: int


def _score(
    hypotheses: Mapping[str, str],
    references: Mapping[str, str],
    texts: Mapping[str, FloresText] | None,
) -> FloresScore:
    from sacrebleu.metrics.chrf import CHRF

    from dllm_planners.analysis.contrasts import chrf_f_score, chrf_sentence_stats

    ids = sorted(hypotheses)
    missing = [i for i in ids if i not in references]
    if missing:
        raise KeyError(f"no FLORES reference for {missing[:10]}")
    hyps = [hypotheses[i].strip() for i in ids]
    refs = [references[i].strip() for i in ids]
    metric = CHRF(word_order=CHRF_WORD_ORDER)
    corpus = metric.corpus_score(hyps, [refs]) if ids else None
    stats = chrf_sentence_stats(hyps, refs, word_order=CHRF_WORD_ORDER) if ids else []
    rows = []
    for item_id, hyp, s in zip(ids, hyps, stats, strict=True):
        t = texts.get(item_id) if texts is not None else None
        rows.append(
            FloresRow(
                item_id=item_id,
                chrf_stats=s,
                chrf=float(chrf_f_score([s], word_order=CHRF_WORD_ORDER)[0]),
                newline_cut=t.newline_cut if t else None,
                newline_chars_dropped=t.newline_chars_dropped if t else None,
                empty=not hyp,
            )
        )
    return FloresScore(
        rows=rows,
        corpus_chrf=float(corpus.score) if corpus is not None else float("nan"),
        signature=metric.get_signature().format(),
        n_newline_cut=sum(1 for r in rows if r.newline_cut),
        n_empty=sum(1 for r in rows if r.empty),
    )


def score_hypotheses(hypotheses: Mapping[str, str], references: Mapping[str, str]) -> FloresScore:
    """chrF++ of plain hypotheses (item id -> text already cut); both sides are stripped."""
    return _score(hypotheses, references, None)


def score_flores(
    samples: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]],
    references: Mapping[str, str],
    *,
    item_id: Callable[[Mapping[str, Any]], str] | None = None,
) -> FloresScore:
    """chrF++ over (`result.json`, manifest) pairs with the FLORES cut (`flores_text`). The item
    id is the result's `sample_id` (our dataset item id) unless `item_id(result)` says otherwise;
    `references[item id]` is the target sentence (`DatasetItem.reference`). Rows in id order."""
    texts: dict[str, FloresText] = {}
    for result, manifest in samples:
        sid = item_id(result) if item_id is not None else result["sample_id"]
        if sid in texts:
            raise ValueError(f"two results for item {sid!r}")
        texts[sid] = flores_text(result, manifest)
    return _score({k: t.hypothesis for k, t in texts.items()}, references, texts)


__all__ = [
    "CHRF_WORD_ORDER",
    "FloresRow",
    "FloresScore",
    "FloresText",
    "cut_at_newline",
    "flores_text",
    "score_flores",
    "score_hypotheses",
]
