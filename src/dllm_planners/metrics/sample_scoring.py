"""Shared plumbing of the per-sample, per-language scorers (`language_fidelity@1`, `grammar@1`):
the text each one scores, the fields every sample row carries, and the run / experiment loops.
Same rules as `broken_words@2` (`metrics/broken_words_v2.py`): the language of a sample comes from
its dataset item (`DatasetItem.lang`, no default), the output is cut at the first stop token, and
every cell is scored in memory before any file is written or deleted. Rows go to
`results/<exp>/metrics/<scorer>/<run_id>.jsonl`, a folder `aggregate` of v1 never reads. The text
these scorers see has the strings of special tokens (mask, pad, <|endoftext|>, ...) left before
the stop token blanked with spaces (`blank_special`), as `broken_words` excludes special words."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT, metrics_dir, write_rows
from dllm_planners.metrics.broken_words import (
    TokenizerLoader,
    _load_once,
    decoding_fields,
    default_meta,
    ensure_char_spans,
    reference_kind,
    sample_dirs,
)
from dllm_planners.metrics.words import EXCLUDED, cut_at_stop, is_special_piece, sample_words
from dllm_planners.trace import io as trace_io

# (result, manifest, lang, meta) -> rows of one sample
SampleScorer = Callable[[Mapping[str, Any], Mapping[str, Any], str, Mapping[str, Any]], list]


@dataclass
class SampleText:
    """What a scorer sees of one sample: the text before the first stop token with its special
    tokens blanked (`text`; `raw_text` is the text before blanking), and its word count (words
    not excluded by `metrics/words.py`, the denominator of `broken_words@2`)."""

    text: str
    n_words: int
    n_kept: int
    n_kept_fwds: int
    raw_text: str = ""
    n_special: int = 0


def blank_special(text: str, tokens: Sequence[Mapping[str, Any]], special_ids) -> tuple[str, int]:
    """`text` with the span of every special token (an id in `special_ids`, or a special-token
    piece such as <|endoftext|>, the rule `metrics/words.py` uses for `special` words) replaced
    by as many spaces, so offsets into it are offsets into the original; and how many there
    were."""
    chars = list(text)
    n = 0
    for tok in tokens:
        if tok["id"] in special_ids or is_special_piece(tok["piece"]):
            start, end = tok["char_span"]
            chars[start:end] = " " * (end - start)
            n += 1
    return "".join(chars), n


def sample_text(result: Mapping[str, Any], manifest: Mapping[str, Any]) -> SampleText:
    stop_ids = set(manifest["model"]["stop_ids"])
    special = stop_ids | {manifest["model"]["mask_id"]}
    kept, raw = cut_at_stop(result, stop_ids)
    text, n_special = blank_special(raw, kept, special)
    words = sample_words(result, stop_ids=stop_ids, special_ids=special)
    return SampleText(
        text=text,
        n_words=sum(1 for w in words if w.skip not in EXCLUDED),
        n_kept=len(kept),
        n_kept_fwds=len({int(t["reveal_fwd"]) for t in kept}),
        raw_text=raw,
        n_special=n_special,
    )


def check_lang(scorer: str, lang: Any, langs: Sequence[str]) -> str:
    if lang not in langs:
        raise ValueError(f"{scorer} needs the sample language, one of {tuple(langs)}; got {lang!r}")
    return lang


def base_fields(
    scorer: str,
    result: Mapping[str, Any],
    manifest: Mapping[str, Any],
    lang: str,
    meta: Mapping[str, Any] | None,
    st: SampleText,
) -> dict[str, Any]:
    """The fields every sample row of these scorers starts with."""
    meta = meta or default_meta(manifest)
    totals = result["totals"]
    return {
        "scorer": scorer,
        **meta,
        "sample_id": result["sample_id"],
        "lang": lang,
        "kind": "sample",
        "stopped_by": result["stopped_by"],
        "n_generated": totals["n_generated"],
        "nfe_decode": totals["nfe_decode"],
        "n_kept": st.n_kept,
        "n_kept_fwds": st.n_kept_fwds,
        "n_words": st.n_words,
        "reference": reference_kind(manifest),
        **decoding_fields(manifest, meta.get("setting")),
        "kept_text": st.raw_text,
        "scored_text": st.text,
        "n_special_blanked": st.n_special,
    }


def rows_dir(scorer: str, exp: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    return metrics_dir(exp, results_root) / scorer


def score_run(
    run_dir: Path,
    score_sample: SampleScorer,
    *,
    langs: Mapping[str, str] | None = None,
    lang: str | None = None,
    meta: Mapping[str, Any] | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> list[dict[str, Any]]:
    """Rows of every finished sample of one run. The language of a sample is `langs[sample_id]`
    (from the dataset), else `lang`; the scorer raises on a sample with neither."""
    manifest = trace_io.read_manifest(Path(run_dir))
    loader = _load_once(tokenizer_loader)
    rows: list[dict[str, Any]] = []
    for sdir in sample_dirs(run_dir):
        result = ensure_char_spans(trace_io.read_result(sdir), manifest, loader)
        sample_lang = (langs or {}).get(result["sample_id"], lang)
        rows.extend(score_sample(result, manifest, sample_lang, meta or default_meta(manifest)))
    return rows


def score_experiment(
    spec: Any,
    scorer: str,
    supported: Sequence[str],
    score_sample: SampleScorer,
    *,
    runs_dir: Path,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    tokenizer_loader: TokenizerLoader | None = None,
) -> Any:
    """Score every cell of a spec into results/<exp>/metrics/<scorer>/<run_id>.jsonl (the cell
    rules of `broken_words@2`: missing and mismatched runs are reported and their stale files
    deleted; dataset languages are checked first; nothing is written or deleted until every
    cell scored)."""
    from dllm_planners.bench.spec import expand
    from dllm_planners.metrics.broken_words import ScoreReport

    langs = {item.id: item.lang for item in spec.items}
    bad = sorted(item_id for item_id, lang in langs.items() if lang not in supported)
    if bad:
        more = " ..." if len(bad) > 5 else ""
        raise ValueError(
            f"{scorer} supports the languages {tuple(supported)}; dataset items with another "
            f"one: {', '.join(bad[:5])}{more} (nothing was written)"
        )
    report = ScoreReport()
    pending: list[tuple[Path, list[dict[str, Any]]]] = []
    stale: list[Path] = []
    for cell in expand(spec):
        run_dir = Path(runs_dir) / cell.run_id
        out = rows_dir(scorer, spec.name, results_root) / f"{cell.run_id}.jsonl"
        if not (run_dir / "manifest.json").is_file():
            report.missing.append(cell.run_id)
            stale.append(out)
            continue
        manifest = trace_io.read_manifest(run_dir)
        if (manifest.get("experiment") or {}).get("cell_id") != cell.cell_id:
            report.mismatched.append(cell.run_id)
            stale.append(out)
            continue
        meta = {
            **default_meta(manifest),
            "experiment": spec.name,
            "cell_id": cell.cell_id,
            "model": cell.model,
            "setting": cell.slug,
            "seed": cell.seed,
        }
        rows = score_run(
            run_dir, score_sample, langs=langs, meta=meta, tokenizer_loader=tokenizer_loader
        )
        pending.append((out, rows))
        report.scored.append(cell.run_id)
        report.n_samples += sum(1 for r in rows if r["kind"] == "sample")
    for out in stale:
        out.unlink(missing_ok=True)
    for out, rows in pending:
        write_rows(out, rows)
    return report
