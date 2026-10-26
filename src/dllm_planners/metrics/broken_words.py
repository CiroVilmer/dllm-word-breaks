"""Broken-word scorer for H-001 (`broken_words@1`): per word of each sample, whether it is out of
the dictionary, whether it repeats the previous word, and whether its pieces (or the pair's
pieces) were revealed in the same forward.

PROVISIONAL definitions [hypothesis: fixed before looking at data for the H-001 pilot (vault
investigation 2026-10-25-h001-test-design); not validated against human annotation]:
- Broken = OOV or adjacent duplicate. "Co-revealed" is the EXPOSURE that is compared, never part
  of the definition of broken.
- OOV (multi-token words only): the normalised word (metrics/words.py) is absent from
  pyspellchecker es AND has wordfreq Zipf < `OOV_ZIPF` (1.5). Skipped words (digits, acronyms,
  proper nouns) get `oov: null` and are left out of the OOV numerator and denominator.
- `co_revealed` (multi-token words only): at least two of the word's tokens share the same
  `reveal_fwd`.
- `dup`: the word equals the previous word after normalisation. `pair_co_revealed`: some token
  of the previous word and some token of this word have the same `reveal_fwd` (the exposure of
  the pair, defined for every adjacent pair). `dup_co_revealed` = `dup` and `pair_co_revealed`.
  Pairs with an excluded word (special piece, cut by the length budget) get `dup: null`.
- Excluded words (`skip` in `metrics.words.EXCLUDED`) are kept as rows but left out of every
  count by `analysis/aggregate.py`.

Rows: one `kind: "sample"` row per sample (generation totals) and one `kind: "word"` row per word,
so `aggregate` never reads runs/. Every row carries `scorer`."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT, metrics_dir, write_rows
from dllm_planners.metrics.words import (
    EXCLUDED,
    Lexicon,
    cut_at_stop,
    get_lexicon,
    reveal_fwds,
    sample_words,
    sentence_context,
)
from dllm_planners.trace import io as trace_io

SCORER = "broken_words@1"
OOV_ZIPF = 1.5

TokenizerLoader = Callable[[str, str, bool], Any]


def planner_label(manifest: Mapping[str, Any]) -> str:
    """A readable setting label for runs outside a spec: planner name plus count params."""
    planner = manifest["planner"]
    params = ",".join(f"{k}={v}" for k, v in sorted(planner["count"]["params"].items()))
    return f"{planner['name']} [{params}]" if params else planner["name"]


def default_meta(manifest: Mapping[str, Any]) -> dict[str, Any]:
    experiment = manifest.get("experiment") or {}
    return {
        "experiment": experiment.get("name"),
        "run_id": manifest["run_id"],
        "cell_id": experiment.get("cell_id"),
        "model": manifest["model"]["key"],
        "setting": planner_label(manifest),
        "seed": manifest["sampling"]["seed"],
        "git_sha": (manifest.get("git") or {}).get("sha"),
    }


def ensure_char_spans(
    result: Mapping[str, Any],
    manifest: Mapping[str, Any],
    tokenizer_loader: TokenizerLoader | None = None,
) -> Mapping[str, Any]:
    """Return the result unchanged when every token has `char_span` (traces written since the
    presentation fields exist). Otherwise load the run's tokenizer only (like the API) and fill
    the spans the same way the writer does (trace/pieces.py `char_spans`)."""
    if all(t.get("char_span") is not None for t in result["tokens"]):
        return result
    from dllm_planners.api.tokenizers import load_registry_tokenizer
    from dllm_planners.models.registry import load_registry
    from dllm_planners.trace.pieces import char_spans

    model = manifest["model"]
    trust = bool(load_registry().get(model["key"], {}).get("trust_remote_code", False))
    loader = tokenizer_loader or load_registry_tokenizer
    tokenizer = loader(model["hf_id"], model["revision"], trust)
    spans = char_spans(tokenizer, result["output_ids"])
    tokens = [{**t, "char_span": s} for t, s in zip(result["tokens"], spans, strict=True)]
    return {**result, "tokens": tokens}


def score_sample(
    result: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    meta: Mapping[str, Any] | None = None,
    lexicon: Lexicon | None = None,
) -> list[dict[str, Any]]:
    """Rows for one sample: the sample row first, then one row per word in order."""
    lexicon = lexicon or get_lexicon()
    base = {"scorer": SCORER, **(meta or default_meta(manifest)), "sample_id": result["sample_id"]}
    stop_ids = set(manifest["model"]["stop_ids"])
    special = stop_ids | {manifest["model"]["mask_id"]}
    words = sample_words(result, stop_ids=stop_ids, special_ids=special)
    _, text = cut_at_stop(result, stop_ids)  # contexts too: never past the stop token
    rows: list[dict[str, Any]] = []
    prev = None
    for w in words:
        fwds = reveal_fwds(w.tokens)
        pieces = len(w.tokens)
        multi = pieces >= 2
        co = len(set(fwds)) < len(fwds) if multi else None
        zipf = lexicon.zipf(w.norm)
        in_dict = lexicon.known(w.norm)
        oov = (not in_dict and zipf < OOV_ZIPF) if multi and w.skip is None else None
        if prev is None or prev["skip"] in EXCLUDED or w.skip in EXCLUDED:
            dup = pair_co = dup_co = None
        else:
            dup = w.norm == prev["norm"]
            pair_co = bool(set(prev["reveal_fwds"]) & set(fwds))
            dup_co = dup and pair_co
        row = {
            **base,
            "kind": "word",
            "position": w.position,
            "word": w.raw,
            "norm": w.norm,
            "char_start": w.start,
            "char_end": w.end,
            "context": sentence_context(text, w.start, w.end),
            "pieces": pieces,
            "piece_texts": [text[t["char_span"][0] : t["char_span"][1]] for t in w.tokens],
            "reveal_fwds": fwds,
            "multi_token": multi,
            "co_revealed": co,
            "any_forced": any(bool(t.get("forced")) for t in w.tokens),
            "min_conf": min((float(t["conf"]) for t in w.tokens), default=None),
            "zipf": zipf,
            "in_dict": in_dict,
            "skip": w.skip,
            "oov": oov,
            "dup": dup,
            "pair_co_revealed": pair_co,
            "dup_co_revealed": dup_co,
        }
        rows.append(row)
        prev = row
    totals = result["totals"]
    sample_row = {
        **base,
        "kind": "sample",
        "stopped_by": result["stopped_by"],
        "n_generated": totals["n_generated"],
        "nfe_decode": totals["nfe_decode"],
        "n_words": sum(1 for r in rows if r["skip"] not in EXCLUDED),
    }
    return [sample_row, *rows]


def sample_dirs(run_dir: Path) -> list[Path]:
    """Finished samples (those with result.json), in name order."""
    samples = Path(run_dir) / "samples"
    if not samples.is_dir():
        return []
    return sorted(p for p in samples.iterdir() if (p / "result.json").is_file())


def score_run(
    run_dir: Path,
    *,
    meta: Mapping[str, Any] | None = None,
    lexicon: Lexicon | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> list[dict[str, Any]]:
    """Rows of every finished sample of one run directory (CLI runs too: no spec needed)."""
    manifest = trace_io.read_manifest(Path(run_dir))
    rows: list[dict[str, Any]] = []
    for sdir in sample_dirs(run_dir):
        result = ensure_char_spans(trace_io.read_result(sdir), manifest, tokenizer_loader)
        rows.extend(score_sample(result, manifest, meta=meta, lexicon=lexicon))
    return rows


@dataclass
class ScoreReport:
    scored: list[str] = field(default_factory=list)  # run ids written
    missing: list[str] = field(default_factory=list)  # cells without a run directory
    mismatched: list[str] = field(default_factory=list)  # run dirs of another cell (not scored)
    n_samples: int = 0


def score_experiment(
    spec: Any,
    *,
    runs_dir: Path,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    lexicon: Lexicon | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> ScoreReport:
    """Score every cell of an experiment spec into results/<exp>/metrics/<run_id>.jsonl. A run
    directory whose manifest belongs to another cell is reported and not scored."""
    from dllm_planners.bench.spec import expand

    report = ScoreReport()
    for cell in expand(spec):
        run_dir = Path(runs_dir) / cell.run_id
        if not (run_dir / "manifest.json").is_file():
            report.missing.append(cell.run_id)
            continue
        manifest = trace_io.read_manifest(run_dir)
        if (manifest.get("experiment") or {}).get("cell_id") != cell.cell_id:
            report.mismatched.append(cell.run_id)
            continue
        meta = {
            **default_meta(manifest),
            "experiment": spec.name,
            "cell_id": cell.cell_id,
            "model": cell.model,
            "setting": cell.slug,
            "seed": cell.seed,
        }
        rows = score_run(run_dir, meta=meta, lexicon=lexicon, tokenizer_loader=tokenizer_loader)
        write_rows(metrics_dir(spec.name, results_root) / f"{cell.run_id}.jsonl", rows)
        report.scored.append(cell.run_id)
        report.n_samples += sum(1 for r in rows if r["kind"] == "sample")
    return report
