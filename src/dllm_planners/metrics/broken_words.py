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
- Pieces: a word's tokens minus punctuation-only tokens (metrics/words.py). `pieces`,
  `multi_token` (>= 2 pieces), `co_revealed`, `min_conf` and `pair_co_revealed` use pieces only.
- `co_revealed` (multi-token words only): at least two of the word's pieces share the same
  `reveal_fwd`.
- `dup`: the word equals the previous word after normalisation. `pair_co_revealed`: some token
  piece of the previous word and some piece of this word have the same `reveal_fwd` (the exposure of
  the pair, defined for every adjacent pair). `dup_co_revealed` = `dup` and `pair_co_revealed`.
  Pairs with an excluded word (special piece, cut by the length budget) get `dup: null`.
- Excluded words (`skip` in `metrics.words.EXCLUDED`) are kept as rows but left out of every
  count by `analysis/aggregate.py`.

Rows: one `kind: "sample"` row per sample (generation totals; `n_kept` = tokens before the first
stop token, `n_kept_fwds` = distinct `reveal_fwd` among them; and the fields the paired contrast
of `analysis/paired.py` needs: `reference` (`reference_kind` of the manifest), the
`decoding_fields` (`DECODING_FIELDS`) and `kept_text`, the output text before the first stop
token) and one
`kind: "word"` row per word, so `aggregate` never reads runs/. Every row carries `scorer`."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dllm_planners.bench.slugs import GROUPING_SLUGS
from dllm_planners.ids import SAMPLE_ID_PATTERN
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


REFERENCE_THRESHOLD = "threshold tau=1.0"
REFERENCE_SCHEDULE = "schedule steps=max_new_tokens"


def reference_kind(manifest: Mapping[str, Any]) -> str | None:
    """Whether a run is the one-token-per-step reference of its (model, sampling, seed) group,
    read from its manifest, or None.

    PROVISIONAL [hypothesis: the reference choice of the H-001 paired contrast, not reviewed]:
    - `threshold` count rule with tau == 1.0: the planner reveals `conf > tau` (strict,
      decoding/planners/count.py) plus the forced argmax, and conf <= 1, so one token per step
      by construction;
    - a `top-k-schedule*` count rule (Dream's `top-k-schedule-dream` included) with steps ==
      regime.max_new_tokens: one token per step on average. For Dream this is only the
      lowest-parallelism setting, not exactly one token per step: its k per forward is
      `int(n_left * (1 - s_j / t_j))`, 0 at some forwards (DreamScheduledTopK in
      decoding/planners/count.py), so other forwards reveal more than one.
      `kept_tokens_per_reveal_fwd` in paired.csv shows what each reference realized.
    Other rules (plain top-k with k == 1 among them) are not detected.
    An autoregressive run is never a reference, whatever its count rule says: it is a different
    model, not the low-parallelism counterfactual of a dLLM, and its co-reveal is zero by
    construction (one token per forward). The paradigm check comes first."""
    if (manifest.get("model") or {}).get("paradigm") == "autoregressive":
        return None
    count = manifest["planner"]["count"]
    rule = str(count["rule"])
    params = count.get("params") or {}
    regime = manifest.get("regime") or {}
    if rule == "threshold" and params.get("tau") is not None and float(params["tau"]) == 1.0:
        return REFERENCE_THRESHOLD
    if rule.startswith("top-k-schedule"):
        steps = params.get("steps")
        max_new = regime.get("max_new_tokens")
        if steps is not None and max_new is not None and int(steps) == int(max_new):
            return REFERENCE_SCHEDULE
    return None


# A bench cell slug: the rate part (bench/spec.py `_slug`) then, optionally, "-<tag>".
# The EOS marker (`noeos`) stays in the tag on purpose: the tag is a pairing field, so cells with
# and without LLaDA's EOS-confidence suppression never share a paired group.
# `ar-gen-b<B>` (engine hf-generate) before `ar`, so its batch marker is not read as a tag.
# `ptau<t>` (count rule threshold-prefix) and a top-k grouping-arm marker (`k4-gopw`) are part of
# the rate, not the tag: those cells pair with the reference of their batch size, like any other
# planner at another rate [hypothesis: the pairing E3b needs; not reviewed by a human].
_TAU = r"tau\d+(?:\.\d+)?(?:e[+-]?\d+)?"
# the grouping markers come from the one mapping `bench/slugs.GROUPING_SLUGS` (`gopw`, `grp`, ...)
_GROUPING_MARKERS = "|".join(re.escape(m) for m in GROUPING_SLUGS.values())
_SLUG_RE = re.compile(
    rf"^(?:{_TAU}|p{_TAU}|steps\d+|k\d+(?:-(?:{_GROUPING_MARKERS}))?|ar-gen-b\d+|ar)"
    r"(?:-(?P<tag>.+))?$"
)
DECODING_FIELDS = (
    "temperature",
    "top_p",
    "max_new_tokens",
    "block_size",
    "alg",
    "chat",
    "dtype",
    "tag",
)


def cell_tag(setting: Any) -> str | None:
    """The spec `tag` of a bench cell, parsed from its setting slug (`tau0.9-greedy` ->
    `greedy`), prefixed by the `noeos` marker when the cell has LLaDA's EOS-confidence
    suppression off (`k2-noeos-greedy` -> `noeos-greedy`, `k2-noeos` -> `noeos`); None for an
    untagged slug or a setting that is not a bench slug (CLI runs)."""
    match = _SLUG_RE.match(str(setting)) if setting is not None else None
    return match.group("tag") if match else None


def decoding_fields(manifest: Mapping[str, Any], setting: Any = None) -> dict[str, Any]:
    """What identifies a run's decoding apart from its parallelism level (the paired contrast
    groups cells by these plus model and seed): sampling temperature and top_p, the regime's
    max_new_tokens, block_size and alg, the chat flag (None in runs older than
    manifest.prompt), the requested dtype, and the cell's tag (`cell_tag`: the spec tag, with the
    `noeos` marker). PROVISIONAL [hypothesis:
    chosen for H-001; a field that differs between cells of one group would mix conditions]."""
    regime = manifest.get("regime") or {}
    sampling = manifest.get("sampling") or {}
    return {
        "temperature": sampling.get("temperature"),
        "top_p": sampling.get("top_p"),
        "max_new_tokens": regime.get("max_new_tokens"),
        "block_size": regime.get("block_size"),
        "alg": regime.get("alg"),
        "chat": (manifest.get("prompt") or {}).get("chat"),
        "dtype": (manifest.get("dtype") or {}).get("requested"),
        "tag": cell_tag(setting),
    }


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
        fwds = reveal_fwds(w.pieces)
        pieces = len(w.pieces)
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
            "piece_texts": w.piece_texts,
            "n_tokens": len(w.tokens),
            "reveal_fwds": fwds,
            "multi_token": multi,
            "co_revealed": co,
            "any_forced": any(bool(t.get("forced")) for t in w.tokens),
            "min_conf": min((float(t["conf"]) for t in w.pieces), default=None),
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
    kept, _ = cut_at_stop(result, stop_ids)
    sample_row = {
        **base,
        "kind": "sample",
        "stopped_by": result["stopped_by"],
        "n_generated": totals["n_generated"],
        "nfe_decode": totals["nfe_decode"],
        "n_kept": len(kept),
        "n_kept_fwds": len({int(t["reveal_fwd"]) for t in kept}),
        "n_words": sum(1 for r in rows if r["skip"] not in EXCLUDED),
        "reference": reference_kind(manifest),
        **decoding_fields(manifest, base.get("setting")),
        "kept_text": text,
    }
    return [sample_row, *rows]


def sample_dirs(run_dir: Path) -> list[Path]:
    """Finished samples (a valid sample id with result.json), in name order. A writer's in-flight
    `<sid>.tmp` directory is not a sample (same rule as `api/service.py` `sample_ids`)."""
    samples = Path(run_dir) / "samples"
    if not samples.is_dir():
        return []
    return sorted(
        p
        for p in samples.iterdir()
        if SAMPLE_ID_PATTERN.fullmatch(p.name) and (p / "result.json").is_file()
    )


def _load_once(tokenizer_loader: TokenizerLoader | None) -> TokenizerLoader:
    """Wrap a loader (default: the API's tokenizer-only loader) so it runs at most once."""
    cache: list[Any] = []

    def load(hf_id: str, revision: str, trust: bool) -> Any:
        if not cache:
            if tokenizer_loader is None:
                from dllm_planners.api.tokenizers import load_registry_tokenizer

                cache.append(load_registry_tokenizer(hf_id, revision, trust))
            else:
                cache.append(tokenizer_loader(hf_id, revision, trust))
        return cache[0]

    return load


def score_run(
    run_dir: Path,
    *,
    meta: Mapping[str, Any] | None = None,
    lexicon: Lexicon | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> list[dict[str, Any]]:
    """Rows of every finished sample of one run directory (CLI runs too: no spec needed). For
    old traces the tokenizer is loaded at most once per run, and only if a sample needs it."""
    manifest = trace_io.read_manifest(Path(run_dir))
    loader = _load_once(tokenizer_loader)
    rows: list[dict[str, Any]] = []
    for sdir in sample_dirs(run_dir):
        result = ensure_char_spans(trace_io.read_result(sdir), manifest, loader)
        rows.extend(score_sample(result, manifest, meta=meta, lexicon=lexicon))
    return rows


def spec_cells(spec: Any) -> dict[str, str]:
    """{run_id: cell_id} of every current cell of a spec: what aggregate and export read."""
    from dllm_planners.bench.spec import expand

    return {cell.run_id: cell.cell_id for cell in expand(spec)}


@dataclass
class ScoreReport:
    scored: list[str] = field(default_factory=list)  # run ids written
    missing: list[str] = field(default_factory=list)  # cells without a run directory
    mismatched: list[str] = field(default_factory=list)  # run dirs of another cell (not scored)
    n_samples: int = 0
    # {language: samples} left unscored because the metric has no word boundaries there (v2:
    # ja, zh, th); their word-break columns are null in items.csv
    skipped: dict[str, int] = field(default_factory=dict)


def score_experiment(
    spec: Any,
    *,
    runs_dir: Path,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    lexicon: Lexicon | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> ScoreReport:
    """Score every cell of an experiment spec into results/<exp>/metrics/<run_id>.jsonl. A run
    directory whose manifest belongs to another cell is reported and not scored; a metrics file
    left from an earlier score of a missing or refused cell is deleted."""
    from dllm_planners.bench.spec import expand

    report = ScoreReport()
    for cell in expand(spec):
        run_dir = Path(runs_dir) / cell.run_id
        out = metrics_dir(spec.name, results_root) / f"{cell.run_id}.jsonl"
        if not (run_dir / "manifest.json").is_file():
            report.missing.append(cell.run_id)
            out.unlink(missing_ok=True)
            continue
        manifest = trace_io.read_manifest(run_dir)
        if (manifest.get("experiment") or {}).get("cell_id") != cell.cell_id:
            report.mismatched.append(cell.run_id)
            out.unlink(missing_ok=True)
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
        write_rows(out, rows)
        report.scored.append(cell.run_id)
        report.n_samples += sum(1 for r in rows if r["kind"] == "sample")
    return report
