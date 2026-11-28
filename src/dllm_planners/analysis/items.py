"""Per-item results rows of the comparison experiment (issue #14, WP-L): one row per (cell, item,
seed) behind a versioned, fixed column list, written to `results/<exp>/items.csv` by
`scripts/bench.py rows`. A DRAFT of a shared contract [hypothesis: not reviewed by a human; it
must go through a PR]. Research note: vault/10-research/investigations/2026-11-02-results-rows.md.

- Version: `RESULTS_SCHEMA_VERSION` ("items/0") is the first column of every row. The column list
  of a version never changes once a file of it is committed; a new column then means a new
  version and a new tuple. `items/0` has never been written to a committed file (no `items.csv`
  is tracked), so `nfe_gen` and `nfe_gen_per_word` were added to it in place (113 columns), as
  the vault note on the reconciliation did for the earlier changes of v0, and then `grouping`,
  `out_words`, `requested_total`, `shortfall_steps` and `shortfall_positions` (118 columns;
  plan 2026-11-08-e3b-arms-and-pard, Task 8; still no committed `items.csv`, checked with `git
  ls-files results/` on 2026-11-08).
- Grain: a bench cell is one run (model, planner/rate, seed) over a dataset that holds both
  languages, so one row = (cell, item); the seed is part of the cell. `run_mode` is always
  "trace"; `batch_size` is the real size of the batch the row was decoded in (`row_batch_size`:
  engine batched from `totals.batch`, hf-generate from `regime.engine.batches`, so a short last
  batch counts its real rows), 1 for the loop engine. Cost columns (FLOPs, bytes) are null for
  engine batched cells: no cost model of the sub-block cache is built.
- Nulls: a value not computed is null (empty in the CSV), never 0: language fidelity, grammar and
  timing (not built), quality of a task the replay refuses (`UNSUPPORTED_TASKS`, empty today),
  broken words when `broken_words@2` rows are absent, cost when the model dims are unavailable,
  `eos_suppress` for models without LLaDA's suppression, `nfe_to_last_content` and
  `tpf_content` when there is no content token. A count the loop
  made is a number even when it is 0 (a role absent from `nfe_by_role` ran 0 forwards).
- Quality: `scoring/quality.py`. FLORES rows carry the chrF++ sentence statistics
  (`chrf_stats`, a JSON list) and `quality_primary` is null: the FLORES score is corpus chrF++,
  recomputed from summed statistics, never a mean of sentence scores (`chrf_sentence` is for
  display only). IFEval rows also carry the counts without `language:*` and
  `length_constraints:*` instructions (`ifeval_core_*`) and two flags, for the decided es-en
  sensitivity (02 §1.1).
- Dataset: the benchmark, prompt condition and shots come from the dataset file name, and the
  file is checked against `datasets/<condition>-v<N>.meta.json` (`files[<name>.jsonl].sha256`
  must equal the spec's dataset sha256), so a renamed file is refused.
- Partial cells: a cell whose finished samples do not cover every item it should decode
  (`spec.select_items(items, cell.limit)`) gives NO rows (`ItemsReport.partial`); `bench.py rows`
  refuses to write while any cell is missing or partial, or when the existing items.csv holds
  rows the new one would lose, unless `--allow-shrink`.
- Broken words: read from `results/<exp>/metrics/broken_words@2/<run_id>.jsonl` (written by
  `bench.py score --metric broken_words@2`) at each row's primary tau, counted with
  `analysis.broken_words_v2.word_counts`. Computed on the text cut at the stop token and, for
  FLORES items, at the first newline after the stripped start (OD-74), the same text chrF++
  scores (`scoring.flores.flores_cut`).
- Cost: NFE from `result.json` totals (counted in the loop); tokens from the trace; analytic
  FLOPs and bytes from `speed/cost.py` over `steps.jsonl`. Content tokens are those before the
  first stop token. `tpf_content` = n_content / nfe_to_last_content (forwards up to and
  including the one that revealed the last content token: the draft schema's definition and
  02 §1.3's "committed tokens / forwards"); `tpf_raw` = n_revealed / nfe_total. The
  `kept_tokens_per_reveal_fwd` of report.json (n_content / n_content_fwds, distinct forwards
  that revealed a content token) is NOT stored as a ratio; both counts are.
- NFE and batch size: in engine batched cells `nfe_decode` and `nfe_commit` can depend on the
  batch: with the sub-block cache the batch-wide refresh (gf:102) can change a row's tokens and
  its reveal schedule, which is what the batch-agreement check d measures; identical counts in
  and out of a batch are pinned only on the CPU stub ([200, 40] case). `nfe_by_role["prefill"]`,
  and so `nfe_total` and `nfe_per_word`, additionally depend on the batch's prompt lengths even
  with identical tokens (a row pays one prefill-role forward per prompt-only block between the
  batch's shortest prompt block and its own first generation block: a 200-token prompt has
  prefill 6 in the batch [200, 40] and 1 alone [measured on the CPU stub]). Decision (Ciro,
  2026-11-07): comparisons across batch sizes, against batch-1 or LLaDA cells, use
  `nfe_gen_per_word` =
  (`nfe_decode` + `nfe_commit`) / `out_words` (pooled in contrasts as `nfe_gen_per_word` =
  `nfe_gen` / `out_words`; the denominator was `words_out` until Task 8 of plan 2026-11-08),
  with `nfe_prefill` reported separately; `nfe_total` and the
  contrast `nfe_per_word` stay as they were (prefill included) and are not the cross-batch
  metric. The decode + commit caveat above still applies when a cache makes tokens batch-
  dependent. The two columns are read from `nfe_by_role` whatever the engine; what the roles
  hold differs by model (`decoding/loop.py` counts a prefill only when the adapter's prefill
  returns a cost): an AR row has prefill 1 and the rest decode; MDLM, LLaDA, Qwen3-MDLM and
  Dream loop rows have prefill 0 (their prefill returns `cost=None`) and only decode; a
  Fast-dLLM v2 loop row has prefill 1, decode and one commit forward per block.
- Words (plan 2026-11-08-e3b-arms-and-pard, Task 8): `out_words` = `\\p{L}+` words (letter
  runs, U+FFFD counted as a letter; spec-final §2.6, its name) of the output before the stop
  token, special tokens left out (`out_words()`), the denominator of `nfe_gen_per_word`; traces
  without `char_span` get their spans refilled with the run's tokenizer
  (`metrics.broken_words.ensure_char_spans`, as broken_words@2 does). `words_out` = `\\S+`
  words (`totals.words_out`, unchanged), still the denominator of the contrast stat
  `nfe_per_word`. `bw_words` = the words broken_words@2 scores, now also `\\p{L}+` words,
  minus its excluded ones (special tokens and the last word of a length-stopped sample).
  Usually `bw_words` <= `out_words`, but not always: a special token inside a letter run
  ("hola<|mask|>mundo") gives broken_words@2 two words ("hola", "mundo"; the "mask" run is
  excluded) and `out_words` one, since `out_words` drops the special token's text and joins
  its neighbours [hypothesis: rare in real outputs; not checked on real runs].
- E3b arms: `requested_total`, `shortfall_steps` and `shortfall_positions` come from the
  decode rows of `steps.jsonl` (`shortfall_columns()`); null when any decode step lacks
  `requested`: null for rules without k and for traces written before the fields existed
  (both the batch-1 loop and the batched loop's planner path record them). `grouping` is
  the manifest's `planner.grouping` as JSON (rule and params; `grouping_column()`).
- No free text: no prompt, output or reference text (FLORES+ is gated), only short extracted
  answers and gold answers.

CSV: UTF-8, `newline=""`, header = the column list, rows sorted by (run_id, item_id), written
through a temp file and a rename. Encoding: null -> empty field; bool -> true/false; json ->
compact JSON with sorted keys; float -> repr. A str value may not be empty (so empty means null).
`read_items_csv` parses back by `COLUMN_TYPES`.

`contrast_rows` turns rows into `analysis.contrasts` rows: item = `pair` (the resampling unit,
the same for es and en), cell = (model, setting, lang) without the seed (`seed` stays a row
field, so seeds are averaged per item), rows whose stats are null are dropped and counted.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RESULTS_SCHEMA_VERSION = "items/0"
ITEMS_NAME = "items.csv"

STR, INT, FLOAT, BOOL, JSON = "str", "int", "float", "bool", "json"
_COLUMNS: tuple[tuple[str, str], ...] = (
    # identity and condition
    ("schema_version", STR),
    ("experiment", STR),
    ("spec_sha", STR),
    ("cell_id", STR),
    ("run_id", STR),
    ("model", STR),
    ("model_revision", STR),
    ("paradigm", STR),
    ("pairs_with", STR),
    ("setting", STR),
    ("rate_kind", STR),
    ("planner", STR),
    ("count_rule", STR),
    ("grouping_rule", STR),
    ("grouping", JSON),
    ("k", INT),
    ("tau", FLOAT),
    ("steps", INT),
    ("block_size", INT),
    ("max_new_tokens", INT),
    ("tag", STR),
    ("eos_suppress", BOOL),
    ("temperature", FLOAT),
    ("top_p", FLOAT),
    ("seed", INT),
    ("sample_seed", INT),
    ("dataset", STR),
    ("dataset_sha", STR),
    ("dataset_revision", STR),
    ("benchmark", STR),
    ("prompt_condition", STR),
    ("n_shots", INT),
    ("split", STR),
    ("task", STR),
    ("doc_id", INT),
    ("item_id", STR),
    ("pair", STR),
    ("lang", STR),
    ("src_lang", STR),
    ("chat", BOOL),
    ("prompt_tokens", INT),
    ("git_sha", STR),
    ("git_dirty", BOOL),
    ("dtype", STR),
    ("run_mode", STR),
    ("batch_size", INT),
    # status and quality
    ("stopped_by", STR),
    ("truncated", BOOL),
    ("quality_status", STR),
    ("quality_note", STR),
    ("quality_scorer", STR),
    ("quality_metric", STR),
    ("quality_primary", FLOAT),
    ("quality_metric_secondary", STR),
    ("quality_secondary", FLOAT),
    ("gold_answer", STR),
    ("extracted_answer", STR),
    ("extraction_failed", BOOL),
    # MGSM final-answer extractor (scoring/extractors.final_answer), the primary MGSM score of the
    # Nemotron analysis; null for non-MGSM items (`mgsm_final_correct` also without a gold number)
    ("mgsm_final_answer", FLOAT),
    ("mgsm_final_correct", FLOAT),
    ("lm_eval_until_hit", STR),
    ("ifeval_inst_n", INT),
    ("ifeval_inst_strict_followed", INT),
    ("ifeval_inst_loose_followed", INT),
    ("ifeval_has_language_instr", BOOL),
    ("ifeval_has_length_instr", BOOL),
    ("ifeval_core_inst_n", INT),
    ("ifeval_core_inst_strict_followed", INT),
    ("ifeval_core_inst_loose_followed", INT),
    ("ifeval_core_prompt_strict", FLOAT),
    ("ifeval_core_prompt_loose", FLOAT),
    ("chrf_stats", JSON),
    ("chrf_sentence", FLOAT),
    ("chrf_signature", STR),
    ("flores_newline_cut", BOOL),
    ("flores_newline_chars_dropped", INT),
    ("flores_empty", BOOL),
    # language and form
    ("bw_scorer", STR),
    ("bw_tau", FLOAT),
    ("bw_words", INT),
    ("bw_multi", INT),
    ("bw_broken", INT),
    ("bw_broken_multi", INT),
    ("bw_non_word", INT),
    ("bw_splice", INT),
    ("bw_duplicate", INT),
    ("bw_truncation", INT),
    ("bw_foreign", INT),
    ("lang_fid_lines_eligible", INT),
    ("lang_fid_lines_pass", INT),
    ("lang_fid_response_pass", BOOL),
    ("grammar_matches", INT),
    # cost
    ("n_generated", INT),
    ("n_content", INT),
    ("n_revealed", INT),
    ("words_out", INT),
    ("out_words", INT),
    ("nfe_total", INT),
    ("nfe_prefill", INT),
    ("nfe_decode", INT),
    ("nfe_commit", INT),
    ("nfe_gen", INT),
    ("nfe_gen_per_word", FLOAT),
    ("n_content_fwds", INT),
    ("nfe_to_last_content", INT),
    ("tpf_content", FLOAT),
    ("tpf_raw", FLOAT),
    # E3b arms: what the grouping constraint removed (null without k, and in older traces)
    ("requested_total", INT),
    ("shortfall_steps", INT),
    ("shortfall_positions", INT),
    ("flops_total", INT),
    ("bytes_core", FLOAT),
    ("bytes_total", FLOAT),
    ("cost_by_role", JSON),
    ("cost_bytes_per_param", FLOAT),
    # timing (no timing mode yet: always null)
    ("timing_wall_s", FLOAT),
    ("timing_prefill_s", FLOAT),
    ("timing_decode_s", FLOAT),
    ("peak_mem_allocated_gib", FLOAT),
    ("peak_mem_reserved_gib", FLOAT),
)
RESULTS_COLUMNS_V0: tuple[str, ...] = tuple(name for name, _ in _COLUMNS)
COLUMN_TYPES: dict[str, str] = dict(_COLUMNS)
# Columns added after the first files were written: `read_items_csv` still reads a file without
# them (experiment 1's items.csv, built before the Nemotron analysis) and gives them as None.
# Consumers that need them (`scripts/nemotron_report.py`) check `items_csv_has_columns` and refuse.
LATE_COLUMNS: tuple[str, ...] = ("mgsm_final_answer", "mgsm_final_correct")

# --- dataset names ------------------------------------------------------------------------------

# prompt condition (the benchmark dataset name without version and split) -> (benchmark, shots);
# `data/benchmarks.py` BUILDERS. Unknown names are refused: there is no benchmark field in the
# dataset items or the spec, so the file name is the only source.
CONDITIONS: dict[str, tuple[str, int]] = {
    "mgsm-cot-0shot": ("mgsm", 0),
    "mgsm-cot-8shot": ("mgsm", 8),
    "mgsm11-cot-0shot": ("mgsm", 0),
    "ifeval": ("ifeval", 0),
    "mmluprox-lite-cot-0shot": ("mmluprox", 0),
    "flores-plus-devtest": ("flores", 0),
}
_DATASET_RE = re.compile(
    r"^(?P<cond>[a-z0-9-]+?)-v(?P<version>\d+)(?:-(?P<split>pilot|main|sub\d+|main-r\d+s\d+))?$"
)
# `<condition>-v<N>-main-r<pairs>s<seed>`: seeded random pairs of the -main file, written by
# `scripts/build_benchmarks.py subsample` with its own `<name>.meta.json` beside it
_SEEDED_SPLIT_RE = re.compile(r"main-r\d+s\d+")


def _match(name: str):
    match = _DATASET_RE.match(name)
    if match is None or match.group("cond") not in CONDITIONS:
        raise ValueError(
            f"dataset {name!r} is not a benchmark dataset of data/benchmarks.py "
            f"(<condition>-v<N>[-pilot|-main|-subN|-main-r<N>s<S>], conditions "
            f"{sorted(CONDITIONS)})"
        )
    return match


def dataset_condition(name: str) -> tuple[str, str, int, str]:
    """(benchmark, prompt condition, shots, split) of a benchmark dataset file stem
    (`<condition>-v<N>[-pilot|-main|-sub<N>|-main-r<N>s<S>]`); split "full" without a suffix.
    A `-main-r<N>s<S>` file (seeded random pairs of -main) has split `main-r<N>s<S>`."""
    match = _match(name)
    cond = match.group("cond")
    bench, shots = CONDITIONS[cond]
    return bench, cond, shots, match.group("split") or "full"


def check_dataset_meta(name: str, sha256: str, datasets_dir: Path | None = None) -> Path:
    """Refuse a dataset whose sha256 is not the one `data/benchmarks.py` recorded for that file
    name in `<datasets_dir>/<condition>-v<N>.meta.json` (default: the repo's `datasets/`). The
    name is the only source of benchmark and shots, so a renamed file must not pass."""
    if datasets_dir is None:
        from dllm_planners.models.registry import ROOT

        datasets_dir = ROOT / "datasets"
    match = _match(name)
    meta_path = Path(datasets_dir) / f"{match.group('cond')}-v{match.group('version')}.meta.json"
    if _SEEDED_SPLIT_RE.fullmatch(match.group("split") or ""):
        return _check_seeded_meta(name, sha256, Path(datasets_dir), meta_path)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        recorded = meta["files"][f"{name}.jsonl"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise ValueError(
            f"dataset {name!r}: no recorded sha256 in {meta_path} ({type(err).__name__}: {err})"
        ) from err
    if recorded != sha256:
        raise ValueError(
            f"dataset {name!r} has sha256 {sha256} but {meta_path.name} records {recorded}: "
            "not the benchmark file its name says (renamed or edited?)"
        )
    return meta_path


def _check_seeded_meta(name: str, sha256: str, datasets_dir: Path, bench_meta: Path) -> Path:
    """A `-main-r<N>s<S>` file: its own `<name>.meta.json` (in `datasets_dir` or its `gated/`)
    must record this sha256, and the source it was drawn from must be the `-main` file whose
    sha256 the benchmark metadata records. Returns the subsample's meta path."""
    candidates = [datasets_dir / f"{name}.meta.json", datasets_dir / "gated" / f"{name}.meta.json"]
    path = next((p for p in candidates if p.is_file()), candidates[0])
    try:
        sub = json.loads(path.read_text(encoding="utf-8"))
        source = Path(sub["source"]).name
        recorded = json.loads(bench_meta.read_text(encoding="utf-8"))["files"][source]["sha256"]
        ok = (
            sub["sha256"] == sha256
            and sub["source_sha256"] == recorded
            and source == f"{name.rsplit('-r', 1)[0]}.jsonl"
        )
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise ValueError(
            f"dataset {name!r}: no subsample metadata in {path} or no recorded source sha256 in "
            f"{bench_meta} ({type(err).__name__}: {err})"
        ) from err
    if not ok:
        raise ValueError(
            f"dataset {name!r} (sha256 {sha256}) does not match {path.name} or its source is not "
            f"the -main file recorded in {bench_meta.name}"
        )
    return path


def _src_lang(item, bench: str) -> str:
    if bench != "flores":
        return item.lang
    direction = item.tags[1] if len(item.tags) > 1 else ""
    src, _, out = direction.partition("-")
    if out != item.lang or not src:
        raise ValueError(
            f"FLORES item {item.id!r}: direction tag {direction!r} vs lang {item.lang}"
        )
    return src


def check_item(item, bench: str) -> None:
    """Fail loudly when an item does not follow the benchmark id layout of data/benchmarks.py."""
    if not item.id.startswith(f"{bench}-{item.lang}-"):
        raise ValueError(f"item {item.id!r} is not `{bench}-{item.lang}-<n>` (lang {item.lang!r})")
    if item.pair is None or not item.pair.startswith(f"{bench}-"):
        raise ValueError(f"item {item.id!r}: pair {item.pair!r} is not `{bench}-<n>`")
    if item.pair != f"{bench}-{item.id[len(bench) + len(item.lang) + 2 :]}":
        raise ValueError(f"item {item.id!r}: pair {item.pair!r} does not match its id")


# --- token and forward counts -------------------------------------------------------------------


def content_counts(
    result: Mapping[str, Any], steps: Sequence[Mapping[str, Any]], stop_ids: Iterable[int]
) -> dict[str, int | None]:
    """Token and forward counts of one sample. Content = tokens before the first stop token;
    `nfe_to_last_content` is None when there is none."""
    stops = set(stop_ids)
    tokens = list(result["tokens"])
    k = next((i for i, t in enumerate(tokens) if t["id"] in stops), len(tokens))
    content = tokens[:k]
    fwds = {int(t["reveal_fwd"]) for t in content}
    last = max(fwds) if fwds else None
    return {
        "n_generated": len(result["output_ids"]),
        "n_content": len(content),
        "n_revealed": len({pos for row in steps for pos in row["chosen"]}),
        "n_content_fwds": len(fwds),
        "nfe_to_last_content": (
            None if last is None else sum(1 for r in steps if r["fwd"] <= last)
        ),
    }


BYTES_PER_PARAM = {"float16": 2, "bfloat16": 2, "float32": 4}


def bytes_per_param(manifest: Mapping[str, Any]) -> float | None:
    effective = str((manifest.get("dtype") or {}).get("effective", ""))
    return BYTES_PER_PARAM.get(effective.removeprefix("torch."))


def _ratio(num: float, den: float | None) -> float | None:
    return None if not den else num / den


def generation_cost_columns(
    nfe_by_role: Mapping[str, int], out_words: int | None
) -> dict[str, Any]:
    """`nfe_gen` = decode + commit forwards of the row (the prefill role left out; a role absent
    from `nfe_by_role` ran 0 forwards) and `nfe_gen_per_word` = `nfe_gen / out_words` (`\\p{L}+`
    words; the `broken_words@2` word in bn and te; null in ja, zh and th, see `out_words`), null
    when there are no words. The roles are read from `nfe_by_role` whatever the
    engine: AR rows have prefill 1 and decode; MDLM, LLaDA, Qwen3-MDLM and Dream loop rows have
    prefill 0 (their prefill returns no cost) and decode; Fast-dLLM v2 rows have prefill, decode
    and commit."""
    nfe_gen = nfe_by_role.get("decode", 0) + nfe_by_role.get("commit", 0)
    return {"nfe_gen": nfe_gen, "nfe_gen_per_word": _ratio(nfe_gen, out_words)}


def out_words(
    result: Mapping[str, Any],
    *,
    stop_ids: Iterable[int],
    special_ids: Iterable[int],
    newline: bool = False,
    lang: str | None = None,
) -> int | None:
    """`\\p{L}+` words (`tokenization/words.py`, scheme `letters`; spec-final §2.6) of the output
    before the first stop token, special tokens (`special_ids`) left out: the text of the kept
    tokens, read from their `char_span` in `output_text` and joined, the same text the speed
    scripts' `count_words` decodes from the ids without the special ids [hypothesis: equal up to
    the tokenizer's joining of adjacent pieces; the stub test pins it on one output]. Null when
    a token has no `char_span`: not computed, never 0 (`build_item_rows` refills the spans
    of older traces first, with `metrics.broken_words.ensure_char_spans`). With `newline` (FLORES
    items, spec-final §2.6, OD-74) only the first line after the stripped start counts: tokens
    starting at or after the FLORES cut end are left out, the same cut `broken_words@2` makes.

    `lang` picks the word definition where `\\p{L}+` is wrong (final review B, Important 2):
    - bn and te (`MARK_JOINED_LANGS`): the `broken_words@2` word, a letter run that takes its
      combining marks and zero-width joiners (`\\p{L}+` splits those words at every vowel sign:
      a 3-word te phrase reads as 11 and a 4-word bn phrase as 6 [measured: 2026-11-28, the toy
      strings of `test_out_words_by_language_final_review_b`]);
    - ja, zh and th (`UNSUPPORTED_LANGS`): no whitespace word boundaries, so there is no word
      count: null (the cost per word is undefined there, not 0);
    - any other language or None (es, en and the rest): `\\p{L}+`, unchanged."""
    from dllm_planners.metrics.broken_words_v2 import (
        MARK_JOINED_LANGS,
        UNSUPPORTED_LANGS,
        word_spans,
    )
    from dllm_planners.tokenization.words import count_letter_words

    if lang in UNSUPPORTED_LANGS:
        return None
    stops, special = set(stop_ids), set(special_ids)
    text = result["output_text"]
    end = len(text)
    if newline:
        from dllm_planners.scoring.flores import flores_cut

        stop_start = len(text)
        for tok in result["tokens"]:
            if tok["id"] in stops:
                span = tok.get("char_span")
                if span is None:
                    return None
                stop_start = span[0]
                break
        end = flores_cut(text[:stop_start])[2]
    parts: list[str] = []
    for tok in result["tokens"]:
        if tok["id"] in stops:
            break
        span = tok.get("char_span")
        if span is None:
            return None
        if span[0] >= end and newline:
            continue
        if tok["id"] not in special:
            parts.append(text[span[0] : min(span[1], end)])
    joined = "".join(parts)
    if lang in MARK_JOINED_LANGS:
        return len(word_spans(joined, lang))
    return count_letter_words(joined)


SHORTFALL_COLUMNS = ("requested_total", "shortfall_steps", "shortfall_positions")


def shortfall_columns(steps: Sequence[Mapping[str, Any]]) -> dict[str, int | None]:
    """Over the decode steps (`role == "decode"`; prefill and commit forwards choose nothing
    through the planner): `requested_total` = sum of `requested`, `shortfall_steps` = steps with
    `shortfall > 0`, `shortfall_positions` = sum of `shortfall` (plan 2026-11-08, global
    constraints: `requested = min(k, n_candidates)` for top-k, `shortfall = requested -
    revealed`). All three are null unless every decode step records both fields: null for rules
    without k (threshold, threshold-prefix, schedules) and for traces written before the fields
    existed. Both `decoding/loop.py` and the planner path of `decoding/batch_loop.py` (through
    `loop._decode_record`) record them."""
    decode = [s for s in steps if s.get("role") == "decode"]
    if not decode or any(s.get("requested") is None or s.get("shortfall") is None for s in decode):
        return dict.fromkeys(SHORTFALL_COLUMNS)
    return {
        "requested_total": sum(int(s["requested"]) for s in decode),
        "shortfall_steps": sum(1 for s in decode if int(s["shortfall"]) > 0),
        "shortfall_positions": sum(int(s["shortfall"]) for s in decode),
    }


def grouping_column(planner: Mapping[str, Any]) -> dict[str, Any] | None:
    """The manifest's `planner.grouping` as a JSON value, `{"rule": ..., "params": {...}}`
    (params default `{}`): the grouping rule with its parameters (e.g. `shifted-boundary`'s
    shift), which `grouping_rule` (the name alone) does not carry. Null when the manifest has no
    grouping block."""
    grouping = planner.get("grouping")
    if not grouping:
        return None
    return {"rule": grouping.get("rule"), "params": dict(grouping.get("params") or {})}


# --- broken words ------------------------------------------------------------------------------


def broken_words_by_sample(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """{sample_id: bw columns} from the broken_words@2 rows of one run, at each sample's primary
    tau (`row["tau"]`). The sample row's `n_words` must equal the counted words. A sample with
    no word rows gets the run's primary tau (every word row of a run carries the same one; None
    only when the run has no word row at all)."""
    from dllm_planners.analysis.broken_words_v2 import word_counts
    from dllm_planners.metrics.broken_words_v2 import SCORER

    samples: dict[str, Mapping[str, Any]] = {}
    totals: dict[str, dict[str, float]] = {}
    for row in rows:
        sid = row["sample_id"]
        if row["kind"] == "sample":
            samples[sid] = row
            continue
        counts = word_counts(row, row["tau"])
        acc = totals.setdefault(sid, {})
        for name, value in counts.items():
            acc[name] = acc.get(name, 0.0) + value
        acc["_tau"] = row["tau"]
    run_taus = {t["_tau"] for t in totals.values()}
    if len(run_taus) > 1:
        raise ValueError(f"broken_words@2 rows of one run carry several primary taus: {run_taus}")
    run_tau = float(run_taus.pop()) if run_taus else None
    out = {}
    for sid, sample in samples.items():
        t = totals.get(sid, {})
        words = int(t.get("words", 0))
        if words != sample["n_words"]:
            raise ValueError(
                f"broken_words@2 sample {sid!r}: {words} words vs n_words {sample['n_words']}"
            )
        out[sid] = {
            "lang": sample["lang"],
            "bw_scorer": SCORER,
            "bw_tau": float(t["_tau"]) if "_tau" in t else run_tau,
            "bw_words": words,
            "bw_multi": int(t.get("multi", 0)),
            "bw_broken": int(t.get("broken", 0)),
            "bw_broken_multi": int(t.get("broken_multi", 0)),
            "bw_non_word": int(t.get("non_word", 0)),
            "bw_splice": int(t.get("splice", 0)),
            "bw_duplicate": int(t.get("duplicate", 0)),
            "bw_truncation": int(t.get("truncation", 0)),
            "bw_foreign": int(t.get("foreign", 0)),
        }
    return out


def broken_words_at_tau(rows: Iterable[Mapping[str, Any]], tau: float) -> dict[str, dict[str, Any]]:
    """`broken_words_by_sample` of one run at `tau` instead of each row's primary tau: every
    word row is read through its stored `by_tau` classification at `tau` (a tau the rows were
    not scored at raises, naming the ones they have), so the sensitivity tau needs no rescoring.
    The word count does not depend on tau (exclusion is tau-free), so the `n_words` check holds.
    `bw_tau` is `tau` for every sample."""
    tau = float(tau)
    out = broken_words_by_sample({**r, "tau": tau} if r["kind"] != "sample" else r for r in rows)
    for value in out.values():
        value["bw_tau"] = tau
    return out


def rows_at_tau(
    item_rows: Iterable[Mapping[str, Any]], tau: float, *, results_root: Path
) -> list[dict[str, Any]]:
    """Copies of items rows with their `bw_*` columns rebuilt at `tau` from the stored
    broken_words@2 rows (`results_root/<experiment>/metrics/broken_words@2/<run_id>.jsonl`,
    read with the cell-id filter and the words-stamp check of `read_scored_rows`), one run at a
    time (sample ids repeat across runs). A run without rows, or an item missing from them,
    raises: a rebuilt table never silently mixes taus. The input rows are not changed."""
    from dllm_planners.metrics.broken_words_v2 import SCORER, read_scored_rows

    rows = list(item_rows)
    runs: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (row["experiment"], row["run_id"], row["cell_id"])
        if key not in runs:
            try:
                scored = list(read_scored_rows(key[0], results_root, {key[1]: key[2]}))
            except FileNotFoundError:
                scored = []
            runs[key] = broken_words_at_tau(scored, tau)
            if not runs[key]:
                raise ValueError(
                    f"no {SCORER} rows for run {key[1]!r} (cell {key[2]!r}) under {results_root}: "
                    f"run `bench.py score --metric {SCORER}` before rebuilding tau {tau}"
                )
    out = []
    for row in rows:
        sample = runs[(row["experiment"], row["run_id"], row["cell_id"])].get(row["item_id"])
        if sample is None:
            raise ValueError(f"{row['run_id']}/{row['item_id']}: no {SCORER} row (rescore)")
        sample = dict(sample)
        if sample.pop("lang") != row["lang"]:
            raise ValueError(f"{row['run_id']}/{row['item_id']}: scored in another language")
        out.append({**row, **sample})
    return out


# --- rows -------------------------------------------------------------------------------------

DimsFor = Callable[[str], Any]


def default_dims(model_key: str):
    """Dims from the pinned config.json in the HF cache only (never the network)."""
    from dllm_planners.speed.arch import load_dims

    return load_dims(model_key, local_files_only=True)


@dataclass
class ItemsReport:
    rows: list[dict[str, Any]] = field(default_factory=list)
    cells: list[str] = field(default_factory=list)  # run ids with rows
    missing: list[str] = field(default_factory=list)  # cells without a run directory
    partial: list[str] = field(default_factory=list)  # cells missing samples: no rows written
    warnings: list[str] = field(default_factory=list)


class ItemsError(ValueError):
    """The runs cannot be turned into rows (a run of another cell, ids that do not line up)."""


def recorded_batch_sizes(manifest: Mapping[str, Any]) -> dict[str, int]:
    """{item id: size of the batch it was decoded in} from `regime.engine.batches` (engines
    hf-generate and batched); empty for a loop run."""
    engine = (manifest.get("regime") or {}).get("engine") or {}
    return {item_id: len(batch) for batch in engine.get("batches") or [] for item_id in batch}


def row_batch_size(result: Mapping[str, Any], batch_sizes: Mapping[str, int]) -> int:
    """The real size of the batch a sample was decoded in: `totals.batch.batch_size` (engine
    batched), else the recorded batches (hf-generate), else 1 (the loop engine)."""
    block = (result.get("totals") or {}).get("batch") or {}
    if "batch_size" in block:
        return int(block["batch_size"])
    return int(batch_sizes.get(result["sample_id"], 1))


def _cost_columns(steps, result, manifest, dims, stop_ids) -> dict[str, Any]:
    from dllm_planners.speed.cost import kv_policy_for, sample_cost

    bpp = bytes_per_param(manifest)
    if dims is None or bpp is None:
        return {}
    if ((manifest.get("regime") or {}).get("engine") or {}).get("name") == "batched":
        # Engine batched runs with the sub-block cache (8-token partial forwards, block-cache
        # writes); no cost model for it is built, and the v2 policy here is prefix-only: null,
        # never a number computed under the wrong cache.
        return {}
    model = manifest["model"]
    policy = kv_policy_for(model["key"], paradigm=model["paradigm"])
    cost = sample_cost(steps, result, dims, policy, stop_ids, bytes_per_param=bpp)
    by_role = {
        role: {
            "n_forwards": rc.n_forwards,
            "flops": rc.flops.total,
            "bytes_core": rc.bytes.core,
            "bytes_total": rc.bytes.total,
        }
        for role, rc in sorted(cost.by_role.items())
    }
    return {
        "flops_total": int(cost.flops.total),
        "bytes_core": float(cost.bytes.core),
        "bytes_total": float(cost.bytes.total),
        "cost_by_role": by_role,
        "cost_bytes_per_param": float(bpp),
    }


def _gold_number(answer: Any) -> float | None:
    try:
        value = float(str(answer).replace(",", "").strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def mgsm_final_columns(bench: str, output_text: str, answer: Any) -> dict[str, Any]:
    """`mgsm_final_answer` / `mgsm_final_correct` of one item: `extractors.final_answer` over the
    output cut at the first stop string (the text the bench scores), compared with the gold number
    by `same_number`. Null for non-MGSM items; `mgsm_final_correct` null without a gold number
    and 0.0 when nothing is extracted. The extractor is not validated against human labels yet
    [hypothesis: reads the final answer better than flexible-extract on Nemotron's LaTeX endings;
    measured on the smoke: vault/30-experiments/2026-11-28-nemotron-smoke.md section 4]."""
    if bench != "mgsm":
        return {}
    from dllm_planners.scoring.extractors import final_answer, same_number

    got = final_answer(output_text)
    gold = _gold_number(answer)
    return {
        "mgsm_final_answer": got,
        "mgsm_final_correct": None if gold is None else float(same_number(got, gold)),
    }


def _quality_columns(q) -> dict[str, Any]:
    if q is None:
        return {}
    return {
        "quality_status": q.status,
        "quality_note": q.note,
        "quality_scorer": q.scorer,
        "quality_metric": q.metric,
        "quality_primary": q.primary,
        "quality_metric_secondary": q.metric_secondary,
        "quality_secondary": q.secondary,
        "extracted_answer": q.extracted or None,
        "extraction_failed": q.extraction_failed,
        "lm_eval_until_hit": q.until_hit,
        "ifeval_inst_n": q.inst_n,
        "ifeval_inst_strict_followed": q.inst_strict_followed,
        "ifeval_inst_loose_followed": q.inst_loose_followed,
        "ifeval_has_language_instr": q.has_language_instr,
        "ifeval_has_length_instr": q.has_length_instr,
        "ifeval_core_inst_n": q.core_inst_n,
        "ifeval_core_inst_strict_followed": q.core_inst_strict_followed,
        "ifeval_core_inst_loose_followed": q.core_inst_loose_followed,
        "ifeval_core_prompt_strict": q.core_prompt_strict,
        "ifeval_core_prompt_loose": q.core_prompt_loose,
        "chrf_stats": list(q.chrf_stats) if q.chrf_stats is not None else None,
        "chrf_sentence": q.chrf_sentence,
        "chrf_signature": q.chrf_signature,
        "flores_newline_cut": q.newline_cut,
        "flores_newline_chars_dropped": q.newline_chars_dropped,
        "flores_empty": q.empty,
    }


def build_item_rows(
    spec: Any,
    *,
    runs_dir: Path,
    results_root: Path,
    task_configs: Mapping[str, Mapping[str, Any]] | None = None,
    dims_for: DimsFor | None = None,
    task_manager=None,
    datasets_dir: Path | None = None,
) -> ItemsReport:
    """Rows of every finished sample of every cell of `spec` (module doc). A run directory of
    another cell raises `ItemsError` (nothing is returned); a cell without one is reported."""
    from dllm_planners.bench.spec import expand, select_items
    from dllm_planners.metrics.broken_words import (
        _load_once,
        cell_tag,
        ensure_char_spans,
        sample_dirs,
    )
    from dllm_planners.metrics.broken_words_v2 import (
        SCORER as BW_SCORER,
    )
    from dllm_planners.metrics.broken_words_v2 import (
        UNSUPPORTED_LANGS as UNSUPPORTED_BW_LANGS,
    )
    from dllm_planners.metrics.broken_words_v2 import read_scored_rows, rows_dir
    from dllm_planners.metrics.words import is_flores_item
    from dllm_planners.scoring.quality import score_cell, source_revision
    from dllm_planners.trace import io as trace_io

    bench, condition, shots, split = dataset_condition(spec.dataset_name)
    check_dataset_meta(spec.dataset_name, spec.dataset_sha, datasets_dir)
    items = {item.id: item for item in spec.items}
    for item in items.values():
        check_item(item, bench)
    dims_for = dims_for or default_dims
    dims_cache: dict[str, Any] = {}
    report = ItemsReport()
    cells = expand(spec)
    mismatched = []
    for cell in cells:
        run_dir = Path(runs_dir) / cell.run_id
        if not (run_dir / "manifest.json").is_file():
            report.missing.append(cell.run_id)
            continue
        manifest = trace_io.read_manifest(run_dir)
        if (manifest.get("experiment") or {}).get("cell_id") != cell.cell_id:
            mismatched.append(cell.run_id)
    if mismatched:
        raise ItemsError(f"run directories of another cell (re-run or move them): {mismatched}")

    for cell in cells:
        run_dir = Path(runs_dir) / cell.run_id
        if cell.run_id in report.missing:
            continue
        manifest = trace_io.read_manifest(run_dir)
        sdirs = sample_dirs(run_dir)
        load_tokenizer = _load_once(None)  # only for traces without char_span
        expected = {i.id for i in select_items(spec.items, cell.limit)}
        lacking = expected - {s.name for s in sdirs}
        if lacking:
            report.partial.append(cell.run_id)
            report.warnings.append(
                f"{cell.run_id}: {len(lacking)} of {len(expected)} item(s) not decoded yet: "
                "no rows for this cell"
            )
            continue
        samples = [(trace_io.read_result(s), trace_io.read_steps(s)) for s in sdirs]
        for result, _ in samples:
            if result["sample_id"] not in items:
                raise ItemsError(
                    f"{cell.run_id}: sample {result['sample_id']!r} is not a dataset item"
                )
        quality = score_cell(
            items,
            [(r, manifest) for r, _ in samples],
            bench,
            task_configs=task_configs,
            task_manager=task_manager,
        )
        bw_path = rows_dir(spec.name, results_root) / f"{cell.run_id}.jsonl"
        bw: dict[str, dict[str, Any]] | None = None
        if bw_path.is_file():
            bw = broken_words_by_sample(
                read_scored_rows(spec.name, results_root, {cell.run_id: cell.cell_id})
            )
        else:
            report.warnings.append(
                f"{cell.run_id}: no {BW_SCORER} rows (run `bench.py score --metric {BW_SCORER}`):"
                " broken-word columns are null"
            )
        model = manifest["model"]
        if cell.model not in dims_cache:
            try:
                dims_cache[cell.model] = dims_for(cell.model)
            except Exception as err:  # noqa: BLE001 - dims are optional: null cost columns
                dims_cache[cell.model] = None
                report.warnings.append(
                    f"{cell.model}: no architecture dims ({type(err).__name__}: {err}): "
                    "FLOPs and bytes are null"
                )
        dims = dims_cache[cell.model]
        stop_ids = set(model["stop_ids"])
        # the special ids broken_words@2 leaves out of its words: the stop ids and the mask
        special_ids = stop_ids | {model["mask_id"]}
        planner = manifest["planner"]
        params = planner["count"].get("params") or {}
        regime = manifest.get("regime") or {}
        sampling = manifest.get("sampling") or {}
        git = manifest.get("git") or {}
        batch_sizes = recorded_batch_sizes(manifest)
        for result, steps in samples:
            item = items[result["sample_id"]]
            totals = result["totals"]
            nfe_by_role = totals["nfe_by_role"]
            if len(steps) != totals["nfe_total"]:
                raise ItemsError(
                    f"{cell.run_id}/{item.id}: {len(steps)} steps.jsonl rows but nfe_total "
                    f"{totals['nfe_total']}: cost and NFE would count different forwards"
                )
            counts = content_counts(result, steps, stop_ids)
            spanned = ensure_char_spans(result, manifest, load_tokenizer)
            n_out_words = out_words(
                spanned,
                stop_ids=stop_ids,
                special_ids=special_ids,
                newline=is_flores_item(item.id),
                lang=item.lang,
            )
            if n_out_words is None and item.lang in UNSUPPORTED_BW_LANGS:
                note = (
                    f"{cell.run_id}: out_words and nfe_gen_per_word are null in {item.lang} "
                    "(no whitespace word boundaries: no word count)"
                )
                if note not in report.warnings:
                    report.warnings.append(note)
            sample_bw = (bw or {}).get(item.id)
            if bw is not None and sample_bw is None:
                if item.lang not in UNSUPPORTED_BW_LANGS:
                    raise ItemsError(f"{cell.run_id}/{item.id}: no {BW_SCORER} row (rescore)")
                # no whitespace word boundaries there: the metric writes no row, the columns
                # stay null (one warning per cell and language)
                note = (
                    f"{cell.run_id}: {BW_SCORER} has no rows in {item.lang} (no whitespace word "
                    "boundaries): broken-word columns are null for those items"
                )
                if note not in report.warnings:
                    report.warnings.append(note)
            if sample_bw is not None and sample_bw.pop("lang") != item.lang:
                raise ItemsError(
                    f"{cell.run_id}/{item.id}: broken words scored in another language"
                )
            row: dict[str, Any] = dict.fromkeys(RESULTS_COLUMNS_V0)
            row.update(
                schema_version=RESULTS_SCHEMA_VERSION,
                experiment=spec.name,
                spec_sha=spec.spec_sha,
                cell_id=cell.cell_id,
                run_id=cell.run_id,
                model=cell.model,
                model_revision=model.get("revision"),
                paradigm=model.get("paradigm"),
                pairs_with=regime.get("pairs_with"),
                setting=cell.slug,
                rate_kind=cell.rate_kind,
                planner=planner.get("name"),
                count_rule=planner["count"].get("rule"),
                grouping_rule=(planner.get("grouping") or {}).get("rule"),
                grouping=grouping_column(planner),
                k=params.get("k"),
                tau=None if params.get("tau") is None else float(params["tau"]),
                steps=params.get("steps"),
                block_size=regime.get("block_size"),
                max_new_tokens=regime.get("max_new_tokens"),
                tag=cell_tag(cell.slug),
                eos_suppress=(
                    bool(regime["begin_suppress_ids"]) if "begin_suppress_ids" in regime else None
                ),
                temperature=_opt_float(sampling.get("temperature")),
                top_p=_opt_float(sampling.get("top_p")),
                seed=cell.seed,
                sample_seed=result.get("seed"),
                dataset=spec.dataset_name,
                dataset_sha=spec.dataset_sha,
                dataset_revision=source_revision(item),
                benchmark=bench,
                prompt_condition=condition,
                n_shots=shots,
                split=split,
                task=item.task,
                doc_id=item.doc_id,
                item_id=item.id,
                pair=item.pair,
                lang=item.lang,
                src_lang=_src_lang(item, bench),
                chat=(manifest.get("prompt") or {}).get("chat"),
                prompt_tokens=len(result["prompt_ids"]),
                git_sha=git.get("sha"),
                git_dirty=git.get("dirty"),
                dtype=(manifest.get("dtype") or {}).get("effective"),
                run_mode="trace",
                batch_size=row_batch_size(result, batch_sizes),
                stopped_by=result["stopped_by"],
                truncated=result["stopped_by"] == "length",
                gold_answer=item.answer,
                words_out=totals.get("words_out"),
                out_words=n_out_words,
                nfe_total=totals["nfe_total"],
                nfe_prefill=nfe_by_role.get("prefill", 0),
                nfe_decode=nfe_by_role.get("decode", 0),
                nfe_commit=nfe_by_role.get("commit", 0),
                **generation_cost_columns(nfe_by_role, n_out_words),
                **counts,
                tpf_content=_ratio(counts["n_content"], counts["nfe_to_last_content"]),
                tpf_raw=_ratio(counts["n_revealed"], totals["nfe_total"]),
                **shortfall_columns(steps),
                **_quality_columns(quality.get(item.id)),
                **mgsm_final_columns(bench, result["output_text"], item.answer),
                **(sample_bw or {}),
                **_cost_columns(steps, result, manifest, dims, stop_ids),
            )
            report.rows.append(row)
        report.cells.append(cell.run_id)
    report.rows.sort(key=lambda r: (r["run_id"], r["item_id"]))
    return report


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


def shrink_problems(
    report: ItemsReport, existing: Path, *, complete_only: bool = False
) -> list[str]:
    """Why writing `report.rows` over `existing` would lose information (the `bench.py report`
    shrink rule applied to item rows): cells without a run directory, partial cells (they give
    no rows), and (run_id, item_id) rows of the existing file the new rows lack (an unreadable
    or older-version file counts as all lost). Empty when the write is safe. With
    `complete_only` (`bench.py rows --complete-only`) the missing and partial cells are not
    problems (they are listed apart by `excluded_cells`): only rows that the existing file has
    and the new rows lack are."""
    problems = []
    if not complete_only:
        problems = [f"{run_id}: no run directory" for run_id in report.missing]
        problems += [f"{run_id}: partial cell (no rows)" for run_id in report.partial]
    if Path(existing).is_file():
        try:
            old = {(r["run_id"], r["item_id"]) for r in read_items_csv(existing)}
        except (OSError, ValueError) as err:
            return [*problems, f"{existing}: cannot be compared ({err})"]
        new = {(r["run_id"], r["item_id"]) for r in report.rows}
        lost = sorted(old - new)
        if lost:
            problems.append(
                f"{existing}: {len(lost)} existing row(s) would be lost, e.g. {lost[0]}"
            )
    return problems


def excluded_cells(report: ItemsReport) -> list[str]:
    """The cells of the spec that give no rows, one line each (`bench.py rows --complete-only`):
    a cell without a run directory, or a partial one (some of its items not decoded yet). A
    partial cell never gets rows."""
    lines = [f"{run_id}: no run directory" for run_id in report.missing]
    lines += [f"{run_id}: partial cell, not all its items are decoded" for run_id in report.partial]
    return lines


# --- CSV -------------------------------------------------------------------------------------


def _encode(name: str, value: Any) -> str:
    kind = COLUMN_TYPES[name]
    if value is None:
        return ""
    if kind == STR:
        if not isinstance(value, str):
            raise TypeError(f"{name}: expected str, got {value!r}")
        if not value:
            raise ValueError(f"{name}: empty string (empty means null in the CSV)")
        return value
    if kind == BOOL:
        if not isinstance(value, bool):
            raise TypeError(f"{name}: expected bool, got {value!r}")
        return "true" if value else "false"
    if kind == INT:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name}: expected int, got {value!r}")
        return str(value)
    if kind == FLOAT:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{name}: expected float, got {value!r}")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name}: non-finite {value!r}")
        return repr(float(value))
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _decode(name: str, text: str) -> Any:
    if text == "":
        return None
    kind = COLUMN_TYPES[name]
    if kind == STR:
        return text
    if kind == BOOL:
        if text not in ("true", "false"):
            raise ValueError(f"{name}: not a bool: {text!r}")
        return text == "true"
    if kind == INT:
        return int(text)
    if kind == FLOAT:
        return float(text)
    return json.loads(text)


def write_items_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path = Path(path)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(RESULTS_COLUMNS_V0)
    for row in rows:
        if set(row) != set(RESULTS_COLUMNS_V0):
            extra = sorted(set(row) - set(RESULTS_COLUMNS_V0))
            missing = sorted(set(RESULTS_COLUMNS_V0) - set(row))
            raise ValueError(f"row columns differ from v0 (extra {extra}, missing {missing})")
        if row["schema_version"] != RESULTS_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version {row['schema_version']!r} != {RESULTS_SCHEMA_VERSION}"
            )
        writer.writerow([_encode(name, row[name]) for name in RESULTS_COLUMNS_V0])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        handle.write(buf.getvalue())
    os.replace(tmp, path)
    return path


def items_csv_has_columns(path: Path, columns: Sequence[str]) -> bool:
    """Whether the header of the items.csv at `path` holds every one of `columns`."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle), [])
    return all(c in header for c in columns)


def read_items_csv(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = tuple(next(reader))
        legacy = tuple(c for c in RESULTS_COLUMNS_V0 if c not in LATE_COLUMNS)
        if header not in (RESULTS_COLUMNS_V0, legacy):
            raise ValueError(
                f"{path}: header does not match the current {RESULTS_SCHEMA_VERSION} column "
                "list (a file from an older build of the same version?); regenerate it"
            )
        rows = []
        for record in reader:
            row = dict.fromkeys(RESULTS_COLUMNS_V0)
            row.update({n: _decode(n, t) for n, t in zip(header, record, strict=True)})
            if row["schema_version"] != RESULTS_SCHEMA_VERSION:
                raise ValueError(f"{path}: row with schema_version {row['schema_version']!r}")
            rows.append(row)
    return rows


# --- contrasts --------------------------------------------------------------------------------

CONTRAST_STATS: dict[str, tuple[str, ...]] = {
    "quality_primary": ("quality_primary",),  # 0/1 items: mean_metric()
    "chrf": ("chrf_stats",),  # chrf_metric()
    "broken_per_100": ("bw_broken", "bw_words"),  # broken_words_per_100()
    # word breaks (non_word + splice, no duplicates); `bw_word_break` is derived by
    # analysis/table37.py (`_prepare`), it is not an items column
    "word_break_per_100": ("bw_word_break", "bw_words"),
    "broken_per_100_multi": ("bw_broken_multi", "bw_multi"),
    "ifeval_inst_strict": ("ifeval_inst_strict_followed", "ifeval_inst_n"),  # pooled_ratio
    "ifeval_inst_loose": ("ifeval_inst_loose_followed", "ifeval_inst_n"),
    # without language:* and length_constraints:* (02 §1.1 sensitivity)
    "ifeval_core_inst_strict": ("ifeval_core_inst_strict_followed", "ifeval_core_inst_n"),
    "ifeval_core_prompt_strict": ("ifeval_core_prompt_strict",),
    "nfe": ("nfe_total",),  # log_mean()
    "nfe_per_word": ("nfe_total", "words_out"),  # pooled ratio, prefill included
    # decode + commit forwards per word, prefill left out: the cost per word for comparisons
    # across batch sizes, against batch-1 or LLaDA cells (Ciro, 2026-11-07); words are \p{L}+
    # (out_words, spec-final §2.6; plan 2026-11-08 Task 8)
    "nfe_gen_per_word": ("nfe_gen", "out_words"),
    # decode-only forwards per word, printed beside nfe_gen_per_word (Ciro, 2026-11-08, item 2)
    "nfe_decode_per_word": ("nfe_decode", "out_words"),
}
DEFAULT_CELL_KEYS = ("model", "setting", "lang")
SCOPE_KEYS = ("experiment", "benchmark", "prompt_condition")


def contrast_rows(
    rows: Iterable[Mapping[str, Any]],
    stats: str,
    *,
    cell_keys: Sequence[str] = DEFAULT_CELL_KEYS,
    item_key: str = "pair",
    where: Callable[[Mapping[str, Any]], bool] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """`analysis.contrasts` rows ({item, cell, stats, seed}) for one statistic layout
    (`CONTRAST_STATS`), and the number of rows dropped because a stat is null. Rows (after
    `where`) spanning more than one value of a `SCOPE_KEYS` column not in `cell_keys` raise."""
    if stats not in CONTRAST_STATS:
        raise ValueError(f"unknown contrast stats {stats!r}: {sorted(CONTRAST_STATS)}")
    kept = [r for r in rows if where is None or where(r)]
    for key in SCOPE_KEYS:
        values = {r[key] for r in kept}
        if key not in cell_keys and len(values) > 1:
            raise ValueError(
                f"rows span several {key} values {sorted(map(str, values))}: filter them with "
                f"`where` or add {key!r} to cell_keys (a contrast never pools them)"
            )
    out, dropped = [], 0
    for row in kept:
        values = [row[c] for c in CONTRAST_STATS[stats]]
        if any(v is None for v in values):
            dropped += 1
            continue
        flat = values[0] if stats == "chrf" else values
        out.append(
            {
                "item": row[item_key],
                "cell": tuple(row[k] for k in cell_keys),
                "stats": tuple(float(v) for v in flat),
                "seed": row["seed"],
            }
        )
    return out, dropped


def contrast_rows_pooled(
    rows: Iterable[Mapping[str, Any]],
    stats: str,
    *,
    strata_key: str = "benchmark",
    cell_keys: Sequence[str] = DEFAULT_CELL_KEYS,
    item_key: str = "pair",
    where: Callable[[Mapping[str, Any]], bool] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str], int]:
    """`contrast_rows` over several values of `strata_key` (table 37 pools MGSM, FLORES+ and
    IFEval, one experiment each): returns the contrast rows of every stratum, {item: stratum}
    for `bootstrap_contrast(strata=...)`, and the rows dropped for a null stat. Within one
    stratum the `SCOPE_KEYS` rule of `contrast_rows` still holds (one experiment and one prompt
    condition per benchmark, so pilot and main rows, or 0-shot and 8-shot, never mix). Raises
    when `strata_key` is in `cell_keys` (cells per stratum pool nothing), a row has no stratum,
    or an item id sits in two strata (checked before null rows are dropped)."""
    if strata_key in cell_keys:
        raise ValueError(f"strata_key {strata_key!r} is in cell_keys {tuple(cell_keys)}")
    kept = [r for r in rows if where is None or where(r)]
    strata: dict[str, str] = {}
    for row in kept:
        value = row[strata_key]
        if value is None or value == "":
            raise ValueError(f"row {row.get('item_id')!r} has no {strata_key}")
        item = row[item_key]
        if strata.setdefault(item, value) != value:
            raise ValueError(
                f"item {item!r} sits in two strata ({strata[item]!r} and {value!r}) of "
                f"{strata_key!r}: the stratified bootstrap needs one stratum per item"
            )
    out: list[dict[str, Any]] = []
    dropped = 0
    for value in sorted(set(strata.values())):
        part, n = contrast_rows(
            kept,
            stats,
            cell_keys=cell_keys,
            item_key=item_key,
            where=lambda r, v=value: r[strata_key] == v,
        )
        out += part
        dropped += n
    used = {r["item"] for r in out}
    return out, {i: s for i, s in strata.items() if i in used}, dropped


__all__ = [
    "COLUMN_TYPES",
    "CONDITIONS",
    "CONTRAST_STATS",
    "ITEMS_NAME",
    "ItemsError",
    "ItemsReport",
    "LATE_COLUMNS",
    "items_csv_has_columns",
    "mgsm_final_columns",
    "RESULTS_COLUMNS_V0",
    "RESULTS_SCHEMA_VERSION",
    "SCOPE_KEYS",
    "check_dataset_meta",
    "broken_words_by_sample",
    "build_item_rows",
    "broken_words_at_tau",
    "content_counts",
    "contrast_rows",
    "contrast_rows_pooled",
    "generation_cost_columns",
    "dataset_condition",
    "read_items_csv",
    "rows_at_tau",
    "shrink_problems",
    "write_items_csv",
]
