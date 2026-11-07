"""Derived AR cells (`derive_from`): one generation, several pairs.

An AR model can be the control of two dLLMs with the same prompt ids and nested stop sets
(Qwen2.5-7B-Instruct: Fast-dLLM v2 7B with stop {151645}, Dream 7B with {151645, 151643}). A
greedy AR token depends only on the prompt and the tokens before it, so the output under the
larger stop set is exactly the output under the smaller one cut at the first of the larger set
(the cap is shared). A derived cell is built that way: no model load, each sample replayed from
the source cell's written trace (`models.ar_generate.row_from_steps`) through the loop with the
derived cell's own stop policy, so tokens, totals, NFE and `stopped_by` are recomputed, not
relabelled. At batch size > 1 it also assumes that a row is not affected by what the other rows of
its batch hold (the source's rows go on past the derived stop; a direct run would pad them)
[hypothesis; measured equal on CPU fp32 tiny models: tests/oracle/test_ar_generate_parity.py;
GPU check: gate arm G4]. Switching to a direct run is removing `derive_from` from the group.

Checks before deriving (`derive_problems`; prompt ids also at run time, against the ids the source
run recorded): the source cell is in the spec (same model, engine hf-generate, same batch size
and cell limit, `pairs_with` = `derive_from`, not derived itself); the derived stop set contains
the source's; same `max_new_tokens`, dtype and chat flag (spec level, so always); the canonical
batches equal. Derived samples record `totals.wall_s = 0.0` (no GPU work) and the manifest
carries `regime.derived_from`. Research note:
vault/10-research/investigations/2026-11-02-ar-generate-quality-path.md.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from dllm_planners.bench.spec import AR_KIND, Cell
from dllm_planners.models.ar import ar_pair
from dllm_planners.models.ar_generate import row_from_steps
from dllm_planners.models.registry import get_entry
from dllm_planners.runs.config import ENGINE_HF_GENERATE, chat_kwargs_for, prompt_manifest
from dllm_planners.runs.profiles import PROFILES, resolve_defaults

DERIVED_RULE = (
    "prefix of the source output up to and including the first stop id of this cell's stop set, "
    "or the cap; replayed through the loop with this cell's stop policy"
)


def is_derived(cell: Cell) -> bool:
    return cell.config.derive_from is not None


def source_of(cell: Cell, cells: list[Cell]) -> Cell | None:
    """The cell a derived cell is built from, or None."""
    cfg = cell.config
    for other in cells:
        o = other.config
        if (
            other.rate_kind == AR_KIND
            and other.model == cell.model
            and o.engine == ENGINE_HF_GENERATE
            and o.derive_from is None
            and o.batch_size == cfg.batch_size
            and resolve_defaults(o).pairs_with == cfg.derive_from
            and other.seed == cell.seed
        ):
            return other
    return None


def derive_problems(cells: list[Cell]) -> list[str]:
    """Structural checks of every derived cell (no tokenizer, no model)."""
    problems = []
    for cell in cells:
        if not is_derived(cell):
            continue
        source = source_of(cell, cells)
        if source is None:
            problems.append(
                f"{cell.run_id}: derive_from {cell.config.derive_from!r} needs a non-derived "
                f"hf-generate cell of {cell.model} paired with it at batch size "
                f"{cell.config.batch_size} in the same spec"
            )
            continue
        if source.limit != cell.limit:
            problems.append(
                f"{cell.run_id}: limit {cell.limit} differs from its source "
                f"{source.run_id} ({source.limit}): the item sets (and batches) must be equal"
            )
        entry = get_entry(cell.model)
        own = ar_pair(entry, resolve_defaults(cell.config).pairs_with)
        src = ar_pair(entry, cell.config.derive_from)
        if not set(src.stop_ids) <= set(own.stop_ids):
            problems.append(
                f"{cell.run_id}: its stop set {list(own.stop_ids)} does not contain the source's "
                f"{list(src.stop_ids)}: the output cannot be derived as a prefix"
            )
    return problems


def prompt_id_problems(cell: Cell, source: Cell, items, encode_cell, encode_source) -> list[str]:
    """Items whose prompt ids differ between the derived cell and its source."""
    bad = [i.id for i in items if encode_cell(i).tolist() != encode_source(i).tolist()]
    if not bad:
        return []
    return [
        f"{cell.run_id}: prompt ids differ from its source {source.run_id} on {len(bad)} item(s) "
        f"({', '.join(bad[:5])}): it cannot be derived"
    ]


def derived_manifest(
    source_manifest: dict[str, Any],
    cell: Cell,
    *,
    run_id: str,
    experiment: dict[str, Any],
    fresh: dict[str, Any],
) -> dict[str, Any]:
    """The derived run's manifest: the source's, with this cell's identity (run id, experiment
    block, stop set, pair, prompt route), the current process's provenance (`fresh`: created_at,
    git, hardware, versions) and `regime.derived_from`. The model, dtype, planner, decoding
    parameters and dataset prompt ids are those the outputs were generated with."""
    cfg = resolve_defaults(cell.run_config)
    entry = get_entry(cell.model)
    pair = ar_pair(entry, cfg.pairs_with)
    manifest = copy.deepcopy(source_manifest)
    manifest.pop("sessions", None)
    regime = PROFILES[cell.model].regime(cfg)
    source_regime = source_manifest["regime"]
    regime["engine"] = {**regime["engine"], "batches": source_regime["engine"]["batches"]}
    regime["decoding"] = {**source_regime["decoding"], "eos_token_id": list(pair.stop_ids)}
    regime["derived_from"] = {
        "run_id": source_manifest["run_id"],
        "cell_id": source_manifest["experiment"]["cell_id"],
        "pairs_with": cfg.derive_from,
        "source_stop_ids": list(source_manifest["model"]["stop_ids"]),
        "rule": DERIVED_RULE,
        "timing": "none: no GPU work (totals.wall_s = 0.0); see the source run",
    }
    manifest.update(
        run_id=run_id,
        experiment=experiment,
        regime=regime,
        prompt=prompt_manifest(cfg, chat_kwargs_for(cfg)),
        **fresh,
    )
    manifest["model"] = {**manifest["model"], "stop_ids": list(pair.stop_ids)}
    return manifest


def fresh_provenance() -> dict[str, Any]:
    from dllm_planners.trace.manifest import git_info, hardware_info, version_info

    return {
        "created_at": datetime.now(UTC).isoformat(),
        "git": git_info(),
        "hardware": hardware_info(),
        "versions": version_info(),
    }


def derive_sample(
    source_sample_dir,
    *,
    stop_ids: tuple[int, ...],
    vocab_size: int,
    name: str,
    tokenizer: Any,
    prompt_ids,
    prompt_text: str,
    max_new_tokens: int,
    sample_id: str,
    replay: Callable[..., tuple[Any, dict[str, Any]]],
) -> tuple[Any, dict[str, Any]]:
    """Replay one source sample under the derived stop set (`replay` = `runner.replay_one`)."""
    from dllm_planners.trace.io import read_result, read_steps

    source = read_result(source_sample_dir)
    if source["prompt_ids"] != prompt_ids.tolist():
        raise ValueError(f"{sample_id}: the source sample was generated from other prompt ids")
    row = row_from_steps(len(source["prompt_ids"]), read_steps(source_sample_dir))
    if row.tokens != tuple(source["output_ids"]):
        raise ValueError(f"{sample_id}: the source trace and its output_ids disagree")
    return replay(
        row=row,
        name=name,
        stop_ids=stop_ids,
        vocab_size=vocab_size,
        tokenizer=tokenizer,
        prompt_ids=prompt_ids,
        prompt_text=prompt_text,
        max_new_tokens=max_new_tokens,
        sample_id=sample_id,
        wall_s=0.0,
    )
