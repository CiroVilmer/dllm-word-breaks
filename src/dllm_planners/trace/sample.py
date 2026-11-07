"""Build the content of result.json (per-token table plus totals) from a DecodeResult."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol

from dllm_planners.decoding.batch_records import RowStats
from dllm_planners.decoding.records import DecodeResult, StepRecord
from dllm_planners.decoding.types import is_forced
from dllm_planners.tokenization.words import NO_WORD, WordMap
from dllm_planners.trace.manifest import SCHEMA_VERSION
from dllm_planners.trace.pieces import PRESENTATION_KEYS, ids_in_steps, presentation_fields


class TokenizerLike(Protocol):
    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]: ...

    def decode(self, ids: Sequence[int], **kwargs: Any) -> str: ...


_Reveal = tuple[int, int | None, int, float, int, bool]


def _unit_of(step: StepRecord, j: int) -> int:
    """Id of the unit that revealed chosen[j]: its index in step.units; forced reveals (no
    units) are each their own unit, numbered by their order in the step."""
    if step.units is None:
        return j
    pos = step.chosen[j]
    for unit_id, unit in enumerate(step.units):
        if pos in unit:
            return unit_id
    raise ValueError(f"position {pos} of fwd {step.fwd} is in no unit")


def _reveal_table(result: DecodeResult) -> dict[int, _Reveal]:
    table: dict[int, _Reveal] = {}
    for step in result.steps:
        for j, pos in enumerate(step.chosen):
            table[pos] = (
                step.fwd,
                step.group,
                _unit_of(step, j),
                step.chosen_conf[j],
                step.chosen_rank[j],
                is_forced(step.why[j]),
            )
    return table


BATCH_META_KEYS = frozenset({"batch_size", "batch_index", "slot", "finished_rows"})


def _batch_block(batch: RowStats, batch_meta: Mapping[str, Any]) -> dict[str, Any]:
    if set(batch_meta) != BATCH_META_KEYS:
        raise ValueError(f"batch_meta must have exactly the keys {sorted(BATCH_META_KEYS)}")
    if batch_meta["batch_size"] < 1:
        raise ValueError("batch_meta batch_size must be >= 1")
    return {
        "batch_size": int(batch_meta["batch_size"]),
        "batch_index": int(batch_meta["batch_index"]),
        "slot": int(batch_meta["slot"]),
        "finished_rows": str(batch_meta["finished_rows"]),
        "batch_fwd": batch.batch_fwd,
        "row_present_fwd": batch.row_present_fwd,
        "row_active_fwd": batch.row_active_fwd,
        "row_full_fwd": batch.row_full_fwd,
        "row_partial_fwd": batch.row_partial_fwd,
    }


def build_result(
    result: DecodeResult,
    *,
    tokenizer: TokenizerLike,
    sample_id: str,
    prompt_text: str,
    special_ids: Collection[int] = frozenset(),
    batch: RowStats | None = None,
    batch_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The result.json dict of one decoded sample.

    For a row of a batched decode (`decode_batch`, planner path) pass `batch` (the row's
    `RowStats`) and `batch_meta` (`batch_size`, `batch_index`, `slot`, `finished_rows`) together:
    `totals.batch` is filled, `nfe_*` come from `batch.nfe_by_role`, and `wall_s` =
    `t_forward_s` = the batch wall time (`result.wall_s`) over `batch_size`, the convention of
    `runner.replay_one`. `reveal_fwd` is then the batch forward index (the steps' `fwd`)."""
    if (batch is None) != (batch_meta is None):
        raise ValueError("pass batch and batch_meta together (a batched row) or neither")
    batch_block = None if batch is None else _batch_block(batch, batch_meta or {})
    if batch is not None and not result.steps:
        raise ValueError(
            "this batched row has no steps: only decode_batch(selection='planner', "
            "record_steps=True) records the reveals a trace needs"
        )
    prompt_len = result.prompt_len
    prompt_ids = list(result.output_ids[:prompt_len])
    generated = list(result.output_ids[prompt_len:])
    reveals = _reveal_table(result)
    pieces = tokenizer.convert_ids_to_tokens(generated) if generated else []
    words = WordMap.from_token_ids(
        lambda ids: tokenizer.decode(ids, clean_up_tokenization_spaces=False),
        generated,
        special_ids,
    )
    fields = presentation_fields(
        tokenizer,
        prompt_ids=prompt_ids,
        output_ids=generated,
        step_ids=ids_in_steps(dataclasses.asdict(s) for s in result.steps),
        special_ids=special_ids,
    )
    spans = fields["char_spans"]
    tokens = []
    for i, tok in enumerate(generated):
        pos = prompt_len + i
        if pos not in reveals:
            raise ValueError(f"position {pos} is in the output but was never revealed")
        fwd, group, unit, conf, rank, forced = reveals[pos]
        tokens.append(
            {
                "pos": pos,
                "id": tok,
                "piece": pieces[i],
                "reveal_fwd": fwd,
                "reveal_group": group,
                "reveal_unit": unit,
                "conf": conf,
                "rank": rank,
                "forced": forced,
                "word_id_true": None if words.word_id[i] == NO_WORD else words.word_id[i],
                "is_word_start_true": words.is_word_start[i],
                "char_span": spans[i],
            }
        )
    n = max(len(generated), 1)
    counters = result.counters
    t_forward_s, wall_s = counters.t_forward_s, result.wall_s
    if batch is not None:
        # roles with no forward are left out, as decode()'s Counters leave them out
        by_role = {role: c for role, c in batch.nfe_by_role.items() if c}
        counters = replace(counters, nfe_by_role=by_role)
        t_forward_s = wall_s = result.wall_s / batch_block["batch_size"]
    sample = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "prompt_ids": prompt_ids,
        "prompt_text": prompt_text,
        "output_ids": generated,
        "output_text": tokenizer.decode(generated, clean_up_tokenization_spaces=False),
        "stopped_by": result.stopped_by,
        "tokens": tokens,
        "totals": {
            "n_generated": len(generated),
            "nfe_decode": counters.nfe_decode,
            "nfe_total": counters.nfe_total,
            "nfe_by_role": dict(counters.nfe_by_role),
            "nfe_per_token": counters.nfe_total / n,
            "tokens_processed_per_token": counters.tokens_processed / n,
            "t_forward_s": t_forward_s,
            "wall_s": wall_s,
            "words_out": fields["words_out"],
        },
        **{key: fields[key] for key in PRESENTATION_KEYS},
    }
    if batch_block is not None:
        sample["totals"]["batch"] = batch_block
    return sample
