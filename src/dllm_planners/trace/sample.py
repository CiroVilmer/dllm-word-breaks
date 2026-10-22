"""Build the content of result.json (per-token table plus totals) from a DecodeResult."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Sequence
from typing import Any, Protocol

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


def build_result(
    result: DecodeResult,
    *,
    tokenizer: TokenizerLike,
    sample_id: str,
    prompt_text: str,
    special_ids: Collection[int] = frozenset(),
) -> dict[str, Any]:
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
    return {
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
            "t_forward_s": counters.t_forward_s,
            "wall_s": result.wall_s,
            "words_out": fields["words_out"],
        },
        **{key: fields[key] for key in PRESENTATION_KEYS},
    }
