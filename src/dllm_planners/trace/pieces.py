"""Presentation fields of a trace: raw pieces, display text, char spans, the prompt view and the
prompt hash.

The writer (trace/sample.py) and the API (api/service.py, for traces written before these fields
existed) call the same functions, so refilling an old trace with the same tokenizer gives the same
fields as writing it new (tests/integration/test_trace_fields.py). Claim: the Qwen3 `<think>` ids
are added tokens and not special [measured: n = 1 tokenizer, see the plan's decisions]."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, Protocol

from dllm_planners.tokenization.words import WordMap, prefix_char_ends

PRESENTATION_KEYS = (
    "prompt_rendered",
    "prompt_pieces",
    "prompt_is_special",
    "prompt_sha256",
    "id_pieces",
    "id_display",
)


class PieceTokenizer(Protocol):
    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]: ...

    def decode(self, ids: Sequence[int], **kwargs: Any) -> str: ...


def prompt_sha256(prompt_ids: Sequence[int]) -> str:
    """sha256 of the compact JSON of the prompt ids: the prompt part of the run group key."""
    payload = json.dumps([int(i) for i in prompt_ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def added_token_ids(tokenizer: object) -> frozenset[int]:
    """Ids of added tokens, special or not. Reads `added_tokens_decoder` [sourced: HF tokenizer
    attribute; `<think>` is absent from all_special_ids, measured n = 1 tokenizer]."""
    decoder = getattr(tokenizer, "added_tokens_decoder", None) or {}
    return frozenset(int(i) for i in decoder)


def id_pieces(tokenizer: PieceTokenizer, ids: Iterable[int]) -> dict[str, str]:
    """Raw piece of each distinct id, keyed by str(id)."""
    unique = sorted({int(i) for i in ids})
    if not unique:
        return {}
    pieces = tokenizer.convert_ids_to_tokens(unique)
    return {str(i): piece for i, piece in zip(unique, pieces, strict=True)}


def id_display(tokenizer: PieceTokenizer, ids: Iterable[int]) -> dict[str, str]:
    """Text of each distinct id on its own (decode of one id), keyed by str(id)."""
    unique = sorted({int(i) for i in ids})
    return {str(i): tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in unique}


def char_spans(tokenizer: PieceTokenizer, ids: Sequence[int]) -> list[list[int]]:
    """[start, end) of each token's text inside decode(ids). Computed over every id given, stop
    tokens included, so output_text[start:end] is that token's text. Spans are contiguous and
    never go backwards; a token that ends mid-character gets an empty or shifted span."""

    def decode(sub: Sequence[int]) -> str:
        return tokenizer.decode(sub, clean_up_tokenization_spaces=False)

    spans: list[list[int]] = []
    start = 0
    for end in prefix_char_ends(decode, ids):
        end = max(start, end)
        spans.append([start, end])
        start = end
    return spans


def prompt_view(tokenizer: PieceTokenizer, prompt_ids: Sequence[int]) -> dict[str, Any]:
    ids = [int(i) for i in prompt_ids]
    added = added_token_ids(tokenizer)
    return {
        "prompt_rendered": tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "prompt_pieces": tokenizer.convert_ids_to_tokens(ids),
        "prompt_is_special": [i in added for i in ids],
        "prompt_sha256": prompt_sha256(ids),
    }


def ids_in_steps(rows: Iterable[Mapping[str, Any]]) -> list[int]:
    """Every id that a step mentions: the chosen tokens and the top-k candidates of each forward.
    `rows` are step dicts with keys `tok` and `top_ids` (as in steps.jsonl)."""
    ids: list[int] = []
    for row in rows:
        ids.extend(int(i) for i in row["tok"])
        for candidate in row["top_ids"]:
            ids.extend(int(i) for i in candidate)
    return ids


def presentation_fields(
    tokenizer: PieceTokenizer,
    *,
    prompt_ids: Sequence[int],
    output_ids: Sequence[int],
    step_ids: Sequence[int],
    special_ids: Collection[int],
) -> dict[str, Any]:
    """The six top-level presentation fields, plus `char_spans` (one per output token) and
    `words_out` (for totals)."""
    out = [int(i) for i in output_ids]
    words = WordMap.from_token_ids(
        lambda sub: tokenizer.decode(sub, clean_up_tokenization_spaces=False),
        out,
        special_ids,
    )
    everything = [*prompt_ids, *output_ids, *step_ids]
    return {
        **prompt_view(tokenizer, prompt_ids),
        "id_pieces": id_pieces(tokenizer, everything),
        "id_display": id_display(tokenizer, everything),
        "char_spans": char_spans(tokenizer, out),
        "words_out": len(words.words),
    }


def is_complete(result: Mapping[str, Any]) -> bool:
    """True when a result.json dict already has every presentation field."""
    return (
        all(key in result for key in PRESENTATION_KEYS)
        and "words_out" in result["totals"]
        and all("char_span" in token for token in result["tokens"])
    )


def fill_missing(
    result: Mapping[str, Any],
    step_rows: Sequence[Mapping[str, Any]],
    tokenizer: PieceTokenizer,
    special_ids: Collection[int],
) -> dict[str, Any]:
    """Return a copy of a result dict with every missing presentation field filled in. Values
    already present are kept. Used by the API for traces written before the fields existed."""
    fields = presentation_fields(
        tokenizer,
        prompt_ids=result["prompt_ids"],
        output_ids=result["output_ids"],
        step_ids=ids_in_steps(step_rows),
        special_ids=special_ids,
    )
    top_level = {key: fields[key] for key in PRESENTATION_KEYS if key not in result}
    tokens = [
        token if "char_span" in token else {**token, "char_span": span}
        for token, span in zip(result["tokens"], fields["char_spans"], strict=True)
    ]
    totals = (
        result["totals"]
        if "words_out" in result["totals"]
        else {**result["totals"], "words_out": fields["words_out"]}
    )
    return {**result, **top_level, "tokens": tokens, "totals": totals}
