"""Hand-built result.json and manifest.json dicts for the broken-word scorer: real Spanish words
with chosen token splits and reveal steps. Both are validated against the trace schema, so they
cannot drift from what the writer emits. No model, no tokenizer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dllm_planners.tokenization.words import NO_WORD, WordMap
from dllm_planners.trace.schema import Manifest, SampleResult

STOP_ID = 999
MASK_ID = 998
STOP_TEXT = "<|stop|>"

# One token: (text, reveal_fwd) or (text, reveal_fwd, conf).
Tok = tuple


def toks(*words: tuple[Sequence[str], Sequence[int]] | str, fwd0: int = 0) -> list[Tok]:
    """Tokens for a sequence of words. A word is either a plain string (one token, revealed at its
    own fwd) or (pieces, fwds). A space is prepended to every word but the first. Plain words get
    fwds counting up from `fwd0` (in order)."""
    out: list[Tok] = []
    fwd = fwd0
    for i, word in enumerate(words):
        lead = "" if i == 0 else " "
        if isinstance(word, str):
            out.append((lead + word, fwd))
            fwd += 1
            continue
        pieces, fwds = word
        for j, (piece, f) in enumerate(zip(pieces, fwds, strict=True)):
            out.append(((lead if j == 0 else "") + piece, f))
    return out


def make_result(
    tokens: Sequence[Tok],
    *,
    sample_id: str = "p1",
    stop: bool = True,
    after_stop: Sequence[Tok] = (),
    stopped_by: str | None = None,
    nfe_decode: int | None = None,
) -> dict[str, Any]:
    """A schema-valid result.json dict. `stop` appends a stop token; `after_stop` adds tokens
    after it (the writer never does this; it tests the scorer's own cut)."""
    rows: list[tuple[int, str, int, float]] = []
    for i, tok in enumerate(tokens):
        text, fwd, conf = (*tok, 0.9) if len(tok) == 2 else tok
        rows.append((100 + i, text, fwd, conf))
    last_fwd = max((r[2] for r in rows), default=0)
    if stop:
        rows.append((STOP_ID, STOP_TEXT, last_fwd, 0.99))
    for j, tok in enumerate(after_stop):
        text, fwd, conf = (*tok, 0.9) if len(tok) == 2 else tok
        rows.append((500 + j, text, fwd, conf))
    text = "".join(r[1] for r in rows)
    spans, start = [], 0
    for r in rows:
        spans.append([start, start + len(r[1])])
        start += len(r[1])
    cut = next((k for k, r in enumerate(rows) if r[0] == STOP_ID), len(rows))
    body = text[: spans[cut][0]] if cut < len(rows) else text
    words = WordMap.from_offsets(body, [tuple(s) for s in spans[:cut]])
    tokens_out = []
    for k, (tid, piece_text, fwd, conf) in enumerate(rows):
        wid = words.word_id[k] if k < cut else NO_WORD
        tokens_out.append(
            {
                "pos": 10 + k,
                "id": tid,
                "piece": piece_text.replace(" ", "Ġ"),
                "reveal_fwd": fwd,
                "reveal_group": None,
                "reveal_unit": 0,
                "conf": conf,
                "rank": 0,
                "forced": False,
                "word_id_true": None if wid == NO_WORD else wid,
                "is_word_start_true": words.is_word_start[k] if k < cut else False,
                "char_span": spans[k],
            }
        )
    n = len(rows)
    nfe = nfe_decode if nfe_decode is not None else last_fwd + 1
    result = {
        "schema_version": "trace/0",
        "sample_id": sample_id,
        "prompt_ids": [1, 2, 3],
        "prompt_text": "prompt",
        "output_ids": [r[0] for r in rows],
        "output_text": text,
        "stopped_by": stopped_by or ("stop_token" if stop else "length"),
        "tokens": tokens_out,
        "totals": {
            "n_generated": n,
            "nfe_decode": nfe,
            "nfe_total": nfe + 1,
            "nfe_by_role": {"decode": nfe, "prefill": 1},
            "nfe_per_token": (nfe + 1) / max(n, 1),
            "tokens_processed_per_token": 1.0,
            "t_forward_s": 0.1,
            "wall_s": 0.2,
            "words_out": len(words.words),
        },
    }
    SampleResult.model_validate(result)
    return result


def make_manifest(
    run_id: str = "r1",
    *,
    model_key: str = "qwen3-0.6b-mdlm",
    experiment: dict[str, str] | None = None,
    seed: int = 0,
    planner_name: str = "top-k x co-reveal",
    count: dict[str, Any] | None = None,
    regime: dict[str, Any] | None = None,
    temperature: float = 0.0,
    top_p: float | None = None,
    paradigm: str = "full-diffusion",
) -> dict[str, Any]:
    """A schema-valid manifest.json dict. `count` ({"rule", "params"}) and `regime` replace the
    default top-k k=2 count rule and block-32 regime (to build reference cells: threshold tau 1.0,
    or a schedule with steps == max_new_tokens)."""
    manifest = {
        "schema_version": "trace/0",
        "run_id": run_id,
        "created_at": "2026-10-25T00:00:00+00:00",
        "git": {"sha": "a" * 40, "dirty": False, "branch": "test"},
        "model": {
            "key": model_key,
            "hf_id": f"fake/{model_key}",
            "revision": "0" * 40,
            "paradigm": paradigm,
            "mask_id": MASK_ID,
            "mask_token": "<|mask|>",
            "stop_ids": [STOP_ID],
            "vocab_size": 1000,
        },
        "dtype": {
            "requested": "auto",
            "effective": "float16",
            "softmax_dtype": "native",
            "attn_impl": "sdpa",
        },
        "regime": regime or {"block_size": 32, "max_new_tokens": 64},
        "planner": {
            "name": planner_name,
            "count": count or {"rule": "top-k", "params": {"k": 2}},
            "grouping": {"rule": "co-reveal", "params": {}},
        },
        "sampling": {"temperature": temperature, "top_p": top_p, "seed": seed},
        "trace_level": 2,
        "topk": 5,
        "hardware": {
            "gpu": None,
            "vram_gib": None,
            "compute_capability": None,
            "driver": None,
            "gpu_exclusive": None,
        },
        "versions": {
            "python": "3.11",
            "torch": "2.9.1",
            "transformers": "4.57.6",
            "cuda": None,
            "harness": "0.1.0",
        },
        "dataset": {"name": "test", "split": None, "n": 1, "prompt_ids": [[1, 2, 3]]},
        "oracle": {"checked": False, "against": None},
    }
    if experiment is not None:
        manifest["experiment"] = experiment
    Manifest.model_validate(manifest)
    return manifest


def write_run(run_dir: Path, manifest: dict[str, Any], results: Sequence[dict[str, Any]]) -> Path:
    """Write a run directory the way the bench lays it out (steps.jsonl is left empty: the scorer
    reads only result.json)."""
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), "utf-8")
    for result in results:
        sdir = run_dir / "samples" / result["sample_id"]
        sdir.mkdir(parents=True)
        (sdir / "steps.jsonl").write_text("", "utf-8")
        (sdir / "result.json").write_text(json.dumps(result, ensure_ascii=False), "utf-8")
    return run_dir
