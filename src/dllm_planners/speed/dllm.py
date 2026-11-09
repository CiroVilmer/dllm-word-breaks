"""Wall-clock timing and memory check of the batched Fast-dLLM v2 decoder (`decode_batch`).

Scope: every number here is the batched dLLM only (`"scope": "dllm-batched"`); nothing in this
module runs or reports an AR model. The AR side is `speed/ar.py` (`"scope": "ar-only"`); a ratio
between the two is computed elsewhere, from both files.

Protocol (comparability contract, vault/10-research/investigations/
2026-11-07-batched-dllm-decoding.md, items 1, 3, 4, 6, 8):
- batches are `canonical_batches` (prompt length descending, then item id; the last batch keeps
  its real size; prompts are never cycled or duplicated);
- model load and warmup calls are outside the timer; warmup calls are never synced or counted;
- each timed call is `sync(); t0 = clock(); decode_batch(..., selection="threshold",
  record_steps=False); sync()`, with `sync` and `clock` injected. `decode_batch` keeps no step
  records or logits on this path and calls no `torch.cuda.synchronize` of its own (its `wall_s`
  is a host clock there, DIFF 8 of `batch_loop.py`; not used here). Inside the call remain the
  host reads the official schedule needs (`.item()` / `.any()` / `.all()` / `.tolist()` that
  drive the loop, per-row `done[i]` tests) and the loop's own device bookkeeping, which the
  official `batch_sample` does not have: the settled and capped row tests, the `masked_fill_`
  that pads inert masks, the in-cap and active-row masks and the per-row counter updates. Those
  are small kernels per step with no host read of their own; their cost against gf's loop is
  not measured [hypothesis: small];
- tokens per row are its generated tokens up to and including its first stop id and at most
  `max_new_tokens` (the per-row cut `decode_batch` already makes); words are `\\p{L}+` words
  (letter runs, spec-final §2.6; `count_words`, shared with `speed/ar.py`) of the decoded output
  without the stop id, the definition of the items column `out_words` (not the trace's `\\S+`
  `words_out`);
- throughput is summed tokens (or words) over summed timed walls;
- `batch` is the realized batch size (rows of the largest batch run), `batch_requested` the
  size asked for;
- a CUDA out-of-memory error does not raise: the result has `oom_at_batch == batch` and no
  throughput, as `speed/ar.py` does.

`finished_rows="keep"` (finished rows stay inert in the batch, like HF `generate`) is the primary
mode; `"drop"` (the official removal at the end of a block) is the sensitivity row.

`memory_check` decodes the longest prompts with the stop logit suppressed (every row runs to
its own `max_new_tokens` cap, DIFF 7 of `batch_loop.py`) and reports the CUDA peak allocated
and reserved memory, or an OOM record.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.speed.ar import speed_env, summarize_latencies, tokens_per_second
from dllm_planners.speed.batching import BUCKET_RULE, canonical_batches, selection_header
from dllm_planners.tokenization.words import WordMap

SCOPE = "dllm-batched"
BLOCK_BUDGET = "cap"  # DIFF 7 of batch_loop.py: ceil((max len + max_new_tokens) / 32) blocks
SCOPE_NOTE = (
    "Batched Fast-dLLM v2 only (decode_batch, vectorized threshold path, no step records). No AR "
    "numbers are in this file; the AR side is scripts/speed_ar.py (scope ar-only)."
)
DEFINITIONS = {
    "block_budget": "canvas length: ceil((max prompt length + max_new_tokens) / 32) blocks, so "
    "every row can reach its own max_new_tokens cap (DIFF 7 of batch_loop.py); the official "
    "batch_sample (gf:33) uses max_new_tokens // 32 + max prompt length // 32 blocks, which ends "
    "the canvas early for the longest rows when their length is not a multiple of 32, so a row "
    "that never stops can generate up to 31 tokens more than gf's",
    "tokens": "generated tokens of a row up to and including its first stop id, at most "
    "max_new_tokens (decode_batch's per-row cut)",
    "words": "\\p{L}+ words (maximal letter runs, U+FFFD counted as a letter; spec-final "
    "§2.6) of the row's decoded output without the stop id (WordMap.from_token_ids, scheme "
    "letters; the items column out_words, not the trace's words_out); null without a decoder",
    "output_ids": "generated ids only (no prompt), as result.json output_ids",
    "tokens_per_s": "sum of tokens / sum of timed walls, over all batches and repeats",
    "words_per_s": "sum of words / sum of timed walls, over all batches and repeats",
    "tokens_per_forward": "sum of tokens / sum of (decode + commit) forwards of nfe_by_role "
    "(counters.nfe_gen), pooled over rows and repeats: the same denominator as "
    "gen_forwards_per_word, so tokens_per_forward * gen_forwards_per_word = tokens / words "
    "(Ciro, 2026-11-08; it used to divide by row_active_fwd, decode forwards only). The "
    "numerator includes the tokens revealed by forced prefill and commit forwards",
    "decode_forwards_per_word": "sum of decode forwards of nfe_by_role (counters.nfe_decode) / "
    "sum of words, pooled over rows and repeats: printed beside gen_forwards_per_word, which is "
    "the headline (decode + commit); null without a decoder",
    "forwards_per_word": "uses all three roles: sum of nfe_total (prefill + decode + commit of "
    "nfe_by_role) / sum of words, pooled over rows (analysis nfe_per_word has the same "
    "numerator over the trace's \\S+ words_out instead); for comparisons "
    "across batch sizes use gen_forwards_per_word. The prefill part depends on the "
    "batch's prompt lengths even with identical tokens (a row pays one prefill-role forward "
    "per prompt-only block between the batch's shortest prompt block and its own first "
    "generation block: prompt length 200 has prefill 6 in the batch [200, 40] and 1 alone "
    "[measured on the CPU stub]). Decode and commit can depend on the batch: with the "
    "sub-block cache the batch-wide refresh (gf:102) can change a row's tokens and its reveal "
    "schedule (what check d measures); identical counts in and out of a batch are pinned only "
    "on the CPU stub. Across batch sizes, or against batch-1 or LLaDA cells, use "
    "gen_forwards_per_word (decode + commit) with prefill_forwards reported apart (Ciro, "
    "2026-11-07)",
    "gen_forwards_per_word": "sum of (decode + commit) forwards of nfe_by_role / sum of words, "
    "pooled over rows and repeats: the cost per word for comparisons across batch sizes, "
    "against batch-1 or LLaDA cells (Ciro, 2026-11-07), prefill reported apart; it does not "
    "depend on the batch's prompt lengths through the prefill, but with the sub-block cache "
    "the tokens, and so decode and commit, can depend on the batch (see forwards_per_word); "
    "null without a decoder",
    "prefill_forwards": "sum of the prefill-role forwards of nfe_by_role over rows and repeats "
    "(the same sum as counters.nfe_prefill); depends on the batch's prompt lengths",
    "lang": "the language filter of the item selection (null = both languages as the file holds "
    "them); item_ids: the sorted ids timed; dataset: path, canonical sha256 and whether "
    "--dataset replaced the spec's; started_at_utc: when the run started, before any timed call; "
    "per_batch[*].prompt_lens: prompt token count of each row, in the order of `ids`",
    "batch": "realized batch size: rows of the largest batch actually run (min(batch_requested, "
    "n_prompts)); oom_at_batch reports it too",
    "batch_requested": "the batch size asked for (--batch)",
    "counters": "per-row counters of BatchDecodeResult.stats, summed over all rows of all timed "
    "calls; batch_fwd is summed once per call; nfe_total = nfe_prefill + nfe_gen, nfe_gen = "
    "decode + commit",
}
DIAGNOSTIC_NO_CACHE = "no-block-cache (check d), not a speed measure"
TIMING = (
    "wall clock of one decode_batch call per batch, sync() before and after; model load and "
    "warmup excluded; decode_batch calls no torch.cuda.synchronize on this path; the host reads "
    "the official schedule needs (.item/.any/.all/.tolist) and the loop's settle/cap/inert-pad "
    "bookkeeping kernels are inside the window"
)


@dataclass(frozen=True)
class MemoryProbe:
    """Peak-memory readers: `reset()` before the measured calls, then `allocated()` and
    `reserved()` in bytes. `cuda_probe` returns the torch.cuda ones."""

    reset: Callable[[], None]
    allocated: Callable[[], int]
    reserved: Callable[[], int]


def cuda_probe(adapter: Any) -> MemoryProbe | None:
    """The torch.cuda peak readers when the adapter's model is on CUDA, else None."""
    device = getattr(adapter.model, "device", None)
    if not torch.cuda.is_available() or getattr(device, "type", None) != "cuda":
        return None
    return MemoryProbe(
        torch.cuda.reset_peak_memory_stats,
        torch.cuda.max_memory_allocated,
        torch.cuda.max_memory_reserved,
    )


def _gib(n_bytes: int) -> float:
    return round(n_bytes / 1024**3, 3)


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _lens(prompts: Mapping[str, torch.Tensor]) -> dict[str, int]:
    return {item_id: int(p.numel()) for item_id, p in prompts.items()}


def count_words(
    decode_text: Callable[[Sequence[int]], str], ids: Sequence[int], special_ids: frozenset[int]
) -> int:
    """`\\p{L}+` words of `ids` without the special ids (scheme `letters`), as the items
    column `out_words`. Both speed scripts count words with this function."""
    return len(WordMap.from_token_ids(decode_text, list(ids), special_ids, scheme="letters").words)


def run_speed_dllm(
    adapter: Any,
    prompts: Mapping[str, torch.Tensor],
    *,
    batch: int,
    max_new_tokens: int,
    tau: float,
    finished_rows: str,
    warmup: int,
    repeats: int,
    sync: Callable[[], None],
    clock: Callable[[], float],
    decode_text: Callable[[Sequence[int]], str] | None = None,
    memory: MemoryProbe | None = None,
    lang: str | None = None,
    dataset: Mapping[str, Any] | None = None,
    allow_no_block_cache: bool = False,
) -> dict[str, Any]:
    """Time `repeats` passes over the canonical batches of `prompts` (item id -> prompt ids).

    `decode_text(ids) -> str` (the tokenizer's decode) is needed for words; without it words and
    the per-word ratios are null. `memory` defaults to `cuda_probe(adapter)` (None on CPU: the
    peaks are null, never estimated). Refuses an adapter without the sub-block cache unless
    `allow_no_block_cache=True` (the check-d diagnostic: the header then says
    `block_cache: false` and `diagnostic`, and `analysis.smoke.smoke_table` refuses the file).
    A CUDA
    out-of-memory error (`bench.execute.is_cuda_oom`) returns the record with
    `oom_at_batch == batch` and null throughput instead of raising."""
    from dllm_planners.bench.execute import is_cuda_oom  # lazy: the bench is a heavy import

    if not adapter.block_cache and not allow_no_block_cache:
        raise ValueError("the timed path needs the sub-block cache (adapter.block_cache=True)")
    if finished_rows not in ("keep", "drop"):
        raise ValueError(f"unknown finished_rows {finished_rows!r}")
    if batch < 1 or repeats < 1 or warmup < 0 or max_new_tokens < 1 or not prompts:
        raise ValueError("batch, repeats, max_new_tokens >= 1, warmup >= 0 and prompts required")
    memory = memory if memory is not None else cuda_probe(adapter)
    special = frozenset(adapter.spec.stop_ids)
    batches = canonical_batches(_lens(prompts), batch)

    def call(ids: list[str]):
        return decode_batch(
            adapter,
            [prompts[i] for i in ids],
            max_new_tokens,
            selection="threshold",
            tau=tau,
            finished_rows=finished_rows,
            record_steps=False,
        )

    header: dict[str, Any] = {
        **selection_header(prompts, lang, dataset),
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "batch": max(len(b) for b in batches),
        "batch_requested": batch,
        "max_new_tokens": max_new_tokens,
        "selection": "threshold",
        "tau": tau,
        "finished_rows": finished_rows,
        "block_cache": bool(adapter.block_cache),
        **({} if adapter.block_cache else {"diagnostic": DIAGNOSTIC_NO_CACHE}),
        "small_block": adapter.small_block,
        "block_budget": BLOCK_BUDGET,
        "stop_ids": sorted(special),
        "mask_id": adapter.mask_id,
        "pad_id": adapter.pad_id,
        "warmup": warmup,
        "repeats": repeats,
        "n_prompts": len(prompts),
        "padding": "right (mask id, as the official v2/eval.py caller)",
        "bucket_rule": BUCKET_RULE,
        "batches": batches,
        "timing": TIMING,
        "latency_unit": "per batch (static batch: each request returns when the whole batch does)",
        "definitions": DEFINITIONS,
    }
    timed = []
    try:
        for r in range(warmup):  # never synced and never counted
            call(batches[r % len(batches)])
        if memory is not None:
            memory.reset()
        for rep in range(repeats):
            for ids in batches:
                sync()
                t0 = clock()
                res = call(ids)
                sync()
                timed.append((rep, ids, clock() - t0, res))
    except Exception as err:
        if not is_cuda_oom(err):
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            **header,
            "per_batch": [],
            "latency_s": None,
            "tokens_per_s": None,
            "words_per_s": None,
            "tokens_per_forward": None,
            "decode_forwards_per_word": None,
            "forwards_per_word": None,
            "gen_forwards_per_word": None,
            "prefill_forwards": None,
            "counters": None,
            "tokens_total": None,
            "words_total": None,
            "peak_allocated_gib": None,
            "peak_reserved_gib": None,
            "oom_at_batch": header["batch"],
            "error": str(err).splitlines()[0] if str(err) else type(err).__name__,
            "env": speed_env(),
        }

    words_cache: dict[tuple[int, ...], int] = {}
    per_batch: list[dict[str, Any]] = []
    counters = dict.fromkeys(
        ("batch_fwd", "row_present_fwd", "row_active_fwd", "row_full_fwd", "row_partial_fwd"), 0
    )
    counters["nfe_total"] = 0
    counters["nfe_prefill"] = 0
    counters["nfe_decode"] = 0
    counters["nfe_gen"] = 0
    tokens_total, wall_total = 0, 0.0
    words_total: int | None = 0 if decode_text is not None else None
    for rep, ids, wall, res in timed:
        outputs = [list(row.output_ids[row.prompt_len :]) for row in res.rows]
        tokens = [len(o) for o in outputs]
        words: list[int] | None = None
        if decode_text is not None:
            words = []
            for o in outputs:
                key = tuple(o)
                if key not in words_cache:
                    words_cache[key] = count_words(decode_text, o, special)
                words.append(words_cache[key])
            words_total += sum(words)
        counters["batch_fwd"] += res.batch_fwd
        for s in res.stats:
            for name in ("row_present_fwd", "row_active_fwd", "row_full_fwd", "row_partial_fwd"):
                counters[name] += getattr(s, name)
            counters["nfe_total"] += sum(s.nfe_by_role.values())
            counters["nfe_prefill"] += s.nfe_by_role.get("prefill", 0)
            counters["nfe_decode"] += s.nfe_by_role.get("decode", 0)
            counters["nfe_gen"] += s.nfe_by_role.get("decode", 0) + s.nfe_by_role.get("commit", 0)
        tokens_total += sum(tokens)
        wall_total += wall
        per_batch.append(
            {
                "repeat": rep,
                "ids": list(ids),
                "prompt_lens": [int(prompts[i].numel()) for i in ids],
                "wall_s": wall,
                "tokens": tokens,
                "words": words,
                "output_ids": outputs,
                "stopped_by": [row.stopped_by for row in res.rows],
                "batch_fwd": res.batch_fwd,
                "row_stats": [
                    {
                        "row_present_fwd": s.row_present_fwd,
                        "row_active_fwd": s.row_active_fwd,
                        "row_full_fwd": s.row_full_fwd,
                        "row_partial_fwd": s.row_partial_fwd,
                        "nfe_by_role": dict(s.nfe_by_role),
                    }
                    for s in res.stats
                ],
            }
        )
    summary = summarize_latencies([w for _, _, w, _ in timed])
    return {
        **header,
        "per_batch": per_batch,
        "latency_s": {k: summary[k] for k in ("p50", "p90", "mean", "n")},
        "tokens_per_s": tokens_per_second(tokens_total, wall_total),
        "words_per_s": (
            None if words_total is None else tokens_per_second(words_total, wall_total)
        ),
        "tokens_per_forward": _ratio(tokens_total, counters["nfe_gen"]),
        "decode_forwards_per_word": (
            None if words_total is None else _ratio(counters["nfe_decode"], words_total)
        ),
        "forwards_per_word": (
            None if words_total is None else _ratio(counters["nfe_total"], words_total)
        ),
        "gen_forwards_per_word": (
            None if words_total is None else _ratio(counters["nfe_gen"], words_total)
        ),
        "prefill_forwards": counters["nfe_prefill"],
        "counters": counters,
        "tokens_total": tokens_total,
        "words_total": words_total,
        "peak_allocated_gib": None if memory is None else _gib(memory.allocated()),
        "peak_reserved_gib": None if memory is None else _gib(memory.reserved()),
        "oom_at_batch": None,
        "env": speed_env(),
    }


def memory_check(
    adapter: Any,
    prompts: Mapping[str, torch.Tensor],
    *,
    batch: int = 16,
    max_new_tokens: int = 1280,
    tau: float = 0.9,
    memory: MemoryProbe | None = None,
    lang: str | None = None,
    dataset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Decode the `batch` longest prompts (the first canonical batch) once with the stop logit
    suppressed (`adapter.suppress_stop`, restored afterwards), so every row runs to exactly
    `max_new_tokens` new tokens (the loop's block budget reaches every row's cap, DIFF 7 of
    `batch_loop.py`; `new_tokens` records it per row), and report the peak allocated and
    reserved memory. `reached_cap` is true when every row has exactly `max_new_tokens` new
    tokens (false on OOM). Refuses an adapter without the sub-block cache. A CUDA out-of-memory
    error returns `{"oom": true, ...}` instead of raising.
    Not timed. On CPU (no probe) the peaks are null."""
    from dllm_planners.bench.execute import is_cuda_oom  # lazy: the bench is a heavy import

    if not adapter.block_cache:
        raise ValueError("the memory check needs the sub-block cache (adapter.block_cache=True)")
    if not prompts or batch < 1 or max_new_tokens < 1:
        raise ValueError("prompts, batch >= 1 and max_new_tokens >= 1 required")
    memory = memory if memory is not None else cuda_probe(adapter)
    ids = canonical_batches(_lens(prompts), batch)[0]
    out: dict[str, Any] = {
        **selection_header(prompts, lang, dataset),
        "scope": SCOPE,
        "kind": "memory_check",
        "batch": len(ids),
        "batch_requested": batch,
        "ids": ids,
        "prompt_lens": [int(prompts[i].numel()) for i in ids],
        "max_new_tokens": max_new_tokens,
        "tau": tau,
        "suppress_stop": True,
        "finished_rows": "keep",
        "block_cache": bool(adapter.block_cache),
        "block_budget": BLOCK_BUDGET,
        "oom": False,
        "new_tokens": None,
        "reached_cap": False,
        "stopped_by": None,
        "peak_allocated_gib": None,
        "peak_reserved_gib": None,
        "env": speed_env(),
    }
    previous = adapter.suppress_stop
    adapter.suppress_stop = True
    try:
        if memory is not None:
            memory.reset()
        res = decode_batch(
            adapter,
            [prompts[i] for i in ids],
            max_new_tokens,
            selection="threshold",
            tau=tau,
            finished_rows="keep",
            record_steps=False,
        )
    except Exception as err:
        if not is_cuda_oom(err):
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out["oom"] = True
        out["error"] = str(err).splitlines()[0] if str(err) else type(err).__name__
        return out
    finally:
        adapter.suppress_stop = previous
    out["new_tokens"] = [row.n_generated for row in res.rows]
    out["reached_cap"] = all(n == max_new_tokens for n in out["new_tokens"])
    out["stopped_by"] = [row.stopped_by for row in res.rows]
    if memory is not None:
        out["peak_allocated_gib"] = _gib(memory.allocated())
        out["peak_reserved_gib"] = _gib(memory.reserved())
    return out
