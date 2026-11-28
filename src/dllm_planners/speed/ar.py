"""AR-only wall-clock timing of `model.generate` (docs/plans/2026-10-27-ar-baselines.md, Task 6).

Scope: every number here is autoregressive only (`"scope": "ar-only"`); no dLLM speed number
comes out of this module. The batched dLLM side is `speed/dllm.py` (`"scope": "dllm-batched"`,
not the instrumented trace loop); a dLLM/AR ratio is computed elsewhere, from both files.

Protocol (the fair-comparison requirements of literature/_manifests/D-ar-vs-dllm.md section 3):
model load excluded; warmup generates excluded from every statistic and never synced; the timer
brackets exactly one `generate` call, with `sync()` called once before and once after it and never
inside it; tokens/s is real new tokens over wall clock; batches are left-padded and only real new
tokens up to the first stop id (inclusive) count; batch 1 and a batch ladder up to a max batch,
stopping cleanly at the first OOM. Same prompts, `max_new_tokens`, stop ids and dtype as the
bench cells the model pairs with is the caller's job (the script takes them from a bench spec).

Comparability contract with the batched dLLM timing (`speed/dllm.py`; vault/10-research/
investigations/2026-11-07-batched-dllm-decoding.md, items 1, 4, 5, 8, 9): batches are
`canonical_batches` over the item ids (prompt length descending, then item id; the last batch
keeps its real size; prompts are never cycled or duplicated); each timed batch keeps its item
`ids` and per-row generated `output_ids` (cut after the first stop id, inclusive) for the
batch-vs-batch-1 agreement check; words are counted with the dLLM side's code
(`speed/dllm.py` `count_words`: `\\p{L}+` letter runs, spec-final §2.6, stop ids special);
peak allocated and reserved memory come from injected readers (null off CUDA).
`memory_check_ar` is the forced-length counterpart of `speed/dllm.py` `memory_check`
(`min_new_tokens = max_new_tokens`).
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from dllm_planners.bench.spec import AR_KIND
from dllm_planners.models.ar import PairSpec, harness_generation_config
from dllm_planners.models.ar_generate import hf_generate
from dllm_planners.models.registry import get_entry, load_registry
from dllm_planners.speed.batching import (
    BUCKET_RULE,
    canonical_batches,
    left_pad,
    selection_header,
)

if TYPE_CHECKING:
    from dllm_planners.bench.spec import ExperimentSpec

SCOPE = "ar-only"
SCOPE_NOTE = (
    "AR only: no dLLM speed is measured here and nothing in this file compares AR with a dLLM "
    "(the batched dLLM side is scripts/speed_dllm.py, scope dllm-batched; a ratio between the "
    "two is computed elsewhere, from both files)."
)
DEFINITIONS = {
    "tokens": "real new tokens of a row up to and including its first stop id, at most "
    "max_new_tokens (fixed-length: N)",
    "words": "\\p{L}+ words (maximal letter runs, U+FFFD counted as a letter; spec-final "
    "§2.6) of the row's decoded output without the stop ids (speed/dllm.py count_words, scheme "
    "letters, the same function on both sides; the items column out_words, not the trace's "
    "words_out); null without a decoder",
    "output_ids": "generated ids only (no prompt), cut after the first stop id (inclusive); "
    "fixed-length: all N",
    "tokens_per_s": "sum of real new tokens / sum of timed walls, over all batches and repeats "
    "(aggregate throughput, includes waiting for the slowest row)",
    "words_per_s": "sum of words / sum of timed walls, over all batches and repeats",
    "lang": "the language filter of the item selection (null = both languages as the file "
    "holds them); item_ids: the sorted ids timed; dataset: path, canonical sha256 and whether "
    "--dataset replaced the spec's; started_at_utc: when the run started, before any timed "
    "call; per_batch[*].prompt_lens: prompt token count of each row, in the order of `ids`",
    "batch": "realized batch size: rows of the largest batch actually run (min(batch_requested, "
    "n_prompts)); oom_at_batch reports it too",
    "batch_requested": "the batch size asked for (a ladder rung or --max-batch)",
}


def summarize_latencies(samples_s: Sequence[float]) -> dict[str, float | int]:
    """p50, p90 (linear interpolation between order statistics), mean and n."""
    if not samples_s:
        raise ValueError("no latency samples")
    xs = sorted(float(x) for x in samples_s)

    def pct(q: float) -> float:
        pos = (len(xs) - 1) * q
        lo = math.floor(pos)
        hi = min(lo + 1, len(xs) - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

    return {"p50": pct(0.5), "p90": pct(0.9), "mean": sum(xs) / len(xs), "n": len(xs)}


def tokens_per_second(n_tokens: int, wall_s: float) -> float:
    if wall_s <= 0:
        raise ValueError(f"wall_s must be positive, got {wall_s}")
    return n_tokens / wall_s


def batch_ladder(max_batch: int) -> list[int]:
    """1, 2, 4, ... up to max_batch (powers of two only)."""
    if max_batch < 1:
        raise ValueError(f"max_batch must be >= 1, got {max_batch}")
    out, b = [], 1
    while b <= max_batch:
        out.append(b)
        b *= 2
    return out


def ar_keys() -> list[str]:
    """The AR keys this timing path takes: HF causal LMs only. A same-weights AR key
    (`same_weights_as`, the Nemotron AR mode) is left out: its HF `generate` is the remote
    block-diffusion `generate`, not an AR decode."""
    return sorted(
        k
        for k, e in load_registry().items()
        if e.get("paradigm") == "autoregressive" and "same_weights_as" not in e
    )


SAME_WEIGHTS_TIMING = (
    "its AR timing path is scripts/nemotron_smoke.py or the batched bench "
    "(engine batched, models/nemotron_batch.py)"
)


def require_ar_key(model_key: str) -> dict[str, Any]:
    """The registry entry of an AR model this path can time; any other key is refused, naming
    the AR keys. A same-weights AR key is refused too (see `ar_keys`)."""
    entry = get_entry(model_key)
    if entry.get("paradigm") != "autoregressive":
        raise ValueError(
            f"{model_key!r} is not an autoregressive model; this script is AR-only "
            f"(scope {SCOPE}). AR keys: {', '.join(ar_keys())}"
        )
    if "same_weights_as" in entry:
        raise ValueError(
            f"{model_key!r} runs a diffusion model's weights in AR mode through remote code: HF "
            f"generate on it is the remote block-diffusion generate, not an AR decode; "
            f"{SAME_WEIGHTS_TIMING}. AR keys here: {', '.join(ar_keys())}"
        )
    return entry


def bench_alignment(
    spec: ExperimentSpec,
    model_key: str,
    pairs_with: str,
    *,
    limit: int | None,
    max_new_tokens: int | None,
    dtype: str | None,
) -> dict[str, Any]:
    """What the speed run times, against the bench cell it pairs with. The bench decodes the
    first `limit` items of `select_items` (cell-level `limit`), spec-level `max_new_tokens` and
    `dtype`. The reference cell is the spec's autoregressive cell of `model_key` (and `pairs_with`),
    else the paired dLLM's cell(s). `limit`, `max_new_tokens` and `dtype` are the user's overrides
    (None = take the bench's). Each override that differs is recorded and warned about; two cells
    with different limits cannot be matched without an explicit `--limit`."""
    ar_groups = [
        g
        for g in spec.groups
        if g.rate_kind == AR_KIND and g.model == model_key and g.pairs_with in (None, pairs_with)
    ]
    if ar_groups:
        source, groups = "ar-cell", ar_groups
    else:
        dllm = [g for g in spec.groups if g.rate_kind != AR_KIND and g.model == pairs_with]
        source, groups = ("paired-dllm-cell", dllm) if dllm else ("none", [])
    limits = {g.limit for g in groups}
    if len(limits) > 1:
        shown = sorted(("all" if v is None else str(v)) for v in limits)
        if limit is None:
            raise ValueError(
                f"the {source} of {model_key!r} in {spec.name} have different limits "
                f"({', '.join(shown)}): pass --limit to choose the prompt set"
            )
        bench_limit = None  # no single bench value: any explicit limit is a mismatch
    else:
        bench_limit = next(iter(limits)) if limits else None
    bench = {
        "source": source,
        "limit": bench_limit,
        "max_new_tokens": spec.max_new_tokens,
        "dtype": spec.dtype,
    }
    used = {
        "limit": bench_limit if limit is None else limit,
        "max_new_tokens": spec.max_new_tokens if max_new_tokens is None else max_new_tokens,
        "dtype": spec.dtype if dtype is None else dtype,
    }
    overrides: list[dict[str, Any]] = []
    warnings: list[str] = []
    if source == "none":
        warnings.append(
            f"no bench cell for {model_key!r} paired with {pairs_with!r} in {spec.name}: "
            "nothing to match, the whole dataset is timed unless --limit is given"
        )
    for name in ("limit", "max_new_tokens", "dtype"):
        if source != "none" and used[name] != bench[name]:
            overrides.append({"field": name, "bench": bench[name], "used": used[name]})
            warnings.append(
                f"{name}={used[name]} differs from bench cell ({source}: {bench[name]})"
            )
    return {
        **used,
        "bench_cell": bench,
        "overrides": overrides,
        "warnings": warnings,
        "matches_bench": None if source == "none" else not overrides,
    }


def count_new_tokens(
    new_ids: torch.Tensor, stop_ids: Sequence[int], *, fixed_length: bool
) -> list[int]:
    """Real new tokens per row of `[B, T]` generated ids: up to and including the first stop id
    (padding after a stop is never counted, even when the pad id equals a stop id). In fixed-length
    mode stops are ignored and every row counts T."""
    if fixed_length:
        return [int(new_ids.shape[1])] * int(new_ids.shape[0])
    stops = set(stop_ids)
    counts = []
    for row in new_ids.tolist():
        n = len(row)
        for j, tok in enumerate(row):
            if tok in stops:
                n = j + 1
                break
        counts.append(n)
    return counts


def timing_config(
    stop_ids: tuple[int, ...], pad_id: int, max_new_tokens: int, *, fixed_length: bool
) -> Any:
    """The harness config; fixed-length mode forces N tokens (`min_new_tokens = N`). Setting
    `eos_token_id = None` here does not mean "no eos": under `use_model_defaults=False`
    transformers 4.57.6 refills it from the repo's `generation_config` (`generation/utils.py`
    1793-1794). It is harmless because `min_new_tokens == max_new_tokens` suppresses those ids
    for all N steps; the suppressed set is the repo's eos list, not the pair's."""
    cfg = harness_generation_config(stop_ids, pad_id, max_new_tokens)
    if fixed_length:
        cfg.min_new_tokens = max_new_tokens
        cfg.eos_token_id = None
    return cfg


def default_generate(
    model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor, cfg: Any
) -> torch.Tensor:
    """One batched `generate` under `cfg` (the shared wrapper `models.ar_generate.hf_generate`,
    which passes `use_model_defaults=False`). Returns only the new ids `[B, T]`."""
    return hf_generate(model, input_ids, attention_mask, cfg)


def speed_env() -> dict[str, Any]:
    """GPU, driver, compute capability, CUDA, torch, transformers, python; None where absent."""
    from dllm_planners.trace.manifest import hardware_info, version_info

    hw, ver = hardware_info(), version_info()
    return {
        "gpu": hw["gpu"],
        "driver": hw["driver"],
        "compute_capability": hw["compute_capability"],
        "cuda": ver["cuda"] if torch.cuda.is_available() else None,
        "torch": ver["torch"],
        "transformers": ver["transformers"],
        "python": ver["python"],
    }


def _on_cuda(model: Any) -> bool:
    return torch.cuda.is_available() and next(model.parameters()).device.type == "cuda"


def _cuda_memory(model: Any) -> Any:
    """The torch.cuda peak readers (`reset`, `allocated`, `reserved`, the `speed/dllm.py`
    `MemoryProbe`) when the model is on CUDA, else None: off CUDA the peaks are null."""
    if not _on_cuda(model):
        return None
    from dllm_planners.speed.dllm import MemoryProbe  # lazy: dllm.py imports this module

    return MemoryProbe(
        torch.cuda.reset_peak_memory_stats,
        torch.cuda.max_memory_allocated,
        torch.cuda.max_memory_reserved,
    )


def _gib(n_bytes: int) -> float:
    return round(n_bytes / 1024**3, 3)


def _lens(prompts: Mapping[str, torch.Tensor]) -> dict[str, int]:
    return {item_id: int(p.numel()) for item_id, p in prompts.items()}


def _pad_id(tokenizer: Any, pad_id: int | None, pair: PairSpec) -> int:
    pad = pad_id if pad_id is not None else getattr(tokenizer, "pad_token_id", None)
    return pair.stop_ids[0] if pad is None else int(pad)


def _is_oom(err: BaseException) -> bool:
    """The bench's CUDA OOM test (`bench.execute.is_cuda_oom`): `torch.cuda.OutOfMemoryError` or a
    RuntimeError naming a cuBLAS/cuDNN allocation failure, as `speed/dllm.py`."""
    from dllm_planners.bench.execute import is_cuda_oom  # lazy: the bench is a heavy import

    return is_cuda_oom(err)


def memory_check_alignment(alignment: dict[str, Any], max_new_tokens: int) -> dict[str, Any]:
    """`bench_alignment` (computed without a token override) for a memory check: records the
    `max_new_tokens` actually used and marks it as an intended override (no warning, does not
    change `matches_bench`). Shared by `scripts/speed_ar.py` and `scripts/speed_dllm.py`."""
    bench = alignment.get("bench_cell", {}).get("max_new_tokens", alignment["max_new_tokens"])
    return {
        **alignment,
        "max_new_tokens": max_new_tokens,
        "intended_overrides": [
            {
                "field": "max_new_tokens",
                "bench": bench,
                "used": max_new_tokens,
                "reason": "memory check",
            }
        ],
    }


def _error(err: BaseException) -> str:
    return str(err).splitlines()[0] if str(err) else type(err).__name__


def run_speed(
    model: Any,
    tokenizer: Any,
    prompts: Mapping[str, torch.Tensor],
    *,
    model_key: str,
    pair: PairSpec,
    batch: int,
    max_new_tokens: int,
    fixed_length: bool,
    warmup: int,
    repeats: int,
    sync: Callable[[], None],
    dtype: str | None = None,
    seed: int = 0,
    generate: Callable[..., torch.Tensor] | None = None,
    pad_id: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
    decode_text: Callable[[Sequence[int]], str] | None = None,
    memory: Any = None,
    lang: str | None = None,
    dataset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Time `repeats` passes over the canonical batches of `prompts` (item id -> prompt ids) of
    size `batch` (AR model `model_key`).

    `generate(model, input_ids, attention_mask, cfg) -> new ids [B, T]` defaults to
    `default_generate`; tests inject a stub. `decode_text(ids) -> str` (the tokenizer's decode)
    is needed for words; without it words and `words_per_s` are null. `memory` (an object with
    `reset()`, `allocated()`, `reserved()` in bytes, as `speed/dllm.py` `MemoryProbe`) defaults
    to the torch.cuda readers when the model is on CUDA, else None (peaks null, never estimated).
    An OOM at this batch size does not raise: the result has `oom_at_batch == batch` and no
    throughput. Latency is per batch (every request of a batch returns when the batch does);
    `per_batch` lists each timed batch's item ids, wall, tokens, words and generated ids;
    `per_request` (kept for older readers) each request's latency and real new tokens."""
    entry = require_ar_key(model_key)
    if batch < 1 or repeats < 1 or warmup < 0 or max_new_tokens < 1 or not len(prompts):
        raise ValueError("batch, repeats, max_new_tokens >= 1, warmup >= 0 and prompts required")
    generate = generate or default_generate
    memory = memory if memory is not None else _cuda_memory(model)
    pad = _pad_id(tokenizer, pad_id, pair)
    special = frozenset(pair.stop_ids)
    cfg = timing_config(pair.stop_ids, pad, max_new_tokens, fixed_length=fixed_length)
    batch_ids = canonical_batches(_lens(prompts), batch)
    batches = [left_pad([prompts[i] for i in ids], pad) for ids in batch_ids]  # outside the timer
    result: dict[str, Any] = {
        **selection_header(prompts, lang, dataset),
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "model": model_key,
        "revision": entry.get("revision"),
        "pairs_with": pair.dllm,
        "batch": max(len(b) for b in batch_ids),
        "batch_requested": batch,
        "max_new_tokens": max_new_tokens,
        "fixed_length": fixed_length,
        "stop_ids": list(pair.stop_ids),
        "pad_id": pad,
        "dtype": dtype,
        "seed": seed,
        "seed_note": "greedy decoding draws no random numbers; the seed is recorded only",
        "warmup": warmup,
        "repeats": repeats,
        "n_prompts": len(prompts),
        "n_requests_per_repeat": len(prompts),
        "padding": "left",
        "bucket_rule": BUCKET_RULE,
        "batches": batch_ids,
        "token_count": "real new tokens up to and including the first stop id; fixed-length: N",
        "timing": "wall clock of one generate call (host-to-device copy of the ids included), "
        "sync() before and after, model load and warmup excluded",
        "latency_unit": "per batch (static batch: each request returns when the whole batch does)",
        "definitions": DEFINITIONS,
        "tokens_per_s_definition": DEFINITIONS["tokens_per_s"],
        "tokens_per_s": None,
        "words_per_s": None,
        "tokens_total": None,
        "words_total": None,
        "latency_s": None,
        "per_batch": [],
        "per_request": [],
        "peak_vram_gib": None,
        "peak_allocated_gib": None,
        "peak_reserved_gib": None,
        "oom_at_batch": None,
        "env": speed_env(),
    }
    starts = [sum(len(b) for b in batch_ids[:k]) for k in range(len(batch_ids))]
    timed: list[tuple[int, int, list[str], float, torch.Tensor]] = []
    try:
        for r in range(warmup):  # never synced and never counted
            ids, mask = batches[r % len(batches)]
            generate(model, ids, mask, cfg)
        if memory is not None:
            memory.reset()
        for rep in range(repeats):
            for bi, (item_ids, (ids, mask)) in enumerate(zip(batch_ids, batches, strict=True)):
                sync()
                t0 = clock()
                new_ids = generate(model, ids, mask, cfg)
                sync()
                timed.append((rep, starts[bi], item_ids, clock() - t0, new_ids))
    except Exception as err:
        if not _is_oom(err):
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        result["oom_at_batch"] = result["batch"]
        result["error"] = _error(err)
        return result

    words_cache: dict[tuple[int, ...], int] = {}
    total_tokens, total_wall = 0, 0.0
    total_words: int | None = 0 if decode_text is not None else None
    per_batch: list[dict[str, Any]] = []
    per_request: list[dict[str, Any]] = []
    for rep, start, item_ids, wall, new_ids in timed:
        counts = count_new_tokens(new_ids, pair.stop_ids, fixed_length=fixed_length)
        outputs = [row[:n] for row, n in zip(new_ids.tolist(), counts, strict=True)]
        words: list[int] | None = None
        if decode_text is not None:
            from dllm_planners.speed.dllm import count_words  # lazy: dllm.py imports this module

            words = []
            for out in outputs:
                key = tuple(out)
                if key not in words_cache:
                    words_cache[key] = count_words(decode_text, out, special)
                words.append(words_cache[key])
            total_words += sum(words)
        total_tokens += sum(counts)
        total_wall += wall
        per_batch.append(
            {
                "repeat": rep,
                "ids": list(item_ids),
                "prompt_lens": [int(prompts[i].numel()) for i in item_ids],
                "wall_s": wall,
                "tokens": counts,
                "words": words,
                "output_ids": outputs,
            }
        )
        per_request += [
            {"repeat": rep, "request": start + j, "id": i, "latency_s": wall, "new_tokens": n}
            for j, (i, n) in enumerate(zip(item_ids, counts, strict=True))
        ]
    summary = summarize_latencies([wall for _, _, _, wall, _ in timed])
    result["tokens_per_s"] = tokens_per_second(total_tokens, total_wall)
    if total_words is not None:
        result["words_per_s"] = tokens_per_second(total_words, total_wall)
    result["tokens_total"] = total_tokens
    result["words_total"] = total_words
    result["latency_s"] = {k: summary[k] for k in ("p50", "p90", "mean", "n")}
    result["per_batch"] = per_batch
    result["per_request"] = per_request
    if memory is not None:
        result["peak_allocated_gib"] = _gib(memory.allocated())
        result["peak_reserved_gib"] = _gib(memory.reserved())
        result["peak_vram_gib"] = result["peak_allocated_gib"]  # older name of the same peak
    return result


def memory_check_ar(
    model: Any,
    prompts: Mapping[str, torch.Tensor],
    *,
    model_key: str,
    pair: PairSpec,
    batch: int = 16,
    max_new_tokens: int = 1280,
    tokenizer: Any = None,
    pad_id: int | None = None,
    generate: Callable[..., torch.Tensor] | None = None,
    memory: Any = None,
    lang: str | None = None,
    dataset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate once for the `batch` longest prompts (the first canonical batch) with
    `min_new_tokens = max_new_tokens` (`timing_config(fixed_length=True)`: forced length, the AR
    counterpart of the dLLM stop suppression of `speed/dllm.py` `memory_check`), so every row has
    exactly `max_new_tokens` new tokens (`new_tokens` records the returned length per row), and
    report the peak allocated and reserved memory after a reset. A CUDA out-of-memory error
    returns `{"oom": true, ...}` instead of raising. Not timed. Off CUDA (no readers) the peaks
    are null."""
    entry = require_ar_key(model_key)
    if not len(prompts) or batch < 1 or max_new_tokens < 1:
        raise ValueError("prompts, batch >= 1 and max_new_tokens >= 1 required")
    generate = generate or default_generate
    memory = memory if memory is not None else _cuda_memory(model)
    pad = _pad_id(tokenizer, pad_id, pair)
    cfg = timing_config(pair.stop_ids, pad, max_new_tokens, fixed_length=True)
    ids = canonical_batches(_lens(prompts), batch)[0]
    input_ids, mask = left_pad([prompts[i] for i in ids], pad)
    out: dict[str, Any] = {
        **selection_header(prompts, lang, dataset),
        "scope": SCOPE,
        "kind": "memory_check",
        "model": model_key,
        "revision": entry.get("revision"),
        "pairs_with": pair.dllm,
        "batch": len(ids),
        "batch_requested": batch,
        "ids": ids,
        "prompt_lens": [int(prompts[i].numel()) for i in ids],
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": cfg.min_new_tokens,
        "stop_ids": list(pair.stop_ids),
        "pad_id": pad,
        "padding": "left",
        "oom": False,
        "new_tokens": None,
        "reached_cap": False,
        "peak_allocated_gib": None,
        "peak_reserved_gib": None,
        "env": speed_env(),
    }
    try:
        if memory is not None:
            memory.reset()
        new_ids = generate(model, input_ids, mask, cfg)
    except Exception as err:
        if not _is_oom(err):
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out["oom"] = True
        out["error"] = _error(err)
        return out
    out["new_tokens"] = count_new_tokens(new_ids, pair.stop_ids, fixed_length=True)
    out["reached_cap"] = all(n == max_new_tokens for n in out["new_tokens"])
    if memory is not None:
        out["peak_allocated_gib"] = _gib(memory.allocated())
        out["peak_reserved_gib"] = _gib(memory.reserved())
    return out


def run_ladder(max_batch: int, **kwargs: Any) -> list[dict[str, Any]]:
    """`run_speed` at 1, 2, 4, ... max_batch; stops after the first OOM (that result is kept)
    and after the first rung that runs every prompt in one batch (`b >= n_prompts`: a larger rung
    would repeat the same measurement)."""
    out = []
    for b in batch_ladder(max_batch):
        res = run_speed(batch=b, **kwargs)
        out.append(res)
        if res["oom_at_batch"] is not None:
            print(f"OOM at batch {res['batch']}; stopping the sweep", file=sys.stderr)
            break
        if b >= len(kwargs["prompts"]):
            break
    return out
