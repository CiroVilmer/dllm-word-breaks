"""AR-only wall-clock timing of `model.generate` (docs/plans/2026-10-27-ar-baselines.md, Task 6).

Scope: every number here is autoregressive only (`"scope": "ar-only"`). The dLLM loop is the
instrumented trace loop at batch 1 (it syncs CUDA at every forward), so it is not timed here and
no dLLM-vs-AR speed number comes out of this module. The dLLM comparison is left for later.

Protocol (the fair-comparison requirements of literature/_manifests/D-ar-vs-dllm.md section 3):
model load excluded; warmup generates excluded from every statistic and never synced; the timer
brackets exactly one `generate` call, with `sync()` called once before and once after it and never
inside it; tokens/s is real new tokens over wall clock; batches are left-padded and only real new
tokens up to the first stop id (inclusive) count; batch 1 and a batch ladder up to a max batch,
stopping cleanly at the first OOM. Same prompts, `max_new_tokens`, stop ids and dtype as the
bench cells the model pairs with is the caller's job (the script takes them from a bench spec).
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from dllm_planners.bench.spec import AR_KIND
from dllm_planners.models.ar import PairSpec, harness_generation_config
from dllm_planners.models.registry import get_entry, load_registry

if TYPE_CHECKING:
    from dllm_planners.bench.spec import ExperimentSpec

SCOPE = "ar-only"
SCOPE_NOTE = (
    "AR only: the dLLM decode loop is instrumented (CUDA sync at every forward) and batch 1, so "
    "no dLLM speed is measured here and nothing in this file compares AR with a dLLM."
)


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
    return sorted(k for k, e in load_registry().items() if e.get("paradigm") == "autoregressive")


def require_ar_key(model_key: str) -> dict[str, Any]:
    """The registry entry of an AR model; any other key is refused, naming the AR keys."""
    entry = get_entry(model_key)
    if entry.get("paradigm") != "autoregressive":
        raise ValueError(
            f"{model_key!r} is not an autoregressive model; this script is AR-only "
            f"(scope {SCOPE}). AR keys: {', '.join(ar_keys())}"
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


def left_pad(prompts: Sequence[torch.Tensor], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad 1-D id tensors to one [B, L] batch and the matching attention mask (1 = real)."""
    width = max(int(p.numel()) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, p in enumerate(prompts):
        n = int(p.numel())
        ids[i, width - n :] = p.to("cpu").long()
        mask[i, width - n :] = 1
    return ids, mask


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
    """One batched `generate` under `cfg`. `use_model_defaults=False` is required: transformers
    4.57.6 would otherwise let the repo's generation_config leak in (models/ar.py generate_greedy).
    Returns only the new ids `[B, T]`."""
    device = next(model.parameters()).device
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            generation_config=cfg,
            use_model_defaults=False,
        )
    return out[:, input_ids.shape[1] :]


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


def _batches(prompts: Sequence[torch.Tensor], batch: int) -> list[list[torch.Tensor]]:
    """Chunks of exactly `batch` prompts; the last one is filled by cycling from the start."""
    n = math.ceil(len(prompts) / batch) * batch
    cycled = [prompts[i % len(prompts)] for i in range(n)]
    return [cycled[i : i + batch] for i in range(0, n, batch)]


def run_speed(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[torch.Tensor],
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
) -> dict[str, Any]:
    """Time `repeats` passes over all `prompts` in batches of `batch` (AR model `model_key`).

    `generate(model, input_ids, attention_mask, cfg) -> new ids [B, T]` defaults to
    `default_generate`; tests inject a stub. An OOM at this batch size does not raise: the result
    has `oom_at_batch == batch` and no throughput. Latency is per batch (every request of a batch
    returns when the batch does); `per_request` lists each request's latency and real new tokens."""
    entry = require_ar_key(model_key)
    if batch < 1 or repeats < 1 or warmup < 0 or max_new_tokens < 1 or not len(prompts):
        raise ValueError("batch, repeats, max_new_tokens >= 1, warmup >= 0 and prompts required")
    generate = generate or default_generate
    pad = pad_id if pad_id is not None else getattr(tokenizer, "pad_token_id", None)
    pad = pair.stop_ids[0] if pad is None else int(pad)
    cfg = timing_config(pair.stop_ids, pad, max_new_tokens, fixed_length=fixed_length)
    batches = [left_pad(b, pad) for b in _batches(list(prompts), batch)]
    result: dict[str, Any] = {
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "model": model_key,
        "revision": entry.get("revision"),
        "pairs_with": pair.dllm,
        "batch": batch,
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
        "n_requests_per_repeat": len(batches) * batch,
        "padding": "left",
        "token_count": "real new tokens up to and including the first stop id; fixed-length: N",
        "timing": "wall clock of one generate call (host-to-device copy of the ids included), "
        "sync() before and after, model load and warmup excluded",
        "latency_unit": "per batch (static batch: each request returns when the whole batch does)",
        "tokens_per_s_definition": "sum of real new tokens / sum of timed walls, over all "
        "batches and repeats (aggregate throughput, includes waiting for the slowest row)",
        "duplicated_prompts_in_batch": batch > len(prompts),
        "tokens_per_s": None,
        "latency_s": None,
        "per_request": [],
        "peak_vram_gib": None,
        "oom_at_batch": None,
        "env": speed_env(),
    }
    try:
        for r in range(warmup):  # never synced and never counted
            ids, mask = batches[r % len(batches)]
            generate(model, ids, mask, cfg)
        if _on_cuda(model):
            torch.cuda.reset_peak_memory_stats()
        lat: list[float] = []
        total_tokens, total_wall = 0, 0.0
        per_request: list[dict[str, Any]] = []
        for rep in range(repeats):
            for bi, (ids, mask) in enumerate(batches):
                sync()
                t0 = clock()
                new_ids = generate(model, ids, mask, cfg)
                sync()
                wall = clock() - t0
                counts = count_new_tokens(new_ids, pair.stop_ids, fixed_length=fixed_length)
                lat.append(wall)
                total_wall += wall
                total_tokens += sum(counts)
                per_request += [
                    {"repeat": rep, "request": bi * batch + j, "latency_s": wall, "new_tokens": n}
                    for j, n in enumerate(counts)
                ]
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        result["oom_at_batch"] = batch
        return result
    summary = summarize_latencies(lat)
    result["tokens_per_s"] = tokens_per_second(total_tokens, total_wall)
    result["latency_s"] = {k: summary[k] for k in ("p50", "p90", "mean", "n")}
    result["per_request"] = per_request
    if _on_cuda(model):
        result["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    return result


def run_ladder(max_batch: int, **kwargs: Any) -> list[dict[str, Any]]:
    """`run_speed` at 1, 2, 4, ... max_batch; stops after the first OOM (that result is kept)."""
    out = []
    for b in batch_ladder(max_batch):
        res = run_speed(batch=b, **kwargs)
        out.append(res)
        if res["oom_at_batch"] is not None:
            print(f"OOM at batch {b}; stopping the sweep", file=sys.stderr)
            break
    return out
