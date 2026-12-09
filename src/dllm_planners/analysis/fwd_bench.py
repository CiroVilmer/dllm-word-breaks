"""Denoise-forward microbenchmark of Nemotron-Labs-Diffusion-3B with a LoRA adapter, on real
batched PARD decode states (phase 1 of the ft-es speed plan, vault note
10-research/investigations/2026-12-05-ft-es-speed-plan.md, "Fase 0" item 5 and "Fase 1").
CLI: `scripts/fwd_bench.py` (GPU: human-run, ask first). Its job: which LoRA implementation is
fastest per batch size, and when active-row compaction (`decode_rows="active"`) pays, on the L4.
Nothing here is a result until a human-run L4 run produces it [hypothesis].

One reference decode of one frozen Spanish batch of the spec's cell (the adapter model,
`peft-fp32`, `decode_rows="all"`, `finished_rows="keep"`, the cell's PARD planner, seeds and
`conf_scale`; `record_steps=False`) runs with an observer (`decode_batch_nemotron(...,
on_denoise=...)`) that sees every denoise forward before it runs. Nothing of the decode is timed.

Fidelity (`decisions.csv`, `compaction.csv`, and their `*_summary.csv`): the sampled states are
spread over the whole decode, deterministically: with `n_blocks = max_new_tokens // 32`, every
`block_stride = ceil(n_blocks / fidelity_max)`-th block is sampled, each at its in-block denoise
forwards 0, `fidelity_every`, 2 * `fidelity_every`, ... up to `ceil(fidelity_max / sampled
blocks)` states per block and `fidelity_max` in all (the plan is in the manifest). At a sampled
forward the observer
1. runs the forward under `peft-fp32` (the reference logits) and computes each active row's PARD
   selection with the decoder's own `block_view` and `DecodeState` code (`DenoiseCall.view`,
   `DenoiseCall.decode_state`) and the cell's planner;
2. for each implementation in `impls` (`peft-fp32` itself included: run-to-run repeatability)
   installs it (`set_lora_impl`), runs the same forward, computes the selections, and installs
   `peft-fp32` again before going on (also when the forward raises);
3. `comparison=row-alone-same-cache` (`peft-fp32`): each active row alone, fed as a one-row
   compacted call (`call.logits([i])`) against the reference row inside the batch. It keeps the
   batch's cache (its rows as a view), left padding, canvas and key-padding mask of that row, so
   it is NOT the B = 1 decode drift (a B = 1 decode builds its own canvas and cache with no
   padding; that comparison is `scripts/batch_agreement.py` / the B = 1 oracle tests);
4. compaction pair (`compaction.csv`, only when some live row is not active): the decoder's own
   compacted forward on the active rows against the reference full forward, per original row.
A fidelity state that raises `OutOfMemoryError` is logged (manifest `fidelity_errors`), its partial
records dropped, and the run goes on.
Per (state, row, comparison): `pad` (the row's left padding), same positions, same tokens, counts
revealed, max |logit diff| over the row's masked slots (float32), `near_tau` and the margins.
`near_tau` counts, among the candidates PARD's decision reads (the leading run above tau plus the
first at or below it, `ThresholdPrefix.choose`; the first `max(run_ref, run_other) + 1`
candidates in position order), those whose reference or other confidence lies within `near_tau`
of tau. `margin_ref` / `margin_other` are the smallest top-1 minus top-2 probability (`view.top_p`)
over the positions each side revealed, and `margin_flip` the same over the positions both sides
revealed with different tokens (argmax near-ties). A decision that differs only near tau, and a
token flip only at a small margin, are the expected mechanisms [hypothesis]; the columns let the
reader check it.

Timing (`timing.csv`, appended after every (round, impl) and for M0): at the first denoise forward
whose block start (the physical cache length of the left-padded batch) reaches each `ctx` target,
the observer copies to CPU the block, key-padding mask, active flags and every cache layer's keys
and values. After the decode each snapshot is replayed through the decoder's own
`_denoise_logits`, `warmup` untimed forwards and then `repeats` forwards timed with CUDA events
(perf_counter on CPU) under `torch.no_grad`, diffusion on. EVERY policy syncs the device before
each timed forward, as the production decoder does (its per-row `bool(...any())` reads sync before
each forward); queued (unsynced) timings are not recorded. Policies, per snapshot with `n` live
rows and per batch size B:
- `full`: B = n, the decoder's full-batch call;
- `slice`: B < n, the first B rows as a contiguous no-copy cache view with the subset's mask: the
  no-gather baseline, what a batch of B rows costs;
- `compact`: B < n, B rows evenly spaced over rows 1..n-1 (row 0 left out, so the key-padding mask
  is the subset's) fed through the decoder's compacted path on the full snapshot batch: index
  tensor to the device, per-layer `index_select` of K/V when the rows are not contiguous (column
  `gather`), mask switches with their `keep.all()` host syncs, logits. B = n has no compaction;
- `subset`: B < n, the same rows as `compact` (same indices, same key-padding mask, so the same
  `masked` and attention path), preselected OUTSIDE the timer as a contiguous copy of their canvas,
  mask, positions and cache; the timed call is the full-batch forward on it. `compact` minus
  `subset` isolates the compaction (selection) cost at the same attention path; `slice` does not,
  since it uses rows 0..B-1, whose mask can be None (an unpadded row 0 alone takes the unmasked
  SDPA path) where `compact`'s rows are padded and take the masked one (compare the `masked`
  column) [hypothesis: the two paths differ in cost];
- `compact-active`: the snapshot's own active rows, when 0 < active < n (a rare row, since
  snapshots are the first denoise forward of a block).
`masked` is whether the key-padding mask of the fed rows was not None (some fed row has left
padding; an all-True mask turns into None and takes the stock unmasked SDPA path), `n_active` the
fed rows that are active.
Drift: the implementations are timed in `rounds` rounds, odd rounds in `--impls` order and even
rounds reversed (not interleaved per (snapshot, B): each switch re-derives the merged weights);
M0 runs its rounds back to back. A `round` column and per block `sm_mhz`, `power_w`, `temp_c`,
`throttle` (`nvidia-smi --query-gpu`, sampled right after the block, blank when unavailable) let
the reader compare rounds and spot clock throttling. `max_mem_gib` is `torch.cuda.max_memory_
allocated` over the block (reset at its start; resident weights, the merged copy and the replayed
snapshot included) and `mem_base_gib` the allocated memory at the reset, so the transient is the
difference. Then the adapter model is released, the base model (no adapter, `model=<base key>`,
impl `none`) is loaded and the same snapshots are timed (M0). One model resident at a time.
Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation (recorded in the
manifest).

`profile`: one forward at the largest timed B on the first snapshot per implementation and for
M0 (round 1) under `torch.profiler` (CPU and CUDA activities), `key_averages().table(...)` sorted
by CUDA time (CPU time without CUDA), 40 rows, to `profile_<name>.txt`.

`manifest.json` is written before the first model load with `"complete": false`, rewritten as the
run advances (an error is recorded in it) and finalized with `"complete": true`: git sha and dirty
flag (tracked files only), sha256 of this module, `models/nemotron_batch.py` and
`models/nemotron_lora.py`, model ids and revisions, adapter identity, model and parameter dtypes,
softmax dtype, versions (torch, transformers, peft, CUDA), GPU, driver and clocks at start, OS
kernel, SDPA backend flags, TF32 flags, `PYTORCH_CUDA_ALLOC_CONF`, spec path and sha256, batch
item ids and seeds, the snapshots taken, all settings, the fidelity plan and errors.
`--reference-run RUN_DIR` compares the reference decode's per-row `output_ids` with the
`samples/<id>/result.json` of a stored run for the same items (manifest `reference_run`).
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from dllm_planners.models import nemotron_batch as NB
from dllm_planners.models import nemotron_lora as NL
from dllm_planners.models.nemotron import BLOCK, MASK_ID, PAD_ID
from dllm_planners.models.nemotron_attention import padded_attention
from dllm_planners.models.nemotron_lora import LORA_IMPLS, lora_impl, set_lora_impl

REF_IMPL = "peft-fp32"
BASE_IMPL = "none"  # the impl column of the base model's rows (no adapter)
SPANISH = "es"
NEAR_TAU = 0.02
NEAR_MARGIN = 0.02
OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
CMP_IMPL = "impl"
CMP_ROW_ALONE = "row-alone-same-cache"
CMP_COMPACT = "compact-vs-full"

TIMING_FIELDS = (
    "model",
    "impl",
    "round",
    "policy",
    "B",
    "n_fed",
    "n_active",
    "masked",
    "gather",
    "ctx_target",
    "ctx_actual",
    "warmup",
    "repeats",
    "median_ms",
    "p25_ms",
    "p75_ms",
    "min_ms",
    "max_mem_gib",
    "mem_base_gib",
    "sm_mhz",
    "power_w",
    "temp_c",
    "throttle",
)
DECISION_FIELDS = (
    "state",
    "fwd",
    "block",
    "ctx",
    "n_live",
    "n_active",
    "row",
    "item_id",
    "pad",
    "comparison",
    "impl",
    "same_positions",
    "same_tokens",
    "n_ref",
    "n_other",
    "max_abs_logit_diff",
    "near_tau",
    "margin_ref",
    "margin_other",
    "margin_flip",
    "n_flips",
    "n_flips_small_margin",
)
SUMMARY_FIELDS = (
    "comparison",
    "impl",
    "n_states",
    "n_rows",
    "frac_same_positions",
    "frac_same_tokens",
    "frac_same_decision",
    "n_rows_near_tau",
    "frac_same_decision_near_tau",
    "frac_same_decision_not_near_tau",
    "n_token_flips",
    "n_token_flips_small_margin",
    "max_abs_logit_diff",
    "median_abs_logit_diff",
)


# ---------------------------------------------------------------- inputs


@dataclass(frozen=True)
class BenchInputs:
    """The batch the reference decode runs and the cell settings it uses."""

    key: str
    base_key: str
    item_ids: list[str]
    prompts: list[list[int]]
    seeds: list[int]
    cell_seed: int
    max_new_tokens: int
    tau: float
    conf_scale: float
    planner_factory: Callable[[], Any]
    batch_index: int = 0
    n_batches: int = 1
    spec_path: str | None = None
    cell_id: str | None = None


def _batched_cell(cells: Sequence[Any], key: str) -> Any:
    from dllm_planners.runs.config import ENGINE_BATCHED

    mine = [
        c
        for c in cells
        if c.model == key and c.config.engine == ENGINE_BATCHED and c.config.conf_scale is None
    ]
    if len(mine) != 1:
        raise ValueError(
            f"{key}: the spec needs exactly one batched cell of this model without conf_scale, "
            f"found {len(mine)}"
        )
    return mine[0]


def bench_inputs(
    spec_path: Path,
    key: str,
    base_key: str,
    *,
    batch_index: int = 0,
    tokenizer_loader: Callable[[str, Any], Any] | None = None,
) -> BenchInputs:
    """The `batch_index`-th frozen batch of the Spanish population of `key`'s batched PARD cell
    (no `conf_scale`), encoded as the bench encodes it; tokenizer only, no weights. `base_key`
    must have a batched cell with the same population (M0 of the same spec)."""
    from dllm_planners.bench.execute import sample_seed
    from dllm_planners.bench.spec import expand, load_spec, select_items
    from dllm_planners.models.registry import get_entry
    from dllm_planners.runs import build_planner_for, prompt_encoder
    from dllm_planners.runs.config import default_tokenizer_loader
    from dllm_planners.speed.batching import batches_for

    check_adapter_pairing(key, base_key, get_entry)
    spec = load_spec(spec_path)
    cells = expand(spec)
    cell = _batched_cell(cells, key)
    base_cell = _batched_cell(cells, base_key)
    cfg = cell.run_config
    if cfg.planner != "threshold-prefix":
        raise ValueError(f"{key}: the cell's planner is {cfg.planner!r}, not threshold-prefix")
    ids = [i.id for i in select_items(spec.items, cell.limit) if i.lang == SPANISH]
    base_ids = [i.id for i in select_items(spec.items, base_cell.limit) if i.lang == SPANISH]
    if not ids or ids != base_ids:
        raise ValueError(f"{key} and {base_key} must share one non-empty Spanish population")
    loader = default_tokenizer_loader if tokenizer_loader is None else tokenizer_loader
    tokenizer = loader(key, get_entry(key))
    items = {i.id: i for i in spec.items}
    encode = prompt_encoder(cfg, tokenizer, "cpu")
    prompts = {i: encode(items[i].text, items[i].chat).tolist() for i in ids}
    batches = batches_for(
        {k: len(v) for k, v in prompts.items()}, cell.config.batch_size, cell.config.batching
    )
    if not 0 <= batch_index < len(batches):
        raise ValueError(f"--batch-index must be in 0..{len(batches) - 1}, got {batch_index}")
    batch = list(batches[batch_index])
    return BenchInputs(
        key=key,
        base_key=base_key,
        item_ids=batch,
        prompts=[prompts[i] for i in batch],
        seeds=[sample_seed(cell.seed, i) for i in batch],
        cell_seed=cell.seed,
        max_new_tokens=cfg.max_new_tokens,
        tau=float(cfg.tau),
        conf_scale=1.0 if cfg.conf_scale is None else float(cfg.conf_scale),
        planner_factory=lambda: build_planner_for(cfg),
        batch_index=batch_index,
        n_batches=len(batches),
        spec_path=str(spec_path),
        cell_id=cell.cell_id,
    )


def check_adapter_pairing(
    key: str, base_key: str, entry_of: Callable[[str], dict[str, Any]]
) -> None:
    """Refuse (before any weights load) unless `key` is a registry adapter of exactly `base_key`
    (`adapter_of`), so the M0 rows (`impl=none`) come from the adapter's own base and never from
    another adapter key or an unrelated model."""
    got = entry_of(key).get("adapter_of")
    if got != base_key:
        raise ValueError(
            f"--model {key} must be an adapter of --base-model {base_key} "
            f"(registry adapter_of is {got!r})"
        )


@dataclass(frozen=True)
class Settings:
    impls: tuple[str, ...] = LORA_IMPLS
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    ctx: tuple[int, ...] = (150, 450)
    warmup: int = 10
    repeats: int = 50
    rounds: int = 2
    fidelity_every: int = 4
    fidelity_max: int = 40
    profile: bool = False
    near_tau: float = NEAR_TAU
    near_margin: float = NEAR_MARGIN
    device: str = "cuda"

    def check(self) -> None:
        unknown = [i for i in self.impls if i not in LORA_IMPLS]
        if unknown or not self.impls:
            raise ValueError(f"impls must be a non-empty subset of {LORA_IMPLS}, got {unknown}")
        if len(set(self.impls)) != len(self.impls):
            raise ValueError(f"impls listed twice: {self.impls}")
        if not self.batch_sizes or any(b < 1 for b in self.batch_sizes):
            raise ValueError(f"batch sizes must be >= 1, got {self.batch_sizes}")
        if not self.ctx or any(c < 1 for c in self.ctx):
            raise ValueError(f"ctx targets must be >= 1, got {self.ctx}")
        if self.warmup < 0 or self.repeats < 1 or self.rounds < 1:
            raise ValueError("warmup must be >= 0, repeats >= 1 and rounds >= 1")
        if self.fidelity_every < 1 or self.fidelity_max < 0:
            raise ValueError("fidelity_every must be >= 1 and fidelity_max >= 0")


def fidelity_plan(n_blocks: int, settings: Settings) -> dict[str, int]:
    """Which denoise forwards get a fidelity state (module doc): every `block_stride`-th block,
    at most `quota_per_block` states per sampled block, `fidelity_max` in all."""
    if settings.fidelity_max == 0 or n_blocks < 1:
        return {"n_blocks": n_blocks, "block_stride": 1, "sampled_blocks": 0, "quota_per_block": 0}
    stride = -(-n_blocks // settings.fidelity_max)
    sampled = -(-n_blocks // stride)
    return {
        "n_blocks": n_blocks,
        "block_stride": stride,
        "sampled_blocks": sampled,
        "quota_per_block": -(-settings.fidelity_max // sampled),
    }


# ---------------------------------------------------------------- the observer


@dataclass
class Snapshot:
    """One denoise forward's inputs, on CPU: what a replay needs."""

    targets: list[int]
    ctx: int  # block start = cache length (left-padded canvas)
    be: int
    fwd: int
    call_index: int  # 0-based index of this denoise forward in the decode
    block_index: int
    block: torch.Tensor  # [n, 32]
    keep: torch.Tensor  # [n, be]
    active: tuple[bool, ...]
    alive: tuple[int, ...]
    keys: list[torch.Tensor]
    values: list[torch.Tensor]

    @property
    def n_live(self) -> int:
        return int(self.block.shape[0])

    def meta(self) -> dict[str, Any]:
        return {
            "targets": self.targets,
            "ctx": self.ctx,
            "fwd": self.fwd,
            "denoise_index": self.call_index,
            "block": self.block_index,
            "n_live": self.n_live,
            "n_active": sum(self.active),
            "alive": list(self.alive),
        }


def selection(call: Any, planner: Any, i: int, logits_row: torch.Tensor) -> tuple:
    """(positions, tokens, view) of PARD on live row `i` from its logits, with the decoder's
    view and state builders."""
    view = call.view(i, logits_row)
    sel = planner.select(view, call.decode_state(i))
    tok_by_pos = dict(zip(view.pos.tolist(), view.tok.tolist(), strict=True))
    positions = tuple(int(p) for p in sel.positions)
    return positions, tuple(tok_by_pos[p] for p in positions), view


def _max_diff(a: torch.Tensor, b: torch.Tensor, masked: torch.Tensor) -> float:
    if not bool(masked.any()):
        return 0.0
    return float((a[masked].float() - b[masked].float()).abs().max())


def dependent_candidates(conf: torch.Tensor, tau: float) -> int:
    """How many leading candidates PARD's decision reads: the run with `conf > tau` (compared in
    the softmax dtype, as the planner does) plus the first one at or below tau (`ThresholdPrefix.
    choose`: it reveals the run, or the leftmost when the run is empty)."""
    above = (conf > tau).tolist()
    run = 0
    while run < len(above) and above[run]:
        run += 1
    return min(run + 1, len(above))


def _margins(view: Any) -> dict[int, float]:
    """Top-1 minus top-2 probability per candidate position (empty when top_p has < 2 columns)."""
    top = view.top_p
    if top.shape[-1] < 2:
        return {}
    gap = (top[:, 0] - top[:, 1]).tolist()
    return dict(zip(view.pos.tolist(), gap, strict=True))


def _min_or_none(values: Sequence[float]) -> float | None:
    return min(values) if values else None


class Observer:
    """The `on_denoise` callback of the reference decode: fidelity records and snapshots."""

    def __init__(
        self,
        inputs: BenchInputs,
        settings: Settings,
        *,
        set_impl: Callable[[Any, str], None] = set_lora_impl,
        read_impl: Callable[[Any], str] = lora_impl,
    ) -> None:
        self.inputs = inputs
        self.settings = settings
        self.planner = inputs.planner_factory()
        self.set_impl = set_impl
        self.read_impl = read_impl
        self.decisions: list[dict[str, Any]] = []
        self.compaction: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.snapshots: list[Snapshot] = []
        self.decode_info: dict[str, Any] = {}
        self.plan = fidelity_plan(inputs.max_new_tokens // BLOCK, settings)
        self.states_by_block: dict[int, int] = {}
        self._pending = sorted(set(settings.ctx))
        self._block = -1
        self._in_block = 0
        self._taken = 0
        self.n_calls = 0
        self.n_states = 0  # sampled states, failed ones included (the `state` column)
        self.n_ok = 0

    def _sampled(self, call: Any, k: int) -> bool:
        s, plan = self.settings, self.plan
        return (
            self.n_states < s.fidelity_max
            and call.block_index % plan["block_stride"] == 0
            and k % s.fidelity_every == 0
            and self._taken < plan["quota_per_block"]
            and any(call.active)
        )

    def __call__(self, call: Any) -> None:
        if not self.decode_info:
            self.decode_info = {
                "softmax_dtype": str(call.softmax_dtype),
                "top_k": call.top_k,
                "decode_rows": call.decode_rows,
                "conf_scale": call.conf_scale,
            }
        reached = [t for t in self._pending if call.bs >= t]
        if reached:
            self.snapshots.append(self._snapshot(call, reached, self.n_calls))
            self._pending = [t for t in self._pending if t not in reached]
        if call.block_index != self._block:
            self._block, self._in_block, self._taken = call.block_index, 0, 0
        k = self._in_block
        self._in_block += 1
        if self._sampled(call, k):
            self._taken += 1
            failed = False
            try:
                decisions, compaction = self._fidelity(call)
            except OOM as err:
                failed = True
                self.errors.append(
                    {
                        "state": self.n_states,
                        "fwd": call.fwd,
                        "block": call.block_index,
                        "error": f"{type(err).__name__}: {str(err)[:300]}",
                    }
                )
            else:
                self.decisions.extend(decisions)
                self.compaction.extend(compaction)
                self.n_ok += 1
                self.states_by_block[call.block_index] = (
                    self.states_by_block.get(call.block_index, 0) + 1
                )
            self.n_states += 1
            if failed:  # outside the except block, so the traceback no longer pins the tensors
                _release()
        self.n_calls += 1

    @staticmethod
    def _snapshot(call: Any, targets: list[int], call_index: int) -> Snapshot:
        cache = call.cache
        return Snapshot(
            targets=list(targets),
            ctx=call.bs,
            be=call.be,
            fwd=call.fwd,
            call_index=call_index,
            block_index=call.block_index,
            block=call.block.detach().to("cpu", copy=True),
            keep=call.keep[:, : call.be].detach().to("cpu", copy=True),
            active=tuple(call.active),
            alive=call.alive,
            keys=[layer.keys.detach().to("cpu", copy=True) for layer in cache.layers],
            values=[layer.values.detach().to("cpu", copy=True) for layer in cache.layers],
        )

    def _record(
        self,
        out: list[dict[str, Any]],
        call: Any,
        i: int,
        comparison: str,
        impl: str,
        ref: tuple,
        other: tuple,
        ref_logits: torch.Tensor,
        other_logits: torch.Tensor,
    ) -> None:
        tau, width = self.inputs.tau, self.settings.near_tau
        ref_view, other_view = ref[2], other[2]
        n_dep = max(
            dependent_candidates(ref_view.conf, tau), dependent_candidates(other_view.conf, tau)
        )
        ref_c = ref_view.conf[:n_dep].float()
        other_c = other_view.conf[:n_dep].float()
        near = int((((ref_c - tau).abs() <= width) | ((other_c - tau).abs() <= width)).sum())
        m_ref, m_other = _margins(ref_view), _margins(other_view)
        tok_ref = dict(zip(ref[0], ref[1], strict=True))
        tok_other = dict(zip(other[0], other[1], strict=True))
        flips = [  # per flipped position: the smaller of the two sides' top-1 minus top-2 margins
            min(m_ref[p], m_other[p])
            for p in sorted(tok_ref.keys() & tok_other.keys())
            if tok_ref[p] != tok_other[p] and p in m_ref and p in m_other
        ]
        masked = call.block[i] == MASK_ID
        out.append(
            {
                "state": self.n_states,
                "fwd": call.fwd,
                "block": call.block_index,
                "ctx": call.bs,
                "n_live": call.n_live,
                "n_active": sum(call.active),
                "row": call.alive[i],
                "item_id": self.inputs.item_ids[call.alive[i]],
                "pad": call.pad(i),
                "comparison": comparison,
                "impl": impl,
                "same_positions": ref[0] == other[0],
                "same_tokens": ref[1] == other[1],
                "n_ref": len(ref[0]),
                "n_other": len(other[0]),
                "max_abs_logit_diff": _max_diff(ref_logits, other_logits, masked),
                "near_tau": near,
                "margin_ref": _min_or_none([m_ref[p] for p in ref[0] if p in m_ref]),
                "margin_other": _min_or_none([m_other[p] for p in other[0] if p in m_other]),
                "margin_flip": _min_or_none(flips),
                "n_flips": len(flips),
                "n_flips_small_margin": sum(m <= self.settings.near_margin for m in flips),
            }
        )

    def _fidelity(self, call: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The records of one sampled state (returned, so a state that fails adds nothing)."""
        model = call.model
        current = self.read_impl(model)
        if current != REF_IMPL:
            raise RuntimeError(f"the reference decode must run {REF_IMPL}, found {current}")
        decisions: list[dict[str, Any]] = []
        compaction: list[dict[str, Any]] = []
        rows = [i for i in range(call.n_live) if call.active[i]]
        ref_logits = call.logits()
        ref = {i: selection(call, self.planner, i, ref_logits[i]) for i in rows}
        for impl in self.settings.impls:
            try:
                if impl != REF_IMPL:
                    self.set_impl(model, impl)
                other_logits = call.logits()
            finally:
                if impl != REF_IMPL:
                    self.set_impl(model, REF_IMPL)
            for i in rows:
                other = selection(call, self.planner, i, other_logits[i])
                self._record(
                    decisions,
                    call,
                    i,
                    CMP_IMPL,
                    impl,
                    ref[i],
                    other,
                    ref_logits[i],
                    other_logits[i],
                )
            del other_logits
        for i in rows:  # the row alone, fed on the batch's cache, padding and mask, vs in the batch
            alone = call.logits([i])[0]
            other = selection(call, self.planner, i, alone)
            self._record(
                decisions, call, i, CMP_ROW_ALONE, REF_IMPL, ref[i], other, ref_logits[i], alone
            )
        if len(rows) < call.n_live:  # compaction pair: the decoder's compacted call
            compact = call.logits(rows)
            for j, i in enumerate(rows):
                other = selection(call, self.planner, i, compact[j])
                self._record(
                    compaction,
                    call,
                    i,
                    CMP_COMPACT,
                    REF_IMPL,
                    ref[i],
                    other,
                    ref_logits[i],
                    compact[j],
                )
        return decisions, compaction


# ---------------------------------------------------------------- GPU state


_SMI_THROTTLE = ("clocks_throttle_reasons.active", "clocks_event_reasons.active")
_SMI_UNAVAILABLE = ("[n/a]", "[not supported]", "n/a")


def _smi(fields: str, index: int = 0) -> list[str] | None:
    """One `nvidia-smi --query-gpu` line as stripped strings (blank where the driver reports
    N/A), or None when the tool or a field is unavailable."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={fields}",
                "--format=csv,noheader,nounits",
                "-i",
                str(index),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.stdout.strip().splitlines()
    if not lines:
        return None
    return ["" if v.strip().lower() in _SMI_UNAVAILABLE else v.strip() for v in lines[0].split(",")]


def gpu_state() -> dict[str, str]:
    """SM clock (MHz), power draw (W), temperature (C) and the throttle-reason bitmask of GPU 0,
    blank values when `nvidia-smi` or a field is unavailable."""
    blank = {"sm_mhz": "", "power_w": "", "temp_c": "", "throttle": ""}
    for reason in _SMI_THROTTLE:
        got = _smi(f"clocks.sm,power.draw,temperature.gpu,{reason}")
        if got is not None and len(got) == 4:
            return dict(zip(blank, got, strict=True))
    return blank


def gpu_clocks() -> dict[str, str]:
    """Current and maximum SM and memory clocks of GPU 0 (blank when unavailable)."""
    names = ("sm_mhz", "sm_max_mhz", "mem_mhz", "mem_max_mhz")
    got = _smi("clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem")
    return (
        dict(zip(names, got, strict=True))
        if got is not None and len(got) == 4
        else dict.fromkeys(names, "")
    )


# ---------------------------------------------------------------- replay and timing


class Replay:
    """A snapshot on the model's device: the canvas (pads except the block), the mask and a
    `DynamicCache` holding the snapshot's keys and values. `batch(B, set_keep)` gives the decoder's
    `_Batch` of the first B rows (cache: the full one, or a contiguous no-copy view); `batch(n)`
    with the snapshot's live row count is the whole batch, which a compacted call selects from."""

    def __init__(self, snap: Snapshot, device: torch.device) -> None:
        from transformers import DynamicCache

        self.snap = snap
        n, be, bs = snap.n_live, snap.be, snap.ctx
        self.x = torch.full((n, be), PAD_ID, dtype=torch.long, device=device)
        self.x[:, bs:be] = snap.block.to(device)
        self.keep = snap.keep.to(device)
        self.cache = DynamicCache()
        for layer, (k, v) in enumerate(zip(snap.keys, snap.values, strict=True)):
            self.cache.update(k.to(device), v.to(device), layer)

    def batch(self, b: int, set_keep: Callable[[Any], None]) -> Any:
        n = self.snap.n_live
        batch = NB._Batch(self.x[:b], self.keep[:b], set_keep)
        batch.cache = self.cache if b == n else NB._RowsCache(self.cache, list(range(b)))
        return batch

    def subset_batch(self, rows: Sequence[int], set_keep: Callable[[Any], None]) -> Any:
        """The decoder's `_Batch` of exactly `rows` (ascending snapshot rows), preselected: a
        contiguous copy of those rows' canvas, key-padding mask, positions and cache, built here
        (the caller keeps it outside the timer). Feeding all of it is the same forward, with the
        same rows, key-padding mask and attention path (`masked`), as the compacted call on `rows`
        of the full batch, minus that call's selection work (index tensor, per-layer gather, mask
        switches)."""
        from transformers import DynamicCache

        idx = torch.tensor(list(rows), device=self.x.device, dtype=torch.long)
        batch = NB._Batch(self.x[idx], self.keep[idx], set_keep)  # sets the subset's mask
        cache = DynamicCache()
        for layer, src in enumerate(self.cache.layers):
            cache.update(src.keys.index_select(0, idx), src.values.index_select(0, idx), layer)
        batch.cache = cache
        return batch

    def forward(self, model: Any, batch: Any, fed: Sequence[int] | None = None) -> torch.Tensor:
        rows = list(range(batch.x.shape[0])) if fed is None else list(fed)
        return NB._denoise_logits(model, batch, self.snap.ctx, self.snap.be, rows)


def spread_rows(n: int, b: int) -> list[int]:
    """`b` evenly spaced rows of `n` that leave out row 0 (ascending, distinct; needs
    1 <= b <= n - 1): the subset of a compacted call that is not a prefix of the batch."""
    if not 1 <= b <= n - 1:
        raise ValueError(f"need 1 <= b <= n - 1, got b={b}, n={n}")
    if b == 1:
        return [n // 2]
    return [round(1 + k * (n - 2) / (b - 1)) for k in range(b)]


def time_calls(fn: Callable[[], Any], *, warmup: int, repeats: int, cuda: bool) -> list[float]:
    """Milliseconds of `repeats` calls of `fn` after `warmup` untimed ones: CUDA events around
    each call on CUDA, the device synced before each start (the production decoder syncs before
    each forward), read after one final sync; perf_counter on CPU."""
    with torch.no_grad():
        for _ in range(warmup):
            del_out = fn()
            del del_out
        if cuda:
            torch.cuda.synchronize()
            pairs = []
            for _ in range(repeats):
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                out = fn()
                end.record()
                del out
                pairs.append((start, end))
            torch.cuda.synchronize()
            return [float(s.elapsed_time(e)) for s, e in pairs]
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            times.append((time.perf_counter() - t0) * 1000.0)
            del out
        return times


def _quantile(values: Sequence[float], q: float) -> float:
    xs = sorted(values)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _stats(times: Sequence[float]) -> dict[str, float]:
    return {
        "median_ms": round(_quantile(times, 0.5), 4),
        "p25_ms": round(_quantile(times, 0.25), 4),
        "p75_ms": round(_quantile(times, 0.75), 4),
        "min_ms": round(min(times), 4),
    }


def _profile(fn: Callable[[], Any], path: Path, *, cuda: bool) -> None:
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    with torch.no_grad():
        fn()  # one more warm call outside the trace
        if cuda:
            torch.cuda.synchronize()
        with profile(activities=activities) as prof:
            out = fn()
            if cuda:
                torch.cuda.synchronize()
            del out
    sort_by = "cuda_time_total" if cuda else "cpu_time_total"
    table = prof.key_averages().table(sort_by=sort_by, row_limit=40)
    path.write_text(table + "\n", encoding="utf-8")


def _gib(n_bytes: int) -> float:
    return round(n_bytes / 1024**3, 3)


def _time_block(
    fn: Callable[[], Any],
    settings: Settings,
    cuda: bool,
    telemetry: Callable[[], dict[str, Any]],
) -> tuple[list[float], dict[str, Any]]:
    """Time one (impl, B, policy) block: peak memory reset at its start, GPU state read at
    its end."""
    extra: dict[str, Any] = {}
    if cuda:
        torch.cuda.synchronize()
        extra["mem_base_gib"] = _gib(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
    times = time_calls(fn, warmup=settings.warmup, repeats=settings.repeats, cuda=cuda)
    if cuda:
        extra["max_mem_gib"] = _gib(torch.cuda.max_memory_allocated())
    extra.update(telemetry())
    return times, extra


class _Timer:
    """Times the policies of one (model, impl, round) and collects the rows."""

    def __init__(
        self,
        model: Any,
        settings: Settings,
        common: dict[str, Any],
        set_keep: Callable[[Any], None],
        telemetry: Callable[[], dict[str, Any]],
        cuda: bool,
    ) -> None:
        self.model = model
        self.settings = settings
        self.common = common
        self.set_keep = set_keep
        self.telemetry = telemetry
        self.cuda = cuda
        self.rows: list[dict[str, Any]] = []

    def run(
        self,
        replay: Replay,
        policy: str,
        fed_rows: list[int],
        n_batch: int,
        fed: list[int] | None,
        batch: Any | None = None,
    ) -> None:
        """One block: the decoder's `_denoise_logits` on a `_Batch` of the snapshot's first
        `n_batch` rows (or the prebuilt `batch`, e.g. `Replay.subset_batch`, built by the caller
        and already holding its key-padding mask), fed on `fed` (None: every row of that batch),
        whose logits are rows `fed_rows` of the snapshot."""
        snap = replay.snap
        if batch is None:
            batch = replay.batch(n_batch, self.set_keep)  # sets the key-padding mask it feeds
        times, extra = _time_block(
            lambda: replay.forward(self.model, batch, fed), self.settings, self.cuda, self.telemetry
        )
        contiguous = fed_rows == list(range(fed_rows[0], fed_rows[0] + len(fed_rows)))
        for target in snap.targets:
            self.rows.append(
                {
                    **self.common,
                    "policy": policy,
                    "B": len(fed_rows),
                    "n_fed": len(fed_rows),
                    "n_active": sum(snap.active[i] for i in fed_rows),
                    "masked": not bool(snap.keep[fed_rows].all()),
                    "gather": fed is not None and not contiguous,
                    "ctx_target": target,
                    "ctx_actual": snap.ctx,
                    **_stats(times),
                    **extra,
                }
            )


def time_model(
    model: Any,
    snapshots: Sequence[Snapshot],
    settings: Settings,
    *,
    model_key: str,
    impl: str,
    round_idx: int,
    out_dir: Path,
    profile_name: str | None,
    telemetry: Callable[[], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Timing rows of one (model, impl, round) over every snapshot, batch size and policy (see the
    module doc); the caller installs the impl."""
    device = torch.device(getattr(model, "device", "cpu"))
    cuda = device.type == "cuda"
    probe = telemetry if telemetry is not None else (gpu_state if cuda else dict)
    common = {
        "model": model_key,
        "impl": impl,
        "round": round_idx,
        "warmup": settings.warmup,
        "repeats": settings.repeats,
    }
    with padded_attention(model) as set_keep:
        timer = _Timer(model, settings, common, set_keep, probe, cuda)
        for s_idx, snap in enumerate(snapshots):
            replay = Replay(snap, device)
            n = snap.n_live
            sizes = [b for b in settings.batch_sizes if b <= n]
            for b in sizes:
                if b == n:
                    timer.run(replay, "full", list(range(n)), n, None)
                    continue
                timer.run(replay, "slice", list(range(b)), b, None)
                subset = spread_rows(n, b)
                timer.run(replay, "compact", subset, n, subset)
                # the same rows, mask and attention path, selected outside the timer
                pre = replay.subset_batch(subset, set_keep)
                timer.run(replay, "subset", subset, len(subset), None, batch=pre)
                del pre
            active_rows = [i for i, a in enumerate(snap.active) if a]
            if 0 < len(active_rows) < n:  # the decoder's own compacted call on the active rows
                timer.run(replay, "compact-active", active_rows, n, active_rows)
            if settings.profile and profile_name and round_idx == 1 and s_idx == 0 and sizes:
                batch = replay.batch(sizes[-1], set_keep)
                _profile(
                    lambda r=replay, bt=batch: r.forward(model, bt),
                    out_dir / f"profile_{profile_name}.txt",
                    cuda=cuda,
                )
                del batch
            del replay  # free this snapshot's device copy before the next
    return timer.rows


# ---------------------------------------------------------------- summaries and files


def summarize(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (comparison, impl): fractions of rows with the same PARD decision, split by
    whether a decision-relevant confidence lay within `near_tau` of tau, the number of flipped
    token positions (both sides revealed the position with different tokens; summed over rows, a
    row may flip several) and how many of them had a top-1 minus top-2 margin at most the
    observer's `near_margin` (counted per position when the record was made), and the logit
    differences."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r["comparison"], r["impl"]), []).append(r)
    out = []
    for (comparison, impl), rs in groups.items():
        same = [r["same_positions"] and r["same_tokens"] for r in rs]
        near = [s for s, r in zip(same, rs, strict=True) if r["near_tau"] > 0]
        far = [s for s, r in zip(same, rs, strict=True) if r["near_tau"] == 0]
        diffs = [r["max_abs_logit_diff"] for r in rs]
        n_flips = sum(r.get("n_flips") or 0 for r in rs)
        n_flips_small = sum(r.get("n_flips_small_margin") or 0 for r in rs)

        def frac(xs: Sequence[bool]) -> float | None:
            return round(sum(xs) / len(xs), 6) if xs else None

        out.append(
            {
                "comparison": comparison,
                "impl": impl,
                "n_states": len({r["state"] for r in rs}),
                "n_rows": len(rs),
                "frac_same_positions": frac([r["same_positions"] for r in rs]),
                "frac_same_tokens": frac([r["same_tokens"] for r in rs]),
                "frac_same_decision": frac(same),
                "n_rows_near_tau": len(near),
                "frac_same_decision_near_tau": frac(near),
                "frac_same_decision_not_near_tau": frac(far),
                "n_token_flips": n_flips,
                "n_token_flips_small_margin": n_flips_small,
                "max_abs_logit_diff": max(diffs),
                "median_abs_logit_diff": _quantile(diffs, 0.5),
            }
        )
    return out


def _csv_row(row: dict[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    return {k: "" if row.get(k) is None else row[k] for k in fields}


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow(_csv_row(row, fields))


class CsvAppender:
    """A CSV whose header is written at once and whose rows are appended as the run goes, so a
    crash keeps what was measured."""

    def __init__(self, path: Path, fields: Sequence[str]) -> None:
        self.path = path
        self.fields = list(fields)
        write_csv(path, [], fields)

    def append(self, rows: Sequence[dict[str, Any]]) -> None:
        with self.path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.fields)
            for row in rows:
                writer.writerow(_csv_row(row, self.fields))


def _sha256(path: str | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_describe(key: str) -> dict[str, Any]:
    """Registry identity of a model key (hf id, revision, adapter block)."""
    from dllm_planners.models.registry import get_entry

    entry = get_entry(key)
    return {k: entry.get(k) for k in ("hf_id", "revision", "adapter_of", "adapter")}


def environment() -> dict[str, Any]:
    from importlib import metadata

    from dllm_planners.trace.manifest import git_info, hardware_info, version_info

    try:
        peft = metadata.version("peft")
    except metadata.PackageNotFoundError:
        peft = None
    return {"git": git_info(), "versions": {**version_info(), "peft": peft}, **hardware_info()}


def runtime_info(clocks: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """What else changes timings: OS kernel, SDPA backend and TF32 flags, the allocator setting,
    GPU clocks now, and the hash of the code under test (git_info ignores untracked files)."""
    sdp = {}
    for name in ("flash", "mem_efficient", "math", "cudnn"):
        fn = getattr(torch.backends.cuda, f"{name}_sdp_enabled", None)
        sdp[name] = None if fn is None else bool(fn())
    modules = {
        "analysis/fwd_bench.py": __file__,
        "models/nemotron_batch.py": NB.__file__,
        "models/nemotron_lora.py": NL.__file__,
    }
    return {
        "os": {"system": platform.system(), "release": platform.release()},
        "sdp_backends": sdp,
        "tf32": {
            "cuda_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "env": {"PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
        "gpu_clocks_at_start": clocks(),
        "code_sha256": {name: _sha256(path) for name, path in modules.items()},
    }


def model_precision(model: Any) -> dict[str, Any]:
    """The loaded model's dtype and the dtypes of all its parameters (LoRA ones included)."""
    try:
        main = str(model.dtype)
    except AttributeError:
        main = None
    return {"model_dtype": main, "param_dtypes": sorted({str(p.dtype) for p in model.parameters()})}


def compare_reference_run(
    run_dir: Path, item_ids: Sequence[str], outputs: Sequence[Sequence[int]]
) -> dict[str, Any]:
    """The reference decode's per-row `output_ids` against `samples/<id>/result.json` of a stored
    run for the same items: per item `match`, `differ` (with the first differing index) or
    `missing`. Our ids are the row's prompt followed by its output (`DecodeResult.output_ids`);
    the bench's `result.json` stores them apart (`prompt_ids`, `output_ids`), so the stored side
    is their concatenation (found on the L4 smoke of 2026-12-06: comparing `output_ids` alone
    reported 0 of 32 matches, and the concatenation hashed equal for 32 of 32)."""
    items: dict[str, dict[str, Any]] = {}
    for item, ours in zip(item_ids, outputs, strict=True):
        path = Path(run_dir) / "samples" / item / "result.json"
        if not path.is_file():
            items[item] = {"status": "missing"}
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        stored = [int(t) for t in data.get("prompt_ids", [])] + [int(t) for t in data["output_ids"]]
        mine = [int(t) for t in ours]
        if stored == mine:
            items[item] = {"status": "match", "n_tokens": len(mine)}
            continue
        first = next(
            (j for j, (a, b) in enumerate(zip(stored, mine, strict=False)) if a != b),
            min(len(stored), len(mine)),
        )
        items[item] = {
            "status": "differ",
            "first_diff": first,
            "n_stored": len(stored),
            "n_ours": len(mine),
        }
    counts = [v["status"] for v in items.values()]
    return {
        "run_dir": str(run_dir),
        "n_items": len(items),
        "n_match": counts.count("match"),
        "n_differ": counts.count("differ"),
        "n_missing": counts.count("missing"),
        "items": items,
    }


# ---------------------------------------------------------------- the run


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _write_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(out_dir / "manifest.json")


def run_fwd_bench(
    inputs: BenchInputs,
    settings: Settings,
    out_dir: Path,
    *,
    load_model: Callable[[str], Any],
    describe: Callable[[str], dict[str, Any]] = default_describe,
    env: Callable[[], dict[str, Any]] = environment,
    set_impl: Callable[[Any, str], None] = set_lora_impl,
    read_impl: Callable[[Any], str] = lora_impl,
    telemetry: Callable[[], dict[str, Any]] | None = None,
    clocks: Callable[[], dict[str, Any]] | None = None,
    reference_run: Path | None = None,
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The whole bench (module doc). `load_model(key)` returns a Nemotron batch adapter
    (`.model`, `.decode`); it is called for `inputs.key`, then, after that model is released,
    for `inputs.base_key`. Returns the manifest (also written, provisionally from the start)."""
    from dllm_planners.bench.execute import seed_everything
    from dllm_planners.models.nemotron_lora import adapter_info

    settings.check()
    check_adapter_pairing(inputs.key, inputs.base_key, describe)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cuda = settings.device == "cuda"
    probe = telemetry if telemetry is not None else (gpu_state if cuda else dict)
    seed_everything(inputs.cell_seed)
    manifest: dict[str, Any] = {
        "command": "fwd-bench",
        "complete": False,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "finished_at": None,
        **env(),
        "runtime": runtime_info(clocks if clocks is not None else (gpu_clocks if cuda else dict)),
        "models": {
            inputs.key: describe(inputs.key),
            inputs.base_key: describe(inputs.base_key),
        },
        "spec": {"path": inputs.spec_path, "sha256": _sha256(inputs.spec_path)},
        "cell_id": inputs.cell_id,
        "batch": {
            "index": inputs.batch_index,
            "of": inputs.n_batches,
            "item_ids": inputs.item_ids,
            "seeds": inputs.seeds,
            "cell_seed": inputs.cell_seed,
            "prompt_lens": [len(p) for p in inputs.prompts],
        },
        "decode": {
            "max_new_tokens": inputs.max_new_tokens,
            "tau": inputs.tau,
            "conf_scale": inputs.conf_scale,
            "finished_rows": "keep",
            "decode_rows": "all",
            "reference_impl": REF_IMPL,
        },
        "settings": {**asdict(settings), "impls": list(settings.impls)},
        "args": args or {},
    }
    _write_manifest(out_dir, manifest)
    timing = CsvAppender(out_dir / "timing.csv", TIMING_FIELDS)
    try:
        _execute(
            inputs,
            settings,
            out_dir,
            manifest,
            timing,
            probe,
            load_model=load_model,
            set_impl=set_impl,
            read_impl=read_impl,
            reference_run=reference_run,
            adapter_info=adapter_info,
        )
    except BaseException as exc:
        manifest["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        manifest["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        _write_manifest(out_dir, manifest)
        raise
    manifest["complete"] = True
    manifest["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    _write_manifest(out_dir, manifest)
    return manifest


def _impl_order(settings: Settings, round_idx: int) -> tuple[str, ...]:
    """Odd rounds in `impls` order, even rounds reversed (drift: module doc)."""
    return settings.impls if round_idx % 2 == 1 else tuple(reversed(settings.impls))


def _execute(
    inputs: BenchInputs,
    settings: Settings,
    out_dir: Path,
    manifest: dict[str, Any],
    timing: CsvAppender,
    probe: Callable[[], dict[str, Any]],
    *,
    load_model: Callable[[str], Any],
    set_impl: Callable[[Any, str], None],
    read_impl: Callable[[Any], str],
    reference_run: Path | None,
    adapter_info: Callable[[Any], Any],
) -> None:
    adapter = load_model(inputs.key)
    model = adapter.model
    manifest["models"][inputs.key]["adapter_info"] = adapter_info(model)
    manifest["precision"] = model_precision(model)
    if read_impl(model) != REF_IMPL:
        set_impl(model, REF_IMPL)
    _write_manifest(out_dir, manifest)
    observer = Observer(inputs, settings, set_impl=set_impl, read_impl=read_impl)
    t0 = time.perf_counter()
    try:
        result = adapter.decode(
            [torch.tensor(p, device=model.device) for p in inputs.prompts],
            inputs.max_new_tokens,
            planner=inputs.planner_factory(),
            finished_rows="keep",
            record_steps=False,
            seeds=inputs.seeds,
            conf_scale=inputs.conf_scale,
            decode_rows="all",
            on_denoise=observer,
        )
    finally:  # keep the partial fidelity records of a decode that fails
        write_csv(out_dir / "decisions.csv", observer.decisions, DECISION_FIELDS)
        write_csv(out_dir / "compaction.csv", observer.compaction, DECISION_FIELDS)
    decode_s = time.perf_counter() - t0
    if read_impl(model) != REF_IMPL:
        raise RuntimeError("the observer left a LoRA impl other than peft-fp32 installed")
    write_csv(out_dir / "decisions_summary.csv", summarize(observer.decisions), SUMMARY_FIELDS)
    write_csv(out_dir / "compaction_summary.csv", summarize(observer.compaction), SUMMARY_FIELDS)
    snapshots = observer.snapshots
    outputs = [list(r.output_ids) for r in result.rows]
    manifest["precision"] = {**manifest["precision"], **observer.decode_info}
    manifest["reference"] = {
        "decode_wall_s_with_observer": round(decode_s, 3),
        "batch_fwd": result.batch_fwd,
        "denoise_forwards": observer.n_calls,
        "fidelity_states": observer.n_ok,
        "fidelity_attempted": observer.n_states,
        "fidelity_plan": observer.plan,
        "fidelity_states_by_block": {
            str(k): v for k, v in sorted(observer.states_by_block.items())
        },
        "fidelity_errors": observer.errors,
        "output_sha256": [hashlib.sha256(json.dumps(o).encode()).hexdigest() for o in outputs],
    }
    if reference_run is not None:
        manifest["reference_run"] = compare_reference_run(reference_run, inputs.item_ids, outputs)
    manifest["snapshots"] = [s.meta() for s in snapshots]
    manifest["ctx_not_reached"] = [
        t for t in settings.ctx if not any(t in s.targets for s in snapshots)
    ]
    _write_manifest(out_dir, manifest)
    del result, outputs

    for round_idx in range(1, settings.rounds + 1):
        for impl in _impl_order(settings, round_idx):
            try:
                if impl != REF_IMPL:
                    set_impl(model, impl)
                rows = time_model(
                    model,
                    snapshots,
                    settings,
                    model_key=inputs.key,
                    impl=impl,
                    round_idx=round_idx,
                    out_dir=out_dir,
                    profile_name=impl,
                    telemetry=probe,
                )
            finally:
                if impl != REF_IMPL:
                    set_impl(model, REF_IMPL)
            timing.append(rows)
    del adapter, model, observer
    _release()

    base = load_model(inputs.base_key)
    if NL.lora_layers(base.model):  # M0 must be the bare base: no LoRA layer in the denoising
        raise RuntimeError(
            f"the baseline {inputs.base_key} has LoRA layers; M0 timings must come from the "
            "model without an adapter"
        )
    manifest["models"][inputs.base_key]["precision"] = model_precision(base.model)
    for round_idx in range(1, settings.rounds + 1):
        timing.append(
            time_model(
                base.model,
                snapshots,
                settings,
                model_key=inputs.base_key,
                impl=BASE_IMPL,
                round_idx=round_idx,
                out_dir=out_dir,
                profile_name="m0",
                telemetry=probe,
            )
        )
    del base
    _release()


# ---------------------------------------------------------------- CLI


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(",") if x.strip())


def build_parser() -> Any:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--model", required=True, help="adapter key (e.g. ...-ft-m2)")
    p.add_argument("--base-model", required=True, help="base key, timed as M0")
    p.add_argument("--impls", default=",".join(LORA_IMPLS))
    p.add_argument("--batch-sizes", default="1,2,4,8,16,32")
    p.add_argument("--ctx", default="150,450")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--fidelity-every", type=int, default=4)
    p.add_argument("--fidelity-max", type=int, default=40)
    p.add_argument("--batch-index", type=int, default=0)
    p.add_argument("--reference-run", type=Path, default=None)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--out", required=True, type=Path)
    return p


def default_load_model(key: str, spec_path: Path, device: str) -> Any:
    """The bench's batch loader for `key`'s batched cell (adapter attached and fingerprint
    checked for an adapter key), on `device`."""
    from dllm_planners.bench.spec import expand, load_spec
    from dllm_planners.models.registry import get_entry
    from dllm_planners.runs import PROFILES, resolve_dtype

    cell = _batched_cell(expand(load_spec(spec_path)), key)
    cfg = cell.run_config
    profile = PROFILES[key]
    kwargs = profile.batch_loader_kwargs(cfg)
    adapter, _tokenizer = profile.batch_loader(
        get_entry(key), resolve_dtype(cfg.dtype), device=device, **kwargs
    )
    return adapter


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required (GPU: human-run, ask first); --device cpu is for tests")
    settings = Settings(
        impls=tuple(x for x in args.impls.split(",") if x),
        batch_sizes=_ints(args.batch_sizes),
        ctx=_ints(args.ctx),
        warmup=args.warmup,
        repeats=args.repeats,
        rounds=args.rounds,
        fidelity_every=args.fidelity_every,
        fidelity_max=args.fidelity_max,
        profile=args.profile,
        device=args.device,
    )
    settings.check()  # before any load
    inputs = bench_inputs(args.spec, args.model, args.base_model, batch_index=args.batch_index)
    run_fwd_bench(
        inputs,
        settings,
        args.out,
        load_model=lambda key: default_load_model(key, args.spec, args.device),
        reference_run=args.reference_run,
        args={k: str(v) for k, v in vars(args).items()},
    )
    print(f"wrote {args.out}")
    return 0
