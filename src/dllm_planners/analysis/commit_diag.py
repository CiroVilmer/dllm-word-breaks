"""Mechanism diagnostics of the Spanish fine-tune of Nemotron-Labs-Diffusion-3B (design
`vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`, §6.3 D1 and
§6.2 D2b), plus the timing loop of `scripts/ft_diagnostics.py timing` (§6, seconds per sample).

**D1, PARD commits from stored traces.** A *commit* is one decode-role step of a PARD
(`threshold-prefix`) decode: the positions it reveals at once. The step rows are read with their
on-disk names (`trace/io.write_sample`, one `StepRecord` per line): `role`, `block` (the absolute
start of the block), `cand` (the step's masked candidates, ascending), `conf` (aligned with
`cand`: the softmax probability of the argmax over the full vocabulary, under the run's
`conf_scale`), `chosen` (absolute positions, prompt included), `tok` and `why` (both aligned with
`chosen`). Prefill and commit-role rows are the causal passes' forced reveals of each block's
slot 0, not PARD decisions, so they are not commits.
- positions are made output-relative by subtracting the prompt length (`len(prompt_ids)` of
  result.json; batched rows are already row-local, without the left padding);
- a commit is cut at the first EOS of `output_ids` (the EOS itself is kept; later positions are
  dropped, and a commit left empty is dropped);
- `frontier` is the step's first masked slot relative to its block (`min(cand) - block`), and
  `frontier_conf` that slot's `conf`;
- the forced-leftmost rate is the fraction of commits whose `why` contains `forced_leftmost`
  (`ThresholdPrefix`, `decoding/planners/count.py`: nothing above tau, the leftmost is revealed).

**D1, agreement with the AR mode.** `ar_mode_argmax` runs one causal pass of a model in AR mode
(the remote `ar_generate` call path: `model.encoder` with the diffusion flag off, then
`model.diffusion_head`) over prompt + output, so its argmax at output position i is what the AR
mode would fix after the output's own prefix [:i]. PARD never re-masks, so at a commit every
position before its frontier already holds the output's token: the AR argmax at the frontier is
taken on the same prefix PARD saw. A commit's `ar_prefix` is its number of leading positions
equal to that argmax; it disagrees when `ar_prefix` is shorter than the commit. The agreement is
also split by frontier: f = 1 (where PARD opens every block) against the later ones.

**D2b, argmax of two adapters on fixed PARD states.** From validation examples (Task 4's
`TrainExample`s), `pard_canvases` draws, per (example, block), a frontier f uniform in {1..31}
from `training.masks.block_generator(seed, D2B_EPOCH, example id, block, "frontier")` (epoch
`D2B_EPOCH` = -1, a key no training draw uses: the trainer's fixed validation (`VAL_SEED` 0,
`VAL_EPOCH` -1) draws on the same key for the same examples, but validation never trains, so
nothing leaks into the adapters) and masks the supervised slots >= f (never slot 0,
never past the first EOS, as `training.layout.pack_batch`'s `loss_ok`); blocks with no such slot
give no canvas. `pard_canvases` picks n of them by `SELECTION_RULE` (seeded, stratified by the
example's `source`). `canvas_argmax` builds the canvas with `pack_batch`, runs the teacher pass
(adapter off, causal: the cache of the clean prefix) and the student block forward (adapter on)
of `training.passes`, and takes the argmax at the masked slots. Both models see the same canvases
in the same batches. A positive rescaling of the logits never moves an argmax (D2), so every
masked slot where the two argmaxes differ is a change that a confidence scale cannot reproduce.

**Timing.** `time_models` loads each model outside the timer, runs one untimed warm-up batch
(the first frozen batch), then times every frozen batch as `sync(); t0 = clock(); decode;
sync(); t1 = clock()`, the protocol of `speed/dllm.py`, and records one elapsed time and sample
count per batch. The same batch list is used for every model. `time_configs` does the same over
configurations (model key x LoRA implementation x batch policy) in round-trip order over several
passes: consecutive configs of one key share a load, the LoRA implementation is switched in place,
and a warm-up batch runs after every load and every change of implementation or policy.

The functions here run on CPU in the tests (stub and tiny models); on the real weights they are
GPU work (`scripts/ft_diagnostics.py`), human-run.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from dllm_planners.decoding.types import ROLE_DECODE
from dllm_planners.models.nemotron import BLOCK, MASK_ID, PAD_ID, STOP_ID, diffusion_mode
from dllm_planners.trace import io as trace_io

FORCED_LEFTMOST = "forced_leftmost"
D2B_EPOCH = -1  # the epoch key of D2b's frontier draws: no training draw uses it (validation does)
F1 = "f1"
LATER = "later"


# ---------------------------------------------------------------- D1: commits


@dataclass(frozen=True)
class Commit:
    block: int  # output-relative block index
    frontier: int  # first masked slot of the block at this step, relative to the block
    positions: tuple[int, ...]  # output-relative, ascending, cut at the first EOS
    tokens: tuple[int, ...]
    reasons: tuple[str, ...]  # the step's `why`, aligned with `positions`
    frontier_conf: float  # `conf` of the frontier slot (full-vocabulary softmax of the argmax)


def _field(step: Any, name: str) -> Any:
    return step[name] if isinstance(step, Mapping) else getattr(step, name)


def eos_cut(output_ids: Sequence[int], eos_id: int = STOP_ID) -> int:
    """The number of output positions a commit may keep: up to and including the first EOS."""
    output = list(output_ids)
    return output.index(eos_id) + 1 if eos_id in output else len(output)


def commits(
    steps: Sequence[Any],
    prompt_len: int,
    output_ids: Sequence[int],
    *,
    eos_id: int = STOP_ID,
    block_size: int = BLOCK,
) -> list[Commit]:
    """The PARD commits of one sample, in decode order (see the module doc). `steps` are the
    steps.jsonl rows (dicts) or `StepRecord`s; `output_ids` the generated ids of result.json.
    Raises ValueError when a kept token differs from `output_ids` (a trace that does not belong
    to this output, or a wrong `prompt_len`) or a chosen position is not a candidate."""
    limit = eos_cut(output_ids, eos_id)
    out: list[Commit] = []
    for step in steps:
        if _field(step, "role") != ROLE_DECODE:
            continue
        cand = list(_field(step, "cand"))
        conf = list(_field(step, "conf"))
        chosen = list(_field(step, "chosen"))
        tok = list(_field(step, "tok"))
        why = list(_field(step, "why"))
        block_abs = _field(step, "block")
        if not cand or not chosen or block_abs is None:
            raise ValueError(f"decode step without candidates, reveals or block: {step!r}")
        if not set(chosen) <= set(cand):
            raise ValueError(f"chosen positions {chosen} are not all candidates {cand}")
        first = cand.index(min(cand))
        kept = sorted(
            (pos - prompt_len, t, w)
            for pos, t, w in zip(chosen, tok, why, strict=True)
            if 0 <= pos - prompt_len < limit
        )
        if not kept:
            continue
        for pos, t, _w in kept:
            if output_ids[pos] != t:
                raise ValueError(
                    f"trace token {t} at output position {pos} is not the output's "
                    f"{output_ids[pos]} (wrong prompt_len, or another sample's trace?)"
                )
        out.append(
            Commit(
                block=(block_abs - prompt_len) // block_size,
                frontier=min(cand) - block_abs,
                positions=tuple(k[0] for k in kept),
                tokens=tuple(k[1] for k in kept),
                reasons=tuple(k[2] for k in kept),
                frontier_conf=float(conf[first]),
            )
        )
    return out


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


@dataclass(frozen=True)
class CommitStats:
    n_decode_steps: int  # commits counted (decode steps with a position before the EOS cut)
    mean_commit_len: float | None
    forced_leftmost_rate: float | None
    frontier_freq: dict[int, float]  # frontier -> fraction of commits
    mean_frontier_conf: float | None = None
    frontier_conf: dict[int, float] | None = None  # frontier -> mean frontier conf


def commit_stats(commit_list: Sequence[Commit]) -> CommitStats:
    """Pooled over `commit_list` (one sample, or every sample of a run). Means are None when
    there is no commit."""
    n = len(commit_list)
    by_f: dict[int, list[float]] = {}
    for c in commit_list:
        by_f.setdefault(c.frontier, []).append(c.frontier_conf)
    return CommitStats(
        n_decode_steps=n,
        mean_commit_len=_mean([len(c.positions) for c in commit_list]),
        forced_leftmost_rate=_mean([float(FORCED_LEFTMOST in c.reasons) for c in commit_list]),
        frontier_freq={f: len(v) / n for f, v in sorted(by_f.items())},
        mean_frontier_conf=_mean([c.frontier_conf for c in commit_list]),
        frontier_conf={f: sum(v) / len(v) for f, v in sorted(by_f.items())},
    )


# ---------------------------------------------------------------- D1: agreement with AR


def ar_prefix_len(commit: Commit, ar_argmax: Sequence[int]) -> int:
    """Leading positions of `commit` whose token is the AR-mode argmax there."""
    if commit.positions and commit.positions[-1] >= len(ar_argmax):
        raise ValueError(
            f"the AR argmax covers {len(ar_argmax)} output positions; the commit reaches "
            f"{commit.positions[-1]}"
        )
    n = 0
    for pos, tok in zip(commit.positions, commit.tokens, strict=True):
        if ar_argmax[pos] != tok:
            break
        n += 1
    return n


@dataclass(frozen=True)
class AgreeStats:
    n_commits: int
    frac_disagree: float | None
    mean_ar_prefix: float | None
    by_frontier: dict[str, dict[str, Any]]  # "f1" / "later" -> {n, frac_disagree, mean_ar_prefix}


def _agree(pairs: Sequence[tuple[Commit, int]]) -> dict[str, Any]:
    return {
        "n": len(pairs),
        "frac_disagree": _mean([float(p < len(c.positions)) for c, p in pairs]),
        "mean_ar_prefix": _mean([float(p) for _c, p in pairs]),
    }


def agreement_from_prefixes(pairs: Sequence[tuple[Commit, int]]) -> AgreeStats:
    """`AgreeStats` of (commit, ar_prefix) pairs: pools commits of several samples, each scored
    against its own sample's AR argmax."""
    whole = _agree(pairs)
    return AgreeStats(
        n_commits=whole["n"],
        frac_disagree=whole["frac_disagree"],
        mean_ar_prefix=whole["mean_ar_prefix"],
        by_frontier={
            F1: _agree([(c, p) for c, p in pairs if c.frontier == 1]),
            LATER: _agree([(c, p) for c, p in pairs if c.frontier != 1]),
        },
    )


def ar_agreement(commit_list: Sequence[Commit], ar_argmax: Sequence[int]) -> AgreeStats:
    """Agreement of one sample's commits with its AR-mode argmax (output-relative)."""
    return agreement_from_prefixes([(c, ar_prefix_len(c, ar_argmax)) for c in commit_list])


def _device(model: Any) -> torch.device:
    device = getattr(model, "device", None)
    if isinstance(device, torch.device):
        return device
    return next(model.parameters()).device


@torch.no_grad()
def ar_mode_argmax(model: Any, prompt_ids: Sequence[int], output_ids: Sequence[int]) -> list[int]:
    """One causal pass in AR mode over prompt + output (the remote `ar_generate` calls, as
    `models/nemotron_ar.NemotronARAdapter`; the diffusion flag off and any adapter off through
    `diffusion_mode`). Returns, per output position i, the argmax of the logit at absolute
    position len(prompt) + i - 1, the AR mode's next token after prompt + output[:i]."""
    from transformers import DynamicCache

    p, n = len(prompt_ids), len(output_ids)
    if p < 1 or n < 1:
        raise ValueError("the AR pass needs a prompt and at least one output token")
    device = _device(model)
    ids = torch.tensor([list(prompt_ids) + list(output_ids)], dtype=torch.long, device=device)
    pos = torch.arange(p + n, device=device)
    with diffusion_mode(model, False):
        out = model.encoder(
            input_ids=ids,
            position_ids=pos.unsqueeze(0),
            past_key_values=DynamicCache(),
            use_cache=True,
            cache_position=pos,
        )
        # only the n logits that predict output positions go through the head
        logits = model.diffusion_head(out.last_hidden_state[:, p - 1 : p - 1 + n, :])
    return logits[0].argmax(dim=-1).tolist()


# ---------------------------------------------------------------- reading runs


@dataclass(frozen=True)
class Sample:
    sample_id: str
    prompt_ids: list[int]
    output_ids: list[int]
    steps: list[dict[str, Any]]


def load_samples(run_dir: Path) -> list[Sample]:
    """Every finished sample of a run directory (`samples/<sid>/result.json` exists), joined by
    sample id with its steps.jsonl, in sample id order."""
    out = []
    for result_path in sorted(Path(run_dir).glob("samples/*/result.json")):
        sample_dir = result_path.parent
        result = trace_io.read_result(sample_dir)
        if result["sample_id"] != sample_dir.name:
            raise ValueError(f"{sample_dir}: result.json is sample {result['sample_id']!r}")
        out.append(
            Sample(
                sample_id=result["sample_id"],
                prompt_ids=list(result["prompt_ids"]),
                output_ids=list(result["output_ids"]),
                steps=trace_io.read_steps(sample_dir),
            )
        )
    return out


# ---------------------------------------------------------------- D2b


class _Example(Protocol):
    id: str
    prompt_ids: list[int]
    target_ids: list[int]


SELECTION_RULE = (
    "pool: every (example, block) with a supervised slot >= its frontier, examples in file order, "
    "blocks in order; selection: per `source`, the pool's canvases in a random.Random("
    "'d2b|<seed>|<source>') shuffle, taken round-robin over the sources (sorted) until n, a "
    "source that runs out is skipped; the chosen canvases are returned in pool order"
)


@dataclass(frozen=True)
class Canvas:
    example_id: str
    block: int  # block index within the example's target
    frontier: int  # f in {1..31}
    slots: tuple[int, ...]  # masked slots of the block: supervised slots >= f
    source: str = ""  # the example's `source` (TrainExample), "" when it has none


def canvas_pool(examples: Sequence[_Example], seed: int, *, block: int = BLOCK) -> list[Canvas]:
    """Every PARD-state canvas of `examples` (see the module doc), in example then block order.
    The frontier of (example, block) depends only on (seed, example id, block)."""
    from dllm_planners.training.masks import block_generator

    out: list[Canvas] = []
    for ex in examples:
        eos_at = len(ex.target_ids) - 1  # Task 4: the target ends in its only EOS
        source = str(getattr(ex, "source", "") or "")
        for b in range(-(-len(ex.target_ids) // block)):
            gen = block_generator(seed, D2B_EPOCH, str(ex.id), b, "frontier")
            f = int(torch.randint(1, block, (), generator=gen))
            slots = tuple(k for k in range(f, block) if block * b + k <= eos_at)
            if slots:
                out.append(Canvas(str(ex.id), b, f, slots, source))
    return out


def pard_canvases(
    examples: Sequence[_Example], n_blocks: int | None, seed: int, *, block: int = BLOCK
) -> list[Canvas]:
    """`n_blocks` canvases of the pool (`None`: all of them), chosen by `SELECTION_RULE`: a
    seeded shuffle per source, round-robin across sources, so a val file sorted by id (every
    Bactrian-X id before every GSM8K-es id) still gives both sources and blocks spread over many
    examples. Raises ValueError when the pool holds fewer canvases."""
    import random

    pool = canvas_pool(examples, seed, block=block)
    if n_blocks is None:
        return pool
    if n_blocks < 1:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
    if n_blocks > len(pool):
        raise ValueError(f"the examples hold only {len(pool)} canvases; {n_blocks} were asked")
    by_source: dict[str, list[int]] = {}
    for i, c in enumerate(pool):
        by_source.setdefault(c.source, []).append(i)
    queues = []
    for source in sorted(by_source):
        order = list(by_source[source])
        random.Random(f"d2b|{int(seed)}|{source}").shuffle(order)
        queues.append(order)
    chosen: list[int] = []
    depth = 0
    while len(chosen) < n_blocks:
        for queue in queues:
            if depth < len(queue) and len(chosen) < n_blocks:
                chosen.append(queue[depth])
        depth += 1
    return [pool[i] for i in sorted(chosen)]


@torch.no_grad()
def canvas_argmax(
    model: Any,
    examples: Sequence[_Example],
    canvases: Sequence[Canvas],
    *,
    batch_size: int = 4,
    pad_id: int = PAD_ID,
    mask_id: int = MASK_ID,
    eos_id: int = STOP_ID,
) -> list[tuple[int, ...]]:
    """Per canvas, the model's argmax at its masked slots: teacher pass (adapter off) then the
    student block forward (adapter on), `training.passes`. The examples that hold a canvas are
    packed `batch_size` at a time, in the canvases' order, so two models given the same
    arguments see the same batches."""
    from dllm_planners.training.layout import pack_batch
    from dllm_planners.training.passes import student_block, teacher_pass

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    by_id = {str(ex.id): ex for ex in examples}
    order: list[str] = []
    for c in canvases:
        if c.example_id not in by_id:
            raise ValueError(f"canvas of unknown example {c.example_id!r}")
        if c.example_id not in order:
            order.append(c.example_id)
    result: list[tuple[int, ...] | None] = [None] * len(canvases)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            row = {eid: i for i, eid in enumerate(chunk)}
            batch = pack_batch(
                [by_id[eid] for eid in chunk], pad_id=pad_id, eos_id=eos_id, mask_id=mask_id
            )
            teacher = teacher_pass(model, batch)
            mine = [(j, c) for j, c in enumerate(canvases) if c.example_id in row]
            for b in sorted({c.block for _j, c in mine}):
                at_b = [(j, c) for j, c in mine if c.block == b]
                block_input = batch.canvas[:, b].clone()
                for _j, c in at_b:
                    block_input[row[c.example_id], list(c.slots)] = mask_id
                logits = student_block(model, batch, teacher, b, block_input)
                argmax = logits.argmax(dim=-1).cpu()
                for j, c in at_b:
                    result[j] = tuple(argmax[row[c.example_id], list(c.slots)].tolist())
            del teacher
    finally:
        model.train(was_training)
    missing = [j for j, r in enumerate(result) if r is None]
    if missing:  # every canvas's example is in some chunk, so this means a bug
        raise RuntimeError(f"canvases {missing[:5]} got no argmax")
    return [r for r in result if r is not None]


@dataclass(frozen=True)
class ArgmaxCompare:
    n_canvases: int
    n_masked: int
    n_disagree: int
    frac_disagree: float | None
    per_canvas: tuple[int, ...]  # disagreements per canvas


def compare_argmax(
    a: Sequence[Sequence[int]], b: Sequence[Sequence[int]], canvases: Sequence[Canvas]
) -> ArgmaxCompare:
    if not len(a) == len(b) == len(canvases):
        raise ValueError("one argmax tuple per canvas on each side")
    per = []
    for x, y, c in zip(a, b, canvases, strict=True):
        if not len(x) == len(y) == len(c.slots):
            raise ValueError(f"canvas {c}: argmax lengths {len(x)} and {len(y)}")
        per.append(sum(int(u != v) for u, v in zip(x, y, strict=True)))
    n_masked = sum(len(c.slots) for c in canvases)
    return ArgmaxCompare(
        n_canvases=len(canvases),
        n_masked=n_masked,
        n_disagree=sum(per),
        frac_disagree=sum(per) / n_masked if n_masked else None,
        per_canvas=tuple(per),
    )


def argmax_disagreement(
    model_a: Any,
    model_b: Any,
    examples: Sequence[_Example],
    canvases: Sequence[Canvas],
    *,
    batch_size: int = 4,
) -> ArgmaxCompare:
    """D2b's core on two models (each with its own adapter): the same canvases and batches for
    both, the fraction of masked slots where their argmaxes differ, with the count and n. The
    CLI loads one model at a time and calls `canvas_argmax` and `compare_argmax` itself."""
    a = canvas_argmax(model_a, examples, canvases, batch_size=batch_size)
    b = canvas_argmax(model_b, examples, canvases, batch_size=batch_size)
    return compare_argmax(a, b, canvases)


def check_val_sha256(val_path: Path, adapter_dir_a: Path, adapter_dir_b: Path) -> str:
    """Ruling R6: both adapters' `step.json` must record the same `val_sha256`, and it must be
    the sha256 of the bytes of `val_path`. Returns it; raises ValueError otherwise."""
    from dllm_planners.training.filter import sha256_file

    recorded = []
    for adapter_dir in (adapter_dir_a, adapter_dir_b):
        path = Path(adapter_dir) / "step.json"
        if not path.is_file():
            raise ValueError(f"{adapter_dir}: no step.json (the trainer writes one per checkpoint)")
        data = json.loads(path.read_text(encoding="utf-8"))
        sha = data.get("val_sha256") if isinstance(data, dict) else None
        if not isinstance(sha, str) or not sha:
            raise ValueError(f"{path}: no val_sha256")
        recorded.append(sha)
    if recorded[0] != recorded[1]:
        raise ValueError(
            f"the adapters were validated on different files: val_sha256 {recorded[0]} "
            f"({adapter_dir_a}) vs {recorded[1]} ({adapter_dir_b})"
        )
    found = sha256_file(val_path)
    if found != recorded[0]:
        raise ValueError(
            f"{val_path}: sha256 {found} is not the adapters' val_sha256 {recorded[0]}"
        )
    return found


# ---------------------------------------------------------------- timing


@dataclass(frozen=True)
class TimedBatch:
    model: str
    batch_index: int
    n_samples: int
    elapsed_s: float
    batch_sig: str  # sha256 of the batch's item ids, joined: equal composition across models


def batch_sig(batch: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(batch).encode("utf-8")).hexdigest()[:16]


def time_models(
    keys: Sequence[str],
    batches: Sequence[Sequence[str]],
    *,
    load: Callable[[str], Any],
    decode: Callable[[Any, str, Sequence[str]], Any],
    sync: Callable[[], None],
    clock: Callable[[], float],
    release: Callable[[], None] | None = None,
) -> list[TimedBatch]:
    """For each model key in order: `load(key)` (not timed), one untimed warm-up
    `decode(handle, key, batches[0])` (not recorded), then every batch in order, each timed as
    `sync(); t0 = clock(); decode(...); sync(); t1 = clock()`. Then the handle is dropped and
    `release()` called (e.g. gc and `torch.cuda.empty_cache`), before the next model loads, so
    two models are never resident together. The same `batches` for every model."""
    if not batches or any(not b for b in batches):
        raise ValueError("timing needs at least one batch, and no empty batch")
    rows: list[TimedBatch] = []
    for key in keys:
        handle = load(key)
        try:
            decode(handle, key, batches[0])  # warm-up: not timed, not recorded
            sync()
            for index, batch in enumerate(batches):
                sync()
                t0 = clock()
                decode(handle, key, batch)
                sync()
                t1 = clock()
                rows.append(TimedBatch(key, index, len(batch), t1 - t0, batch_sig(batch)))
        finally:
            del handle
            if release is not None:
                release()
    return rows


# ---------------------------------------------------------------- timing: configurations

DEFAULT_LORA_IMPL = "peft-fp32"
DECODE_ROWS = ("all", "active")
FINISHED_ROWS = ("keep", "drop")
CONFIG_WARMUP_RULE = (
    "one untimed batch (the first frozen batch) after every model load and after every change "
    "of lora_impl, decode_rows or finished_rows"
)


@dataclass(frozen=True)
class TimingConfig:
    """One timed configuration: a model key, the LoRA inference implementation installed on it
    (`models.nemotron_lora.set_lora_impl`) and the batch policy of the batched decoder."""

    model: str
    lora_impl: str = DEFAULT_LORA_IMPL
    decode_rows: str = "all"
    finished_rows: str = "keep"

    @property
    def config_id(self) -> str:
        return (
            f"{self.model},lora_impl={self.lora_impl},decode_rows={self.decode_rows},"
            f"finished_rows={self.finished_rows}"
        )

    @property
    def policy(self) -> tuple[str, str, str]:
        return (self.lora_impl, self.decode_rows, self.finished_rows)


@dataclass(frozen=True)
class TimedConfigBatch:
    pass_index: int  # 1-based; odd passes run the configs in order, even passes reversed
    config_id: str
    model: str
    lora_impl: str  # read back from the model after the switch, not the requested value
    decode_rows: str
    finished_rows: str
    batch_index: int
    n_samples: int
    elapsed_s: float
    batch_sig: str
    peak_mem_gib: float | None = None  # peak allocated memory during this batch (None: no CUDA)


def round_trip(configs: Sequence[TimingConfig], passes: int) -> list[list[TimingConfig]]:
    """The run order: pass p (1-based) runs `configs` in order when p is odd, reversed when even
    (A-B-C, C-B-A, A-B-C, ...). With an even number of passes every config sits at mirrored
    positions, so a drift over the job that is linear in time weighs on every config alike; with
    an odd number of passes it does not [hypothesis: the balance follows from the order by
    construction, the drift's linearity is not measured]."""
    if passes < 1:
        raise ValueError(f"passes must be >= 1, got {passes}")
    return [list(configs) if p % 2 else list(reversed(configs)) for p in range(1, passes + 1)]


def time_configs(
    configs: Sequence[TimingConfig],
    batches: Sequence[Sequence[str]],
    *,
    passes: int,
    load: Callable[[str], Any],
    decode: Callable[[Any, TimingConfig, Sequence[str]], Any],
    set_impl: Callable[[Any, str], None],
    read_impl: Callable[[Any], str],
    sync: Callable[[], None],
    clock: Callable[[], float],
    release: Callable[[], None] | None = None,
    on_batch: Callable[[TimedConfigBatch, Sequence[str], Any], None] | None = None,
    reset_peak: Callable[[], None] | None = None,
    read_peak: Callable[[], float | None] | None = None,
) -> list[TimedConfigBatch]:
    """Time every config on every batch, over `passes` passes in `round_trip` order.

    - Consecutive configs (also across a pass boundary) with the same model key share one
      `load(key)` (not timed). A new key first restores the loaded model to `peft-fp32`
      (`set_impl`), drops the handle and calls `release()`, so two models are never resident.
    - `set_impl(handle, impl)` switches the LoRA implementation in place when it differs from the
      current one, then `release()` runs (a switch can leave freed tensors in the allocator's
      cache; outside every timer); `read_impl(handle)` reads it back, and a mismatch is refused
      (ValueError).
    - One untimed warm-up `decode(handle, config, batches[0])` (not recorded) after every load and
      after every change of (lora_impl, decode_rows, finished_rows).
    - Each batch is timed as `time_models` does (`sync(); t0 = clock(); decode; sync(); t1 =
      clock()`); then `on_batch(row, batch, result)` runs outside the timer (e.g. to save the
      outputs). `reset_peak()` runs just before each timed batch's first `sync()` and
      `read_peak()` just after its last one (peak allocated memory of that batch, stored in the
      row; both outside the timed bracket). The same `batches` for every config and pass.
    - At the end (or on an error) the model is restored to `peft-fp32` and released."""
    if not configs:
        raise ValueError("timing needs at least one config")
    if not batches or any(not b for b in batches):
        raise ValueError("timing needs at least one batch, and no empty batch")
    ids = [c.config_id for c in configs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"a config is listed twice: {ids}")
    order = round_trip(configs, passes)
    rows: list[TimedConfigBatch] = []
    handle: Any = None
    key: str | None = None
    impl = DEFAULT_LORA_IMPL
    state: tuple[str, str, str] | None = None

    def drop() -> None:
        nonlocal handle, key, state
        if handle is None:
            return
        try:
            if impl != DEFAULT_LORA_IMPL:
                set_impl(handle, DEFAULT_LORA_IMPL)
        finally:
            handle, key, state = None, None, None
            if release is not None:
                release()

    try:
        for pass_index, pass_configs in enumerate(order, start=1):
            for cfg in pass_configs:
                if cfg.model != key:
                    drop()
                    handle = load(cfg.model)
                    key = cfg.model
                    impl = read_impl(handle)
                if cfg.lora_impl != impl:
                    set_impl(handle, cfg.lora_impl)
                    impl = cfg.lora_impl
                    if release is not None:
                        release()
                actual = read_impl(handle)
                if actual != cfg.lora_impl:
                    raise ValueError(
                        f"{cfg.config_id}: the model reports lora_impl {actual!r} after the switch"
                    )
                impl = actual
                if cfg.policy != state:  # a fresh load resets `state` to None
                    decode(handle, cfg, batches[0])  # warm-up: not timed, not recorded
                    sync()
                    state = cfg.policy
                for index, batch in enumerate(batches):
                    if reset_peak is not None:
                        reset_peak()
                    sync()
                    t0 = clock()
                    result = decode(handle, cfg, batch)
                    sync()
                    t1 = clock()
                    peak = read_peak() if read_peak is not None else None
                    row = TimedConfigBatch(
                        pass_index,
                        cfg.config_id,
                        cfg.model,
                        actual,
                        cfg.decode_rows,
                        cfg.finished_rows,
                        index,
                        len(batch),
                        t1 - t0,
                        batch_sig(batch),
                        peak,
                    )
                    rows.append(row)
                    if on_batch is not None:
                        on_batch(row, batch, result)
                    del result
    finally:
        drop()
    return rows


def item_records(batch_index: int, batch: Sequence[str], result: Any) -> list[dict[str, Any]]:
    """One JSON-ready line per item of a batched decode result (`BatchDecodeResult`: rows and
    stats in input order): output ids (prompt included, cut after the first stop), the prompt
    length, the stop reason, the row's NFE by role and tokens processed, and the batch-level
    forward counters (`RowStats`)."""
    if len(result.rows) != len(batch) or len(result.stats) != len(batch):
        raise ValueError(
            f"batch {batch_index}: {len(batch)} items but {len(result.rows)} rows and "
            f"{len(result.stats)} stats"
        )
    lines = []
    for item_id, row, stat in zip(batch, result.rows, result.stats, strict=True):
        lines.append(
            {
                "item_id": item_id,
                "batch_index": batch_index,
                "output_ids": [int(t) for t in row.output_ids],
                "prompt_len": int(row.prompt_len),
                "stopped_by": row.stopped_by,
                "nfe_by_role": dict(row.counters.nfe_by_role),
                "tokens_processed": int(row.counters.tokens_processed),
                "batch_fwd": int(stat.batch_fwd),
                "row_present_fwd": int(stat.row_present_fwd),
                "row_active_fwd": int(stat.row_active_fwd),
            }
        )
    return lines
