"""The LoRA trainer of the Spanish fine-tune (design §5.1 "Optimización", §9 S1; plan Task 7).

`train(cfg)` fine-tunes a fresh LoRA (r 32, alpha 64, dropout 0, the 7 linears of the encoder
layers; the same seeded init in both arms) on Nemotron-Labs-Diffusion-3B with arm M1 or M2 and
writes everything under `cfg.out_dir`:

- `manifest.json` (fresh start only): config, data sha256s, seed, horizon, regime, model and LoRA
  dtypes, the LoRA init hash, git, versions, machine. `sessions.jsonl`: one line per session.
- `log.jsonl`: one `train` record per optimizer update (loss, l_rand, l_pard, supervised tokens
  per branch, lr, `tokens` = real prompt + target tokens of the update's examples, `tokens_padded`
  = the same with the EOS padding to each micro-batch's longest target (it depends on how the
  update is grouped), tokens/s (of `tokens`), elapsed_s, peak memory, teacher_agree, the update's
  example ids and a hash of its random masks), `val` records, and `stop`, `resume` and
  `nonfinite` events.
- `ckpt-p25`, `ckpt-p50`, `ckpt-p75`, `ckpt-p100`: PEFT adapters (`save_embedding_layers=False`)
  with `step.json` = {step, horizon, arm, train_sha256, val_sha256}; each loads through
  `nemotron_lora.attach_adapter(..., require_step=True)`.
- `state/snap-<step:06d>-<n>/` and `state/LATEST` (the resumable snapshot, below).

**Horizon.** H = `max_steps`, else ceil(epochs · n_train / effective_batch) optimizer updates
(design §9 S1: H = ceil(3 × retained / 32)). The cosine schedule and its warmup
(ceil(warmup_frac·H) updates), the checkpoint fractions and the final validation all derive from
H; a resume refuses any change of H or of another training field. The sampler streams
consecutive seeded epoch permutations and takes exactly `effective_batch` sequences per update,
crossing epoch boundaries when needed: no update is partial, so no sequence weighs more in the
per-update loss reduction. Each example keeps the epoch of the permutation it came from, which
keys its draws (Task 5); a micro-batch that straddles two epochs draws each row with its own.

**Update loop** (design §5.1, "la reducción se define sobre una actualización"): pack the update's
examples into micro-batches, draw every keyed draw (Task 5) and `count_update` the whole update
first; then per micro-batch run the teacher pass once and, for each block with a supervised slot,
the student forward and the backward of its `block_contribution`, the teacher cache a constant.
The gradient summed over the update is the gradient of L_M1 or L_M2 however the update is split.

**Validation** at step 0, every `val_every` updates and the final update, on at most `val_max`
val examples chosen by `select_val_examples`: a VAL_SEED-seeded shuffle per `source`, round-robin
across sources (as `analysis/commit_diag.pard_canvases` does), because the val file sorted by id
puts every Bactrian-X id before every GSM8K-es id and the first `val_max` by id would be almost
only general prompts. The selection depends on the val file, `val_max` and VAL_SEED only, so it is
the same in both arms; its per-source counts go to the manifest and to every `val` record. The
fixed-support measure is the full-vocabulary CE of the student on the masked slots of M1 draws
keyed by (VAL_SEED, VAL_EPOCH): the same positions in both arms and at every validation,
whatever the model does. M2's native loss (its active set moves with the
student) and the mean active-prefix length are recorded beside it, in both arms.

**Snapshots** (resume). Each snapshot is written into a new directory `state/snap-<step>-<n>`
(adapter, optimizer, scheduler, sampler, RNG states, and `state.json` last), then published by
`os.replace` of the small file `state/LATEST`; older directories are pruned only after that. A
crash at any point leaves LATEST naming a complete snapshot. Snapshots are written every
`save_every` updates, at the final update, and when a stop is requested (the stop `Event`, which
the CLI's SIGTERM handler sets, or the `stop_at` deadline): the stop is checked at every
micro-batch boundary; the partial accumulation is dropped and the state at the start of the
current update (the last completed step) is saved. A step-0 snapshot (after the step-0
validation, so it holds `val_fixed_start`) makes a run killed before its first periodic snapshot
resumable. The random draws are keyed and need no state;
the python, numpy, torch CPU and CUDA RNGs are restored anyway.

**A stop during a validation** (step 0 included) is checked at the validation's micro-batch
boundaries, with the same flag and clock as the update loop: the validation is abandoned (it
writes no `val` record and consumes no RNG), the snapshot of the last completed step is published
with `pending_validation: true`, and the run exits with the graceful-stop code. A resume runs that
pending step's post-update (the validation, the checkpoints of that step, a snapshot) before its
next update, so its logs and weights equal an uninterrupted run's. Without this, a stop that
arrives during a long validation would wait for it to end, and a stop during the step-0
validation would leave no resumable run.

**Data checks** (before the model loads): both splits non-empty, every example's `split` equal to
its file's, no example id in both files, and the val file is not the train file (path or sha256).

**Failure flags.** `nonfinite`: a NaN or inf block loss or gradient stops the run at once, before
the optimizer step; a NaN or inf validation value (fixed-support CE or M2's native loss) stops it
too. `diverged`: not (final fixed-support value <= the step-0 one) (S1's rule; a NaN never reads
as "not diverged").

**Gradient clip** (Ciro, 2026-12-03). Before each optimizer step the total L2 norm of the LoRA
gradients is taken; a non-finite norm is the `nonfinite` stop (a NaN or inf loss or gradient, as
before). Otherwise, when `max_grad_norm` is set (default 1.0, `None` = no clip), the gradients are
clipped with `torch.nn.utils.clip_grad_norm_`. Each `train` record carries `grad_norm` (before the
clip) and `grad_clipped`; the manifest regime records `grad_clip` = {max_norm, norm_type 2} or
None. `max_grad_norm` is a training field: a resume cannot change it.

Tested on the tiny real-code model on CPU in fp32 (tests/oracle/test_ft_trainer_tiny.py), where
resumed and uninterrupted runs give bit-identical adapters [measured:
`test_resume_matches_uninterrupted_same_horizon`, CPU fp32, tiny random-weight model; not reviewed
by a human]. On CUDA in bf16 bit-identity is not expected [hypothesis: non-deterministic kernels];
the S1 smoke compares them.

**Resume provenance.** `sessions.jsonl` records per session the torch, transformers and peft
versions, the GPU name and the node. A resume refuses a changed model key, pinned revision or
dtype; a changed package version or GPU only warns and is recorded in the `resume` log record
(`provenance_changes`). A `manifest.json` without `state/LATEST` means a run killed (not
gracefully stopped) during the step-0 validation (nothing trained): a fresh start and a resume
both say so and refuse.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dllm_planners.models.nemotron import BLOCK, MASK_ID, PAD_ID, STOP_ID
from dllm_planners.models.nemotron_lora import (
    LORA_TARGETS,
    cache_lora_layers,
    import_peft,
    lora_layers,
)
from dllm_planners.training.filter import TrainExample, read_train, sha256_file
from dllm_planners.training.layout import Batch, pack_batch
from dllm_planners.training.losses import block_contribution, block_terms
from dllm_planners.training.masks import ARMS, Draws, count_update, draw, student_input
from dllm_planners.training.passes import assert_no_stock_checkpointing, student_block, teacher_pass

MODEL_KEY = "nemotron-labs-diffusion-3b"
VAL_SEED = 0  # the fixed-support validation draws: identical for every arm and training seed
VAL_EPOCH = -1  # never a training epoch
WEIGHT_DECAY = 0.0  # not fixed by the design; decision of this task, pending human review
EXIT_STOPPED = 3
EXIT_NONFINITE = 4
_HHMM = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
# fields a resume may change; every other field must match the snapshot (data by sha256)
_FREE_FIELDS = ("data", "val_data", "out_dir", "stop_at", "resume")


@dataclass(frozen=True)
class TrainConfig:
    arm: str
    data: Path
    out_dir: Path
    val_data: Path | None = None  # default: the sibling val-<tag>.jsonl of train-<tag>.jsonl
    lr: float = 1e-4
    warmup_frac: float = 0.03
    epochs: int = 3
    max_steps: int | None = None  # when set, the horizon in optimizer updates
    micro_batch: int = 4
    effective_batch: int = 32
    max_len: int = 1024
    rho: float = 0.5
    topk: int = 200
    lk_temp: float = 3.0
    eta: float = 0.5
    lora_r: int = 32
    lora_alpha: int = 64
    seed: int = 0
    ckpt_fracs: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    save_every: int = 50
    val_every: int = 100
    val_max: int = 256
    stop_at: str | None = None  # HH:MM local time: a graceful stop before the lab cut
    resume: bool = False
    max_grad_norm: float | None = 1.0  # L2 clip of the LoRA gradients per update; None = no clip


@dataclass(frozen=True)
class TrainSummary:
    steps: int  # completed optimizer updates
    horizon: int
    final_ckpt: Path | None
    val_fixed_start: float | None
    val_fixed_end: float | None
    diverged: bool
    nonfinite: bool
    stopped: bool = False  # a requested stop (SIGTERM or stop_at) saved a snapshot


@dataclass
class TrainHooks:
    """Seams for tests and other callers. `model_factory()` returns the bare base model (default:
    the registry's base NLD in bf16 on CUDA); `now()` is the clock of `stop_at`; `on_micro(update,
    micro)` runs before each micro-batch's stop check (update is 1-based, micro 0-based);
    `on_start(wrapper)` gets the PEFT wrapper once the adapter and optimizer are set up;
    `on_val_micro(step, micro)` runs before each validation micro-batch's stop check (step is the
    validation's step, 0 for the step-0 validation, micro 0-based)."""

    model_factory: Callable[[], Any] | None = None
    now: Callable[[], datetime] | None = None
    on_micro: Callable[[int, int], None] | None = None
    on_start: Callable[[Any], None] | None = None
    on_val_micro: Callable[[int, int], None] | None = None


# ---------------------------------------------------------------- small pure helpers


def horizon(*, n_train: int, cfg: TrainConfig) -> int:
    """H = `max_steps`, else ceil(epochs · n_train / effective_batch). An empty training split is
    refused before either branch: the sampler of an empty split never fills an update."""
    if n_train < 1:
        raise ValueError("the training split is empty (no training examples)")
    if cfg.max_steps is not None:
        if cfg.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {cfg.max_steps}")
        return int(cfg.max_steps)
    return math.ceil(int(cfg.epochs) * n_train / cfg.effective_batch)


def warmup_steps(cfg: TrainConfig, h: int) -> int:
    return math.ceil(cfg.warmup_frac * h)


def checkpoint_steps(cfg: TrainConfig, h: int) -> dict[str, int]:
    """`{"ckpt-p25": step, ...}`: step = ceil(frac · H), at least 1."""
    out = {}
    for frac in cfg.ckpt_fracs:
        if not 0.0 < frac <= 1.0:
            raise ValueError(f"checkpoint fractions must be in (0, 1], got {frac}")
        out[f"ckpt-p{round(frac * 100)}"] = max(1, math.ceil(frac * h - 1e-9))
    return out


def next_deadline(hhmm: str, now: datetime) -> datetime:
    """The first time HH:MM strictly after `now` (today or tomorrow), so a session started in the
    evening with `stop_at` 06:50 stops the next morning."""
    m = _HHMM.match(hhmm or "")
    if not m:
        raise ValueError(f"stop_at must be HH:MM (00:00-23:59), got {hhmm!r}")
    at = now.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=0, microsecond=0)
    return at if at > now else at + timedelta(days=1)


def _check_cfg(cfg: TrainConfig) -> None:
    if cfg.arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {cfg.arm!r}")
    for name in ("micro_batch", "effective_batch", "max_len", "epochs", "save_every"):
        if int(getattr(cfg, name)) < 1:
            raise ValueError(f"{name} must be >= 1")
    for name in ("val_every", "val_max", "lora_r", "lora_alpha"):
        if int(getattr(cfg, name)) < 1:
            raise ValueError(f"{name} must be >= 1")
    if cfg.max_grad_norm is not None and not (
        math.isfinite(cfg.max_grad_norm) and cfg.max_grad_norm > 0
    ):
        raise ValueError(
            f"max_grad_norm must be a finite number > 0 or None, got {cfg.max_grad_norm}"
        )
    if cfg.stop_at is not None:
        next_deadline(cfg.stop_at, datetime(2000, 1, 1))


def _sibling_val(train_path: Path) -> Path:
    if not train_path.name.startswith("train-"):
        raise ValueError(f"{train_path}: name it train-<tag>.jsonl or pass val_data")
    return train_path.with_name("val-" + train_path.name[len("train-") :])


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, tuple | list):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    return obj


def _cfg_dict(cfg: TrainConfig) -> dict[str, Any]:
    return _jsonable(asdict(cfg))


def _run_fields(cfg: TrainConfig) -> dict[str, Any]:
    return {k: v for k, v in _cfg_dict(cfg).items() if k not in _FREE_FIELDS}


def _sha_tensors(named: Sequence[tuple[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for name, t in sorted(named, key=lambda x: x[0]):
        h.update(name.encode())
        h.update(t.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- sampler and RNG


class Sampler:
    """A stream of consecutive seeded per-epoch permutations of the training examples, cut into
    updates of exactly `effective_batch` sequences (an update crosses an epoch boundary when
    needed). A permutation is keyed by (seed, epoch) only, so both arms see the same order.
    State: the current epoch, its permutation and the cursor in it."""

    def __init__(self, n: int, seed: int, effective_batch: int) -> None:
        self.n, self.seed, self.eb = n, seed, effective_batch
        self.epoch, self.perm, self.cursor = 0, self._perm(0), 0

    def _perm(self, epoch: int) -> list[int]:
        key = f"{int(self.seed)}|{int(epoch)}|order".encode()
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)
        return torch.randperm(self.n, generator=torch.Generator().manual_seed(value)).tolist()

    def next_update(self) -> list[tuple[int, int]]:
        """`effective_batch` pairs (epoch, example index), in stream order."""
        out: list[tuple[int, int]] = []
        while len(out) < self.eb:
            if self.cursor >= self.n:
                self.epoch += 1
                self.perm, self.cursor = self._perm(self.epoch), 0
            take = self.perm[self.cursor : self.cursor + self.eb - len(out)]
            out.extend((self.epoch, i) for i in take)
            self.cursor += len(take)
        return out

    def state(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "perm": list(self.perm), "cursor": self.cursor}

    def load(self, state: dict[str, Any]) -> None:
        perm = [int(i) for i in state["perm"]]
        if sorted(perm) != list(range(self.n)):
            raise ValueError("the snapshot's permutation does not fit the training set")
        self.epoch, self.perm, self.cursor = int(state["epoch"]), perm, int(state["cursor"])


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def _capture(sampler: Sampler) -> dict[str, Any]:
    """The sampler and every RNG state, now (the start of the next update)."""
    py = random.getstate()
    nps = np.random.get_state()
    return {
        "sampler": sampler.state(),
        "python": [py[0], list(py[1]), py[2]],
        "numpy": [nps[0], nps[1].tolist(), int(nps[2]), int(nps[3]), float(nps[4])],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(snap: Path) -> None:
    rng = json.loads((snap / "rng.json").read_text("utf-8"))
    py = rng["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    nps = rng["numpy"]
    np.random.set_state((nps[0], np.array(nps[1], dtype=np.uint32), nps[2], nps[3], nps[4]))
    tensors = torch.load(snap / "rng.pt", weights_only=True)
    torch.set_rng_state(tensors["torch"])
    if tensors["cuda"]:
        if not torch.cuda.is_available() or torch.cuda.device_count() != len(tensors["cuda"]):
            raise RuntimeError("the snapshot holds CUDA RNG states for another device count")
        torch.cuda.set_rng_state_all(tensors["cuda"])


# ---------------------------------------------------------------- files


def _fsync_file(path: Path) -> None:
    with open(path, "r+b") as fh:
        os.fsync(fh.fileno())


def _fsync_dir(path: Path) -> None:
    if os.name != "posix":  # Windows cannot open a directory for fsync
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            _fsync_file(path)
    for path in sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True):
        _fsync_dir(path)
    _fsync_dir(root)


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=1) + "\n", "utf-8")


def _write_state_json(snap: Path, state: dict[str, Any]) -> None:
    """Written last into a snapshot directory: its presence marks the directory complete."""
    _write_json(snap / "state.json", state)
    _fsync_file(snap / "state.json")
    _fsync_dir(snap)


def _publish_latest(state_dir: Path, name: str) -> None:
    """Point `state/LATEST` at `name` with one atomic `os.replace` of a small file."""
    tmp = state_dir / f"LATEST.tmp-{os.getpid()}"
    tmp.write_text(name + "\n", "utf-8")
    _fsync_file(tmp)
    os.replace(tmp, state_dir / "LATEST")
    _fsync_dir(state_dir)


def _new_dir(parent: Path, stem: str) -> Path:
    """A new directory `<stem>-<n>` (n the first free integer); never reuses an existing one."""
    n = 0
    while True:
        path = parent / f"{stem}-{n}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            n += 1


def _prune(state_dir: Path, keep: str) -> None:
    for path in state_dir.iterdir():
        if path.is_dir() and path.name.startswith("snap-") and path.name != keep:
            shutil.rmtree(path)
        elif path.is_file() and path.name.startswith("LATEST.tmp-"):
            path.unlink()


def _killed_before_step0(out_dir: Path) -> str:
    """What a `manifest.json` without `state/LATEST` means: the run was killed during the step-0
    validation, before its first snapshot, so nothing was trained."""
    return (
        f"{out_dir} holds a manifest.json but no state/LATEST: a previous run was killed before "
        "its step-0 snapshot (during the step-0 validation), so nothing was trained; delete the "
        "directory and start again"
    )


def _read_latest(out_dir: Path) -> tuple[Path, dict[str, Any]]:
    latest = out_dir / "state" / "LATEST"
    if not latest.is_file():
        detail = (
            _killed_before_step0(out_dir)
            if (out_dir / "manifest.json").is_file()
            else "no snapshot to resume"
        )
        raise FileNotFoundError(f"{latest} does not exist: {detail}")
    name = latest.read_text("utf-8").strip()
    snap = out_dir / "state" / name
    if not (snap / "state.json").is_file():
        raise RuntimeError(f"{latest} names {name!r}, which is not a complete snapshot")
    state = json.loads((snap / "state.json").read_text("utf-8"))
    if state.get("name") != name:
        raise RuntimeError(f"{snap}/state.json names {state.get('name')!r}, not {name!r}")
    return snap, state


class _Log:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(_jsonable(record), ensure_ascii=False, sort_keys=True) + "\n")

    def truncate_after(self, step: int, *, redo_val_at: int | None = None) -> None:
        """Drop the train and val records past `step` (work a resume will redo), and the val
        record at `redo_val_at` (the validation a snapshot marked pending: a resume that is killed
        after logging it must not log it twice). An unparsable LAST line (torn by a kill
        mid-write) is dropped; an unparsable line anywhere else is an error (ValueError)."""
        if not self.path.is_file():
            return
        lines = self.path.read_text("utf-8").splitlines()
        keep = []
        for lineno, line in enumerate(lines, start=1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as err:
                if lineno == len(lines):
                    break  # a torn final record
                raise ValueError(f"{self.path}:{lineno}: unparsable log line: {err}") from err
            if rec.get("kind") in ("train", "val") and int(rec.get("step", 0)) > step:
                continue
            if rec.get("kind") == "val" and int(rec.get("step", 0)) == redo_val_at:
                continue
            keep.append(line)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(x + "\n" for x in keep))
        os.replace(tmp, self.path)


# ---------------------------------------------------------------- model


def default_model_factory() -> Any:
    """The registry's base NLD (pinned revision) in bf16 on CUDA, through the harness loader."""
    from dllm_planners.models.nemotron import load_nemotron
    from dllm_planners.models.registry import get_entry

    if not torch.cuda.is_available():
        raise RuntimeError("training loads the model in bf16 on CUDA; no CUDA device found")
    model, _tokenizer = load_nemotron(get_entry(MODEL_KEY), torch.bfloat16, device="cuda")
    return model


def _lora_config(cfg: TrainConfig) -> Any:
    peft = import_peft()
    return peft.LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        target_modules=list(LORA_TARGETS),
        bias="none",
    )


def _check_lora_scope(wrapper: Any) -> None:
    ids = {id(m) for m in lora_layers(wrapper)}
    names = [n for n, m in wrapper.get_base_model().named_modules() if id(m) in ids]
    outside = [n for n in names if not n.startswith("encoder.layers.")]
    if not names or outside:
        raise RuntimeError(f"LoRA layers outside the encoder layers: {outside[:3]}")


# ---------------------------------------------------------------- validation


@dataclass(frozen=True)
class _ValSet:
    batches: list[Batch]
    fixed: list[Draws]  # M1 draws keyed by (VAL_SEED, VAL_EPOCH): the fixed support
    m2: list[Draws]
    n_examples: int
    fixed_sha256: str
    source_counts: dict[str, int]


def select_val_examples(examples: Sequence[TrainExample], val_max: int) -> list[TrainExample]:
    """At most `val_max` examples: all of them (by id) when the set is not larger, else a seeded
    shuffle per `source` (`VAL_SEED`), round-robin across the sorted sources, returned sorted by
    id. Deterministic and independent of the arm and of the training seed."""
    ordered = sorted(examples, key=lambda e: e.id)
    if len(ordered) <= val_max:
        return ordered
    by_source: dict[str, list[TrainExample]] = {}
    for e in ordered:
        by_source.setdefault(e.source, []).append(e)
    queues = []
    for source in sorted(by_source):
        queue = list(by_source[source])
        random.Random(f"val|{VAL_SEED}|{source}").shuffle(queue)
        queues.append(queue)
    chosen: list[TrainExample] = []
    depth = 0
    while len(chosen) < val_max:
        for queue in queues:
            if depth < len(queue) and len(chosen) < val_max:
                chosen.append(queue[depth])
        depth += 1
    return sorted(chosen, key=lambda e: e.id)


def _val_set(examples: Sequence[TrainExample], cfg: TrainConfig) -> _ValSet:
    chosen = select_val_examples(examples, cfg.val_max)
    if not chosen:
        raise ValueError("the validation set is empty")
    source_counts: dict[str, int] = {}
    for e in chosen:
        source_counts[e.source] = source_counts.get(e.source, 0) + 1
    batches = [
        pack_batch(chosen[i : i + cfg.micro_batch], pad_id=PAD_ID, eos_id=STOP_ID, mask_id=MASK_ID)
        for i in range(0, len(chosen), cfg.micro_batch)
    ]
    fixed = [draw(b, arm="m1", seed=VAL_SEED, epoch=VAL_EPOCH) for b in batches]
    m2 = [draw(b, arm="m2", seed=VAL_SEED, epoch=VAL_EPOCH, rho=cfg.rho) for b in batches]
    h = hashlib.sha256()
    for b, d in zip(batches, fixed, strict=True):
        h.update(json.dumps(b.example_ids).encode())
        h.update(b.target.numpy().tobytes())
        h.update(d.random_mask.numpy().tobytes())
    return _ValSet(
        batches, fixed, m2, len(chosen), h.hexdigest(), dict(sorted(source_counts.items()))
    )


def _draw_rows(batch: Batch, epochs: Sequence[int], *, arm: str, seed: int, rho: float) -> Draws:
    """The draws of `batch` with row i keyed by `epochs[i]` (a micro-batch may straddle two
    epochs). Each draw is per (row, block) and keyed, so row i equals `draw(...)[i]` at its
    epoch whatever the other rows are."""
    per = {e: draw(batch, arm=arm, seed=seed, epoch=e, rho=rho) for e in sorted(set(epochs))}
    if len(per) == 1:
        return next(iter(per.values()))
    return Draws(
        **{
            f.name: torch.stack([getattr(per[e], f.name)[i] for i, e in enumerate(epochs)])
            for f in fields(Draws)
        }
    )


def _val_finite(val: dict[str, Any]) -> bool:
    return math.isfinite(val["val_fixed"]) and math.isfinite(val["m2_native"])


class _ValidationInterrupted(Exception):
    """A stop was requested at a validation micro-batch boundary; the validation is abandoned."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _validate(
    model: Any,
    vs: _ValSet,
    cfg: TrainConfig,
    *,
    interrupt: Callable[[int], str | None] | None = None,
) -> dict[str, Any]:
    """Fixed-support CE (full vocabulary, mean over the fixed masked slots), M2's native loss
    over the val set as one update, and the mean active-prefix length of its PARD blocks.
    `interrupt(micro)` is asked before each micro-batch (a stop check, like the update loop's):
    a reason makes it abandon the validation with `_ValidationInterrupted`, the model's training
    flag restored. It consumes no RNG: the draws are precomputed and keyed, and the passes run
    in eval mode under no_grad (checked by `test_validation_consumes_no_rng`)."""
    was_training = model.training
    model.eval()
    counts = count_update(vs.batches, vs.m2)
    ce_sum, n_fixed, m2_loss, active, n_active_blocks = 0.0, 0, 0.0, 0, 0
    try:
        with torch.no_grad():
            for j, (batch, d_fix, d_m2) in enumerate(zip(vs.batches, vs.fixed, vs.m2, strict=True)):
                if interrupt is not None:
                    reason = interrupt(j)
                    if reason is not None:
                        raise _ValidationInterrupted(reason)
                teacher = teacher_pass(model, batch)
                for b in batch.blocks_with_loss():
                    x_fix = student_input(batch, d_fix, b)
                    x_m2 = student_input(batch, d_m2, b)
                    logits = student_block(model, batch, teacher, b, x_fix)
                    mask = d_fix.random_mask[:, b]
                    if mask.any():
                        dev = logits.device
                        ce = F.cross_entropy(
                            logits.float()[mask.to(dev)],
                            batch.target[:, b][mask].to(dev),
                            reduction="sum",
                        )
                        ce_sum += float(ce)
                        n_fixed += int(mask.sum())
                    if not torch.equal(x_m2, x_fix):
                        logits = student_block(model, batch, teacher, b, x_m2)
                    tl = teacher.ar_logits[:, BLOCK * b : BLOCK * b + BLOCK]
                    terms = block_terms(
                        logits, tl, batch, d_m2, b, k=cfg.topk, temp=cfg.lk_temp, eta=cfg.eta
                    )
                    m2_loss += float(block_contribution(terms, counts, "m2").detach())
                    active += int(terms.n_active.sum())
                    n_active_blocks += int(terms.pard_active.sum())
                del teacher
    finally:
        model.train(was_training)
    if n_fixed == 0:
        raise ValueError("the fixed validation support is empty")
    return {
        "val_fixed": ce_sum / n_fixed,
        "n_fixed": n_fixed,
        "m2_native": m2_loss,
        "active_len": active / n_active_blocks if n_active_blocks else None,
        "n_examples": vs.n_examples,
        "source_counts": dict(vs.source_counts),
        "fixed_sha256": vs.fixed_sha256,
    }


# ---------------------------------------------------------------- snapshots and checkpoints


def _save_snapshot(
    out_dir: Path,
    *,
    step: int,
    wrapper: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    captured: dict[str, Any],
    meta: dict[str, Any],
) -> Path:
    """Write a new snapshot directory, then publish it through LATEST, then prune the others."""
    state_dir = out_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    snap = _new_dir(state_dir, f"snap-{step:06d}")
    wrapper.save_pretrained(str(snap / "adapter"), save_embedding_layers=False)
    torch.save(optimizer.state_dict(), snap / "optimizer.pt")
    torch.save(scheduler.state_dict(), snap / "scheduler.pt")
    torch.save({"torch": captured["torch"], "cuda": captured["cuda"]}, snap / "rng.pt")
    _write_json(snap / "rng.json", {"python": captured["python"], "numpy": captured["numpy"]})
    _fsync_tree(snap)
    _write_state_json(
        snap, {**meta, "name": snap.name, "step": step, "sampler": captured["sampler"]}
    )
    _publish_latest(state_dir, snap.name)
    _prune(state_dir, keep=snap.name)
    return snap


def _save_checkpoint(out_dir: Path, name: str, wrapper: Any, step_meta: dict[str, Any]) -> Path:
    """`out_dir/<name>`: the adapter and its step.json, built in a fresh temporary directory and
    renamed into place (an existing one from a resumed earlier pass is moved aside first)."""
    tmp = _new_dir(out_dir, f".{name}.tmp")
    wrapper.save_pretrained(str(tmp), save_embedding_layers=False)
    _write_json(tmp / "step.json", step_meta)
    _fsync_tree(tmp)
    final = out_dir / name
    old = None
    if final.exists():
        old = _new_dir(out_dir, f".{name}.old")
        old.rmdir()
        os.replace(final, old)
    os.replace(tmp, final)
    if old is not None:
        shutil.rmtree(old)
    return final


# ---------------------------------------------------------------- the trainer


def _check_lengths(examples: Sequence[TrainExample], max_len: int) -> None:
    long = [e.id for e in examples if len(e.prompt_ids) + len(e.target_ids) > max_len]
    if long:
        raise ValueError(
            f"{len(long)} examples exceed max_len {max_len} (never truncated): {long[:3]}"
        )


def _check_splits(
    train_ex: Sequence[TrainExample],
    val_ex: Sequence[TrainExample],
    paths: tuple[Path, Path],
    shas: tuple[str, str],
) -> None:
    """Refuse, before any model is loaded, a validation set that is not disjoint from the training
    set: an empty split, the same file (path or sha256), an example whose `split` is not its
    file's, or an example id present in both. A val file equal to the train file would otherwise
    pass every check and record the training file's hash as `val_sha256`."""
    if not train_ex:
        raise ValueError(f"{paths[0]}: the training split is empty")
    if not val_ex:
        raise ValueError(f"{paths[1]}: the validation split is empty")
    if paths[0].resolve() == paths[1].resolve() or shas[0] == shas[1]:
        raise ValueError(
            f"the validation file {paths[1]} is the training file {paths[0]} "
            "(same path or same sha256)"
        )
    for name, examples, want in (("train", train_ex, "train"), ("val", val_ex, "val")):
        wrong = sorted({e.split for e in examples if e.split != want})
        if wrong:
            raise ValueError(f"the {name} file holds examples of split {wrong}, not {want!r}")
    shared = sorted({e.id for e in train_ex} & {e.id for e in val_ex})
    if shared:
        raise ValueError(
            f"{len(shared)} example ids are in both the train and the val file: {shared[:3]}"
        )


def _stop_requested(
    stop: threading.Event | None, deadline: datetime | None, now: Callable[[], datetime]
) -> str | None:
    if stop is not None and stop.is_set():
        return "signal"
    if deadline is not None and now() >= deadline:
        return "stop_at"
    return None


def _grad_norm(params: Sequence[torch.nn.Parameter]) -> torch.Tensor:
    """The total L2 norm of the gradients (a 0-d tensor; NaN or inf when any entry is). One host
    sync by the caller replaces a per-tensor finiteness check."""
    grads = [p.grad for p in params if p.grad is not None]
    return torch.nn.utils.get_total_norm(grads, norm_type=2.0)


def _peak_mem_gib() -> float | None:
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 3)


def _qualname(fn: Any) -> str:
    return f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', repr(fn))}"


def _manifest(
    cfg: TrainConfig,
    *,
    h: int,
    warm: int,
    paths: tuple[Path, Path],
    shas: tuple[str, str],
    n_train: int,
    n_val: int,
    vs: _ValSet,
    wrapper: Any,
    params: Sequence[tuple[str, torch.nn.Parameter]],
    init_sha: str,
    factory: Callable[[], Any],
    optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    from dllm_planners.models.registry import get_entry
    from dllm_planners.trace.manifest import git_info, hardware_info, version_info

    entry = get_entry(MODEL_KEY)
    base_param = next(p for n, p in wrapper.named_parameters() if "lora_" not in n)
    group = optimizer.param_groups[0]
    versions = version_info()
    versions["peft"] = import_peft().__version__
    versions["numpy"] = np.__version__
    return {
        "kind": "ft-train",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "argv": sys.argv[1:],
        "arm": cfg.arm,
        "seed": cfg.seed,
        "horizon": h,
        "config": _cfg_dict(cfg),
        "data": {
            "train": {"path": str(paths[0]), "sha256": shas[0]},
            "val": {"path": str(paths[1]), "sha256": shas[1]},
            "n_train": n_train,
            "n_val": n_val,
            "n_val_used": vs.n_examples,
        },
        "regime": {
            "optimizer": {
                "name": "AdamW",
                "lr": cfg.lr,
                "betas": list(group["betas"]),
                "eps": group["eps"],
                "weight_decay": group["weight_decay"],
            },
            "grad_clip": (
                None
                if cfg.max_grad_norm is None
                else {"max_norm": cfg.max_grad_norm, "norm_type": 2}
            ),
            "schedule": {"name": "cosine", "warmup_steps": warm, "horizon": h},
            "effective_batch": cfg.effective_batch,
            "micro_batch": cfg.micro_batch,
            "max_len": cfg.max_len,
            "epochs": cfg.epochs,
            "max_steps": cfg.max_steps,
            "sampler": {
                "kind": "stream of seeded per-epoch permutations keyed by (seed, epoch)",
                "sequences_per_update": cfg.effective_batch,
                "partial_updates": False,
                "crosses_epochs": True,
                "passes_per_example": h * cfg.effective_batch / n_train,
            },
            "loss": {
                "arm": cfg.arm,
                "reduction": "per optimizer update, fp32",
                "rho": cfg.rho,
                "topk": cfg.topk,
                "lk_temp": cfg.lk_temp,
                "eta": cfg.eta,
            },
            "draws": "keyed by (seed, epoch, example id, block, stream) (training/masks.py)",
            "stock_gradient_checkpointing": False,
            "checkpoints": checkpoint_steps(cfg, h),
            "validation": {
                "seed": VAL_SEED,
                "epoch": VAL_EPOCH,
                "val_every": cfg.val_every,
                "val_max": cfg.val_max,
                "selection": "seeded shuffle per source, round-robin (select_val_examples)",
                "source_counts": dict(vs.source_counts),
                "fixed_sha256": vs.fixed_sha256,
            },
        },
        "model": {
            "key": MODEL_KEY,
            "hf_id": entry["hf_id"],
            "revision": entry["revision"],
            "factory": _qualname(factory),
            "dtype": str(base_param.dtype).removeprefix("torch."),
            "device": str(base_param.device),
            "lora": {
                "r": cfg.lora_r,
                "alpha": cfg.lora_alpha,
                "dropout": 0.0,
                "targets": list(LORA_TARGETS),
                "scope": "encoder layers",
                "init": "peft default (A kaiming-uniform, B zero) after seeding with the run seed",
            },
            "lora_dtype": str(params[0][1].dtype).removeprefix("torch."),
            "n_trainable": int(sum(p.numel() for _, p in params)),
            "lora_init_sha256": init_sha,
        },
        "git": git_info(),
        "versions": versions,
        "hardware": hardware_info(),
        "machine": {"platform": platform.platform(), "processor": platform.processor()},
    }


def _session_info() -> dict[str, Any]:
    """Per-session provenance for `sessions.jsonl`: torch, transformers and peft versions, the
    GPU name and the machine (a resume may land on another one)."""
    import transformers

    from dllm_planners.trace.manifest import hardware_info

    return {
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": import_peft().__version__,
        },
        "gpu": hardware_info()["gpu"],
        "node": platform.node(),
    }


def _last_session(out: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """The previous session's provenance: the last `sessions.jsonl` line that carries it, else the
    fresh-start manifest's versions and GPU."""
    path = out / "sessions.jsonl"
    if path.is_file():
        for line in reversed(path.read_text("utf-8").splitlines()):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "versions" in rec:
                return rec
    versions = manifest.get("versions", {})
    return {
        "versions": {k: versions.get(k) for k in ("torch", "transformers", "peft")},
        "gpu": manifest.get("hardware", {}).get("gpu"),
    }


def _provenance_changes(prev: dict[str, Any], cur: dict[str, Any]) -> dict[str, list[Any]]:
    """`{name: [before, after]}` for a changed package version or GPU (warned and recorded, not
    refused: the model identity and dtype are the refused ones)."""
    out: dict[str, list[Any]] = {}
    for name, now in cur["versions"].items():
        before = prev["versions"].get(name)
        if before != now:
            out[name] = [before, now]
    if prev.get("gpu") != cur["gpu"]:
        out["gpu"] = [prev.get("gpu"), cur["gpu"]]
    return out


def _check_resume_model(out: Path) -> dict[str, Any]:
    """Refuse a resume whose model key or pinned revision differs from the fresh start's."""
    from dllm_planners.models.registry import get_entry

    path = out / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist: cannot check the model of this run")
    manifest = json.loads(path.read_text("utf-8"))
    was = manifest["model"]
    entry = get_entry(MODEL_KEY)
    for name, now in (("key", MODEL_KEY), ("revision", entry["revision"])):
        if was[name] != now:
            raise ValueError(
                f"a resume cannot change the model {name}: the run started with {was[name]!r}, "
                f"this session has {now!r}"
            )
    return manifest


def _check_resume_dtype(manifest: dict[str, Any], base: Any) -> None:
    param = next(p for n, p in base.named_parameters() if "lora_" not in n)
    now = str(param.dtype).removeprefix("torch.")
    if manifest["model"]["dtype"] != now:
        raise ValueError(
            f"a resume cannot change the model dtype: the run started in "
            f"{manifest['model']['dtype']!r}, this session loaded {now!r}"
        )


def train(
    cfg: TrainConfig, *, hooks: TrainHooks | None = None, stop: threading.Event | None = None
) -> TrainSummary:
    """Train (or, with `cfg.resume`, continue) one arm; see the module doc. `stop` is the flag the
    CLI's SIGTERM handler sets."""
    hooks = hooks or TrainHooks()
    _check_cfg(cfg)
    out = Path(cfg.out_dir)
    train_path = Path(cfg.data)
    val_path = Path(cfg.val_data) if cfg.val_data is not None else _sibling_val(train_path)
    if not val_path.is_file():
        raise FileNotFoundError(f"validation file {val_path} does not exist")
    train_ex, val_ex = read_train(train_path), read_train(val_path)
    shas = (sha256_file(train_path), sha256_file(val_path))
    _check_splits(train_ex, val_ex, (train_path, val_path), shas)
    _check_lengths([*train_ex, *val_ex], cfg.max_len)
    h = horizon(n_train=len(train_ex), cfg=cfg)
    warm = warmup_steps(cfg, h)
    ckpts = checkpoint_steps(cfg, h)
    step_meta = {"horizon": h, "arm": cfg.arm, "train_sha256": shas[0], "val_sha256": shas[1]}

    snap = state = None
    val_start: float | None = None
    val_last: float | None = None
    if cfg.resume:
        snap, state = _read_latest(out)
        theirs, ours = state["config"], _run_fields(cfg)
        changed = sorted(k for k in set(theirs) | set(ours) if theirs.get(k) != ours.get(k))
        if changed:
            raise ValueError(f"a resume cannot change {', '.join(changed)} (snapshot {snap.name})")
        for key, want in (
            ("horizon", h),
            ("arm", cfg.arm),
            *zip(("train_sha256", "val_sha256"), shas, strict=True),
        ):
            if state[key] != want:
                raise ValueError(f"snapshot {snap.name}: {key} {state[key]!r}, this run {want!r}")
    elif (out / "manifest.json").exists() or (out / "state").exists():
        if (out / "manifest.json").exists() and not (out / "state" / "LATEST").is_file():
            raise FileExistsError(_killed_before_step0(out))
        raise FileExistsError(f"{out} already holds a run; pass resume to continue it")
    out.mkdir(parents=True, exist_ok=True)

    prev_manifest = _check_resume_model(out) if snap is not None else None
    now = hooks.now or datetime.now
    deadline = next_deadline(cfg.stop_at, now()) if cfg.stop_at else None
    factory = hooks.model_factory or default_model_factory
    peft = import_peft()
    base = factory()
    if prev_manifest is not None:
        _check_resume_dtype(prev_manifest, base)
    if snap is not None:
        wrapper = peft.PeftModel.from_pretrained(
            base, str(snap / "adapter"), is_trainable=True, strict_adapter_check="error"
        )
    else:
        _seed_all(cfg.seed)  # the same LoRA init in both arms
        wrapper = peft.get_peft_model(base, _lora_config(cfg))
    cache_lora_layers(wrapper)  # the per-forward adapter toggles reuse this list
    _check_lora_scope(wrapper)
    model = wrapper.get_base_model()
    assert_no_stock_checkpointing(model)
    named = [(n, p) for n, p in wrapper.named_parameters() if p.requires_grad]
    if not named or any("lora_" not in n for n, _ in named):
        raise RuntimeError("only the LoRA matrices may be trainable")
    params = [p for _, p in named]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=WEIGHT_DECAY)
    from transformers import get_cosine_schedule_with_warmup

    scheduler = get_cosine_schedule_with_warmup(optimizer, warm, h)
    sampler = Sampler(len(train_ex), cfg.seed, cfg.effective_batch)
    vs = _val_set(val_ex, cfg)
    log = _Log(out / "log.jsonl")
    names = [n for n, _ in named]

    if snap is not None:
        if state["param_names"] != names:
            raise RuntimeError(f"snapshot {snap.name}: the trainable parameters differ")
        optimizer.load_state_dict(torch.load(snap / "optimizer.pt", weights_only=True))
        scheduler.load_state_dict(torch.load(snap / "scheduler.pt", weights_only=True))
        sampler.load(state["sampler"])
        _restore_rng(snap)
        step = int(state["step"])
        pending = bool(state.get("pending_validation", False))
        val_start, val_last = state["val_fixed_start"], state.get("val_fixed_last")
        elapsed0, init_sha = float(state["elapsed_s"]), state["lora_init_sha256"]
        log.truncate_after(step, redo_val_at=step if pending else None)
        changes = _provenance_changes(_last_session(out, prev_manifest), _session_info())
        if changes:
            warnings.warn(
                "resume on a different environment than the previous session: "
                + "; ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in changes.items()),
                stacklevel=2,
            )
        log.write(
            {
                "kind": "resume",
                "from_step": step,
                "snapshot": snap.name,
                "provenance_changes": changes,
            }
        )
    else:
        step, elapsed0 = 0, 0.0
        pending = True  # the step-0 validation is due
        init_sha = _sha_tensors(named)
        _write_json(
            out / "manifest.json",
            _manifest(
                cfg,
                h=h,
                warm=warm,
                paths=(train_path, val_path),
                shas=shas,
                n_train=len(train_ex),
                n_val=len(val_ex),
                vs=vs,
                wrapper=wrapper,
                params=named,
                init_sha=init_sha,
                factory=factory,
                optimizer=optimizer,
            ),
        )
    with (out / "sessions.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        from dllm_planners.trace.manifest import git_info

        session = {
            "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "resume_from": step if snap is not None else None,
            "argv": sys.argv[1:],
            "git": git_info(),
            "machine": {"platform": platform.platform(), "node": platform.node()},
            **_session_info(),
        }
        fh.write(json.dumps(session, sort_keys=True) + "\n")
    if hooks.on_start is not None:
        hooks.on_start(wrapper)

    t0 = time.perf_counter()

    def elapsed() -> float:
        return elapsed0 + time.perf_counter() - t0

    def meta() -> dict[str, Any]:
        return {
            **step_meta,
            "config": _run_fields(cfg),
            "param_names": names,
            "val_fixed_start": val_start,
            "val_fixed_last": val_last,
            "elapsed_s": elapsed(),
            "lora_init_sha256": init_sha,
            "pending_validation": False,  # True only in the snapshot of a stop during a validation
        }

    def summary(**kw: Any) -> TrainSummary:
        done = step == h and not kw.get("stopped", False)
        end = val_last if done else None
        return TrainSummary(
            steps=step,
            horizon=h,
            final_ckpt=(out / "ckpt-p100") if done and (out / "ckpt-p100").is_dir() else None,
            val_fixed_start=val_start,
            val_fixed_end=end,
            diverged=bool(
                done and not (end is not None and val_start is not None and end <= val_start)
            ),
            nonfinite=kw.get("nonfinite", False),
            stopped=kw.get("stopped", False),
        )

    def validate_at(at: int) -> tuple[dict[str, Any] | None, str | None]:
        """The validation of step `at`, or (None, reason) when a stop arrived at a micro-batch
        boundary (the same flag and clock as the update loop's)."""

        def interrupt(micro: int) -> str | None:
            if hooks.on_val_micro is not None:
                hooks.on_val_micro(at, micro)
            return _stop_requested(stop, deadline, now)

        try:
            return _validate(model, vs, cfg, interrupt=interrupt), None
        except _ValidationInterrupted as err:
            return None, err.reason

    def post_update(*, force_snapshot: bool = False) -> TrainSummary | None:
        """What follows the update of `step` (step 0: the start): the validation when due, the
        checkpoints of this step, the periodic snapshot. A stop during the validation abandons it
        and publishes the snapshot of this (completed) step marked `pending_validation`; a resume
        runs the pending post-update before its next update (`force_snapshot`: it then always
        publishes a snapshot, so the one marked pending is superseded). Returns a summary when the
        run ends."""
        nonlocal val_start, val_last
        captured = _capture(sampler)  # before the validation, so an abandoned one leaves no trace
        if step % cfg.val_every == 0 or step == h:
            val, reason = validate_at(step)
            if reason is not None:
                snap_dir = _save_snapshot(
                    out,
                    step=step,
                    wrapper=wrapper,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    captured=captured,
                    meta={**meta(), "pending_validation": True},
                )
                log.write(
                    {
                        "kind": "stop",
                        "reason": reason,
                        "where": "validation",
                        "step": step,
                        "saved_step": step,
                        "snapshot": snap_dir.name,
                        "pending_validation": True,
                    }
                )
                return summary(stopped=True)
            assert val is not None
            val_last = val["val_fixed"]
            if step == 0:
                val_start = val_last
            log.write({"kind": "val", "step": step, **val})
            if not _val_finite(val):
                log.write({"kind": "nonfinite", "step": step, "where": "validation"})
                return summary(nonfinite=True)
        for name, at in ckpts.items():
            if at == step:
                _save_checkpoint(out, name, wrapper, {"step": step, **step_meta})
        # at step 0 too: a run killed before its first periodic snapshot stays resumable
        if force_snapshot or step % cfg.save_every == 0 or step == h:
            _save_snapshot(
                out,
                step=step,
                wrapper=wrapper,
                optimizer=optimizer,
                scheduler=scheduler,
                captured=_capture(sampler),
                meta=meta(),
            )
        return None

    if pending:  # a fresh start (step-0 validation) or a stop that abandoned a validation
        ended = post_update(force_snapshot=True)
        if ended is not None:
            return ended

    model.train()
    while step < h:
        upd = step + 1
        captured = _capture(sampler)  # the state of the last completed step
        pairs = sampler.next_update()
        examples = [train_ex[i] for _, i in pairs]
        epochs = [e for e, _ in pairs]
        t_upd = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        batches = [
            pack_batch(
                examples[i : i + cfg.micro_batch], pad_id=PAD_ID, eos_id=STOP_ID, mask_id=MASK_ID
            )
            for i in range(0, len(examples), cfg.micro_batch)
        ]
        draws = [
            _draw_rows(
                b,
                epochs[i * cfg.micro_batch : (i + 1) * cfg.micro_batch],
                arm=cfg.arm,
                seed=cfg.seed,
                rho=cfg.rho,
            )
            for i, b in enumerate(batches)
        ]
        counts = count_update(batches, draws)
        loss = rand_sum = pard_sum = 0.0
        sup_pard = agree = sup = tokens = tokens_padded = 0
        reason = None
        bad = False
        for j, (batch, d) in enumerate(zip(batches, draws, strict=True)):
            if hooks.on_micro is not None:
                hooks.on_micro(upd, j)
            reason = _stop_requested(stop, deadline, now)
            if reason is not None:
                break
            teacher = teacher_pass(model, batch)
            for b in batch.blocks_with_loss():
                logits = student_block(model, batch, teacher, b, student_input(batch, d, b))
                terms = block_terms(
                    logits,
                    teacher.ar_logits[:, BLOCK * b : BLOCK * b + BLOCK],
                    batch,
                    d,
                    b,
                    k=cfg.topk,
                    temp=cfg.lk_temp,
                    eta=cfg.eta,
                )
                contribution = block_contribution(terms, counts, cfg.arm)
                if not bool(torch.isfinite(contribution)):
                    bad = True
                    break
                contribution.backward()
                loss += float(contribution.detach())
                rand_sum += float(terms.rand_ce_sum.detach().sum())
                pard_sum += float(terms.pard_loss.detach().sum())
                sup_pard += int(terms.n_active.sum())
                agree += int(terms.argmax_agree.sum())
                del logits, terms, contribution
            del teacher
            if bad:
                break
            sup += int(batch.loss_ok.sum())
            # real tokens (prompt + target of each example), independent of how the update is
            # grouped; the padded count (prompt + EOS padding to the micro-batch's longest
            # target) is kept apart as `tokens_padded`
            tokens += sum(
                len(ex.prompt_ids) + len(ex.target_ids)
                for ex in examples[j * cfg.micro_batch : (j + 1) * cfg.micro_batch]
            )
            tokens_padded += int(batch.keep.sum())

        if reason is not None:
            optimizer.zero_grad(set_to_none=True)  # drop the partial accumulation
            snap_dir = _save_snapshot(
                out,
                step=step,
                wrapper=wrapper,
                optimizer=optimizer,
                scheduler=scheduler,
                captured=captured,
                meta=meta(),
            )
            log.write(
                {
                    "kind": "stop",
                    "reason": reason,
                    "update": upd,
                    "micro": j,
                    "saved_step": step,
                    "snapshot": snap_dir.name,
                }
            )
            return summary(stopped=True)
        grad_norm = float("nan") if bad else float(_grad_norm(params))
        if bad or not math.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            log.write({"kind": "nonfinite", "step": upd, "where": "loss" if bad else "gradient"})
            return summary(nonfinite=True)
        grad_clipped = cfg.max_grad_norm is not None and grad_norm > cfg.max_grad_norm
        if cfg.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)

        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        step = upd
        wall = time.perf_counter() - t_upd
        mask_sha = hashlib.sha256(b"".join(d.random_mask.numpy().tobytes() for d in draws))
        m_r, n_p = counts.n_masked_rand, counts.n_pard_blocks
        log.write(
            {
                "kind": "train",
                "step": step,
                "example_epochs": epochs,
                "loss": loss,
                "l_rand": rand_sum / m_r if m_r else None,
                "l_pard": pard_sum / n_p if (cfg.arm == "m2" and n_p) else None,
                "sup_tokens_rand": m_r,
                "sup_tokens_pard": sup_pard,
                "n_rand_blocks": counts.n_rand_blocks,
                "n_pard_blocks": n_p,
                "lr": lr,
                "grad_norm": grad_norm,  # total L2 norm before the clip
                "grad_clipped": grad_clipped,
                "tokens": tokens,
                "tokens_padded": tokens_padded,
                "tokens_per_s": tokens / wall if wall > 0 else None,
                "elapsed_s": elapsed(),
                "peak_mem_gib": _peak_mem_gib(),
                "teacher_agree": agree / sup if sup else None,
                "example_ids": [ex.id for ex in examples],
                "random_mask_sha256": mask_sha.hexdigest(),
            }
        )
        ended = post_update()
        if ended is not None:
            return ended
    return summary()
