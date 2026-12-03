"""The LoRA trainer (Task 7) on a tiny random-weight Nemotron built from the REAL remote code of the
pinned revision (CPU, fp32, LoRA r = 4): shared init, data order and random masks across arms, the
horizon-driven schedule and checkpoints, exact resume (also after a stop in the middle of a
gradient accumulation, off the save cadence: Review Focus 3), atomic snapshot publication, the
fixed-support validation, the non-finite stop and the manifest.

Stops are injected through the same `threading.Event` the CLI's SIGTERM handler sets (or through
the injected clock for `stop_at`), never with a real signal: the tests run on Windows too.

Skipped when the config and code files of the pinned revision are not in the local HF cache.
Random weights check the mechanics, not quality.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
from dataclasses import fields, replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from dllm_planners.models.nemotron import PAD_ID, STOP_ID
from dllm_planners.models.nemotron_lora import (
    ADAPTER_SCOPE,
    adapter_fingerprint,
    adapter_info,
    attach_adapter,
    lora_layers,
)
from dllm_planners.training import trainer as T
from dllm_planners.training.filter import TrainExample, sha256_file, write_train
from dllm_planners.training.layout import pack_batch
from dllm_planners.training.masks import Draws, draw
from dllm_planners.training.trainer import TrainConfig, TrainHooks, horizon, next_deadline, train
from tests.support.tiny_nemotron import N_LAYERS, VOCAB, tiny_base

N_TRAIN = 11  # effective batch 6 (3 micro-batches of 2): updates cross epoch boundaries
H = 8


def toks(n: int, seed: int) -> list[int]:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(200, VOCAB, (n,), generator=gen).tolist()


def make_data(folder: Path) -> Path:
    exs = []
    for i in range(N_TRAIN + 3):
        split = "train" if i < N_TRAIN else "val"
        n_target = 20 + (7 * i) % 41  # 20..60 tokens: one or two blocks, some partial
        exs.append(
            TrainExample(
                id=f"ex{i:02d}",
                split=split,
                source="gsm8k-es",
                prompt_ids=toks(3 + i % 5, 1000 + i),
                target_ids=toks(n_target - 1, 2000 + i) + [STOP_ID],
            )
        )
    train_path, _ = write_train(exs, folder, tag="t")
    return train_path


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    pytest.importorskip("peft")
    tiny_base()  # skips the module when the remote code is not cached
    return make_data(tmp_path_factory.mktemp("data"))


def cfg_for(data: Path, out: Path, **kw) -> TrainConfig:
    base = {
        "arm": "m2",
        "data": data,
        "out_dir": out,
        "lr": 1e-3,
        "max_steps": H,
        "micro_batch": 2,
        "effective_batch": 6,
        "lora_r": 4,
        "lora_alpha": 8,
        "save_every": 2,
        "val_every": 4,
        "val_max": 2,
    }
    base.update(kw)
    return TrainConfig(**base)


def hooks(**kw) -> TrainHooks:
    return TrainHooks(model_factory=tiny_base, **kw)


def stop_at_hook(event: threading.Event, step: int, micro: int):
    def on_micro(s: int, m: int) -> None:
        if (s, m) == (step, micro):
            event.set()

    return on_micro


def read_log(out: Path) -> list[dict]:
    return [json.loads(x) for x in (out / "log.jsonl").read_text("utf-8").splitlines()]


def train_rows(out: Path) -> list[dict]:
    return [r for r in read_log(out) if r["kind"] == "train"]


def final_weights(out: Path) -> dict[str, torch.Tensor]:
    return load_file(str(out / "ckpt-p100" / "adapter_model.safetensors"))


def assert_same_weights(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    diff = [k for k in a if not torch.equal(a[k], b[k])]
    assert not diff, f"{len(diff)} tensors differ, e.g. {diff[:2]}"


@pytest.fixture(scope="module")
def reference(data, tmp_path_factory):
    """The uninterrupted m2 run over the horizon H = 8."""
    out = tmp_path_factory.mktemp("ref")
    summary = train(cfg_for(data, out), hooks=hooks())
    return out, summary


@pytest.fixture(scope="module")
def m1_short(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("m1")
    summary = train(cfg_for(data, out, arm="m1", max_steps=2), hooks=hooks())
    return out, summary


def test_m1_and_m2_share_init_order_and_random_masks(reference, m1_short):
    ref_out, _ = reference
    m1_out, _ = m1_short
    man_ref = json.loads((ref_out / "manifest.json").read_text("utf-8"))
    man_m1 = json.loads((m1_out / "manifest.json").read_text("utf-8"))
    assert man_ref["model"]["lora_init_sha256"] == man_m1["model"]["lora_init_sha256"]
    rows_ref, rows_m1 = train_rows(ref_out)[:2], train_rows(m1_out)
    assert len(rows_m1) == 2
    for a, b in zip(rows_ref, rows_m1, strict=True):
        assert a["example_ids"] == b["example_ids"]
        assert a["random_mask_sha256"] == b["random_mask_sha256"]
        assert b["n_pard_blocks"] == 0 and b["l_pard"] is None
    assert sum(r["n_pard_blocks"] for r in train_rows(ref_out)) > 0  # m2 has a PARD branch
    assert sum(r["n_rand_blocks"] for r in train_rows(ref_out)) > 0


def test_horizon_drives_schedule_and_checkpoint_fractions(reference, data):
    out, summary = reference
    assert summary.horizon == H and summary.steps == H and not summary.stopped
    # H = ceil(epochs · n_train / effective_batch) (design §9 S1)
    assert horizon(n_train=N_TRAIN, cfg=replace(cfg_for(data, out), max_steps=None)) == 6
    assert horizon(n_train=64, cfg=replace(cfg_for(data, out), max_steps=None)) == 32
    assert horizon(n_train=1100, cfg=TrainConfig(arm="m1", data=data, out_dir=out)) == 104
    rows = train_rows(out)
    assert [r["step"] for r in rows] == list(range(1, H + 1))
    # every update has exactly effective_batch sequences; the stream of consecutive epoch
    # permutations crosses epoch boundaries, each example keeping its own epoch
    assert all(len(r["example_ids"]) == 6 == len(r["example_epochs"]) for r in rows)
    pairs = [zip(r["example_epochs"], r["example_ids"], strict=True) for r in rows]
    stream = [pair for row in pairs for pair in row]
    assert [e for e, _ in stream] == [k // N_TRAIN for k in range(H * 6)]
    for epoch in range(4):  # each full epoch is a permutation of the training set
        ids = [i for e, i in stream if e == epoch]
        assert sorted(ids) == [f"ex{k:02d}" for k in range(N_TRAIN)]
    # cosine with ceil(3% of H) warmup updates, over H (HF's get_cosine_schedule_with_warmup)
    warm = math.ceil(0.03 * H)

    def factor(s):
        if s < warm:
            return s / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, H - warm)))

    for r in rows:
        assert r["lr"] == pytest.approx(1e-3 * factor(r["step"] - 1), abs=1e-12)
    for frac, step in (("p25", 2), ("p50", 4), ("p75", 6), ("p100", 8)):
        meta = json.loads((out / f"ckpt-{frac}" / "step.json").read_text("utf-8"))
        assert meta["step"] == step and meta["horizon"] == H and meta["arm"] == "m2"
        assert meta["train_sha256"] == sha256_file(data)
        assert meta["val_sha256"] == sha256_file(data.with_name("val-t.jsonl"))
    assert summary.final_ckpt == out / "ckpt-p100"
    # each checkpoint loads through the harness loader (step.json required)
    entry = {
        "path": "ckpt-p25",
        "fingerprint": adapter_fingerprint(out / "ckpt-p25"),
        "scope": ADAPTER_SCOPE,
    }
    loaded = attach_adapter(tiny_base(), entry, root=out, require_step=True)
    assert adapter_info(loaded)["step"] == 2
    assert len(lora_layers(loaded)) == 7 * N_LAYERS


def test_resume_matches_uninterrupted_same_horizon(reference, data, tmp_path):
    ref_out, _ = reference
    out = tmp_path / "run"
    clock = {"t": datetime(2026, 12, 3, 6, 0)}

    def on_micro(step, micro):
        if (step, micro) == (4, 0):  # the lab cut arrives before update 4 starts
            clock["t"] = datetime(2026, 12, 3, 6, 51)

    cfg = cfg_for(data, out, stop_at="06:50")
    first = train(cfg, hooks=hooks(now=lambda: clock["t"], on_micro=on_micro))
    assert first.stopped and first.steps == 3 and first.final_ckpt is None
    with pytest.raises(ValueError, match="max_steps"):  # a resume never changes the horizon
        train(replace(cfg, resume=True, stop_at=None, max_steps=H + 1), hooks=hooks())
    second = train(replace(cfg, resume=True, stop_at=None), hooks=hooks())
    assert second.steps == H and not second.stopped
    assert second.val_fixed_start == reference[1].val_fixed_start
    assert_same_weights(final_weights(out), final_weights(ref_out))
    assert [r["lr"] for r in train_rows(out)] == [r["lr"] for r in train_rows(ref_out)]


def test_resume_after_sigterm_off_cadence_mid_accumulation(reference, data, tmp_path):
    """Review Focus 3: save_every = 2 (periodic snapshots at 2 and 4); the stop flag is set
    before micro-batch 2 of update 6, after micro-batches 0 and 1 were backpropagated. The
    trainer drops that partial accumulation and saves the state of step 5 (off the cadence).
    Update 6 straddles the boundary between epochs 2 and 3, so the restored sampler state is
    mid-epoch and the resumed update crosses the boundary again."""
    ref_out, _ = reference
    out = tmp_path / "run"
    stop = threading.Event()
    cfg = cfg_for(data, out)
    first = train(cfg, hooks=hooks(on_micro=stop_at_hook(stop, 6, 2)), stop=stop)
    assert first.stopped and first.steps == 5
    assert sorted(set(train_rows(ref_out)[5]["example_epochs"])) == [2, 3]
    latest = (out / "state" / "LATEST").read_text("utf-8").strip()
    assert latest.startswith("snap-000005-")
    assert len(list((out / "state").glob("snap-*"))) == 1  # older snapshots pruned
    second = train(replace(cfg, resume=True), hooks=hooks())
    assert second.steps == H
    resumes = [r for r in read_log(out) if r["kind"] == "resume"]
    assert [r["from_step"] for r in resumes] == [5]
    assert [r["step"] for r in train_rows(out)] == list(range(1, H + 1))
    assert_same_weights(final_weights(out), final_weights(ref_out))


class SimulatedCrash(RuntimeError):
    pass


@pytest.mark.parametrize("where", ["before_latest", "while_writing"])
def test_interrupted_publication_keeps_previous_snapshot(
    reference, data, tmp_path, monkeypatch, where
):
    """A crash while the snapshot of step 4 is published (its directory complete but LATEST not
    yet replaced, or the directory still being written): LATEST keeps naming the step-2
    snapshot, and the resume from it ends with the uninterrupted weights."""
    ref_out, _ = reference
    out = tmp_path / "run"
    target = "_publish_latest" if where == "before_latest" else "_write_state_json"
    original = getattr(T, target)

    def crashing(*args, **kwargs):
        if "snap-000004-" in str(args[1] if target == "_publish_latest" else args[0]):
            raise SimulatedCrash(where)
        return original(*args, **kwargs)

    monkeypatch.setattr(T, target, crashing)
    cfg = cfg_for(data, out)
    with pytest.raises(SimulatedCrash):
        train(cfg, hooks=hooks())
    monkeypatch.setattr(T, target, original)
    assert (out / "state" / "LATEST").read_text("utf-8").strip().startswith("snap-000002-")
    assert (out / "state" / (out / "state" / "LATEST").read_text("utf-8").strip()).is_dir()
    second = train(replace(cfg, resume=True), hooks=hooks())
    assert second.steps == H
    assert [r["from_step"] for r in read_log(out) if r["kind"] == "resume"] == [2]
    assert_same_weights(final_weights(out), final_weights(ref_out))
    snaps = sorted(p.name for p in (out / "state").glob("snap-*"))
    assert snaps == [(out / "state" / "LATEST").read_text("utf-8").strip()]


def test_resume_loads_adapter_trainable(data, tmp_path):
    out = tmp_path / "run"
    stop = threading.Event()
    cfg = cfg_for(data, out, max_steps=3)
    train(cfg, hooks=hooks(on_micro=stop_at_hook(stop, 2, 1)), stop=stop)
    snap = out / "state" / (out / "state" / "LATEST").read_text("utf-8").strip()
    saved = load_file(str(snap / "adapter" / "adapter_model.safetensors"))
    seen = {}

    def on_start(wrapper):
        peft = pytest.importorskip("peft")
        assert isinstance(wrapper, peft.PeftModel)
        params = dict(wrapper.named_parameters())
        trainable = {n for n, p in params.items() if p.requires_grad}
        assert trainable and all("lora_" in n for n in trainable)
        assert trainable == {n for n in params if "lora_" in n}
        state = wrapper.state_dict()
        for key, value in saved.items():
            match = [k for k in state if k.replace(".default", "") == key]
            assert len(match) == 1, key
            assert torch.equal(state[match[0]], value)
        seen["start"] = {n: p.detach().clone() for n, p in params.items() if p.requires_grad}
        seen["wrapper"] = wrapper

    summary = train(replace(cfg, resume=True), hooks=hooks(on_start=on_start))
    assert summary.steps == 3
    now = dict(seen["wrapper"].named_parameters())
    moved = [n for n, v in seen["start"].items() if not torch.equal(v, now[n].detach())]
    assert moved, "the resumed adapter did not train"


def test_fixed_validation_identical_across_arms_at_step_zero(reference, m1_short):
    ref_out, ref = reference
    m1_out, m1 = m1_short
    assert ref.val_fixed_start == m1.val_fixed_start
    assert math.isfinite(ref.val_fixed_start) and ref.val_fixed_start > 0
    vals_ref = [r for r in read_log(ref_out) if r["kind"] == "val"]
    vals_m1 = [r for r in read_log(m1_out) if r["kind"] == "val"]
    assert [r["step"] for r in vals_ref] == [0, 4, 8]
    assert [r["step"] for r in vals_m1] == [0, 2]  # step 0 and the final update
    a, b = vals_ref[0], vals_m1[0]
    assert a["n_examples"] == b["n_examples"] == 2  # val_max
    assert a["fixed_sha256"] == b["fixed_sha256"]
    for key in ("val_fixed", "m2_native", "active_len", "n_fixed"):
        assert a[key] == b[key], key  # identical models at step 0, identical support
    assert ref.diverged == (ref.val_fixed_end > ref.val_fixed_start)


def test_nonfinite_stops_immediately(data, tmp_path):
    out = tmp_path / "run"
    state = {"armed": False}

    def factory():
        m = tiny_base()

        def poison(module, args, output):
            if state["armed"] and module.training:
                return output * float("nan")
            return output

        m.encoder.norm.register_forward_hook(poison)
        return m

    def on_micro(step, micro):
        if (step, micro) == (2, 1):
            state["armed"] = True

    summary = train(cfg_for(data, out), hooks=TrainHooks(model_factory=factory, on_micro=on_micro))
    assert summary.nonfinite and summary.steps == 1 and summary.final_ckpt is None
    rows = read_log(out)
    assert rows[-1]["kind"] == "nonfinite" and rows[-1]["step"] == 2
    assert [r["step"] for r in rows if r["kind"] == "train"] == [1]
    assert not (out / "ckpt-p25").exists()


def test_manifest_has_data_sha_seed_horizon_and_regime(reference, data):
    out, _ = reference
    man = json.loads((out / "manifest.json").read_text("utf-8"))
    assert man["kind"] == "ft-train"
    assert man["data"]["train"]["sha256"] == sha256_file(data)
    assert man["data"]["val"]["sha256"] == sha256_file(data.with_name("val-t.jsonl"))
    assert man["data"]["n_train"] == N_TRAIN and man["data"]["n_val_used"] == 2
    assert man["seed"] == 0 and man["arm"] == "m2"
    assert man["horizon"] == H
    regime = man["regime"]
    assert regime["optimizer"]["name"] == "AdamW" and regime["optimizer"]["lr"] == 1e-3
    assert regime["schedule"] == {"name": "cosine", "warmup_steps": 1, "horizon": H}
    assert regime["effective_batch"] == 6 and regime["micro_batch"] == 2
    assert regime["max_len"] == 1024
    assert regime["stock_gradient_checkpointing"] is False
    assert man["model"]["dtype"] == "float32" and man["model"]["lora_dtype"] == "float32"
    assert man["model"]["lora"]["r"] == 4 and man["model"]["lora"]["dropout"] == 0.0
    assert sorted(man["model"]["lora"]["targets"]) == sorted(
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    assert man["git"]["sha"] and "versions" in man and "machine" in man
    assert man["config"]["arm"] == "m2"


def test_stop_at_deadline_is_the_next_occurrence():
    evening = datetime(2026, 12, 3, 20, 0)
    assert next_deadline("06:50", evening) == datetime(2026, 12, 4, 6, 50)
    morning = datetime(2026, 12, 3, 5, 0)
    assert next_deadline("06:50", morning) == datetime(2026, 12, 3, 6, 50)
    assert next_deadline("06:50", morning) - morning == timedelta(hours=1, minutes=50)
    for bad in ("6:5", "25:00", "06:60", "x"):
        with pytest.raises(ValueError):
            next_deadline(bad, morning)


def test_refuses_a_missing_val_file_and_an_existing_run(data, tmp_path):
    lone = tmp_path / "train-x.jsonl"
    lone.write_bytes(data.read_bytes())
    (tmp_path / "train-x.jsonl.sha256").write_text(f"{sha256_file(lone)}  train-x.jsonl\n")
    with pytest.raises(FileNotFoundError, match="val-x.jsonl"):
        train(cfg_for(lone, tmp_path / "o1"), hooks=hooks())
    with pytest.raises(FileNotFoundError, match="LATEST"):
        train(cfg_for(data, tmp_path / "o2", resume=True), hooks=hooks())


def test_nonfinite_validation_stops(data, tmp_path):
    """A NaN in the eval-mode student forward (validation only: training runs in train mode, the
    teacher with diffusion off) at the step-4 validation stops the run as nonfinite."""
    out = tmp_path / "run"
    state = {"armed": False}

    def factory():
        m = tiny_base()

        def poison(module, args, output):
            diffusion = m.encoder.layers[0].self_attn.diffusion_lm
            if state["armed"] and not module.training and diffusion:
                return output * float("nan")
            return output

        m.encoder.norm.register_forward_hook(poison)
        return m

    def on_micro(step, micro):
        if (step, micro) == (4, 0):
            state["armed"] = True

    summary = train(cfg_for(data, out), hooks=TrainHooks(model_factory=factory, on_micro=on_micro))
    assert summary.nonfinite and summary.steps == 4 and not summary.diverged
    rows = read_log(out)
    assert rows[-1] == {"kind": "nonfinite", "step": 4, "where": "validation"}
    assert [r["step"] for r in rows if r["kind"] == "train"] == [1, 2, 3, 4]
    assert not (out / "ckpt-p50").exists()


def test_kill_after_step_zero_snapshot_resumes(reference, data, tmp_path):
    """A kill (no graceful save) before the first periodic snapshot: the step-0 snapshot,
    written after the step-0 validation, makes the run resumable, bit-identically."""
    ref_out, ref = reference
    out = tmp_path / "run"

    def kill(step, micro):
        if (step, micro) == (1, 1):
            raise SimulatedCrash("killed")

    cfg = cfg_for(data, out)
    with pytest.raises(SimulatedCrash):
        train(cfg, hooks=hooks(on_micro=kill))
    assert (out / "state" / "LATEST").read_text("utf-8").strip().startswith("snap-000000-")
    second = train(replace(cfg, resume=True), hooks=hooks())
    assert second.steps == H and second.val_fixed_start == ref.val_fixed_start
    assert [r["from_step"] for r in read_log(out) if r["kind"] == "resume"] == [0]
    assert_same_weights(final_weights(out), final_weights(ref_out))


def test_torn_final_log_line_is_dropped_on_resume(data, tmp_path):
    out = tmp_path / "run"
    stop = threading.Event()
    cfg = cfg_for(data, out, max_steps=2)
    train(cfg, hooks=hooks(on_micro=stop_at_hook(stop, 2, 0)), stop=stop)
    log = out / "log.jsonl"
    good = log.read_bytes()
    # a torn line in the middle is corruption, not a kill mid-write: refused
    log.write_bytes(b'{"kind": "tr\n' + good)
    with pytest.raises(ValueError, match="unparsable"):
        train(replace(cfg, resume=True), hooks=hooks())
    log.write_bytes(good + b'{"kind": "train", "st')  # torn by a kill mid-write
    summary = train(replace(cfg, resume=True), hooks=hooks())
    assert summary.steps == 2
    raw = log.read_bytes()
    assert b"\r" not in raw
    rows = [json.loads(x) for x in raw.decode().splitlines()]
    assert [r["step"] for r in rows if r["kind"] == "train"] == [1, 2]


def test_straddling_micro_batch_draws_each_row_at_its_epoch():
    exs = [
        TrainExample("a", "train", "s", toks(4, 1), toks(40, 2) + [STOP_ID]),
        TrainExample("b", "train", "s", toks(6, 3), toks(20, 4) + [STOP_ID]),
    ]
    batch = pack_batch(exs, pad_id=PAD_ID)
    got = T._draw_rows(batch, [2, 3], arm="m2", seed=0, rho=0.5)
    for row, epoch in ((0, 2), (1, 3)):
        want = draw(batch, arm="m2", seed=0, epoch=epoch)
        for f in fields(Draws):
            assert torch.equal(getattr(got, f.name)[row], getattr(want, f.name)[row]), f.name
    # row 1 is not drawn at row 0's epoch (p_mask is continuous: equal only by a keyed collision)
    assert got.p_mask[1] != draw(batch, arm="m2", seed=0, epoch=2).p_mask[1]


# --- validation selection, tokens seen, resume provenance, kills before the step-0 snapshot -----


def mixed_val_examples(n_general: int = 40, n_math: int = 10) -> list[TrainExample]:
    """A val file as the data pipeline writes it: sorted by id, every `bx-` id before every
    `gsm-` id."""
    out = []
    for source, prefix, n in (("bactrian-x", "bx", n_general), ("gsm8k-es", "gsm", n_math)):
        for i in range(n):
            out.append(
                TrainExample(
                    id=f"{prefix}-{i:03d}",
                    split="val",
                    source=source,
                    prompt_ids=toks(3, 5000 + i),
                    target_ids=toks(20, 6000 + i) + [STOP_ID],
                )
            )
    return sorted(out, key=lambda e: e.id)


def test_val_selection_is_per_source_round_robin_and_identical_across_arms(tmp_path):
    exs = mixed_val_examples()
    cfg_m1 = cfg_for(tmp_path / "t.jsonl", tmp_path / "o1", arm="m1", val_max=16)
    cfg_m2 = replace(cfg_m1, arm="m2", out_dir=tmp_path / "o2")
    by_id_prefix = sorted(exs, key=lambda e: e.id)[:16]
    assert {e.source for e in by_id_prefix} == {"bactrian-x"}  # what the old rule would give
    vs1, vs2 = T._val_set(exs, cfg_m1), T._val_set(exs, cfg_m2)
    assert vs1.n_examples == 16 and vs1.source_counts == {"bactrian-x": 8, "gsm8k-es": 8}
    ids1 = [i for b in vs1.batches for i in b.example_ids]
    assert ids1 == [i for b in vs2.batches for i in b.example_ids]
    assert vs1.fixed_sha256 == vs2.fixed_sha256 and vs2.source_counts == vs1.source_counts
    assert ids1 == sorted(ids1)
    assert any(i.startswith("gsm-") for i in ids1) and any(i.startswith("bx-") for i in ids1)
    # deterministic, and independent of the order the file was read in
    assert [e.id for e in T.select_val_examples(reversed(exs), 16)] == ids1
    # a set that fits is taken whole
    assert [e.id for e in T.select_val_examples(exs, 100)] == [e.id for e in exs]
    # one source more than val_max allows is fine; a short source is exhausted, the other fills
    few = mixed_val_examples(n_general=40, n_math=3)
    assert T._val_set(few, cfg_m1).source_counts == {"bactrian-x": 13, "gsm8k-es": 3}


def test_val_records_and_manifest_carry_the_source_counts(reference):
    out, _ = reference
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert manifest["regime"]["validation"]["source_counts"] == {"gsm8k-es": 2}
    for row in (r for r in read_log(out) if r["kind"] == "val"):
        assert row["source_counts"] == {"gsm8k-es": 2}


def test_tokens_are_real_prompt_plus_target_not_padded(reference, data):
    out, _ = reference
    lengths = {e.id: len(e.prompt_ids) + len(e.target_ids) for e in T.read_train(data)}
    for row in train_rows(out):
        assert row["tokens"] == sum(lengths[i] for i in row["example_ids"])
        assert row["tokens_padded"] >= row["tokens"]
    assert any(r["tokens_padded"] > r["tokens"] for r in train_rows(out))  # grouping pads


def stopped_run(data, tmp_path, **kw):
    out = tmp_path / "run"
    stop = threading.Event()
    cfg = cfg_for(data, out, max_steps=3, **kw)
    train(cfg, hooks=hooks(on_micro=stop_at_hook(stop, 2, 0)), stop=stop)
    return out, cfg


def edit_json(path: Path, update) -> None:
    obj = json.loads(path.read_text("utf-8"))
    update(obj)
    path.write_text(json.dumps(obj), "utf-8")


def test_sessions_record_versions_gpu_and_machine(data, tmp_path):
    out, _ = stopped_run(data, tmp_path)
    (session,) = [json.loads(x) for x in (out / "sessions.jsonl").read_text("utf-8").splitlines()]
    assert set(session["versions"]) == {"torch", "transformers", "peft"}
    assert "gpu" in session and session["node"]


@pytest.mark.parametrize("field", ["key", "revision", "dtype"])
def test_resume_refuses_a_changed_model_key_revision_or_dtype(data, tmp_path, field):
    out, cfg = stopped_run(data, tmp_path)
    edit_json(out / "manifest.json", lambda m: m["model"].__setitem__(field, "changed"))
    with pytest.raises(ValueError, match=f"cannot change the model {field}"):
        train(replace(cfg, resume=True), hooks=hooks())


def test_resume_warns_and_records_a_changed_version_or_gpu(data, tmp_path):
    out, cfg = stopped_run(data, tmp_path)

    def older(lines: list[dict]) -> None:
        lines[-1]["versions"]["torch"] = "0.0.0"
        lines[-1]["gpu"] = "Some Other GPU"

    path = out / "sessions.jsonl"
    rows = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
    older(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    with pytest.warns(UserWarning, match="different environment"):
        summary = train(replace(cfg, resume=True), hooks=hooks())
    assert summary.steps == 3  # not refused
    (resume,) = [r for r in read_log(out) if r["kind"] == "resume"]
    assert resume["provenance_changes"]["torch"][0] == "0.0.0"
    assert resume["provenance_changes"]["gpu"][0] == "Some Other GPU"
    assert len(path.read_text("utf-8").splitlines()) == 2  # the resume added its own session


def test_unchanged_environment_records_no_provenance_change(data, tmp_path):
    out, cfg = stopped_run(data, tmp_path)
    train(replace(cfg, resume=True), hooks=hooks())
    (resume,) = [r for r in read_log(out) if r["kind"] == "resume"]
    assert resume["provenance_changes"] == {}


def test_a_run_killed_before_the_step0_snapshot_says_so(data, tmp_path):
    out, cfg = stopped_run(data, tmp_path)
    shutil.rmtree(out / "state")  # manifest.json stays, state/LATEST never existed
    with pytest.raises(FileExistsError, match="nothing was trained.*delete"):
        train(replace(cfg, resume=False), hooks=hooks())
    with pytest.raises(FileNotFoundError, match="LATEST.*nothing was trained.*delete"):
        train(replace(cfg, resume=True), hooks=hooks())


# --- data checks before the model loads ---------------------------------------------------------


def _no_model() -> None:
    raise AssertionError("the model must not be loaded when the data is refused")


def _refused(cfg: TrainConfig, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        train(cfg, hooks=TrainHooks(model_factory=_no_model))


def _sidecar_copy(src: Path, dst: Path) -> Path:
    dst.write_bytes(src.read_bytes())
    dst.with_name(dst.name + ".sha256").write_text(f"{sha256_file(dst)}  {dst.name}\n", "utf-8")
    return dst


def test_val_file_equal_to_the_train_file_is_refused(data, tmp_path):
    # the same file as validation passed every check and recorded the train hash as val_sha256
    _refused(cfg_for(data, tmp_path / "o1", val_data=data), "is the training file")
    copy = _sidecar_copy(data, tmp_path / "train-copy.jsonl")  # another path, the same bytes
    _refused(cfg_for(data, tmp_path / "o2", val_data=copy), "same sha256")


def test_swapped_split_files_are_refused(data, tmp_path):
    val_path = data.with_name("val-t.jsonl")
    _refused(cfg_for(val_path, tmp_path / "o1", val_data=data), "holds examples of split")
    # a "val" file made of train examples (named val-, rows say split train) cannot be read at all
    fake = _sidecar_copy(data, tmp_path / "val-fake.jsonl")
    with pytest.raises(ValueError, match="in a val file"):
        train(
            cfg_for(data, tmp_path / "o2", val_data=fake),
            hooks=TrainHooks(model_factory=_no_model),
        )


def test_an_example_id_in_both_files_is_refused(data, tmp_path):
    leaked = TrainExample(
        id="ex00",  # the id of a training example
        split="val",
        source="gsm8k-es",
        prompt_ids=toks(4, 7),
        target_ids=toks(24, 8) + [STOP_ID],
    )
    _, val_path = write_train([leaked], tmp_path / "other", tag="t")
    _refused(cfg_for(data, tmp_path / "o1", val_data=val_path), "ids are in both")


def test_an_empty_split_is_refused_even_with_max_steps(data, tmp_path):
    only_val = [TrainExample("v1", "val", "gsm8k-es", toks(4, 1), toks(24, 2) + [STOP_ID])]
    only_train = [TrainExample("t1", "train", "gsm8k-es", toks(4, 3), toks(24, 4) + [STOP_ID])]
    empty_train = write_train(only_val, tmp_path / "a", tag="t")[0]
    # max_steps is set: the explicit horizon used to return before any n_train check, and the
    # sampler then looped forever on empty permutations
    _refused(cfg_for(empty_train, tmp_path / "o1", max_steps=2), "training split is empty")
    empty_val = write_train(only_train, tmp_path / "b", tag="t")[0]
    _refused(cfg_for(empty_val, tmp_path / "o2", max_steps=2), "validation split is empty")
    for max_steps in (None, 2):
        with pytest.raises(ValueError, match="training split is empty"):
            horizon(n_train=0, cfg=replace(cfg_for(data, tmp_path / "o3"), max_steps=max_steps))


# --- a stop during a validation -----------------------------------------------------------------

VAL_MAX = 3  # the data holds 3 val examples: two validation micro-batches (2 + 1)
TIMING_KEYS = {"elapsed_s", "tokens_per_s", "peak_mem_gib"}


@pytest.fixture(scope="module")
def reference_val3(data, tmp_path_factory):
    """The uninterrupted m2 run over H = 8 with a two-micro-batch validation."""
    out = tmp_path_factory.mktemp("ref-val3")
    return out, train(cfg_for(data, out, val_max=VAL_MAX), hooks=hooks())


def stop_in_validation(event: threading.Event, step: int, micro: int):
    def on_val_micro(s: int, m: int) -> None:
        if (s, m) == (step, micro):
            event.set()

    return on_val_micro


def val_rows(out: Path) -> list[dict]:
    return [r for r in read_log(out) if r["kind"] == "val"]


def untimed(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in TIMING_KEYS} for r in rows]


def assert_same_run(out: Path, summary, ref_out: Path, ref) -> None:
    """Weights, train and val records, checkpoints and the summary of a stopped-and-resumed run
    equal the uninterrupted run's (timings aside)."""
    assert_same_weights(final_weights(out), final_weights(ref_out))
    assert untimed(train_rows(out)) == untimed(train_rows(ref_out))
    assert val_rows(out) == val_rows(ref_out)
    assert replace(summary, final_ckpt=None) == replace(ref, final_ckpt=None)
    assert summary.final_ckpt == out / "ckpt-p100"
    for name in ("ckpt-p25", "ckpt-p50", "ckpt-p75", "ckpt-p100"):
        meta = json.loads((out / name / "step.json").read_text("utf-8"))
        assert meta == json.loads((ref_out / name / "step.json").read_text("utf-8"))


def latest_state(out: Path) -> dict:
    latest = (out / "state" / "LATEST").read_text("utf-8").strip()
    return json.loads((out / "state" / latest / "state.json").read_text("utf-8"))


def test_stop_during_the_step_zero_validation_leaves_a_resumable_run(
    reference_val3, data, tmp_path
):
    ref_out, ref = reference_val3
    out = tmp_path / "run"
    stop = threading.Event()
    cfg = cfg_for(data, out, val_max=VAL_MAX)
    # the flag is set before validation micro-batch 1: micro-batch 0 is done, the rest abandoned
    first = train(cfg, hooks=hooks(on_val_micro=stop_in_validation(stop, 0, 1)), stop=stop)
    assert first.stopped and first.steps == 0 and first.val_fixed_start is None
    assert val_rows(out) == []  # the abandoned validation writes no record
    state = latest_state(out)
    assert state["step"] == 0 and state["pending_validation"] is True
    assert state["val_fixed_start"] is None
    stop_record = read_log(out)[-1]
    assert stop_record["kind"] == "stop" and stop_record["where"] == "validation"
    assert stop_record["step"] == 0 and stop_record["pending_validation"] is True
    second = train(replace(cfg, resume=True), hooks=hooks())
    assert second.val_fixed_start == ref.val_fixed_start
    assert_same_run(out, second, ref_out, ref)
    assert [r["from_step"] for r in read_log(out) if r["kind"] == "resume"] == [0]
    assert latest_state(out)["pending_validation"] is False  # superseded by a regular snapshot


@pytest.mark.parametrize("where", [(4, 1), (4, 0), (8, 0)])
def test_stop_during_a_later_validation_resumes_to_the_uninterrupted_run(
    reference_val3, data, tmp_path, where
):
    """(4, *): the step-4 validation, which precedes the p50 checkpoint; (8, 0): the final one,
    which precedes the p100 checkpoint."""
    ref_out, ref = reference_val3
    out = tmp_path / "run"
    stop = threading.Event()
    cfg = cfg_for(data, out, val_max=VAL_MAX)
    first = train(cfg, hooks=hooks(on_val_micro=stop_in_validation(stop, *where)), stop=stop)
    step = where[0]
    assert first.stopped and first.steps == step and first.final_ckpt is None
    assert [r["step"] for r in val_rows(out)] == ([0] if step == 4 else [0, 4])
    assert [r["step"] for r in train_rows(out)] == list(range(1, step + 1))
    state = latest_state(out)
    assert state["step"] == step and state["pending_validation"] is True
    assert not (out / ("ckpt-p50" if step == 4 else "ckpt-p100")).exists()  # still to come
    second = train(replace(cfg, resume=True), hooks=hooks())
    assert second.steps == H and not second.stopped
    assert_same_run(out, second, ref_out, ref)
    assert [r["from_step"] for r in read_log(out) if r["kind"] == "resume"] == [step]


def test_stop_at_deadline_during_a_validation_is_checked_too(reference_val3, data, tmp_path):
    ref_out, ref = reference_val3
    out = tmp_path / "run"
    clock = {"t": datetime(2026, 12, 3, 6, 0)}

    def on_val_micro(step, micro):
        if (step, micro) == (4, 1):  # the lab cut arrives in the middle of the validation
            clock["t"] = datetime(2026, 12, 3, 6, 51)

    cfg = cfg_for(data, out, val_max=VAL_MAX, stop_at="06:50")
    first = train(cfg, hooks=hooks(now=lambda: clock["t"], on_val_micro=on_val_micro))
    assert first.stopped and first.steps == 4
    assert read_log(out)[-1]["reason"] == "stop_at"
    second = train(replace(cfg, resume=True, stop_at=None), hooks=hooks())
    assert_same_run(out, second, ref_out, ref)


def test_a_resume_killed_after_the_pending_validation_does_not_log_it_twice(
    reference_val3, data, tmp_path, monkeypatch
):
    """The resumed session logs the pending val record, then dies before its snapshot (the p50
    checkpoint raises): the next resume starts again from the pending snapshot, and the val
    record of that step appears once."""
    ref_out, ref = reference_val3
    out = tmp_path / "run"
    stop = threading.Event()
    cfg = cfg_for(data, out, val_max=VAL_MAX)
    train(cfg, hooks=hooks(on_val_micro=stop_in_validation(stop, 4, 1)), stop=stop)
    original = T._save_checkpoint

    def crashing(*args, **kwargs):
        raise SimulatedCrash("killed after the validation record")

    monkeypatch.setattr(T, "_save_checkpoint", crashing)
    with pytest.raises(SimulatedCrash):
        train(replace(cfg, resume=True), hooks=hooks())
    assert [r["step"] for r in val_rows(out)] == [0, 4]
    assert latest_state(out)["pending_validation"] is True  # still the pending snapshot
    monkeypatch.setattr(T, "_save_checkpoint", original)
    second = train(replace(cfg, resume=True), hooks=hooks())
    assert_same_run(out, second, ref_out, ref)


def test_validation_consumes_no_rng(data, tmp_path):
    """The RNG states seen before, during and after the step-4 validation are all equal: the
    validation consumes none of the python, numpy or torch generators the training path uses."""
    import random

    import numpy as np

    def states():
        return (random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state())

    seen: list = []

    def on_val_micro(step, micro):
        if step == 4:
            seen.append(states())

    def on_micro(step, micro):
        if (step, micro) == (5, 0):
            seen.append(states())

    train(
        cfg_for(data, tmp_path / "run", val_max=VAL_MAX, max_steps=5),
        hooks=hooks(on_val_micro=on_val_micro, on_micro=on_micro),
    )
    assert len(seen) == 3  # two validation micro-batches, then the first micro-batch of update 5
    for other in seen[1:]:
        assert other[0] == seen[0][0] and other[1] == seen[0][1]
        assert torch.equal(other[2], seen[0][2])


def test_the_resumed_pending_validation_is_superseded_off_the_snapshot_cadence(
    reference_val3, data, tmp_path
):
    """save_every = 3 does not hit step 4: after running the pending step-4 validation the resume
    still publishes a snapshot, so a kill in update 5 resumes from a snapshot that is not
    pending (the validation is not run, nor logged, a second time)."""
    ref_out, ref = reference_val3
    out = tmp_path / "run"
    stop = threading.Event()
    cfg = cfg_for(data, out, val_max=VAL_MAX, save_every=3)
    train(cfg, hooks=hooks(on_val_micro=stop_in_validation(stop, 4, 1)), stop=stop)
    assert latest_state(out)["pending_validation"] is True

    def kill(step, micro):
        if (step, micro) == (5, 0):
            raise SimulatedCrash("killed in update 5")

    with pytest.raises(SimulatedCrash):
        train(replace(cfg, resume=True), hooks=hooks(on_micro=kill))
    state = latest_state(out)
    assert state["step"] == 4 and state["pending_validation"] is False
    second = train(replace(cfg, resume=True), hooks=hooks())
    assert_same_run(out, second, ref_out, ref)


# ---------------------------------------------------------------- gradient clip (2026-12-03)


@pytest.fixture
def step_norms():
    """The total L2 norm of the gradients seen by each optimizer step (after any clip)."""
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    seen: list[float] = []

    def pre(optimizer, args, kwargs):
        grads = [p.grad for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        seen.append(float(torch.nn.utils.get_total_norm(grads)))

    handle = register_optimizer_step_pre_hook(pre)
    yield seen
    handle.remove()


def test_a_tiny_max_grad_norm_clips_every_update(data, tmp_path, step_norms):
    out = tmp_path / "run"
    clip = 1e-6
    train(cfg_for(data, out, max_steps=3, max_grad_norm=clip), hooks=hooks())
    rows = train_rows(out)
    assert len(rows) == 3 and len(step_norms) == 3
    for r, post in zip(rows, step_norms, strict=True):
        assert isinstance(r["grad_norm"], float) and r["grad_norm"] > clip
        assert r["grad_clipped"] is True
        assert post == pytest.approx(clip, rel=1e-4)  # the step sees the clipped gradient


def test_no_clip_matches_a_huge_max_grad_norm_and_logs_the_norm(data, tmp_path, step_norms):
    a, b = tmp_path / "none", tmp_path / "huge"
    train(cfg_for(data, a, max_steps=3, max_grad_norm=None), hooks=hooks())
    train(cfg_for(data, b, max_steps=3, max_grad_norm=1e12), hooks=hooks())
    assert_same_weights(final_weights(a), final_weights(b))
    ra, rb = train_rows(a), train_rows(b)
    assert [r["grad_norm"] for r in ra] == [r["grad_norm"] for r in rb]
    assert not any(r["grad_clipped"] for r in ra + rb)
    assert all(r["grad_norm"] > 0 for r in ra)
    # without a clip the step sees exactly the logged norm
    assert step_norms[:3] == pytest.approx([r["grad_norm"] for r in ra], rel=1e-6)


def test_the_default_clips_at_one_and_the_manifest_records_it(reference):
    out, _ = reference
    man = json.loads((out / "manifest.json").read_text("utf-8"))
    assert man["regime"]["grad_clip"] == {"max_norm": 1.0, "norm_type": 2}
    assert man["config"]["max_grad_norm"] == 1.0
    rows = train_rows(out)
    assert all(r["grad_clipped"] == (r["grad_norm"] > 1.0) for r in rows)


def test_the_manifest_records_no_clip_as_none(data, tmp_path):
    out = tmp_path / "run"
    train(cfg_for(data, out, max_steps=1, max_grad_norm=None), hooks=hooks())
    man = json.loads((out / "manifest.json").read_text("utf-8"))
    assert man["regime"]["grad_clip"] is None


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_max_grad_norm_must_be_finite_and_positive(data, tmp_path, bad):
    _refused(cfg_for(data, tmp_path / "run", max_grad_norm=bad), "max_grad_norm")


def test_resume_refuses_a_changed_max_grad_norm(data, tmp_path):
    out, cfg = stopped_run(data, tmp_path)
    with pytest.raises(ValueError, match="max_grad_norm"):
        train(replace(cfg, resume=True, max_grad_norm=0.5), hooks=hooks())


def test_a_nonfinite_gradient_with_a_finite_loss_stops_as_nonfinite(data, tmp_path, monkeypatch):
    out = tmp_path / "run"
    real = T._grad_norm

    def poisoned(params):
        norm = real(params)
        return norm * float("nan") if hooks_state["step"] == 2 else norm

    hooks_state = {"step": 0}
    monkeypatch.setattr(T, "_grad_norm", poisoned)

    def on_micro(step, micro):
        hooks_state["step"] = step

    summary = train(cfg_for(data, out), hooks=hooks(on_micro=on_micro))
    assert summary.nonfinite and summary.steps == 1
    last = read_log(out)[-1]
    assert last["kind"] == "nonfinite" and last["step"] == 2 and last["where"] == "gradient"
