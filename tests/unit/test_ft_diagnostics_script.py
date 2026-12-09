"""The CPU-testable wiring of `scripts/ft_diagnostics.py` (Task 9, review fix round 1):
- `--ar-teacher`: base key and dtype from run manifests in the bench's real format;
- `timing`: cell selection, population, frozen batches and the tokenizer check, with the GPU
  pieces (loader, decode, CUDA sync, clock) injected;
- D2b canvas selection over a mixed-source validation set.
No weights, no GPU."""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import sys
import weakref
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from dllm_planners.analysis.commit_diag import canvas_pool, pard_canvases
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models import registry
from dllm_planners.models.nemotron import STOP_ID
from dllm_planners.models.nemotron_batch import NemotronBatchAdapter
from dllm_planners.models.nemotron_lora import lora_impl
from dllm_planners.runs import PROFILES, RunConfig
from dllm_planners.runs.config import make_manifest
from dllm_planners.runs.profiles import adapter_profiles
from dllm_planners.trace.io import write_manifest
from tests.integration.test_bench_nemotron_stub import DLLM, Model, NemTok, batched, make
from tests.support.tiny_nemotron import tiny_base, with_lora

ROOT = Path(__file__).resolve().parents[2]
FT = "nemotron-labs-diffusion-3b-ft-m1"


def script():
    spec = importlib.util.spec_from_file_location(
        "ft_diagnostics_script", ROOT / "scripts" / "ft_diagnostics.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses in the script look their module up
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ft_registry(tmp_path, monkeypatch):
    """The real registry plus the adapter key FT over the Nemotron base (fingerprint and path
    are placeholders: nothing here reads the adapter files), installed for the test, with FT's
    profile registered as `runs/profiles.py` does at import."""
    data = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text("utf-8"))
    data["models"][FT] = {
        "adapter_of": DLLM,
        "adapter": {"path": "artifacts/none", "fingerprint": "a" * 64, "scope": "bidirectional"},
    }
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(data), "utf-8")
    monkeypatch.setattr(registry, "REGISTRY_PATH", path)
    for key, profile in adapter_profiles(PROFILES, registry.load_registry()).items():
        monkeypatch.setitem(PROFILES, key, profile)
    return registry.load_registry()


# ---------------------------------------------------------------- --ar-teacher


class BF16Model(Model):
    def parameters(self):
        return iter([torch.zeros(1, dtype=torch.bfloat16)])


def bench_manifest(key: str) -> dict:
    """A manifest built by the bench's own `make_manifest` (dtype.effective is
    `str(param dtype)`, "torch.bfloat16"), for model `key`."""
    cfg = RunConfig(
        model=DLLM, planner="threshold-prefix", tau=0.9, max_new_tokens=64, dtype="bf16"
    )
    manifest = make_manifest(
        cfg,
        PROFILES[DLLM],
        registry.get_entry(DLLM),
        NemotronBatchAdapter(BF16Model(), mode="diffusion"),
        NemTok(),
        build_planner("threshold-prefix", tau=0.9),
        torch.tensor([5, 6, 7]),
    )
    return {**manifest, "model": {**manifest["model"], "key": key}}


def test_teacher_base_reads_the_bench_dtype_and_resolves_adapters(tmp_path, ft_registry):
    module = script()
    runs = []
    for name, key in (("m0", DLLM), ("m1", FT)):
        manifest = bench_manifest(key)
        assert manifest["dtype"]["effective"] == "torch.bfloat16"  # the real format
        write_manifest(tmp_path / name, manifest)
        runs.append(tmp_path / name)
    assert module.teacher_base(runs, ft_registry) == (DLLM, "bf16")
    other = bench_manifest(DLLM)
    other["dtype"] = {**other["dtype"], "effective": "torch.float32"}
    write_manifest(tmp_path / "fp32", other)
    with pytest.raises(ValueError, match="dtype"):
        module.teacher_base([runs[0], tmp_path / "fp32"], ft_registry)  # two dtypes
    with pytest.raises(ValueError, match="bf16 or fp16"):
        module.teacher_base([tmp_path / "fp32"], ft_registry)


# ---------------------------------------------------------------- timing


def plain(model=DLLM, batch=2):
    return {**batched("threshold-prefix", [0.9], batch=batch), "model": model}


def scaled(scale, model=DLLM):
    return {**plain(model), "conf_scale": scale}


class ShiftTok(NemTok):
    """Another tokenizer: every id shifted by one."""

    def __call__(self, text, **kwargs):
        out = super().__call__(text, **kwargs)
        out.input_ids = out.input_ids + 1
        return out


def fakes(tokenizers=None):
    log = {"tok": [], "load": [], "decode": []}

    def tokenizer_loader(key, entry):
        log["tok"].append((key, entry["hf_id"], entry.get("adapter_key")))
        return NemTok()

    def load(key, cell):
        log["load"].append((key, cell.cell_id))
        return f"h-{key}", (tokenizers or {}).get(key, NemTok())

    def decode(handle, key, cell, prompts, batch):
        log["decode"].append((key, cell.cell_id, tuple(batch), tuple(map(tuple, prompts))))

    ticks = iter(range(1000))
    kwargs = {
        "load": load,
        "decode": decode,
        "sync": lambda: None,
        "clock": lambda: float(next(ticks)),
        "tokenizer_loader": tokenizer_loader,
        "require_cuda": lambda: None,
        "release": lambda: None,
    }
    return log, kwargs


def test_timing_picks_the_plain_cell_and_freezes_one_batch_list(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(), scaled(1.15), scaled(1.3), plain(FT)])
    plain_ids = {
        c.model: c.cell_id
        for c in module.timing_plan(
            spec.path, [DLLM, FT], tokenizer_loader=lambda k, e: NemTok()
        ).cells.values()
    }
    log, kwargs = fakes()
    out = tmp_path / "timing.csv"
    rows = module.run_timing(spec.path, [FT, DLLM], out, **kwargs)
    # the adapter key first: its tokenizer resolves through the base's registry fields
    base = registry.get_entry(DLLM)
    assert log["tok"] == [(FT, base["hf_id"], FT)]
    # exactly the plain cell of each key (the conf_scale cells are other cells)
    assert log["load"] == [(FT, plain_ids[FT]), (DLLM, plain_ids[DLLM])]
    from dllm_planners.bench.spec import expand

    scaled_ids = {c.cell_id for c in expand(spec) if c.config.conf_scale is not None}
    assert len(scaled_ids) == 2 and not scaled_ids & {d[1] for d in log["decode"]}
    # the same batches (items and prompt ids), in the same order, for both models
    per_model = {k: [d[2:] for d in log["decode"] if d[0] == k] for k in (FT, DLLM)}
    assert per_model[FT] == per_model[DLLM]
    batches = [list(d[0]) for d in per_model[DLLM][1:]]  # after the warm-up
    assert sorted(i for b in batches for i in b) == sorted(i.id for i in spec.items)
    assert all(len(b) <= 2 for b in batches)
    assert [(r.model, r.batch_index) for r in rows] == [
        (k, i) for k in (FT, DLLM) for i in range(len(batches))
    ]
    written = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(written) == len(rows)
    manifest = json.loads(out.with_name("timing-manifest.json").read_text("utf-8"))
    assert manifest["batches"] == batches


def test_timing_refuses_two_plain_cells_for_one_key(tmp_path):
    module = script()
    spec = make(tmp_path, [plain(batch=2), plain(batch=4)])
    log, kwargs = fakes()
    with pytest.raises(ValueError, match="exactly one batched cell"):
        module.run_timing(spec.path, [DLLM], tmp_path / "t.csv", **kwargs)
    assert log["load"] == []


def test_timing_refuses_a_key_whose_tokenizer_gives_other_ids(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    log, kwargs = fakes(tokenizers={FT: ShiftTok()})
    with pytest.raises(ValueError, match="other prompt ids"):
        module.run_timing(spec.path, [DLLM, FT], tmp_path / "t.csv", **kwargs)
    assert {d[0] for d in log["decode"]} == {DLLM}  # FT never decoded
    assert not (tmp_path / "t.csv").exists()


def test_timing_models_path_keeps_its_csv_and_refuses_config_only_flags(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    log, kwargs = fakes()
    out = tmp_path / "timing.csv"
    module.run_timing(spec.path, [DLLM], out, **kwargs)
    header = out.read_text("utf-8").splitlines()[0]
    assert header == ",".join(module.TIMING_FIELDS)
    manifest = json.loads(out.with_name("timing-manifest.json").read_text("utf-8"))
    assert manifest["models"] == [DLLM] and "configs" not in manifest
    assert not list(tmp_path.glob("timing-pass*.jsonl"))
    for flag in (["--passes", "2"], ["--batch-size", "1"], ["--limit", "2"]):
        argv = ["timing", "--spec", str(spec.path), "--models", DLLM, "--out", str(out), *flag]
        with pytest.raises(SystemExit, match="--config only"):
            module.main(argv)
    with pytest.raises(SystemExit):  # --models and --config are mutually exclusive
        module.build_parser().parse_args(
            ["timing", "--spec", "s", "--models", DLLM, "--config", DLLM, "--out", "o"]
        )


# ---------------------------------------------------------------- timing: configurations

AR = "nemotron-labs-diffusion-3b-ar"


def test_parse_config_defaults_options_and_syntax_errors():
    module = script()
    c = module.parse_config(DLLM)
    assert (c.model, c.lora_impl, c.decode_rows, c.finished_rows) == (
        DLLM,
        "peft-fp32",
        "all",
        "keep",  # the bench's BATCHED_FINISHED_ROWS
    )
    c = module.parse_config(f"{FT},finished_rows=drop,lora_impl=fused-bf16,decode_rows=active")
    assert c.policy == ("fused-bf16", "active", "drop")
    assert c.config_id == f"{FT},lora_impl=fused-bf16,decode_rows=active,finished_rows=drop"
    for bad in (
        "",
        "lora_impl=fused-bf16",
        f"{FT},lora_impl=int8",
        f"{FT},decode_rows=some",
        f"{FT},finished_rows=keep,finished_rows=drop",
        f"{FT},batch=4",
        f"{FT},fused-bf16",
    ):
        with pytest.raises(argparse.ArgumentTypeError):
            module.parse_config(bad)


def test_config_refusals_come_before_any_gpu_work(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    cfg = module.parse_config
    module.check_configs([cfg(f"{FT},lora_impl=merged-bf16,decode_rows=active"), cfg(DLLM)])
    cases = [
        ([cfg(f"{DLLM},lora_impl=fused-bf16")], "no adapter"),
        ([cfg(f"{AR},decode_rows=active")], "Nemotron diffusion"),
        ([cfg(DLLM), cfg(DLLM)], "twice"),
        ([cfg("llada-8b-instruct")], "no batched decoder"),
        ([], "at least one"),
    ]
    gpu = []
    for configs, message in cases:
        log, kwargs = fakes()
        kwargs["require_cuda"] = lambda: gpu.append(1)
        with pytest.raises(ValueError, match=message):
            module.run_timing_configs(spec.path, configs, tmp_path / "t.csv", **kwargs)
        assert log["load"] == [] and log["tok"] == [] and gpu == []
    with pytest.raises(ValueError, match="passes"):
        module.run_timing_configs(spec.path, [cfg(DLLM)], tmp_path / "t.csv", passes=0, **kwargs)
    assert log["load"] == [] and log["tok"] == [] and gpu == []  # passes=0: no GPU work either
    assert not (tmp_path / "t.csv").exists()


def test_round_trip_reverses_even_passes():
    from dllm_planners.analysis.commit_diag import TimingConfig, round_trip

    a, b, c = (TimingConfig(k) for k in "abc")
    assert round_trip([a, b, c], 3) == [[a, b, c], [c, b, a], [a, b, c]]
    assert round_trip([a], 1) == [[a]]


class Handle:
    """A loaded model: its LoRA implementation lives on it, like on a real model."""

    def __init__(self, key):
        self.key = key
        self.impl = "peft-fp32"


class Scheduler:
    """Fakes for `time_configs` that log every call and check that at most one model is
    resident (a load while another handle is still alive fails: handles are weakly tracked)."""

    def __init__(self):
        self.events = []
        self.mem = []  # reset/read calls of the peak memory, apart from `events`
        self.live = weakref.WeakSet()
        self.ticks = iter(range(10_000))

    def resident(self):
        gc.collect()
        return len(self.live)

    def load(self, key):
        assert self.resident() == 0, "two models resident"
        handle = Handle(key)
        self.live.add(handle)
        self.events.append(("load", key))
        return handle

    def release(self):
        self.events.append(("release",))

    def set_impl(self, handle, impl):
        handle.impl = impl
        self.events.append(("set", impl))

    def read_impl(self, handle):
        return handle.impl

    def decode(self, handle, cfg, batch):
        self.events.append(("decode", cfg.config_id, tuple(batch), handle.impl))
        return tuple(batch)

    def reset_peak(self):
        self.mem.append("reset")

    def read_peak(self):
        self.mem.append("read")
        return float(self.mem.count("read"))

    def kwargs(self):
        return {
            "load": self.load,
            "decode": self.decode,
            "set_impl": self.set_impl,
            "read_impl": self.read_impl,
            "sync": lambda: None,
            "clock": lambda: float(next(self.ticks)),
            "release": self.release,
            "reset_peak": self.reset_peak,
            "read_peak": self.read_peak,
        }


def test_time_configs_shares_loads_switches_impls_and_warms_up_on_changes():
    from dllm_planners.analysis.commit_diag import TimingConfig, time_configs

    a = TimingConfig(DLLM)
    b = TimingConfig(FT)
    c = TimingConfig(FT, lora_impl="fused-bf16")
    d = TimingConfig(FT, lora_impl="fused-bf16", finished_rows="drop")
    batches = [["x", "y"], ["z"]]
    fake = Scheduler()
    seen = []
    rows = time_configs(
        [a, b, c, d],
        batches,
        passes=2,
        on_batch=lambda row, batch, result: seen.append((row, tuple(batch), result)),
        **fake.kwargs(),
    )

    def run(cfg, impl, warm):
        warmup = [("decode", cfg.config_id, ("x", "y"), impl)] if warm else []
        return warmup + [("decode", cfg.config_id, tuple(bt), impl) for bt in batches]

    expected = (
        [("load", DLLM)]
        + run(a, "peft-fp32", True)
        + [("release",), ("load", FT)]
        + run(b, "peft-fp32", True)
        + [("set", "fused-bf16"), ("release",)]  # the switch is followed by a release
        + run(c, "fused-bf16", True)
        + run(d, "fused-bf16", True)  # policy change: warm-up, no switch
        # pass 2, reversed: d again on the same load and state, so no warm-up
        + run(d, "fused-bf16", False)
        + run(c, "fused-bf16", True)
        + [("set", "peft-fp32"), ("release",)]
        + run(b, "peft-fp32", True)
        + [("release",), ("load", DLLM)]
        + run(a, "peft-fp32", True)
        + [("release",)]
    )
    assert fake.events == expected
    assert fake.resident() == 0
    # the peak memory is reset before and read after each timed batch (16 batches), never for a
    # warm-up
    assert fake.mem == ["reset", "read"] * 16
    assert [r.peak_mem_gib for r in rows] == [float(i) for i in range(1, 17)]
    order = [(r.pass_index, r.config_id) for r in rows[:: len(batches)]]
    assert order == [(1, x.config_id) for x in (a, b, c, d)] + [
        (2, x.config_id) for x in (d, c, b, a)
    ]
    assert [r.lora_impl for r in rows[:: len(batches)]] == [
        "peft-fp32", "peft-fp32", "fused-bf16", "fused-bf16",
        "fused-bf16", "fused-bf16", "peft-fp32", "peft-fp32",
    ]  # fmt: skip
    assert all(r.elapsed_s == 1.0 for r in rows)  # one tick per timed decode
    assert [(r.batch_index, r.n_samples) for r in rows[:2]] == [(0, 2), (1, 1)]
    assert [s[1:] for s in seen] == [(tuple(bt), tuple(bt)) for _ in range(8) for bt in batches]


def test_time_configs_restores_peft_and_releases_on_an_error():
    from dllm_planners.analysis.commit_diag import TimingConfig, time_configs

    fake = Scheduler()

    def failing(handle, cfg, batch):
        if handle.impl == "merged-bf16" and batch == ["z"]:
            raise RuntimeError("out of memory")
        return fake.decode(handle, cfg, batch)

    kwargs = fake.kwargs() | {"decode": failing}
    with pytest.raises(RuntimeError, match="out of memory"):
        time_configs(
            [TimingConfig(FT, lora_impl="merged-bf16")], [["x"], ["z"]], passes=1, **kwargs
        )
    assert fake.events[-2:] == [("set", "peft-fp32"), ("release",)]


def test_time_configs_refuses_an_impl_the_model_does_not_report():
    from dllm_planners.analysis.commit_diag import TimingConfig, time_configs

    fake = Scheduler()
    kwargs = fake.kwargs() | {"set_impl": lambda handle, impl: None}  # a switch that does nothing
    with pytest.raises(ValueError, match="reports lora_impl 'peft-fp32'"):
        time_configs([TimingConfig(FT, lora_impl="peft-bf16")], [["x"]], passes=1, **kwargs)
    assert fake.resident() == 0


def fake_result(prompts, finished_rows):
    rows, stats = [], []
    for i, p in enumerate(prompts):
        rows.append(
            SimpleNamespace(
                output_ids=tuple(p) + (40 + i, STOP_ID),
                prompt_len=len(p),
                stopped_by="stop_token",
                counters=SimpleNamespace(
                    nfe_by_role={"prefill": 1, "decode": 3}, tokens_processed=9
                ),
            )
        )
        stats.append(
            SimpleNamespace(
                batch_fwd=7, row_present_fwd=6 if finished_rows == "drop" else 7, row_active_fwd=4
            )
        )
    return SimpleNamespace(
        rows=tuple(rows), stats=tuple(stats), finished_rows=finished_rows, batch_size=len(prompts)
    )


def written_rows(path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def test_run_timing_configs_writes_csv_jsonl_and_manifest(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(batch=4), plain(FT, batch=4)])
    log, kwargs = fakes()
    calls = []
    impls = {}

    def decode(handle, key, cell, prompts, batch, *, finished_rows, decode_rows):
        calls.append(
            (key, tuple(batch), finished_rows, decode_rows, impls.get(handle, "peft-fp32"))
        )
        return fake_result(prompts, finished_rows)

    peaks = iter(range(1, 1000))
    kwargs |= {
        "decode": decode,
        "set_impl": lambda handle, impl: impls.__setitem__(handle, impl),
        "read_impl": lambda handle: impls.get(handle, "peft-fp32"),
        "adapter_info_of": lambda handle: {"fingerprint": "f" * 64, "step": 7},
        "reset_peak": lambda: None,
        "read_peak": lambda: float(next(peaks)),
    }
    configs = [
        module.parse_config(DLLM),
        module.parse_config(f"{FT},decode_rows=active,finished_rows=drop"),
        module.parse_config(f"{FT},lora_impl=fused-bf16,decode_rows=active,finished_rows=drop"),
    ]
    out = tmp_path / "phase2.csv"
    rows = module.run_timing_configs(
        spec.path, configs, out, passes=2, batch_size=2, limit=3, **kwargs
    )
    # --limit 3: the first three ids; --batch-size 2 overrides the cells' 4
    first3 = sorted(i.id for i in spec.items)[:3]
    manifest = json.loads(out.with_name("phase2-manifest.json").read_text("utf-8"))
    batches = manifest["batches"]
    assert sorted(i for b in batches for i in b) == first3
    assert [len(b) for b in batches] == [2, 1]
    assert manifest["batch_size"] == 2 and manifest["limit"] == 3 and manifest["n_items"] == 3
    assert manifest["passes"] == 2 and manifest["record_steps"] is False
    ids = [c.config_id for c in configs]
    assert manifest["order"] == [ids, ids[::-1]]
    assert manifest["lora_impl_read_back"] == {
        "1": {ids[0]: "peft-fp32", ids[1]: "peft-fp32", ids[2]: "fused-bf16"},
        "2": {ids[0]: "peft-fp32", ids[1]: "peft-fp32", ids[2]: "fused-bf16"},
    }
    assert [c["outputs"] for c in manifest["configs"]] == [
        {"1": f"phase2-pass1-config{i}.jsonl", "2": f"phase2-pass2-config{i}.jsonl"}
        for i in range(3)
    ]
    assert "lora_impl" in manifest["warmup"] and "load" in manifest["warmup"]
    assert manifest["complete"] is True
    # the peak memory: one value per batch in the CSV, the max per (pass, config) in the manifest
    assert [w["peak_mem_gib"] for w in written_rows(out)] == [str(float(i)) for i in range(1, 13)]
    assert manifest["peak_mem_gib"]["1"] == {ids[0]: 2.0, ids[1]: 4.0, ids[2]: 6.0}
    assert manifest["peak_mem_gib"]["2"] == {ids[2]: 8.0, ids[1]: 10.0, ids[0]: 12.0}
    # provenance: hardware, versions (CUDA, peft), each key's id and revision, the adapters
    prov = manifest["provenance"]
    assert {"gpu", "driver", "vram_gib", "compute_capability"} <= set(prov["hardware"])
    assert {"torch", "transformers", "cuda", "peft", "python"} <= set(prov["versions"])
    assert prov["versions"]["peft"] == metadata.version("peft")
    base = registry.get_entry(DLLM)
    for key in (DLLM, FT):
        assert prov["models"][key]["hf_id"] == base["hf_id"]
        assert prov["models"][key]["revision"] == base["revision"]
    assert prov["models"][FT]["adapter"]["fingerprint"] == "a" * 64
    assert prov["models"][DLLM]["adapter"] is None
    assert prov["adapter_info"] == {FT: {"fingerprint": "f" * 64, "step": 7}}  # base: none
    cell = manifest["cells"][FT]
    assert cell["cell_id"] == manifest["cell_ids"][FT]
    wanted = ("planner", "tau", "max_new_tokens", "dtype", "seed")
    assert {k: cell["run_config"][k] for k in wanted} == {
        "planner": "threshold-prefix", "tau": 0.9, "max_new_tokens": 64, "dtype": "fp16", "seed": 0,
    }  # fmt: skip
    assert cell["run_config"]["model"] == FT and "rate_kind" in cell
    # one load per key run; the policy and impl reach the decode
    assert [k for k, _ in log["load"]] == [DLLM, FT, DLLM]
    assert {(c[0], c[2], c[3], c[4]) for c in calls} == {
        (DLLM, "keep", "all", "peft-fp32"),
        (FT, "drop", "active", "peft-fp32"),
        (FT, "drop", "active", "fused-bf16"),
    }
    written = written_rows(out)
    assert list(written[0]) == list(module.CONFIG_TIMING_FIELDS)
    assert len(written) == len(rows) == 2 * 3 * 2
    assert {w["batch_size"] for w in written} == {"2"}
    assert [(w["pass"], w["config_id"]) for w in written[::2]] == [
        ("1", ids[0]), ("1", ids[1]), ("1", ids[2]), ("2", ids[2]), ("2", ids[1]), ("2", ids[0])
    ]  # fmt: skip
    assert written[4]["lora_impl"] == "fused-bf16" and written[4]["decode_rows"] == "active"
    for p in (1, 2):
        for i in range(3):
            path = tmp_path / f"phase2-pass{p}-config{i}.jsonl"
            lines = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
            assert [x["item_id"] for x in lines] == [i for b in batches for i in b]
            assert [x["batch_index"] for x in lines] == [0, 0, 1]
            first = lines[0]
            assert set(first) == {
                "pass", "config_id", "item_id", "batch_index", "output_ids", "prompt_len",
                "stopped_by", "nfe_by_role", "tokens_processed", "batch_fwd", "row_present_fwd",
                "row_active_fwd",
            }  # fmt: skip
            assert {(x["pass"], x["config_id"]) for x in lines} == {(p, ids[i])}
            assert first["output_ids"][-1] == STOP_ID
            assert first["nfe_by_role"] == {"prefill": 1, "decode": 3}
            assert first["row_present_fwd"] == (7 if i == 0 else 6)


def ok_decode(handle, key, cell, prompts, batch, *, finished_rows, decode_rows):
    return fake_result(prompts, finished_rows)


def cfg_fakes(decode=ok_decode):
    """`fakes()` plus the hooks only the `--config` path takes."""
    log, kwargs = fakes()
    impls = {}
    kwargs |= {
        "decode": decode,
        "set_impl": lambda handle, impl: impls.__setitem__(handle, impl),
        "read_impl": lambda handle: impls.get(handle, "peft-fp32"),
        "adapter_info_of": lambda handle: {"fingerprint": "f" * 64, "step": 7},
        "reset_peak": lambda: None,
        "read_peak": lambda: None,
    }
    return log, kwargs


def test_a_new_run_clears_the_previous_outputs_and_a_crash_leaves_an_incomplete_manifest(
    tmp_path, ft_registry
):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    out = tmp_path / "x.csv"
    manifest_path = out.with_name("x-manifest.json")
    cfg = module.parse_config
    log, kwargs = cfg_fakes()
    module.run_timing_configs(
        spec.path, [cfg(DLLM), cfg(FT), cfg(f"{FT},finished_rows=drop")], out, passes=2, **kwargs
    )
    first = json.loads(manifest_path.read_text("utf-8"))
    assert first["complete"] is True
    assert len(list(tmp_path.glob("x-pass*-config*.jsonl"))) == 6
    # a refused run (here: no config) keeps the previous run's files
    with pytest.raises(ValueError, match="at least one"):
        module.run_timing_configs(spec.path, [], out, **kwargs)
    assert json.loads(manifest_path.read_text("utf-8")) == first
    assert len(list(tmp_path.glob("x-pass*-config*.jsonl"))) == 6

    # a second run, with other configs, crashes on its first decode (after the warm-up it would
    # have written a JSONL line)
    def boom(*args, **kw):
        raise RuntimeError("out of memory")

    log, kwargs = cfg_fakes(decode=boom)
    with pytest.raises(RuntimeError, match="out of memory"):
        module.run_timing_configs(
            spec.path, [cfg(f"{FT},finished_rows=drop")], out, passes=1, **kwargs
        )
    left = json.loads(manifest_path.read_text("utf-8"))
    assert left["complete"] is False  # provisional, never finished
    assert [c["config_id"] for c in left["configs"]] == [cfg(f"{FT},finished_rows=drop").config_id]
    assert left["passes"] == 1 and left["lora_impl_read_back"] == {"1": {}}
    assert list(tmp_path.glob("x-pass*-config*.jsonl")) == []  # none of run 1's six files left
    assert [r["pass"] for r in written_rows(out)] == []


def test_clearing_deletes_only_the_exact_generated_names(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    out = tmp_path / "x.csv"
    cfg = module.parse_config
    survivors = [
        "x-pass1-config0-backup.jsonl",  # a near miss of the glob
        "x-pass1-configA.jsonl",
        "x-passX-config0.jsonl",
        "x-pass1-config0.jsonl.bak",
        "x-pass1-config0.jsonl.old.jsonl",
        "x2-pass1-config0.jsonl",  # another stem
        "x-manifest.json.bak",
    ]
    for name in survivors:
        (tmp_path / name).write_text("keep\n", "utf-8")
    stale = ["x-pass1-config0.jsonl", "x-pass12-config34.jsonl", "x-manifest.json"]
    for name in stale:
        (tmp_path / name).write_text("old\n", "utf-8")
    log, kwargs = cfg_fakes()
    module.run_timing_configs(spec.path, [cfg(DLLM), cfg(FT)], out, passes=1, **kwargs)
    for name in survivors:
        assert (tmp_path / name).read_text("utf-8") == "keep\n", name
    assert not (tmp_path / "x-pass12-config34.jsonl").exists()
    # the stale pass 1 / config 0 name is rewritten by this run, with its own content
    assert (tmp_path / "x-pass1-config0.jsonl").read_text("utf-8") != "old\n"
    assert json.loads((tmp_path / "x-manifest.json").read_text("utf-8"))["complete"] is True


def test_clearing_matches_only_the_numbers_the_writer_produces(tmp_path):
    module = script()
    out = tmp_path / "x.csv"
    keep = [
        "x-pass01-config0.jsonl",  # leading zero: never written
        "x-pass0-config0.jsonl",  # passes are 1-based
        "x-pass1-config00.jsonl",
        "x-pass1-config01.jsonl",
        "x-pass1-config٣.jsonl",  # a non-ASCII decimal digit
        "x-pass١-config0.jsonl",
    ]
    gone = ["x-pass1-config0.jsonl", "x-pass10-config10.jsonl", "x-pass9-config105.jsonl"]
    for name in [*keep, *gone, "x-manifest.json"]:
        (tmp_path / name).write_text("old\n", "utf-8")
    module._clear_previous_outputs(out)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(keep)


def test_clearing_folds_the_stem_case_where_the_filesystem_does(tmp_path):
    module = script()
    # a previous run wrote `timing-...`, this one is given `Timing.csv`: on Windows the same files
    stale = ["timing-pass1-config0.jsonl", "timing-pass2-config1.jsonl", "timing-manifest.json"]
    other = ["other-pass1-config0.jsonl"]
    for name in [*stale, *other]:
        (tmp_path / name).write_text("old\n", "utf-8")
    module._clear_previous_outputs(tmp_path / "Timing.csv", normcase=str.lower)
    assert sorted(p.name for p in tmp_path.iterdir()) == other
    # where names are case-sensitive (POSIX normcase is the identity) the other case is another file
    for name in stale:
        (tmp_path / name).write_text("old\n", "utf-8")
    module._clear_previous_outputs(tmp_path / "Timing.csv", normcase=lambda name: name)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*other, *stale[:2]])


def test_a_stale_jsonl_that_survives_cleanup_is_truncated_not_appended_to(
    tmp_path, ft_registry, monkeypatch
):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    out = tmp_path / "x.csv"
    cfg = module.parse_config
    stale = tmp_path / "x-pass1-config0.jsonl"
    stale.write_text('{"stale": true}\n', "utf-8")
    monkeypatch.setattr(module, "_clear_previous_outputs", lambda *a, **k: None)
    log, kwargs = cfg_fakes()
    module.run_timing_configs(spec.path, [cfg(DLLM), cfg(FT)], out, passes=1, **kwargs)
    lines = [json.loads(x) for x in stale.read_text("utf-8").splitlines()]
    assert lines and all("stale" not in x for x in lines)
    first = [x["item_id"] for x in lines]
    assert len(first) == len(set(first))  # one record per item: no duplicate from an append


def test_the_manifest_records_the_spec_and_dataset_sha(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    out = tmp_path / "x.csv"
    log, kwargs = cfg_fakes()
    module.run_timing_configs(spec.path, [module.parse_config(DLLM)], out, **kwargs)
    recorded = json.loads(out.with_name("x-manifest.json").read_text("utf-8"))["spec"]
    from dllm_planners.bench.spec import load_spec

    loaded = load_spec(spec.path)
    assert recorded["spec_sha"] == loaded.spec_sha
    assert recorded["dataset_sha256"] == loaded.dataset_sha
    assert recorded["dataset_name"] == loaded.dataset_name


def test_the_manifest_is_provisional_before_the_first_load(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    out = tmp_path / "x.csv"
    seen = []
    log, kwargs = cfg_fakes()
    real_load = kwargs["load"]

    def load(key, cell):
        seen.append(json.loads(out.with_name("x-manifest.json").read_text("utf-8"))["complete"])
        return real_load(key, cell)

    module.run_timing_configs(
        spec.path, [module.parse_config(DLLM)], out, **(kwargs | {"load": load})
    )
    assert seen == [False]
    assert json.loads(out.with_name("x-manifest.json").read_text("utf-8"))["complete"] is True


def test_configs_whose_cells_differ_beyond_the_model_are_refused_before_any_gpu_work(
    tmp_path, ft_registry
):
    module = script()
    other = {**batched("threshold-prefix", [0.5], batch=2), "model": FT}
    spec = make(tmp_path, [plain(), other])
    gpu = []
    out = tmp_path / "t.csv"
    out.with_name("t-manifest.json").write_text("{}", "utf-8")  # a previous run's: kept
    log, kwargs = cfg_fakes()
    kwargs["require_cuda"] = lambda: gpu.append(1)
    with pytest.raises(ValueError, match="tau: .*0.9.*0.5") as err:
        module.run_timing_configs(
            spec.path, [module.parse_config(DLLM), module.parse_config(FT)], out, **kwargs
        )
    assert DLLM in str(err.value) and FT in str(err.value)  # the difference names both keys
    assert "model:" not in str(err.value) and "batch_size:" not in str(err.value)
    assert log["load"] == [] and gpu == [] and not out.exists()
    assert out.with_name("t-manifest.json").read_text("utf-8") == "{}"
    # one key is always comparable, and the old --models path does not apply this check
    module.run_timing_configs(spec.path, [module.parse_config(FT)], out, **kwargs)
    log, kwargs = fakes()
    module.run_timing(spec.path, [DLLM, FT], tmp_path / "old.csv", **kwargs)


def test_cell_settings_leave_out_only_the_model_and_the_batch_size(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    cells = module.timing_plan(spec.path, [DLLM, FT], tokenizer_loader=lambda k, e: NemTok()).cells
    a, b = (module.cell_settings(cells[k]) for k in (DLLM, FT))
    assert a == b and "model" not in a and "batch_size" not in a
    assert {"planner", "tau", "max_new_tokens", "dtype", "seed", "chat", "batching",
            "conf_scale", "rate_kind", "eos_suppress"} <= set(a)  # fmt: skip
    module.check_cells_comparable(cells)


def test_an_odd_number_of_passes_above_one_warns_on_stderr(tmp_path, ft_registry, capsys):
    module = script()
    spec = make(tmp_path, [plain()])
    for passes, warns in ((1, False), (2, False), (3, True)):
        log, kwargs = cfg_fakes()
        module.run_timing_configs(
            spec.path, [module.parse_config(DLLM)], tmp_path / "w.csv", passes=passes, **kwargs
        )
        err = capsys.readouterr().err
        assert ("odd" in err and "not balanced" in err) == warns, (passes, err)


def good_row(config_id="c", finished_rows="keep", batch_index=0):
    return SimpleNamespace(
        config_id=config_id, finished_rows=finished_rows, batch_index=batch_index
    )


def test_check_result_reads_back_policy_batch_size_and_prompts():
    module = script()
    prompts = {"a": [5, 6], "b": [7]}
    batch = ["a", "b"]
    ok = fake_result([prompts[i] for i in batch], "drop")
    module.check_result(good_row(finished_rows="drop"), batch, ok, prompts)
    with pytest.raises(ValueError, match="finished_rows='drop', asked 'keep'"):
        module.check_result(good_row(finished_rows="keep"), batch, ok, prompts)
    wrong_size = SimpleNamespace(**{**vars(ok), "finished_rows": "keep", "batch_size": 3})
    with pytest.raises(ValueError, match="ran 3 rows, asked 2"):
        module.check_result(good_row(), batch, wrong_size, prompts)
    short = SimpleNamespace(**{**vars(ok), "finished_rows": "keep", "rows": ok.rows[:1]})
    with pytest.raises(ValueError, match="2 items but 1 result rows"):
        module.check_result(good_row(), batch, short, prompts)
    swapped = fake_result([[5, 9], [7]], "keep")  # the first row's output starts with other ids
    with pytest.raises(ValueError, match="item a: the output does not start with its prompt"):
        module.check_result(good_row(), batch, swapped, prompts)
    longer = fake_result([[5, 6, 1], [7]], "keep")  # same ids, but another prompt length
    with pytest.raises(ValueError, match="item a"):
        module.check_result(good_row(), batch, longer, prompts)


def test_a_result_that_is_not_what_was_asked_stops_the_run(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(batch=2), plain(FT, batch=2)])
    out = tmp_path / "r.csv"

    def ignores_the_policy(handle, key, cell, prompts, batch, *, finished_rows, decode_rows):
        return fake_result(prompts, "keep")  # always keep, whatever was asked

    log, kwargs = cfg_fakes(decode=ignores_the_policy)
    configs = [module.parse_config(DLLM), module.parse_config(f"{FT},finished_rows=drop")]
    with pytest.raises(ValueError, match="ran finished_rows='keep', asked 'drop'"):
        module.run_timing_configs(spec.path, configs, out, **kwargs)
    assert {w["model"] for w in written_rows(out)} == {DLLM}  # nothing of the bad config
    assert not (tmp_path / "r-pass1-config1.jsonl").exists()
    assert json.loads(out.with_name("r-manifest.json").read_text("utf-8"))["complete"] is False


# ---------------------------------------------------------------- timing: plumbing of the defaults


class RecordingAdapter:
    """What `default_timing_decode` needs of an adapter; records the decoder's keyword options."""

    model = SimpleNamespace(device="cpu")

    def __init__(self):
        self.calls = []

    def decode(self, prompts, max_new_tokens, **kwargs):
        self.calls.append({"max_new_tokens": max_new_tokens, **kwargs})
        return "result"


def test_default_timing_decode_forwards_the_policy_to_the_batched_decoder(tmp_path, ft_registry):
    module = script()
    spec = make(tmp_path, [plain(), plain(FT)])
    plan = module.timing_plan(spec.path, [FT], tokenizer_loader=lambda k, e: NemTok())
    cell, batch = plan.cells[FT], plan.batches[0]
    prompts = [plan.prompts[i] for i in batch]
    adapter = RecordingAdapter()
    assert module.default_timing_decode(adapter, FT, cell, prompts, batch) == "result"
    module.default_timing_decode(
        adapter, FT, cell, prompts, batch, finished_rows="drop", decode_rows="active"
    )
    module.default_timing_decode(
        adapter, FT, cell, prompts, batch, finished_rows="keep", decode_rows="all"
    )
    keep_default, drop_active, keep_all = adapter.calls
    assert "decode_rows" not in keep_default and keep_default["finished_rows"] == "keep"
    assert drop_active["decode_rows"] == "active" and drop_active["finished_rows"] == "drop"
    assert "decode_rows" not in keep_all  # "all" is the decoder's default: not passed
    for call in adapter.calls:
        assert call["record_steps"] is False and call["max_new_tokens"] == 64
        assert len(call["seeds"]) == len(batch) and "conf_scale" not in call


def test_default_set_and_read_impl_switch_the_lora_of_the_adapters_model():
    module = script()
    wrapper, bare = with_lora()
    adapter = SimpleNamespace(model=bare)
    assert module._default_read_impl(adapter) == "peft-fp32"
    assert module._default_adapter_info(adapter) is None  # not attached through the registry
    module._default_set_impl(adapter, "fused-bf16")
    assert module._default_read_impl(adapter) == "fused-bf16"
    assert lora_impl(wrapper) == "fused-bf16"  # the PEFT wrapper reads the same model
    module._default_set_impl(SimpleNamespace(model=wrapper), "peft-bf16")  # a wrapper works too
    assert module._default_read_impl(adapter) == "peft-bf16"
    module._default_set_impl(adapter, "peft-fp32")
    assert module._default_read_impl(adapter) == "peft-fp32"
    info = {"path": "p", "fingerprint": "f" * 64, "scope": "bidirectional", "step": 3}
    bare._dllm_adapter = info
    assert module._default_adapter_info(adapter) == info
    assert module._default_adapter_info("a handle without a model") is None


def test_run_timing_configs_end_to_end_on_the_tiny_nemotron_with_a_lora(tmp_path, ft_registry):
    """The real `default_timing_decode`, `_default_set_impl` and `_default_read_impl`, the real
    batched decoder and peak-memory hooks, on the tiny random-weight Nemotron built from the
    pinned remote code (CPU); only the loader, the tokenizer and the CUDA calls are injected.
    Random weights check the mechanics, not speed or quality."""
    module = script()
    spec = make(tmp_path, [plain(batch=2), plain(FT, batch=2)])
    bare_models = {}
    info = {"path": "none", "fingerprint": "a" * 64, "scope": "bidirectional", "step": 5}

    def load(key, cell):
        if key == FT:
            _, bare = with_lora()
            bare._dllm_adapter = info
        else:
            bare = tiny_base()
        bare_models.setdefault(key, []).append(bare)
        return NemotronBatchAdapter(bare, mode="diffusion"), NemTok()

    configs = [
        module.parse_config(DLLM),
        module.parse_config(FT),
        module.parse_config(f"{FT},lora_impl=fused-bf16,decode_rows=active,finished_rows=drop"),
    ]
    out = tmp_path / "tiny.csv"
    rows = module.run_timing_configs(
        spec.path,
        configs,
        out,
        passes=2,
        load=load,
        sync=lambda: None,
        tokenizer_loader=lambda key, entry: NemTok(),
        require_cuda=lambda: None,
    )
    ids = [c.config_id for c in configs]
    manifest = json.loads(out.with_name("tiny-manifest.json").read_text("utf-8"))
    batches = manifest["batches"]
    assert manifest["complete"] is True and manifest["provenance"]["adapter_info"] == {FT: info}
    # DLLM, then FT for the three adjacent runs of its configs (one load), then DLLM again
    assert {k: len(v) for k, v in bare_models.items()} == {DLLM: 2, FT: 1}
    assert lora_impl(bare_models[FT][0]) == "peft-fp32"  # restored before the release
    n = len(batches)
    assert len(rows) == 2 * 3 * n and len(written_rows(out)) == 2 * 3 * n
    assert {w["lora_impl"] for w in written_rows(out) if w["config_id"] == ids[2]} == {"fused-bf16"}
    assert "peak_mem_gib" in written_rows(out)[0]
    plan_ids = [i for b in batches for i in b]
    for p in (1, 2):
        for i, cfg_id in enumerate(ids):
            lines = [
                json.loads(x)
                for x in (tmp_path / f"tiny-pass{p}-config{i}.jsonl")
                .read_text("utf-8")
                .splitlines()
            ]
            assert [x["item_id"] for x in lines] == plan_ids
            assert {(x["pass"], x["config_id"]) for x in lines} == {(p, cfg_id)}
            assert all(x["output_ids"] and x["prompt_len"] > 0 for x in lines)

    # the same config twice (pass 1 and pass 2) decodes the same tokens: seeded, deterministic
    def outputs(p, i):
        path = tmp_path / f"tiny-pass{p}-config{i}.jsonl"
        return [json.loads(x)["output_ids"] for x in path.read_text("utf-8").splitlines()]

    for i in range(3):
        assert outputs(1, i) == outputs(2, i)


# ---------------------------------------------------------------- D2b selection


@dataclass
class Ex:
    id: str
    source: str
    prompt_ids: list[int]
    target_ids: list[int]


def mixed_val():
    """A val set sorted by id, as `read_train` returns it: every Bactrian-X id before every
    GSM8K-es id, each example with 3 full blocks (every block holds a canvas)."""
    target = list(range(200, 295)) + [STOP_ID]
    bx = [Ex(f"bx-{i:03d}", "bactrian", [5, 6], target) for i in range(10)]
    gsm = [Ex(f"gsm-{i:03d}", "gsm8k", [5, 6], target) for i in range(4)]
    return bx + gsm


def test_canvases_cover_every_source_and_spread_over_examples():
    exs = mixed_val()
    pool = canvas_pool(exs, seed=0)
    assert len(pool) == 3 * len(exs)
    got = pard_canvases(exs, 6, seed=0)
    assert [c.source for c in got].count("gsm8k") == 3  # round-robin: 3 of each
    assert [c.source for c in got].count("bactrian") == 3
    assert len({c.example_id for c in got}) > 2  # not the blocks of the first examples only
    assert got == pard_canvases(exs, 6, seed=0)
    assert got != pard_canvases(exs, 6, seed=1)
    assert [pool.index(c) for c in got] == sorted(pool.index(c) for c in got)  # pool order
    assert pard_canvases(exs, None, seed=0) == pool  # --n-blocks all
    # a source that runs out is skipped: all 12 gsm8k canvases, the rest bactrian
    many = pard_canvases(exs, 28, seed=0)
    assert [c.source for c in many].count("gsm8k") == 12
    assert [c.source for c in many].count("bactrian") == 16
    assert script().parse_n_blocks("all") is None and script().parse_n_blocks("7") == 7
