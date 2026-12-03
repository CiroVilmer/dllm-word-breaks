"""The CPU-testable wiring of `scripts/ft_diagnostics.py` (Task 9, review fix round 1):
- `--ar-teacher`: base key and dtype from run manifests in the bench's real format;
- `timing`: cell selection, population, frozen batches and the tokenizer check, with the GPU
  pieces (loader, decode, CUDA sync, clock) injected;
- D2b canvas selection over a mixed-source validation set.
No weights, no GPU."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import yaml

from dllm_planners.analysis.commit_diag import canvas_pool, pard_canvases
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models import registry
from dllm_planners.models.nemotron import STOP_ID
from dllm_planners.models.nemotron_batch import NemotronBatchAdapter
from dllm_planners.runs import PROFILES, RunConfig
from dllm_planners.runs.config import make_manifest
from dllm_planners.runs.profiles import adapter_profiles
from dllm_planners.trace.io import write_manifest
from tests.integration.test_bench_nemotron_stub import DLLM, Model, NemTok, batched, make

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
