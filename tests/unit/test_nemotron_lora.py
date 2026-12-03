"""PEFT adapters on Nemotron (models/nemotron_lora.py): the bidirectional-only toggle, force-off,
the fingerprinted identity in the registry, the bench cell id and the run manifest. CPU only: the
toggle tests use a toy module with real PEFT LoRA layers; the bench tests drive the Nemotron stub
(tests/support/stub_nemotron.py) through the bench, as test_bench_nemotron_stub.py does.
"""

import json
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from dllm_planners.bench import plan as plan_module
from dllm_planners.bench.execute import BenchError, run
from dllm_planners.bench.plan import plan
from dllm_planners.bench.spec import expand, load_spec, make_cell_id
from dllm_planners.models import nemotron, nemotron_ar, nemotron_batch, registry
from dllm_planners.models.nemotron import diffusion_mode
from dllm_planners.models.nemotron_lora import (
    ADAPTER_SCOPE,
    AdapterError,
    adapter_fingerprint,
    adapter_forced_off,
    adapter_info,
    attach_adapter,
    cache_lora_layers,
    import_peft,
    invalidate_lora_layers,
    lora_layers,
    resolve_base,
    set_adapter_enabled,
    verify_adapter_entry,
)
from dllm_planners.runs import RunConfig
from dllm_planners.runs.profiles import NEMOTRON_PROFILE, PROFILES, adapter_profiles
from dllm_planners.trace.io import read_manifest
from dllm_planners.trace.schema import Manifest
from tests.integration.test_bench_nemotron_stub import Model, NemTok, make

ROOT = Path(__file__).resolve().parents[2]
BASE = "nemotron-labs-diffusion-3b"
FT = "nemotron-labs-diffusion-3b-ft-test"


# --- a toy model with the Nemotron layer surface and real PEFT LoRA layers -------------------


class _Attn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.diffusion_lm = False
        self.q_proj = nn.Linear(4, 4)


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attn()


class Toy(nn.Module):
    def __init__(self, n_layers: int = 2) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(_Layer() for _ in range(n_layers))

    def forward(self, x):
        for layer in self.encoder.layers:
            x = layer.self_attn.q_proj(x)
        return x


def lora_toy(alpha: int = 4):
    """(PEFT wrapper, bare model) of a toy with LoRA on q_proj, nonzero B."""
    peft = import_peft()
    cfg = peft.LoraConfig(r=2, lora_alpha=alpha, target_modules=["q_proj"], init_lora_weights=False)
    wrapper = peft.get_peft_model(Toy(), cfg)
    return wrapper, wrapper.get_base_model()


def disabled(model):
    return [layer._disable_adapters for layer in lora_layers(model)]


def save_adapter(path: Path, alpha: int = 4, *, step: int | None = 7) -> Path:
    wrapper, _ = lora_toy(alpha)
    wrapper.save_pretrained(str(path))
    if step is not None:
        (path / "step.json").write_text(json.dumps({"step": step, "arm": "m1"}), "utf-8")
    return path


def block(path: Path, fingerprint: str | None = None) -> dict:
    return {
        "path": str(path),
        "fingerprint": fingerprint or adapter_fingerprint(path),
        "scope": ADAPTER_SCOPE,
    }


# --- the toggle ------------------------------------------------------------------------------


def test_set_adapter_enabled_flips_flags():
    wrapper, bare = lora_toy()
    assert disabled(bare) == [False, False]
    set_adapter_enabled(bare, False)
    assert disabled(bare) == [True, True]
    set_adapter_enabled(wrapper, True)  # the PEFT wrapper works too
    assert disabled(bare) == [False, False]
    grads = [p.requires_grad for n, p in bare.named_parameters() if "lora_" in n]
    set_adapter_enabled(bare, False)
    assert [p.requires_grad for n, p in bare.named_parameters() if "lora_" in n] == grads


def test_diffusion_mode_toggles_adapter_only_when_attached():
    wrapper, bare = lora_toy()
    set_adapter_enabled(bare, False)
    for model in (bare, wrapper):
        with diffusion_mode(model, on=True):
            assert disabled(bare) == [False, False]
            assert all(layer.self_attn.diffusion_lm for layer in bare.encoder.layers)
            with diffusion_mode(model, on=False):
                assert disabled(bare) == [True, True]
            assert disabled(bare) == [False, False]
        assert disabled(bare) == [True, True]  # restored
    with pytest.raises(RuntimeError), diffusion_mode(bare, on=True):
        raise RuntimeError
    assert disabled(bare) == [True, True]
    # a model without an adapter: only the mode flags move
    plain = Toy()
    before = {n: p.clone() for n, p in plain.named_parameters()}
    with diffusion_mode(plain, on=True):
        assert lora_layers(plain) == []
    assert not hasattr(plain, "_dllm_adapter_forced_off")
    assert all(torch.equal(p, before[n]) for n, p in plain.named_parameters())


def test_forced_off_beats_diffusion_mode():
    wrapper, bare = lora_toy()
    x = torch.randn(3, 4)
    with diffusion_mode(bare, on=False):
        base_out = bare(x)
    with diffusion_mode(bare, on=True):
        assert not torch.allclose(bare(x), base_out)  # nonzero B: the adapter moves the output
    with adapter_forced_off(wrapper):
        assert disabled(bare) == [True, True]
        with diffusion_mode(bare, on=True):
            assert disabled(bare) == [True, True]
            assert torch.equal(bare(x), base_out)
        with adapter_forced_off(bare):  # nests
            with diffusion_mode(bare, on=True):
                assert disabled(bare) == [True, True]
        with diffusion_mode(bare, on=True):
            assert disabled(bare) == [True, True]
    assert disabled(bare) == [False, False]
    with diffusion_mode(bare, on=True):
        assert disabled(bare) == [False, False]


def test_lora_layer_list_is_cached_and_gives_the_same_layers(monkeypatch):
    wrapper, bare = lora_toy()
    walked = lora_layers(bare)  # no cache yet: the fallback walk
    assert len(walked) == 2 and not hasattr(bare, "_dllm_lora_layers")
    cached = cache_lora_layers(wrapper)  # a wrapper caches on its bare model
    assert cached == walked and hasattr(bare, "_dllm_lora_layers")

    def no_walk(self, *_a, **_k):
        raise AssertionError("module tree walked despite the cache")

    monkeypatch.setattr(nn.Module, "modules", no_walk)
    assert lora_layers(bare) == walked and lora_layers(wrapper) == walked
    with diffusion_mode(bare, on=True):
        assert disabled(bare) == [False, False]
    monkeypatch.undo()
    invalidate_lora_layers(wrapper)
    assert not hasattr(bare, "_dllm_lora_layers") and lora_layers(bare) == walked


# --- loading and identity --------------------------------------------------------------------


def test_attach_adapter_rejects_fingerprint_mismatch(tmp_path):
    path = save_adapter(tmp_path / "a")
    with pytest.raises(AdapterError, match="fingerprint"):
        attach_adapter(Toy(), block(path, "0" * 64), root=tmp_path)


def test_attach_adapter_rejects_missing_path(tmp_path):
    with pytest.raises(AdapterError, match="does not exist"):
        attach_adapter(Toy(), block(tmp_path, "0" * 64) | {"path": "nope"}, root=tmp_path)
    path = save_adapter(tmp_path / "a", step=None)
    good = block(path)
    with pytest.raises(AdapterError, match="step.json"):
        attach_adapter(Toy(), good, root=tmp_path, require_step=True)
    (path / "adapter_model.safetensors").unlink()
    with pytest.raises(AdapterError, match="adapter_model.safetensors"):
        attach_adapter(Toy(), good, root=tmp_path)
    with pytest.raises(AdapterError, match="incomplete"):
        attach_adapter(Toy(), {"path": str(path), "scope": ADAPTER_SCOPE}, root=tmp_path)
    with pytest.raises(AdapterError, match="scope"):
        attach_adapter(Toy(), good | {"scope": "all"}, root=tmp_path)


def test_attach_adapter_loads_the_weights_and_records_the_step(tmp_path):
    path = save_adapter(tmp_path / "a")
    wrapper, _ = lora_toy()  # same seeds: the saved adapter
    x = torch.randn(3, 4)
    expected = wrapper(x)
    relative = block(path) | {"path": "a"}  # resolved against root
    model = attach_adapter(Toy(), relative, root=tmp_path, require_step=True)
    assert len(lora_layers(model)) == 2
    assert disabled(model) == [True, True]  # an unwrapped forward runs M0
    with diffusion_mode(model, on=False):
        assert not torch.allclose(model(x), expected)
    with diffusion_mode(model, on=True):  # enabled in the bidirectional forwards
        assert disabled(model) == [False, False]
        assert torch.allclose(model(x), expected)
    assert disabled(model) == [True, True]
    assert adapter_info(model) == {
        "path": "a",
        "fingerprint": adapter_fingerprint(path),
        "scope": ADAPTER_SCOPE,
        "step": 7,
    }


def test_attach_adapter_rejects_non_lora_tensors(tmp_path):
    """Saved embeddings or modules_to_save would change the causal forwards too."""
    from safetensors.torch import load_file, save_file

    path = save_adapter(tmp_path / "a")
    weights = path / "adapter_model.safetensors"
    tensors = load_file(str(weights))
    save_file({**tensors, "base_model.model.embed_tokens.weight": torch.zeros(2, 2)}, str(weights))
    with pytest.raises(AdapterError, match="lora_A / lora_B"):
        attach_adapter(Toy(), block(path), root=tmp_path)
    path = save_adapter(tmp_path / "b")
    config = path / "adapter_config.json"
    data = json.loads(config.read_text("utf-8"))
    config.write_text(json.dumps({**data, "modules_to_save": ["q_proj"]}), "utf-8")
    with pytest.raises(AdapterError, match="plain LoRA"):
        attach_adapter(Toy(), block(path), root=tmp_path)


def test_attach_adapter_rejects_miskeyed_tensors(tmp_path):
    """A saved key that matches no LoRA layer must fail, not warn and keep the init weights.
    The fingerprint is recomputed, so only the key mismatch is under test."""
    from safetensors.torch import load_file, save_file

    path = save_adapter(tmp_path / "a")
    weights = path / "adapter_model.safetensors"
    tensors = load_file(str(weights))
    first = sorted(tensors)[0]
    renamed = first.replace("base_model.model.", "base_model.model.student.", 1)
    tensors[renamed] = tensors.pop(first)
    save_file(tensors, str(weights))
    with pytest.raises(AdapterError, match="does not fit the model"):
        attach_adapter(Toy(), block(path), root=tmp_path)


def test_step_must_be_an_integer(tmp_path, monkeypatch):
    path = save_adapter(tmp_path / "a", step=None)
    (path / "step.json").write_text(json.dumps({"step": "7"}), "utf-8")
    with pytest.raises(AdapterError, match="integer `step`"):
        attach_adapter(Toy(), block(path), root=tmp_path, require_step=True)
    write_registry(tmp_path, monkeypatch, ft_entry(path))
    with pytest.raises(AdapterError, match="integer `step`"):
        verify_adapter_entry(FT)


def test_fingerprint_covers_config(tmp_path):
    path = save_adapter(tmp_path / "a")
    before = adapter_fingerprint(path)
    config = path / "adapter_config.json"
    data = json.loads(config.read_text("utf-8"))
    config.write_text(json.dumps(data, indent=7), "utf-8")  # same values, other layout
    assert adapter_fingerprint(path) == before
    config.write_text(json.dumps({**data, "lora_alpha": data["lora_alpha"] * 2}), "utf-8")
    assert adapter_fingerprint(path) != before


# --- registry, profiles, cell id -------------------------------------------------------------


def write_registry(tmp_path, monkeypatch, adapter_entry: dict | None, *, register=True) -> None:
    """The real registry plus `FT` (when given), installed as the registry for the test; the
    adapter keys get their base profile as `runs/profiles.py` registers them at import."""
    data = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text("utf-8"))
    if adapter_entry is not None:
        data["models"][FT] = adapter_entry
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(data), "utf-8")
    monkeypatch.setattr(registry, "REGISTRY_PATH", path)
    if register and adapter_entry is not None:
        for key, profile in adapter_profiles(PROFILES, registry.load_registry()).items():
            monkeypatch.setitem(PROFILES, key, profile)


def ft_entry(path: Path, **extra) -> dict:
    return {"adapter_of": BASE, "adapter": block(path), **extra}


def test_resolve_base_uses_adapter_of(tmp_path, monkeypatch):
    path = save_adapter(tmp_path / "a")
    write_registry(tmp_path, monkeypatch, ft_entry(path, description="test"))
    assert resolve_base(FT) == BASE
    assert resolve_base(BASE) == BASE
    assert resolve_base("not-a-key") == "not-a-key"
    entry, base = registry.get_entry(FT), registry.get_entry(BASE)
    for field in ("hf_id", "revision", "loader", "paradigm", "trust_remote_code"):
        assert entry[field] == base[field]
    assert entry["adapter_key"] == FT and entry["description"] == "test"
    assert PROFILES[FT] is NEMOTRON_PROFILE


def test_adapter_of_without_adapter_block_is_rejected(tmp_path, monkeypatch):
    path = save_adapter(tmp_path / "a")
    bad = [
        {"adapter_of": BASE},
        {"adapter_of": BASE, "adapter": {"path": str(path), "scope": ADAPTER_SCOPE}},
        {"adapter_of": BASE, "adapter": block(path) | {"scope": "causal"}},
        {"adapter_of": "nope", "adapter": block(path)},
        ft_entry(path, revision="abc"),  # restating a base field
    ]
    for entry in bad:
        write_registry(tmp_path, monkeypatch, entry, register=False)
        with pytest.raises(AdapterError):
            registry.load_registry()


def test_adapter_over_a_base_other_than_the_nemotron_diffusion_key_is_refused(
    tmp_path, monkeypatch
):
    """Only `load_nemotron` attaches adapters: any other base would evaluate its own weights
    under the adapter key, and the `-ar` key never runs the bidirectional LoRA."""
    path = save_adapter(tmp_path / "a")
    for other in ("fast-dllm-v2-1.5b", "qwen3-0.6b-ar", f"{BASE}-ar"):
        write_registry(
            tmp_path, monkeypatch, {"adapter_of": other, "adapter": block(path)}, register=False
        )
        with pytest.raises(AdapterError, match=f"only supported over '{BASE}'"):
            registry.load_registry()


def test_adapter_chain_and_orphan_adapter_block_are_refused(tmp_path, monkeypatch):
    path = save_adapter(tmp_path / "a")
    data = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text("utf-8"))
    data["models"]["ft-a"] = ft_entry(path)
    data["models"]["ft-b"] = {"adapter_of": "ft-a", "adapter": block(path)}  # adapter of an adapter
    reg = tmp_path / "chain.yaml"
    reg.write_text(yaml.safe_dump(data), "utf-8")
    monkeypatch.setattr(registry, "REGISTRY_PATH", reg)
    with pytest.raises(AdapterError, match="ft-b"):
        registry.load_registry()

    orphan = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text("utf-8"))
    orphan["models"]["orphan"] = {**orphan["models"][BASE], "adapter": block(path)}
    reg.write_text(yaml.safe_dump(orphan), "utf-8")
    with pytest.raises(AdapterError, match="needs `adapter_of"):
        registry.load_registry()


def test_bench_refuses_a_loader_that_ignored_the_adapter(tmp_path, monkeypatch, stub_weights):
    """Fail closed after the load: the model must carry the registry's fingerprint."""
    path = save_adapter(tmp_path / "a")
    write_registry(tmp_path, monkeypatch, ft_entry(path))

    def ignoring_load(entry, dtype, *, device="cuda"):
        return Model(), NemTok()  # no `_dllm_adapter`: the base weights under the adapter key

    for module in (nemotron, nemotron_ar, nemotron_batch):
        monkeypatch.setattr(module, "load_nemotron", ignoring_load)
    with pytest.raises(BenchError, match="does not carry the registry's adapter"):
        run(make(tmp_path, FT_CELLS[:1]), runs_dir=tmp_path / "runs")


def ft_cell_id(revision: str) -> str:
    cfg = RunConfig(model=FT, planner="threshold-prefix", tau=0.9, max_new_tokens=64)
    return make_cell_id("sha", FT, revision, cfg)


def test_cell_id_changes_with_adapter_weights_or_alpha(tmp_path, monkeypatch):
    path = save_adapter(tmp_path / "a", alpha=4)
    write_registry(tmp_path, monkeypatch, ft_entry(path))
    revision = registry.get_entry(FT)["revision"]
    original = ft_cell_id(revision)
    assert original == ft_cell_id(revision)  # stable

    other_alpha = save_adapter(tmp_path / "b", alpha=8)
    write_registry(tmp_path, monkeypatch, ft_entry(other_alpha))
    assert ft_cell_id(revision) != original

    wrapper, _ = lora_toy(alpha=4)
    with torch.no_grad():
        next(p for n, p in wrapper.named_parameters() if "lora_B" in n).add_(1.0)
    wrapper.save_pretrained(str(tmp_path / "c"))  # same config, other weights
    write_registry(tmp_path, monkeypatch, ft_entry(tmp_path / "c"))
    assert ft_cell_id(revision) != original

    write_registry(tmp_path, monkeypatch, ft_entry(path))
    assert ft_cell_id(revision) == original


def test_base_model_cell_ids_unchanged():
    """The ids recorded in the committed results of experiment 2 A (mgsm)."""
    report = json.loads((ROOT / "results" / "nemo-a-mgsm" / "report.json").read_text("utf-8"))
    committed = [c["cell_id"] for c in report["cells"]]
    assert len(committed) == 5
    spec = load_spec(ROOT / "configs" / "experiments" / "nemo-a-mgsm.yaml")
    assert [c.cell_id for c in expand(spec)] == committed


# --- the bench: refusal before the skip, and the manifest ------------------------------------


@pytest.fixture
def stub_weights(monkeypatch):
    """Every Nemotron loader gets the stub; the stub carries the `_dllm_adapter` record
    `attach_adapter` would set for an adapter entry."""
    loads = []

    def fake_load(entry, dtype, *, device="cuda"):
        loads.append(entry.get("adapter_key"))
        model = Model()
        if entry.get("adapter"):
            model._dllm_adapter = {**entry["adapter"], "step": 7}
        return model, NemTok()

    for module in (nemotron, nemotron_ar, nemotron_batch):
        monkeypatch.setattr(module, "load_nemotron", fake_load)
    monkeypatch.setattr(
        "dllm_planners.bench.plan.default_tokenizer_loader", lambda _key, _entry: NemTok()
    )
    return loads


FT_CELLS = [
    {"model": FT, "rate": {"kind": "threshold-prefix", "tau": [0.9]}},
    {
        "model": FT,
        "rate": {"kind": "threshold-prefix", "tau": [0.9], "engine": "batched", "batch": [2]},
    },
]


def test_manifest_records_adapter_fingerprint_and_step(tmp_path, monkeypatch, stub_weights):
    path = save_adapter(tmp_path / "a")
    write_registry(tmp_path, monkeypatch, ft_entry(path))
    spec = make(tmp_path, FT_CELLS)
    run(spec, runs_dir=tmp_path / "runs")
    assert stub_weights == [FT, FT]
    for cell in expand(spec):
        manifest = read_manifest(tmp_path / "runs" / cell.run_id)
        Manifest.model_validate(manifest)
        assert manifest["model"]["key"] == FT
        assert manifest["model"]["adapter"] == {
            "path": str(path),
            "fingerprint": adapter_fingerprint(path),
            "scope": ADAPTER_SCOPE,
            "step": 7,
        }


def test_base_manifest_has_no_adapter_key(tmp_path, stub_weights):
    spec = make(tmp_path, [{**FT_CELLS[0], "model": BASE}])
    run(spec, runs_dir=tmp_path / "runs")
    manifest = read_manifest(tmp_path / "runs" / expand(spec)[0].run_id)
    assert "adapter" not in manifest["model"]


def test_completed_cell_refused_when_files_change_on_disk(tmp_path, monkeypatch, stub_weights):
    path = save_adapter(tmp_path / "a")
    write_registry(tmp_path, monkeypatch, ft_entry(path))
    spec = make(tmp_path, FT_CELLS)
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs)
    assert plan(spec, runs_dir=runs).problems == []
    assert all(c.remaining == 0 for c in plan(spec, runs_dir=runs).cells)  # completed
    loads = len(stub_weights)

    config = path / "adapter_config.json"  # the registry is untouched
    data = json.loads(config.read_text("utf-8"))
    config.write_text(json.dumps({**data, "lora_alpha": data["lora_alpha"] + 1}), "utf-8")

    problems = plan(spec, runs_dir=runs).problems
    assert problems and all("fingerprint" in p for p in problems)
    with pytest.raises(BenchError, match="fingerprint"):
        run(spec, runs_dir=runs)
    # execute checks too, before it skips a completed cell, without relying on plan
    monkeypatch.setattr(plan_module, "verify_adapter_entry", lambda *_a, **_k: None)
    assert plan(spec, runs_dir=runs).problems == []
    with pytest.raises(BenchError, match="fingerprint"):
        run(spec, runs_dir=runs)
    assert len(stub_weights) == loads  # nothing was loaded


def test_ft_key_requires_step_json(tmp_path, monkeypatch, stub_weights):
    path = save_adapter(tmp_path / "a", step=None)
    write_registry(tmp_path, monkeypatch, ft_entry(path))
    problems = plan(make(tmp_path, FT_CELLS[:1]), runs_dir=tmp_path / "runs").problems
    assert problems and "step.json" in problems[0]
