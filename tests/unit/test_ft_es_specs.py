"""The ft-es evaluation specs and registry entries (plan 2026-12-02, Task 11; design
vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md §6).

The committed registry keeps the 8 adapter keys with a placeholder fingerprint until training
ends (S3), and the adapters live in the gitignored `artifacts/`. So the validation tests point the
8 keys at tiny fixture adapters saved in `tmp_path` (ruling R7) and keep every other registry
entry as committed; one test checks that `plan` refuses the real specs until S3 fills them.
CPU only. The one-population test loads the Nemotron tokenizer from the local HF cache (skips when
it is not cached); the FLORES+ test reads the gated dataset (skips when it is not built).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from dllm_planners.analysis import ft_es as F
from dllm_planners.bench.plan import plan
from dllm_planners.bench.spec import expand, load_spec
from dllm_planners.models import registry
from dllm_planners.runs import prompt_encoder
from dllm_planners.runs.config import ENGINE_BATCHED
from dllm_planners.runs.profiles import NEMOTRON_PROFILE, PROFILES, adapter_profiles
from dllm_planners.speed.batching import batches_for
from tests.unit.test_nemotron_lora import block, save_adapter

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "configs" / "experiments"
BASE = "nemotron-labs-diffusion-3b"
M1, M2 = f"{BASE}-ft-m1", f"{BASE}-ft-m2"
E7 = [f"{BASE}-ft-{arm}-p{pct}" for arm in ("m1", "m2") for pct in (25, 50, 75)]
FT_KEYS = [M1, M2, *E7]
PLACEHOLDER = "HUMAN-" + "FILL"  # spelled apart so a grep for the marker never hits this file

C1_ES = "ft-es-c1-mgsm-es"
C1_EN = "ft-es-c1-mgsm-en"
C2_FLORES = "ft-es-c2-flores"
C3_TAU = "ft-es-c3-tau"
SPECS = (C1_ES, C1_EN, C2_FLORES, C3_TAU)
MGSM = "datasets/mgsm-cot-0shot-v1-main.jsonl"
FLORES = "datasets/gated/flores-plus-devtest-v1-main.jsonl"

PARD = "ptau0.9-b32"
# (model, setting slug) of every cell, in the spec's order (the worker's order; a cap drops whole
# cells from the end)
EXPECTED_CELLS = {
    C1_ES: [(BASE, PARD), (M1, PARD), (M2, PARD)]
    + [(key, PARD) for key in E7]
    + [(M1, f"{PARD}-cs1.15"), (M1, f"{PARD}-cs1.3")],
    C1_EN: [(BASE, PARD), (M1, PARD), (M2, PARD)],
    C2_FLORES: [(BASE, PARD), (M1, PARD), (M2, PARD)],
    # The 9 preregistered E2 cells, then M0 at tau 0.6 and 0.55 (a declared deviation, Ciro,
    # 2026-12-09: specs/paper_gaps/preregistration.md §4), last so a cap drops them first.
    C3_TAU: [
        (model, f"ptau{tau}-b32") for model in (BASE, M1, M2) for tau in ("0.7", "0.8", "0.95")
    ]
    + [(BASE, "ptau0.6-b32"), (BASE, "ptau0.55-b32")],
}


def ckpt_path(key: str) -> str:
    """The trainer's per-arm output folder (`ft_train.py --out artifacts/ft-es/<arm>`) and its
    checkpoint `ckpt-p25..p100` (training/trainer.py); the final model is `ckpt-p100`."""
    arm, _, pct = key.removeprefix(f"{BASE}-ft-").partition("-p")
    return f"artifacts/ft-es/{arm}/ckpt-p{pct or 100}"


def spec_path(name: str) -> Path:
    return EXP / f"{name}.yaml"


def load(name: str):
    raw = yaml.safe_load(spec_path(name).read_text("utf-8"))
    if not (ROOT / raw["dataset"]).is_file():
        pytest.skip(f"{raw['dataset']} is not built here (gated: build_benchmarks.py)")
    return load_spec(spec_path(name))


@pytest.fixture
def fixture_registry(tmp_path, monkeypatch):
    """The committed registry with the 8 ft-es keys pointed at tiny fixture adapters (a real
    PEFT LoRA save with `step.json`, its true fingerprint) under tmp_path."""
    data = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text("utf-8"))
    for i, key in enumerate(FT_KEYS):
        adapter = save_adapter(tmp_path / "adapters" / key, alpha=4 + i)
        data["models"][key] = {"adapter_of": BASE, "adapter": block(adapter)}
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(data), "utf-8")
    monkeypatch.setattr(registry, "REGISTRY_PATH", path)
    for key, profile in adapter_profiles(PROFILES, registry.load_registry()).items():
        monkeypatch.setitem(PROFILES, key, profile)
    return path


def test_registry_holds_the_eight_adapter_keys():
    """Before S3 the fingerprint is the placeholder; after S3 a human fills the sha256 (64 hex)
    computed from the files on the L4. Both are valid committed states."""
    raw = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text("utf-8"))["models"]
    for key in FT_KEYS:
        fingerprint = raw[key]["adapter"]["fingerprint"]
        assert fingerprint == PLACEHOLDER or re.fullmatch(r"[0-9a-f]{64}", fingerprint), key
        assert raw[key] == {
            "adapter_of": BASE,
            "adapter": {
                "path": ckpt_path(key),
                "fingerprint": fingerprint,
                "scope": "bidirectional",
            },
        }, key
    resolved = registry.load_registry()
    base = resolved[BASE]
    for key in FT_KEYS:
        assert resolved[key]["revision"] == base["revision"]
        assert resolved[key]["hf_id"] == base["hf_id"]
        assert PROFILES[key] is NEMOTRON_PROFILE
    # only these 8 keys are adapters of the base
    assert sorted(k for k, e in resolved.items() if e.get("adapter_of") == BASE) == sorted(FT_KEYS)
    assert [ckpt_path(k) for k in (M1, M2)] == [
        "artifacts/ft-es/m1/ckpt-p100",
        "artifacts/ft-es/m2/ckpt-p100",
    ]


def test_ft_es_specs_validate(fixture_registry, tmp_path):
    for name in SPECS:
        raw = yaml.safe_load(spec_path(name).read_text("utf-8"))
        assert raw["name"] == name
        assert raw["seeds"] == [0]
        # settings ft_report parses: no tag, no batching key (padded is the default), no
        # eos_suppress, no AR key
        for group in raw["cells"]:
            assert set(group) <= {"model", "rate", "conf_scale"}, (name, group)
            assert set(group["rate"]) == {"kind", "tau", "engine", "batch"}, (name, group)
        spec = load(name)
        cells = expand(spec)
        assert [(c.model, c.slug) for c in cells] == EXPECTED_CELLS[name], name
        for c in cells:
            assert c.rate_kind == "threshold-prefix"
            assert c.config.engine == ENGINE_BATCHED and c.config.batch_size == 32
            assert c.config.batching == "padded"
            assert c.seed == 0 and c.limit is None
            assert c.run_id == f"{name}-{c.model}-{c.slug}-s0"
        p = plan(spec, runs_dir=tmp_path / "runs")
        assert p.problems == [], (name, p.problems)
        # every cell is one ft_report recognises: M0, M1, M2, the E7 keys, D2 and E2 settings
        rows = [
            {"model": c.model, "setting": c.slug, "benchmark": "b", "lang": "l", "item_id": "i"}
            for c in cells
        ]
        assert F.check_cells(rows) == [], name
        labels = {F.cell_label(r) for r in rows}
        assert {"M0", "M1", "M2"} <= {label.split("@")[0] for label in labels}, (name, labels)
        assert not any("@ptau" in label for label in labels), (name, labels)  # no odd settings


def test_ft_es_spec_settings():
    c1 = yaml.safe_load(spec_path(C1_ES).read_text("utf-8"))
    en = yaml.safe_load(spec_path(C1_EN).read_text("utf-8"))
    tau = yaml.safe_load(spec_path(C3_TAU).read_text("utf-8"))
    for raw, lang in ((c1, "es"), (en, "en"), (tau, "es")):
        assert raw["dataset"] == MGSM and raw["max_new_tokens"] == 512
        assert raw["langs"] == [lang]
    # MGSM-es and MGSM-en are separate specs (design §6: one population per language)
    assert c1["name"] != en["name"]


@pytest.mark.parametrize("adapters_on_disk", [False, True])
def test_specs_are_refused_while_the_fingerprints_are_placeholders(
    tmp_path, monkeypatch, adapters_on_disk
):
    """The pre-S3 state, rebuilt in tmp_path whatever the committed registry holds: placeholder
    fingerprints, with the adapter folders absent or present. `plan` refuses every adapter cell
    (missing directory, or a fingerprint mismatch), so the specs cannot run before S3."""
    data = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text("utf-8"))
    for key in FT_KEYS:
        folder = tmp_path / "adapters" / key
        if adapters_on_disk:
            save_adapter(folder)
        data["models"][key] = {
            "adapter_of": BASE,
            "adapter": {"path": str(folder), "fingerprint": PLACEHOLDER, "scope": "bidirectional"},
        }
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(data), "utf-8")
    monkeypatch.setattr(registry, "REGISTRY_PATH", path)
    spec = load(C1_ES)
    problems = plan(spec, runs_dir=tmp_path / "runs").problems
    reason = "fingerprint mismatch" if adapters_on_disk else "does not exist"
    for key in FT_KEYS:
        assert any(key in p and reason in p for p in problems), (key, problems)
    m0 = [p for p in problems if f"-{BASE}-{PARD}-s0" in p]
    assert m0 == [], m0  # the base cell itself is fine


# The fill slots of the files the launcher greps (experiments.sh EXP_FILLED): the marker may stand
# only in these slots, and each file has exactly this many slots (filled or not). A marker in prose
# would block every launch even after the humans filled the real slots.
FINGERPRINT_ROW = re.compile(
    r"^\| `nemotron-labs-diffusion-3b-ft-m[12](-p(25|50|75))?` \| `artifacts/ft-es/m[12]/"
    r"ckpt-p(25|50|75|100)` \| (?P<slot>.+) \|$"
)
PREDICTION_LINE = re.compile(
    r"^\*\*(Ciro|Juan)'s\*\* \(written before S3, then frozen\): (?P<slot>.+)$"
)
CAP_ROW = re.compile(r"^\| (?P<n>[123]) \| [^|]+ \| (?P<slot>[^|]+) \|$")
REGISTRY_FINGERPRINT = re.compile(r"^      fingerprint: (?P<slot>\S+)$")
SLOTS = {
    "specs/ft_es_experiment/preregistration.md": ((FINGERPRINT_ROW, 8), (PREDICTION_LINE, 2)),
    "specs/ft_es_experiment/worker/prompt.md": ((CAP_ROW, 3),),
    "configs/models.yaml": ((REGISTRY_FINGERPRINT, 8),),
    "configs/experiments/ft-es-c1-mgsm-es.yaml": (),
    "configs/experiments/ft-es-c1-mgsm-en.yaml": (),
}


def test_fill_slots_are_the_only_marker_occurrences():
    for rel, slots in SLOTS.items():
        text = (ROOT / rel).read_text("utf-8")
        assert "TO-CONFIRM" not in text, rel
        lines = text.splitlines()
        slot_of: dict[int, str] = {}
        for pattern, count in slots:
            found = {
                i: m.group("slot") for i, line in enumerate(lines) if (m := pattern.match(line))
            }
            assert len(found) == count, (rel, pattern.pattern, len(found))
            slot_of.update(found)
        for i, line in enumerate(lines):
            n = line.count(PLACEHOLDER)
            if i in slot_of:
                # at most once, and as the slot's value (or its start), never in prose around it
                assert n <= 1 and (n == 0 or slot_of[i].startswith(PLACEHOLDER)), (rel, i + 1)
            else:
                assert n == 0, (rel, i + 1, line)


def _population(spec, tokenizer):
    """Per batched cell: (sorted item ids, batches at the cell's batch size and mode)."""
    out = {}
    for cell in expand(spec):
        encode = prompt_encoder(cell.run_config, tokenizer, "cpu")
        lens = {i.id: int(encode(i.text, i.chat).numel()) for i in spec.items}
        batches = batches_for(lens, cell.config.batch_size, cell.config.batching)
        out[cell.run_id] = (sorted(lens), batches)
    return out


def test_spanish_cells_share_one_population(fixture_registry):
    from tests.unit.test_ar_prompt_parity import cached_tokenizer

    c1, c3 = load(C1_ES), load(C3_TAU)
    assert c1.dataset_sha == c3.dataset_sha and c1.langs == c3.langs == ("es",)
    ids_c1 = [i.id for i in c1.items]
    assert ids_c1 == [i.id for i in c3.items]
    assert len(ids_c1) == 200 and {i.lang for i in c1.items} == {"es"}
    tokenizer = cached_tokenizer(BASE)  # skips when the tokenizer is not in the local HF cache
    populations = {**_population(c1, tokenizer), **_population(c3, tokenizer)}
    assert len(populations) == len(EXPECTED_CELLS[C1_ES]) + len(EXPECTED_CELLS[C3_TAU])
    first = next(iter(populations.values()))
    assert first[0] == sorted(ids_c1)
    assert [len(b) for b in first[1]] == [32] * 6 + [8]
    for run_id, population in populations.items():
        assert population == first, run_id  # same items, same batch composition at B = 32


def test_ft_es_specs_pass_the_prompt_check(fixture_registry, tmp_path):
    """`bench.py plan --check-prompts` (tokenizer only, from the local HF cache)."""
    from tests.unit.test_ar_prompt_parity import cached_loader, cached_tokenizer

    cached_tokenizer(BASE)  # skips when the tokenizer is not in the local HF cache
    for name in SPECS:
        spec = load(name)
        p = plan(
            spec, runs_dir=tmp_path / "runs", check_prompts=True, tokenizer_loader=cached_loader
        )
        assert p.problems == [], (name, p.problems)


def test_ft_es_flores_spec_is_en_to_es_256(fixture_registry):
    raw = yaml.safe_load(spec_path(C2_FLORES).read_text("utf-8"))
    assert raw["dataset"] == FLORES and raw["max_new_tokens"] == 256 and raw["langs"] == ["es"]
    spec = load(C2_FLORES)
    assert len(spec.items) == 962
    for item in spec.items:
        # `langs: [es]` selects the en->es direction: English source, Spanish output
        assert item.lang == "es" and "en-es" in item.tags, item.id
        assert item.source.endswith("devtest/eng_Latn.jsonl->devtest/spa_Latn.jsonl"), item.id
        assert item.text.startswith("English sentence:"), item.id
        assert item.text.rstrip().endswith("Spanish sentence:"), item.id
    assert [(c.model, c.slug) for c in expand(spec)] == EXPECTED_CELLS[C2_FLORES]


def test_spec_headers_do_not_carry_launch_markers():
    """EXP_FILLED greps the c1 specs for the placeholder markers: a header that merely mentions
    them would block every launch."""
    for name in SPECS:
        text = spec_path(name).read_text("utf-8")
        assert PLACEHOLDER not in text and "TO-CONFIRM" not in text, name
