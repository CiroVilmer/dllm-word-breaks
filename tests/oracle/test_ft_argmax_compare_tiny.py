"""D2b, the argmax comparison of two adapters on fixed PARD-state canvases (design §6.2 "D2b"),
on a tiny random-weight Nemotron built from the REAL remote code of the pinned revision (CPU,
fp32, LoRA r = 4 with random B), plus the input check of ruling R6 (the validation file's sha256
must match both adapters' `step.json`), which needs no model.

Skipped (the model tests only) when the config and code files of the pinned revision are not in
the local HF cache. Random weights check the mechanics, not what the trained adapters learned.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from dllm_planners.analysis.commit_diag import (
    argmax_disagreement,
    canvas_argmax,
    check_val_sha256,
    pard_canvases,
)
from dllm_planners.models.nemotron import BLOCK, STOP_ID
from dllm_planners.models.nemotron_lora import LORA_TARGETS, import_peft
from dllm_planners.training.filter import TrainExample, read_train, sha256_file, write_train
from tests.support.tiny_nemotron import VOCAB, tiny_base, with_lora

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Ex:
    id: str
    prompt_ids: list[int]
    target_ids: list[int]


def toks(n: int, seed: int) -> list[int]:
    """`n` random ids in [200, VOCAB): never the mask (100), the EOS (11) or the pad (0)."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(200, VOCAB, (n,), generator=gen).tolist()


def examples():
    """Four validation rows of different prompt and target lengths (left padding and partial last
    blocks are exercised). At least 6 blocks can always hold a canvas, whatever the frontier
    draws: the full blocks plus every block 0."""
    return [
        Ex("v0", toks(6, 1), toks(44, 2) + [STOP_ID]),
        Ex("v1", toks(10, 3), toks(69, 4) + [STOP_ID]),
        Ex("v2", toks(8, 5), toks(20, 6) + [STOP_ID]),
        Ex("v3", toks(7, 7), toks(95, 8) + [STOP_ID]),
    ]


def other_lora():
    """A second nonzero LoRA (another seed than `with_lora`) on a fresh tiny model: bare model."""
    peft = import_peft()
    base = tiny_base()  # seeds 0 itself: the LoRA seed must come after it
    torch.manual_seed(2)
    cfg = peft.LoraConfig(
        r=4,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=list(LORA_TARGETS),
        init_lora_weights=False,
    )
    wrapper = peft.get_peft_model(base, cfg)
    wrapper.eval()
    return wrapper.get_base_model()


def test_canvases_are_seeded_pard_states():
    exs = examples()
    canvases = pard_canvases(exs, 5, seed=3)
    assert len(canvases) == 5
    assert canvases == pard_canvases(exs, 5, seed=3)  # fixed by the seed
    assert canvases != pard_canvases(exs, 5, seed=4)
    by_id = {e.id: e for e in exs}
    for c in canvases:
        eos_at = len(by_id[c.example_id].target_ids) - 1
        assert 1 <= c.frontier <= BLOCK - 1
        # the masked slots: every supervised slot from the frontier on (never slot 0, never
        # past the first EOS); a canvas with none is never drawn
        want = tuple(k for k in range(c.frontier, BLOCK) if BLOCK * c.block + k <= eos_at)
        assert c.slots == want and c.slots
    with pytest.raises(ValueError, match="canvases"):
        pard_canvases(exs, 1000, seed=3)


def test_identical_adapters_give_zero_disagreement():
    exs = examples()
    canvases = pard_canvases(exs, 6, seed=0)
    result = argmax_disagreement(with_lora()[1], with_lora()[1], exs, canvases, batch_size=2)
    assert result.n_canvases == 6
    assert result.n_masked == sum(len(c.slots) for c in canvases) > 0
    assert result.n_disagree == 0 and result.frac_disagree == 0.0


def test_different_adapters_give_a_nonzero_fraction():
    exs = examples()
    canvases = pard_canvases(exs, 6, seed=0)
    a = with_lora()[1]
    result = argmax_disagreement(a, other_lora(), exs, canvases, batch_size=2)
    assert 0 < result.n_disagree <= result.n_masked
    assert result.frac_disagree == pytest.approx(result.n_disagree / result.n_masked)
    # the batch split does not change the argmax (rows are independent under left padding):
    # one model, two batch sizes, compared directly
    assert canvas_argmax(a, exs, canvases, batch_size=2) == canvas_argmax(
        a, exs, canvases, batch_size=3
    )


def write_val(tmp_path: Path) -> Path:
    """The examples as a frozen val file: v0 and v1 Bactrian-X, v2 and v3 GSM8K-es (sorted by
    id, so a first-N selection would take only Bactrian-X)."""
    sources = {"v0": "bactrian", "v1": "bactrian", "v2": "gsm8k", "v3": "gsm8k"}
    rows = [
        TrainExample(e.id, "val", sources[e.id], e.prompt_ids, e.target_ids) for e in examples()
    ]
    _train, val = write_train(rows, tmp_path / "data")
    return val


def adapter_dir(tmp_path: Path, name: str, val_sha: str) -> Path:
    path = tmp_path / name
    path.mkdir()
    step = {"step": 10, "horizon": 40, "arm": name, "train_sha256": "t" * 64, "val_sha256": val_sha}
    (path / "step.json").write_text(json.dumps(step), encoding="utf-8")
    return path


def test_refuses_a_val_file_whose_sha256_differs(tmp_path):
    val = write_val(tmp_path)
    sha = sha256_file(val)
    a = adapter_dir(tmp_path, "m1", sha)
    b = adapter_dir(tmp_path, "m2", sha)
    assert check_val_sha256(val, a, b) == sha
    with pytest.raises(ValueError, match="val_sha256"):  # the two adapters disagree
        check_val_sha256(val, a, adapter_dir(tmp_path, "m2x", "f" * 64))
    with pytest.raises(ValueError, match="sha256"):  # both agree, but not with this file
        check_val_sha256(
            val, adapter_dir(tmp_path, "o1", "e" * 64), adapter_dir(tmp_path, "o2", "e" * 64)
        )
    with pytest.raises(ValueError, match="step.json"):
        check_val_sha256(val, a, tmp_path)  # no step.json
    assert len(read_train(val)) == 4


def script():
    spec = importlib.util.spec_from_file_location(
        "ft_diagnostics_script", ROOT / "scripts" / "ft_diagnostics.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses in the script look their module up
    spec.loader.exec_module(module)
    return module


def test_argmax_compare_cli_refuses_before_loading_any_model(tmp_path):
    module = script()
    val = write_val(tmp_path)
    dirs = {"a": adapter_dir(tmp_path, "m1", "e" * 64), "b": adapter_dir(tmp_path, "m2", "e" * 64)}

    def never(_key):
        raise AssertionError("a model was loaded before the sha256 check")

    with pytest.raises(ValueError, match="sha256"):
        module.run_argmax_compare(
            "a", "b", val, n_blocks=2, seed=0, out=tmp_path / "d2b.csv",
            adapter_dirs=dirs, load=never,
        )  # fmt: skip
    assert not (tmp_path / "d2b.csv").exists()


def test_argmax_compare_cli_reports_every_source(tmp_path):
    """Fewer canvases than the pool, on a val file whose Bactrian-X ids sort first: both sources
    are measured, the per-canvas CSV names the source, the summary has `all` plus one line per
    source, and the lines add up."""
    module = script()
    val = write_val(tmp_path)
    sha = sha256_file(val)
    dirs = {"a": adapter_dir(tmp_path, "m1", sha), "b": adapter_dir(tmp_path, "m2", sha)}
    models = {"a": lambda: with_lora()[1], "b": other_lora}
    out = tmp_path / "d2b.csv"
    lines = module.run_argmax_compare(
        "a", "b", val, n_blocks=4, seed=0, out=out, adapter_dirs=dirs,
        load=lambda key: models[key](), batch_size=2,
    )  # fmt: skip
    per = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(per) == 4 and {r["source"] for r in per} == {"bactrian", "gsm8k"}
    summary = list(csv.DictReader(out.with_name("d2b-summary.csv").open(encoding="utf-8")))
    assert [r["source"] for r in summary] == ["all", "bactrian", "gsm8k"]
    assert [line["source"] for line in lines] == ["all", "bactrian", "gsm8k"]
    total, *parts = lines
    for key in ("n_canvases", "n_masked", "n_disagree"):
        assert total[key] == sum(p[key] for p in parts)
    assert total["n_disagree"] > 0 and total["val_sha256"] == sha
