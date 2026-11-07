"""`cell_id` must not change for cells that existed before `RunConfig.pairs_with`, or
`results/h001-smoke/report.json` would be stale and resume would be refused."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from dllm_planners.bench.spec import expand, load_spec, make_cell_id
from dllm_planners.models.registry import load_registry
from dllm_planners.runs import RunConfig

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs" / "experiments" / "h001-smoke.yaml"
SMOKE_IDS = [
    "3b70b3b90619",
    "a3ea38138929",
    "6edf506368bc",
    "30cb89c6c2a7",
    "92e2e90f0b33",
    "74865f10dec2",
]


def test_existing_cell_ids_unchanged():
    ids = [c.cell_id for c in expand(load_spec(SMOKE))]
    assert ids == SMOKE_IDS


def test_committed_report_has_the_same_ids():
    report = json.loads((ROOT / "results" / "h001-smoke" / "report.json").read_text("utf-8"))
    assert [c["cell_id"] for c in report["cells"]] == SMOKE_IDS


def test_pairs_with_changes_the_id_only_when_set():
    base = RunConfig(model="fast-dllm-v2-1.5b", tau=0.9, max_new_tokens=64)
    args = ("sha", "fast-dllm-v2-1.5b", "rev")
    assert make_cell_id(*args, base) == make_cell_id(*args, replace(base, pairs_with=None))
    ar = RunConfig(model="qwen2.5-7b-instruct-ar", max_new_tokens=64)
    a = make_cell_id("sha", ar.model, "rev", replace(ar, pairs_with="dream-7b-instruct"))
    b = make_cell_id("sha", ar.model, "rev", replace(ar, pairs_with="fast-dllm-v2-7b"))
    assert a != b


# Pinned with the registry values of 2026-10-27 (stop set, prompt source, paired revision). It
# changes, on purpose, when any of those changes.
AR_PINNED_ID = "823b51558389"


def _ar_id(registry: dict, model="qwen3-0.6b-ar", pair="qwen3-0.6b-mdlm") -> str:
    cfg = RunConfig(model=model, pairs_with=pair, max_new_tokens=64)
    with patch("dllm_planners.bench.spec.load_registry", return_value=registry):
        return make_cell_id("sha", model, registry[model]["revision"], cfg)


def test_ar_cell_id_pinned():
    registry = load_registry()
    assert _ar_id(registry) == AR_PINNED_ID


def test_ar_cell_id_changes_with_the_pair_registry_values():
    base = _ar_id(load_registry())
    for mutate in (
        lambda r: r["qwen3-0.6b-ar"]["pairs"]["qwen3-0.6b-mdlm"].update(stop_ids=[151645, 151643]),
        lambda r: r["qwen3-0.6b-ar"]["pairs"]["qwen3-0.6b-mdlm"].update(prompt="own-template"),
        lambda r: r["qwen3-0.6b-mdlm"].update(revision="0" * 40),
    ):
        registry = copy.deepcopy(load_registry())
        mutate(registry)
        assert _ar_id(registry) != base


def test_dllm_cell_id_ignores_the_pair_registry():
    registry = copy.deepcopy(load_registry())
    cfg = RunConfig(model="fast-dllm-v2-1.5b", tau=0.9, max_new_tokens=64)
    before = make_cell_id("sha", cfg.model, "rev", cfg)
    registry["qwen3-0.6b-ar"]["pairs"]["qwen3-0.6b-mdlm"]["stop_ids"] = [1]
    with patch("dllm_planners.bench.spec.load_registry", return_value=registry):
        assert make_cell_id("sha", cfg.model, "rev", cfg) == before


# The large AR loop cells, pinned with the code before `RunConfig.engine` / `batch_size` /
# `derive_from` existed (computed at 671ffa0): adding those fields must not move them.
LARGE_AR_PINNED = {
    ("qwen2.5-7b-instruct-ar", "fast-dllm-v2-7b"): "4537ae97a518",
    ("qwen2.5-7b-instruct-ar", "dream-7b-instruct"): "52e0d539501a",
    ("llama-3-8b-instruct-ar", "llada-8b-instruct"): "7bd06c4af482",
}


def test_large_ar_loop_cell_ids_unchanged_by_the_engine_fields():
    for (model, pair), expected in LARGE_AR_PINNED.items():
        cfg = RunConfig(model=model, pairs_with=pair, max_new_tokens=512, chat=True)
        assert make_cell_id("sha", model, "rev", cfg) == expected
