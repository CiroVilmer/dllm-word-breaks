"""`bench_alignment`: the prompt set, max_new_tokens and dtype the AR speed script times are the
ones of the bench cell the model pairs with, and every override is recorded and warned about."""

from pathlib import Path

import pytest

from dllm_planners.bench.spec import load_spec
from dllm_planners.speed.ar import bench_alignment

ROOT = Path(__file__).resolve().parents[2]
AR, DLLM = "qwen3-0.6b-ar", "qwen3-0.6b-mdlm"


def _spec(tmp_path, cells: str, dtype: str = "auto"):
    path = tmp_path / "spec.yaml"
    path.write_text(
        "name: align-test\n"
        f"dataset: {(ROOT / 'datasets' / 'es-handwritten-v1.jsonl').as_posix()}\n"
        f"max_new_tokens: 64\nseeds: [0]\ndtype: {dtype}\ncells:\n{cells}",
        encoding="utf-8",
    )
    return load_spec(path)


DLLM_CELL = f"""  - model: {DLLM}
    block_size: 32
    rate: {{kind: steps_fraction, values: [1, 2]}}
    limit: 10
"""
AR_CELL = f"""  - model: {AR}
    pairs_with: {DLLM}
    rate: {{kind: autoregressive}}
    limit: 4
"""


def _align(spec, **kw):
    base = dict(limit=None, max_new_tokens=None, dtype=None)
    base.update(kw)
    return bench_alignment(spec, AR, DLLM, **base)


def test_defaults_to_the_ar_cell(tmp_path):
    out = _align(_spec(tmp_path, DLLM_CELL + AR_CELL))
    assert out["limit"] == 4 and out["bench_cell"]["source"] == "ar-cell"
    assert out["max_new_tokens"] == 64 and out["dtype"] == "auto"
    assert out["overrides"] == [] and out["warnings"] == [] and out["matches_bench"] is True


def test_defaults_to_the_paired_dllm_cell_when_no_ar_cell(tmp_path):
    out = _align(_spec(tmp_path, DLLM_CELL))
    assert out["limit"] == 10 and out["bench_cell"]["source"] == "paired-dllm-cell"
    assert out["matches_bench"] is True and out["overrides"] == []


def test_limit_override_is_recorded_and_warned(tmp_path):
    out = _align(_spec(tmp_path, DLLM_CELL + AR_CELL), limit=6)
    assert out["limit"] == 6 and out["matches_bench"] is False
    assert out["overrides"] == [{"field": "limit", "bench": 4, "used": 6}]
    assert any("differs from bench cell" in w and "limit" in w for w in out["warnings"])


def test_override_equal_to_the_bench_value_is_not_an_override(tmp_path):
    out = _align(_spec(tmp_path, DLLM_CELL + AR_CELL), limit=4, max_new_tokens=64, dtype="auto")
    assert out["overrides"] == [] and out["matches_bench"] is True


def test_max_new_tokens_and_dtype_overrides(tmp_path):
    out = _align(_spec(tmp_path, DLLM_CELL + AR_CELL), max_new_tokens=32, dtype="bf16")
    assert (out["max_new_tokens"], out["dtype"]) == (32, "bf16")
    assert {o["field"] for o in out["overrides"]} == {"max_new_tokens", "dtype"}
    assert len(out["warnings"]) == 2 and out["matches_bench"] is False


def test_ambiguous_paired_cells_need_an_explicit_limit(tmp_path):
    cells = DLLM_CELL + DLLM_CELL.replace("limit: 10", "limit: 20")
    with pytest.raises(ValueError, match="--limit"):
        _align(_spec(tmp_path, cells))
    out = _align(_spec(tmp_path, cells), limit=10)  # the user picks one: still recorded
    assert out["limit"] == 10 and out["matches_bench"] is False
    assert any("differs from bench cell" in w for w in out["warnings"])


def test_no_bench_cell_for_the_pair(tmp_path):
    other = (
        DLLM_CELL.replace(DLLM, "fast-dllm-v2-1.5b")
        .replace("    block_size: 32\n", "")
        .replace("{kind: steps_fraction, values: [1, 2]}", "{kind: threshold, tau: [1.0]}")
    )
    out = _align(_spec(tmp_path, other))
    assert out["bench_cell"]["source"] == "none" and out["matches_bench"] is None
    assert out["limit"] is None
    assert any("no bench cell" in w for w in out["warnings"])
