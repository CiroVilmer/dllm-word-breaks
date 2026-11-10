"""`scripts/build_benchmarks.py build` without access to a gated benchmark (no network)."""

import importlib.util
from pathlib import Path

import pytest

from dllm_planners.data import benchmarks as bm

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_benchmarks.py"


@pytest.fixture
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("build_benchmarks_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def no_access():
        raise bm.GatedAccessError("openlanguagedata/flores_plus is gated ...")

    monkeypatch.setitem(bm.BUILDERS, "flores-plus-devtest", no_access)
    return module


@pytest.mark.parametrize("check", [True, False])
def test_default_names_skip_the_gated_benchmark_with_a_warning(script, capsys, check):
    assert script.cmd_build(["flores-plus-devtest"], check=check, explicit=False) == 0
    out = capsys.readouterr().out
    assert "SKIPPED, NOT" in out and "openlanguagedata/flores_plus" in out


def test_named_gated_benchmark_fails_with_the_message(script, capsys):
    assert script.cmd_build(["flores-plus-devtest"], check=True, explicit=True) == 1
    assert "openlanguagedata/flores_plus" in capsys.readouterr().err


# ---------------------------------------------------------------- subsample


def _mgsm_items(n):
    docs = {
        lang: [
            bm.Doc(f"mgsm_native_cot_{lang}", i, {"answer_number": i}, f"{lang} q{i}")
            for i in range(n)
        ]
        for lang in bm.LANGS
    }
    return bm.mgsm_items(docs)


def test_random_pairs_is_seeded_paired_and_matches_random_sample():
    import random

    items = _mgsm_items(40)
    chosen = bm.random_pairs(items, 10, 0)
    pairs = bm.check_paired(chosen)  # both languages of every drawn pair
    assert len(pairs) == 10 and len(chosen) == 20
    assert set(pairs) == set(random.Random(0).sample(sorted({i.pair for i in items}), 10))
    assert bm.random_pairs(list(reversed(items)), 10, 0) == chosen  # input order is irrelevant
    assert bm.random_pairs(items, 10, 1) != chosen
    assert [i.id for i in chosen] == sorted(i.id for i in chosen)


@pytest.mark.parametrize("n", [0, 41])
def test_random_pairs_rejects_impossible_sizes(n):
    with pytest.raises(ValueError, match="n_pairs"):
        bm.random_pairs(_mgsm_items(40), n, 0)


def test_subsample_writes_file_and_meta_and_refuses_a_different_file(script, tmp_path, capsys):
    import json

    from dllm_planners.data.io import canonical_bytes, read_dataset

    source = tmp_path / "src.jsonl"
    source.write_bytes(canonical_bytes(sorted(_mgsm_items(12), key=lambda i: i.id)))
    out = tmp_path / "out.jsonl"
    assert script.cmd_subsample(source, 3, 0, out) == 0
    items, sha = read_dataset(out)
    meta = json.loads((tmp_path / "out.meta.json").read_text(encoding="utf-8"))
    assert len(items) == 6 and meta["sha256"] == sha and meta["seed"] == 0
    assert meta["pairs"] == bm.check_paired(items) and meta["n_pairs"] == 3
    assert script.cmd_subsample(source, 3, 0, out) == 0  # same arguments: a no-op
    assert script.cmd_subsample(source, 3, 1, out) == 1  # different draw: refused
    assert "not overwritten" in capsys.readouterr().err
    assert read_dataset(out)[1] == sha


def test_subsample_of_a_gated_source_must_stay_under_gated(script, tmp_path, capsys):
    source = script.GATED_DIR / "flores-plus-devtest-v1-main.jsonl"
    assert script.cmd_subsample(source, 3, 0, tmp_path / "out.jsonl") == 1
    assert "gated source" in capsys.readouterr().err
