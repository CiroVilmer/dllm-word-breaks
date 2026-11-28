"""The optional top-level spec key `langs` (bench/spec.py): parsing, item filtering before item
selection, plan counts, cell identity, and that a spec without the key is unchanged. CPU only."""

import json

import pytest
import torch
import yaml

from dllm_planners.bench.execute import cell_batches
from dllm_planners.bench.plan import plan, plan_lines
from dllm_planners.bench.spec import SpecError, expand, load_spec, make_cell_id
from dllm_planners.models.registry import load_registry

V2 = "fast-dllm-v2-1.5b"
LANGS = ("en", "es", "de")
PAIRS = ("p0", "p1", "p2", "p3")


def write_multilang(path):
    """4 pairs x 3 languages, ids `<lang>-<pair>`."""
    lines = []
    for lang in LANGS:
        for pair in PAIRS:
            obj = {
                "id": f"{lang}-{pair}",
                "lang": lang,
                "pair": pair,
                "text": f"Prompt {lang} {pair}.",
                "chat": True,
                "source": "test",
                "license": "CC0",
                "author": "test",
                "tags": [lang],
            }
            lines.append(json.dumps(obj, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


CELL = {"model": V2, "rate": {"kind": "threshold", "tau": [0.9]}}
BATCHED = {
    "model": V2,
    "rate": {"kind": "threshold", "tau": [0.9], "engine": "batched", "batch": [2]},
}


def make(tmp_path, *, langs=None, absent=False, cells=(CELL,), name="ml"):
    dataset = tmp_path / "ml.jsonl"
    write_multilang(dataset)
    body = {
        "name": name,
        "dataset": str(dataset),
        "max_new_tokens": 64,
        "seeds": [0],
        "cells": list(cells),
    }
    if not absent:
        body["langs"] = langs
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return load_spec(path)


# --- parsing ----------------------------------------------------------------------------------


def test_absent_key_keeps_every_language(tmp_path):
    spec = make(tmp_path, absent=True)
    assert spec.langs is None
    assert len(spec.items) == 12
    assert {i.lang for i in spec.items} == set(LANGS)


def test_valid_list_filters_the_items(tmp_path):
    spec = make(tmp_path, langs=["de", "es"])
    assert spec.langs == ("de", "es")
    assert [i.id for i in spec.items] == sorted(
        f"{lang}-{p}" for lang in ("de", "es") for p in PAIRS
    )


@pytest.mark.parametrize("bad", [[], None, "es", [""], [1]])
def test_empty_or_malformed_list_is_refused(tmp_path, bad):
    with pytest.raises(SpecError, match="non-empty list of language codes"):
        make(tmp_path, langs=bad)


def test_duplicate_codes_are_refused(tmp_path):
    with pytest.raises(SpecError, match=r"duplicate language codes \['es'\]"):
        make(tmp_path, langs=["es", "de", "es"])


def test_unknown_code_is_refused(tmp_path):
    with pytest.raises(SpecError, match=r"\['fr'\] are not in the dataset"):
        make(tmp_path, langs=["es", "fr"])


# --- identity ---------------------------------------------------------------------------------


def test_dataset_sha_is_the_file_sha(tmp_path):
    full, sub = make(tmp_path, absent=True), make(tmp_path, langs=["es"])
    assert full.dataset_sha == sub.dataset_sha


def test_cell_id_is_unchanged_without_langs_and_changes_with_it(tmp_path):
    full = make(tmp_path, absent=True)
    (cell,) = expand(full)
    revision = load_registry()[V2].get("revision")
    legacy = make_cell_id(full.dataset_sha, V2, revision, cell.run_config, limit=None)
    assert cell.cell_id == legacy  # no `langs` key: the payload is today's
    (sub_cell,) = expand(make(tmp_path, langs=["es", "de"]))
    (all_cell,) = expand(make(tmp_path, langs=["en", "es", "de"]))
    (reordered,) = expand(make(tmp_path, langs=["de", "es"]))
    assert sub_cell.run_id == cell.run_id
    assert sub_cell.cell_id != cell.cell_id  # resuming a full run with langs is refused
    assert all_cell.cell_id != cell.cell_id  # an explicit list is its own cell
    assert reordered.cell_id == sub_cell.cell_id  # order does not matter


def test_plan_refuses_a_run_started_without_langs(tmp_path):
    runs = tmp_path / "runs"
    full = make(tmp_path, absent=True)
    (cell,) = expand(full)
    run_dir = runs / cell.run_id
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps({"experiment": {"name": "ml", "cell_id": cell.cell_id}}), encoding="utf-8"
    )
    p = plan(make(tmp_path, langs=["es"]), runs_dir=runs)
    assert any("belongs to another cell" in problem for problem in p.problems), p.problems


# --- plan -------------------------------------------------------------------------------------


def test_plan_counts_only_the_chosen_languages(tmp_path):
    full = plan(make(tmp_path, absent=True), runs_dir=tmp_path / "runs")
    sub = plan(make(tmp_path, langs=["es", "de"]), runs_dir=tmp_path / "runs")
    assert [c.total for c in full.cells] == [12]
    assert [c.total for c in sub.cells] == [8]
    assert {i.lang for i in sub.cells[0].items} == {"es", "de"}
    lines = plan_lines(sub)
    assert "dataset ml.jsonl: 8 items" in lines[1] and lines[1].endswith(", langs es,de")
    assert "langs" not in plan_lines(full)[1]


def test_filter_runs_before_limit_selection(tmp_path):
    cell = {**CELL, "limit": 2}
    p = plan(make(tmp_path, langs=["de"], cells=(cell,)), runs_dir=tmp_path / "runs")
    assert [c.total for c in p.cells] == [2]
    assert {i.lang for i in p.cells[0].items} == {"de"}


def test_batched_cells_batch_only_the_chosen_languages(tmp_path):
    p = plan(make(tmp_path, langs=["es", "en"], cells=(BATCHED,)), runs_dir=tmp_path / "runs")
    (cell,) = p.cells
    ids = {item.id: torch.arange(5) for item in cell.items}
    batches = cell_batches(cell, ids)
    flat = sorted(i for b in batches for i in b)
    assert flat == sorted(f"{lang}-{q}" for lang in ("es", "en") for q in PAIRS)
