"""report.json labels autoregressive cells as a control (provisional notes); nothing changes for
experiments without one. Hand-built experiment, as in test_report.py."""

import json

import yaml

from dllm_planners.analysis.aggregate import aggregate
from dllm_planners.analysis.report import AR_CONTROL_NOTE, PROVISIONAL_NOTES
from dllm_planners.bench.spec import expand, load_spec
from dllm_planners.metrics.broken_words import score_experiment, spec_cells
from tests.integration.test_score import IDS, sample
from tests.support.bench_fakes import write_dataset
from tests.support.word_traces import make_manifest, write_run

NOTE = (
    "AR cells are a control: co-reveal is zero by construction (one token per forward), "
    "not a measured planner effect."
)


def build(tmp_path, cells, manifests):
    dataset = tmp_path / "data.jsonl"
    write_dataset(dataset, IDS)
    body = {
        "name": "ar",
        "dataset": str(dataset),
        "max_new_tokens": 64,
        "seeds": [0],
        "cells": cells,
    }
    path = tmp_path / "ar.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    spec = load_spec(path)
    runs, results = tmp_path / "runs", tmp_path / "results"
    for cell, kwargs in zip(expand(spec), manifests, strict=True):
        manifest = make_manifest(
            cell.run_id,
            model_key=cell.model,
            experiment={"name": spec.name, "cell_id": cell.cell_id, "spec_sha": spec.spec_sha},
            **kwargs,
        )
        write_run(runs / cell.run_id, manifest, [sample(i, False) for i in IDS[:2]])
    score_experiment(spec, runs_dir=runs, results_root=results)
    aggregate("ar", results_root=results, cells=spec_cells(spec), spec=spec, runs_dir=runs)
    return json.loads((results / "ar" / "report.json").read_text("utf-8"))


AR_CELL = {
    "model": "qwen3-0.6b-ar",
    "pairs_with": "qwen3-0.6b-mdlm",
    "rate": {"kind": "autoregressive"},
}
DLLM_CELL = {
    "model": "qwen3-0.6b-mdlm",
    "block_size": 32,
    "rate": {"kind": "steps_fraction", "values": [1]},
}
AR_MANIFEST = {
    "paradigm": "autoregressive",
    "count": {"rule": "top-k", "params": {"k": 1}},
    "regime": {"max_new_tokens": 64},
}
DLLM_MANIFEST = {
    "count": {"rule": "top-k-schedule", "params": {"steps": 64}},
    "regime": {"block_size": 32, "max_new_tokens": 64, "steps": 64},
}


def test_report_ar_control_note(tmp_path):
    report = build(tmp_path, [AR_CELL, DLLM_CELL], [AR_MANIFEST, DLLM_MANIFEST])
    notes = report["provisional"]["notes"]
    assert notes.count(NOTE) == 1
    assert AR_CONTROL_NOTE == NOTE
    assert notes[: len(PROVISIONAL_NOTES)] == list(PROVISIONAL_NOTES)
    assert report["report_version"] == 1
    ar = [r for r in report["paired"] if r["model"] == "qwen3-0.6b-ar"]
    assert [r["status"] for r in ar] == ["no_reference"]
    assert all(r["reference_kind"] is None for r in report["paired"])


def test_report_without_ar_has_no_control_note(tmp_path):
    report = build(tmp_path, [DLLM_CELL], [DLLM_MANIFEST])
    assert report["provisional"]["notes"] == list(PROVISIONAL_NOTES)
    assert NOTE not in report["provisional"]["notes"]
