"""The experiments routes of the trace API (ADR-0013): discovery over configs/experiments/ and
results/, live cell progress from runs/, report.json and its CSV fallback, staleness. The
experiment is hand-built as in test_score.py and scored and aggregated with the real code, so
report.json is genuine. No model, no tokenizer, no network."""

import json
import math
import os
import shutil

import pytest
import yaml
from fastapi.testclient import TestClient

from dllm_planners.analysis.aggregate import PER_SAMPLE_COLUMNS, SUMMARY_COLUMNS, aggregate
from dllm_planners.analysis.paired import PAIRED_COLUMNS
from dllm_planners.api.app import create_app
from dllm_planners.api.bench import _csv_rows
from dllm_planners.api.errors import InvalidRequest
from dllm_planners.api.models import PairedRow, PerSampleRow, SummaryRow
from dllm_planners.api.paths import experiment_dir_of
from dllm_planners.bench.spec import expand, load_spec
from dllm_planners.metrics.broken_words import score_experiment, spec_cells
from tests.integration.test_score import IDS, sample
from tests.support.bench_fakes import write_dataset
from tests.support.word_traces import make_manifest, write_run

QWEN = "qwen3-0.6b-mdlm"


class Layout:
    """configs/experiments/, datasets/, results/ and runs/ under one tmp dir."""

    def __init__(self, root):
        self.root = root
        self.configs = root / "configs" / "experiments"
        self.datasets = root / "datasets"
        self.results = root / "results"
        self.runs = root / "runs"
        for path in (self.configs, self.datasets, self.results, self.runs):
            path.mkdir(parents=True)

    def client(self):
        app = create_app(
            self.runs,
            results_dir=self.results,
            configs_dir=self.configs,
            datasets_dir=self.datasets,
        )
        return TestClient(app)

    def write_spec(self, name="sc", values=(1, 2), description="two cells", extra=""):
        dataset = self.datasets / "data.jsonl"
        if not dataset.exists():
            write_dataset(dataset, IDS)
        body = {
            "name": name,
            "description": description,
            "dataset": str(dataset),  # absolute: load_spec resolves relative paths at the repo
            "max_new_tokens": 64,
            "seeds": [0],
            "cells": [
                {
                    "model": QWEN,
                    "block_size": 32,
                    "rate": {"kind": "steps_fraction", "values": list(values)},
                }
            ],
        }
        path = self.configs / f"{name}.yaml"
        path.write_text(yaml.safe_dump(body) + extra, encoding="utf-8")
        bump(path)
        return load_spec(path)

    def write_runs(self, spec, ids=IDS[:2]):
        ref, fast = expand(spec)[:2]
        for cell, broken, steps in ((ref, False, 64), (fast, True, 32)):
            manifest = make_manifest(
                cell.run_id,
                experiment={"name": spec.name, "cell_id": cell.cell_id, "spec_sha": spec.spec_sha},
                count={"rule": "top-k-schedule", "params": {"steps": steps}},
                regime={"block_size": 32, "max_new_tokens": 64, "steps": steps},
            )
            write_run(self.runs / cell.run_id, manifest, [sample(i, broken) for i in ids])
        return ref, fast

    def score(self, spec):
        score_experiment(spec, runs_dir=self.runs, results_root=self.results)
        aggregate(
            spec.name,
            results_root=self.results,
            cells=spec_cells(spec),
            spec=spec,
            runs_dir=self.runs,
        )
        return json.loads((self.results / spec.name / "report.json").read_text("utf-8"))


def bump(path):
    """Move the mtime forward so an mtime cache sees the change on coarse clocks too."""
    stat = path.stat()
    later = stat.st_mtime_ns + 2_000_000_000
    os.utime(path, ns=(later, later))


def add_sample(layout, cell, item_id, broken=False):
    sdir = layout.runs / cell.run_id / "samples" / item_id
    sdir.mkdir(parents=True)
    (sdir / "steps.jsonl").write_text("", "utf-8")
    (sdir / "result.json").write_text(json.dumps(sample(item_id, broken)), "utf-8")


@pytest.fixture
def layout(tmp_path):
    return Layout(tmp_path)


@pytest.fixture
def scored(layout):
    spec = layout.write_spec()
    ref, fast = layout.write_runs(spec)
    report = layout.score(spec)
    return spec, ref, fast, report


def by_name(entries):
    return {entry["name"]: entry for entry in entries}


def close(a, b):
    if a is None or b is None or isinstance(a, bool | str) or isinstance(b, bool | str):
        return a == b
    return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-12)


def test_row_models_match_the_report_columns():
    assert list(SummaryRow.model_fields) == list(SUMMARY_COLUMNS)
    assert list(PairedRow.model_fields) == list(PAIRED_COLUMNS)
    assert list(PerSampleRow.model_fields) == list(PER_SAMPLE_COLUMNS)


def test_lists_experiments_with_progress(layout, scored):
    spec, ref, fast, _ = scored
    layout.write_spec(name="later", description=None)  # a spec with no runs and no results
    client = layout.client()
    entries = client.get("/api/experiments").json()
    assert [e["name"] for e in entries] == ["later", "sc"]
    sc = by_name(entries)["sc"]
    assert sc["status"] == "in_progress"
    assert sc["description"] == "two cells" and sc["dataset_name"] == "data"
    assert sc["n_items"] == 3 and sc["models"] == [QWEN] and sc["n_cells"] == 2
    assert (sc["done"], sc["total"], sc["scored"]) == (4, 6, 4)
    assert sc["has_paired"] is True and sc["report_available"] is True
    assert sc["stale"] is False and sc["spec_error"] is None
    later = by_name(entries)["later"]
    assert later["status"] == "not_started" and later["done"] == 0 and later["total"] == 6
    assert later["scored"] == 0 and later["has_paired"] is False
    assert later["report_available"] is False
    # A spec without results is a 200 with live cells, not a 404.
    body = client.get("/api/experiments/later").json()
    assert body["status"] == "not_started" and body["summary"] == [] and body["paired"] == []
    assert [c["done"] for c in body["progress"]] == [0, 0]
    # Progress is live: the third sample of each cell makes it complete without a re-aggregate.
    add_sample(layout, ref, IDS[2])
    add_sample(layout, fast, IDS[2], broken=True)
    sc = by_name(client.get("/api/experiments").json())["sc"]
    assert sc["status"] == "complete" and sc["done"] == 6 and sc["scored"] == 4


def test_experiment_report_from_report_json(layout, scored):
    spec, ref, fast, report = scored
    client = layout.client()
    body = client.get("/api/experiments/sc").json()
    assert body["name"] == "sc" and body["status"] == "in_progress"
    assert body["report_available"] is True and body["stale"] is False
    assert body["stale_reasons"] == [] and body["report_version"] == 1
    assert body["experiment"]["spec_sha"] == spec.spec_sha
    assert body["provenance"]["scorer"] == report["provenance"]["scorer"]
    assert body["cells"] == report["cells"]
    assert body["per_sample"] == report["per_sample"]
    assert body["definitions"] == report["definitions"]
    assert body["provisional"]["reviewed"] is False and body["provisional"]["notes"]
    for name in ("summary", "paired"):
        assert len(body[name]) == len(report[name]) > 0
        for got, want in zip(body[name], report[name], strict=True):
            assert list(got) == list(want)
            assert all(close(got[k], want[k]) for k in want), name
    progress = {c["run_id"]: c for c in body["progress"]}
    assert set(progress) == {ref.run_id, fast.run_id}
    one = progress[ref.run_id]
    assert one["cell_id"] == ref.cell_id and one["setting"] == ref.slug
    assert (one["done"], one["total"], one["done_source"]) == (2, 3, "runs")
    assert one["run_present"] is True and one["report_done"] == 2
    assert one["scored"] is True and one["n_scored"] == 2
    # A sample decoded after the aggregate shows in the live progress, not in the report cells.
    add_sample(layout, ref, IDS[2])
    body = client.get("/api/experiments/sc").json()
    progress = {c["run_id"]: c for c in body["progress"]}
    assert progress[ref.run_id]["done"] == 3 and progress[ref.run_id]["report_done"] == 2
    assert {c["run_id"]: c["done"] for c in body["cells"]}[ref.run_id] == 2


def test_progress_falls_back_to_the_report_without_run_dirs(layout, scored):
    """runs/ is gitignored and results/ is committed: on a clone without the run directories the
    committed report's counts stand in, marked as such."""
    shutil.rmtree(layout.runs)
    layout.runs.mkdir()
    client = layout.client()
    body = client.get("/api/experiments/sc").json()
    assert [(c["done"], c["done_source"], c["run_present"]) for c in body["progress"]] == [
        (2, "report", False),
        (2, "report", False),
    ]
    sc = by_name(client.get("/api/experiments").json())["sc"]
    assert sc["status"] == "in_progress" and sc["done"] == 4


def test_csv_fallback_without_report(layout, scored):
    spec, ref, fast, report = scored
    (layout.results / "sc" / "report.json").unlink()
    client = layout.client()
    body = client.get("/api/experiments/sc").json()
    assert body["report_available"] is False and body["per_sample"] == []
    assert body["report_version"] is None and body["stale"] is False
    assert body["cells"] == [] and body["provenance"] is None
    assert body["experiment"]["spec_sha"] == spec.spec_sha  # from the current spec
    assert body["provisional"]["reviewed"] is False and body["provisional"]["notes"]
    assert body["definitions"]["chart_x_axis"] == report["definitions"]["chart_x_axis"]
    for name in ("summary", "paired"):
        assert len(body[name]) == len(report[name]) > 0
        for got, want in zip(body[name], report[name], strict=True):
            for column in want:
                assert close(got[column], want[column]), (name, column, got[column])
    assert any(row["oov_rate_co"] is None for row in body["summary"])  # "" in the CSV
    assert all(isinstance(row["seed"], int) for row in body["summary"])
    progress = {c["run_id"]: c for c in body["progress"]}
    assert progress[ref.run_id]["n_scored"] == 2 and progress[ref.run_id]["report_done"] is None
    sc = by_name(client.get("/api/experiments").json())["sc"]
    assert sc["report_available"] is False and sc["scored"] == 4 and sc["has_paired"] is True


def test_csv_values_are_typed(tmp_path):
    path = tmp_path / "paired.csv"
    header = "experiment,seed,chat,temperature,top_p,d_oov_rate_n"
    path.write_text(f"{header}\nx,0,True,0,,3\n", "utf-8")
    (row,) = _csv_rows(path, PairedRow, PAIRED_COLUMNS)
    assert row.chat is True and row.seed == 0 and row.temperature == 0.0
    assert row.top_p is None and row.d_oov_rate_n == 3 and row.status is None


def test_stale_report_is_flagged(layout, scored):
    spec, ref, fast, _ = scored
    client = layout.client()
    assert client.get("/api/experiments/sc").json()["stale"] is False
    # Same cells, different spec bytes: the sha differs.
    layout.write_spec(extra="# a comment\n")
    body = client.get("/api/experiments/sc").json()
    assert body["stale"] is True and len(body["stale_reasons"]) == 1
    assert "spec_sha" in body["stale_reasons"][0]
    assert by_name(client.get("/api/experiments").json())["sc"]["stale"] is True
    # A changed rate: one report cell is no longer in the spec.
    layout.write_spec(values=(1, 4))
    body = client.get("/api/experiments/sc").json()
    assert body["stale"] is True and len(body["stale_reasons"]) == 2
    assert fast.cell_id in body["stale_reasons"][1]
    # A report of another version is not parsed: the CSVs are served instead.
    layout.write_spec()
    path = layout.results / "sc" / "report.json"
    data = json.loads(path.read_text("utf-8"))
    path.write_text(json.dumps({**data, "report_version": 2}), "utf-8")
    bump(path)
    body = client.get("/api/experiments/sc").json()
    assert body["stale"] is True and body["report_available"] is False
    assert "report_version" in body["stale_reasons"][0] and body["summary"]
    # An unreadable report is a stale reason too, not a 500.
    path.write_text("{not json", "utf-8")
    bump(path)
    body = client.get("/api/experiments/sc").json()
    assert body["stale"] is True and body["report_available"] is False and body["summary"]


def test_stale_csv_rows_are_flagged(layout, scored):
    spec, ref, fast, _ = scored
    (layout.results / "sc" / "report.json").unlink()
    layout.write_spec(values=(1, 4))
    body = layout.client().get("/api/experiments/sc").json()
    assert body["stale"] is True and fast.cell_id in body["stale_reasons"][0]


def test_stale_reasons_do_not_accumulate(layout, scored):
    path = layout.results / "sc" / "report.json"
    data = json.loads(path.read_text("utf-8"))
    path.write_text(json.dumps({**data, "report_version": 2}), "utf-8")
    (layout.results / "sc" / "summary.csv").write_bytes(b"\xff\xfe\x00 not utf-8")
    client = layout.client()
    first = client.get("/api/experiments/sc").json()["stale_reasons"]
    assert len(first) == 2 and "summary.csv" in first[1]
    assert client.get("/api/experiments/sc").json()["stale_reasons"] == first


def test_invalid_spec_is_an_entry(layout, scored):
    (layout.configs / "broken.yaml").write_text("name: [unclosed\n", encoding="utf-8")
    (layout.configs / "unknown-key.yaml").write_text("name: x\nbogus: 1\n", encoding="utf-8")
    # A stem that is not a valid experiment name must not break the listing.
    (layout.configs / "borrador señal.yaml").write_text("name: [", encoding="utf-8")
    outside = layout.root / "elsewhere.jsonl"
    write_dataset(outside, IDS)
    escaped = {
        "name": "escaped",
        "dataset": str(outside),
        "max_new_tokens": 64,
        "seeds": [0],
        "cells": [{"model": QWEN, "rate": {"kind": "steps_fraction", "values": [1]}}],
    }
    (layout.configs / "escaped.yaml").write_text(yaml.safe_dump(escaped), encoding="utf-8")
    client = layout.client()
    entries = by_name(client.get("/api/experiments").json())
    assert set(entries) == {"borrador señal", "broken", "escaped", "sc", "unknown-key"}
    for name in ("borrador señal", "broken", "escaped", "unknown-key"):
        assert entries[name]["status"] == "invalid_spec", name
        assert entries[name]["spec_error"], name
    assert "datasets" in entries["escaped"]["spec_error"]
    assert entries["sc"]["status"] == "in_progress"
    body = client.get("/api/experiments/broken").json()
    assert body["status"] == "invalid_spec" and body["spec_error"] and body["progress"] == []


def test_orphan_results(layout, scored):
    spec, ref, fast, report = scored
    shutil.copytree(layout.results / "sc", layout.results / "gone")
    (layout.results / "csv-only").mkdir()
    shutil.copy(layout.results / "sc" / "summary.csv", layout.results / "csv-only")
    (layout.results / "README.md").write_text("not an experiment\n", encoding="utf-8")
    client = layout.client()
    entries = by_name(client.get("/api/experiments").json())
    assert set(entries) == {"csv-only", "gone", "sc"}
    gone = entries["gone"]
    assert gone["status"] == "orphan" and gone["report_available"] is True
    assert gone["description"] == "two cells" and gone["n_cells"] == 2 and gone["done"] == 4
    assert entries["csv-only"]["status"] == "orphan" and entries["csv-only"]["scored"] == 4
    body = client.get("/api/experiments/gone").json()
    assert body["status"] == "orphan" and body["report_available"] is True
    assert body["per_sample"] == report["per_sample"]
    assert {c["run_id"] for c in body["progress"]} == {ref.run_id, fast.run_id}
    body = client.get("/api/experiments/csv-only").json()
    assert body["report_available"] is False and body["paired"] == [] and body["summary"]


def test_experiment_name_containment(layout, scored):
    client = layout.client()
    assert client.get("/api/experiments/bad%20id").status_code == 400
    assert client.get("/api/experiments/sc.").status_code == 400
    assert client.get("/api/experiments/nope").status_code == 404
    with pytest.raises(InvalidRequest):
        experiment_dir_of(layout.results, "..")
    with pytest.raises(InvalidRequest):
        experiment_dir_of(layout.results, "a..b")
    assert experiment_dir_of(layout.results, "sc") == layout.results / "sc"
