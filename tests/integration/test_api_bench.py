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
from dllm_planners.analysis.report import FINALIZE_FAILED_NAME
from dllm_planners.api import bench as bench_api
from dllm_planners.api.app import create_app
from dllm_planners.api.bench import ExperimentStore, MetricsIndex, _csv_rows
from dllm_planners.api.errors import InvalidRequest
from dllm_planners.api.models import PairedRow, PerSampleRow, SummaryRow
from dllm_planners.api.paths import experiment_dir_of
from dllm_planners.bench import spec as bench_spec
from dllm_planners.bench.spec import expand, load_spec
from dllm_planners.metrics.broken_words import score_experiment, spec_cells
from dllm_planners.models.registry import REGISTRY_PATH, load_registry
from tests.integration.test_score import IDS, sample
from tests.support.bench_fakes import write_dataset
from tests.support.links import make_directory_link
from tests.support.word_traces import make_manifest, make_result, toks, write_run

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
    later = stat.st_mtime_ns + 5_000_000_000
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


def _ar_spec(layout):
    dataset = layout.datasets / "data.jsonl"
    if not dataset.exists():
        write_dataset(dataset, IDS)
    body = {
        "name": "arx",
        "description": "dllm and its AR control",
        "dataset": str(dataset),
        "max_new_tokens": 64,
        "seeds": [0],
        "cells": [
            {"model": QWEN, "block_size": 32, "rate": {"kind": "threshold", "tau": [0.9]}},
            {
                "model": "qwen3-0.6b-ar",
                "pairs_with": QWEN,
                "rate": {"kind": "autoregressive"},
            },
        ],
    }
    path = layout.configs / "arx.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    bump(path)
    return load_spec(path)


def test_api_experiment_lists_paradigm(layout):
    _ar_spec(layout)
    client = layout.client()
    entry = by_name(client.get("/api/experiments").json())["arx"]
    assert entry["model_paradigms"] == {
        QWEN: "full-diffusion",
        "qwen3-0.6b-ar": "autoregressive",
    }
    body = client.get("/api/experiments/arx").json()
    paradigms = {c["model"]: c["paradigm"] for c in body["progress"]}
    assert paradigms == {QWEN: "full-diffusion", "qwen3-0.6b-ar": "autoregressive"}
    assert bench_api.paradigm_of({}, "no-such-model") is None


def test_api_prompt_cell_carries_paradigm(layout):
    _ar_spec(layout)
    body = layout.client().get(f"/api/experiments/arx/prompts/{IDS[0]}").json()
    assert {c["model"]: c["paradigm"] for c in body["cells"]} == {
        QWEN: "full-diffusion",
        "qwen3-0.6b-ar": "autoregressive",
    }


def test_experiment_report_from_report_json(layout, scored):
    spec, ref, fast, report = scored
    client = layout.client()
    body = client.get("/api/experiments/sc").json()
    assert body["name"] == "sc" and body["status"] == "in_progress"
    assert body["report_available"] is True and body["stale"] is False
    assert body["stale_reasons"] == [] and body["report_version"] == 1
    assert body["experiment"]["spec_sha"] == spec.spec_sha
    assert body["provenance"]["scorer"] == report["provenance"]["scorer"]
    # `oom` is optional in report.json (only on cells that ran out of memory): an old report
    # without it still loads, and the response carries it as null
    assert body["cells"] == [{**c, "oom": c.get("oom")} for c in report["cells"]]
    assert all("oom" not in c for c in report["cells"])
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


# --- fix round 1 ----------------------------------------------------------------------------


def test_listing_marks_where_done_counts_come_from(layout, scored):
    spec, ref, fast, _ = scored
    client = layout.client()
    assert by_name(client.get("/api/experiments").json())["sc"]["done_source"] == "runs"
    shutil.rmtree(layout.runs / fast.run_id)
    assert by_name(client.get("/api/experiments").json())["sc"]["done_source"] == "mixed"
    shutil.rmtree(layout.runs / ref.run_id)
    assert by_name(client.get("/api/experiments").json())["sc"]["done_source"] == "report"
    layout.write_spec(name="later")
    assert by_name(client.get("/api/experiments").json())["later"]["done_source"] == "none"


def test_registry_change_refreshes_cell_ids(layout, scored, monkeypatch):
    spec, ref, fast, _ = scored
    registry = layout.root / "models.yaml"
    shutil.copy(REGISTRY_PATH, registry)
    monkeypatch.setattr(bench_spec, "load_registry", lambda: load_registry(registry))
    app = create_app(
        layout.runs,
        results_dir=layout.results,
        configs_dir=layout.configs,
        datasets_dir=layout.datasets,
        registry_path=registry,
    )
    client = TestClient(app)
    body = client.get("/api/experiments/sc").json()
    assert body["stale"] is False and {c["cell_id"] for c in body["progress"]} == {
        ref.cell_id,
        fast.cell_id,
    }
    data = yaml.safe_load(registry.read_text("utf-8"))
    data["models"][QWEN]["revision"] = "f" * 40
    registry.write_text(yaml.safe_dump(data), "utf-8")
    bump(registry)
    body = client.get("/api/experiments/sc").json()
    new_ids = {c["cell_id"] for c in body["progress"]}
    assert not new_ids & {ref.cell_id, fast.cell_id}
    assert body["stale"] is True
    assert all(c["revision"] == "f" * 40 for c in body["progress"])


def test_malformed_csv_is_a_stale_reason_not_a_500(layout, scored):
    (layout.results / "sc" / "report.json").unlink()
    big = "a" * 200_000  # over csv.field_size_limit: csv.Error, not a ValueError
    (layout.results / "sc" / "summary.csv").write_text(f'model\n"{big}"\n', "utf-8")
    client = layout.client()
    response = client.get("/api/experiments")
    assert response.status_code == 200 and by_name(response.json())["sc"]["stale"] is True
    body = client.get("/api/experiments/sc").json()
    assert any("summary.csv" in r for r in body["stale_reasons"])


def test_csv_newer_than_report_is_stale(layout, scored):
    client = layout.client()
    assert client.get("/api/experiments/sc").json()["stale"] is False
    bump(layout.results / "sc" / "summary.csv")
    body = client.get("/api/experiments/sc").json()
    assert body["stale"] is True and "summary.csv" in body["stale_reasons"][0]


def test_stale_checks_say_what_was_compared(layout, scored):
    client = layout.client()
    checks = client.get("/api/experiments/sc").json()["stale_checks"]
    assert checks == bench_api.REPORT_CHECKS
    assert checks == [
        "report_version",
        "spec_sha",
        "cell_ids",
        "csv_mtime",
        "scorer",
        "finalize_failed",
    ]
    (layout.results / "sc" / "report.json").unlink()
    assert client.get("/api/experiments/sc").json()["stale_checks"] == [
        "cell_ids",
        "scorer",
        "finalize_failed",
    ]


def test_csv_counts_stand_in_without_runs_or_report(layout, scored):
    """No contradiction: scored samples were decoded, so the status is not not_started."""
    (layout.results / "sc" / "report.json").unlink()
    shutil.rmtree(layout.runs)
    layout.runs.mkdir()
    client = layout.client()
    body = client.get("/api/experiments/sc").json()
    assert [(c["done"], c["done_source"]) for c in body["progress"]] == [(2, "report")] * 2
    sc = by_name(client.get("/api/experiments").json())["sc"]
    assert sc["status"] == "in_progress" and sc["done"] == 4 and sc["scored"] == 4


def test_entry_that_fails_is_listed_with_its_error(layout, scored, monkeypatch):
    layout.write_spec(name="later")
    original = ExperimentStore._build

    def build(self, name, entry, orphan):
        if name == "later":
            raise OSError("disk on fire")
        return original(self, name, entry, orphan)

    monkeypatch.setattr(ExperimentStore, "_build", build)
    entries = by_name(layout.client().get("/api/experiments").json())
    assert entries["later"]["status"] == "error" and "disk on fire" in entries["later"]["error"]
    assert entries["sc"]["status"] == "in_progress" and entries["sc"]["error"] is None


def test_malformed_manifest_is_not_a_500(layout, scored):
    spec, ref, fast, _ = scored
    path = layout.runs / ref.run_id / "manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    manifest["model"] = ["not", "a", "mapping"]
    path.write_text(json.dumps(manifest), "utf-8")
    response = layout.client().get("/api/experiments/sc")
    assert response.status_code == 200
    assert {c["run_id"]: c["done"] for c in response.json()["progress"]}[ref.run_id] == 2


def test_type_errors_get_a_json_body():
    app = create_app()

    @app.get("/boom")
    def boom():
        raise TypeError("bad data")

    response = TestClient(app, raise_server_exceptions=False).get("/boom")
    assert response.status_code == 500 and "bad data" in response.json()["detail"]


def test_run_of_another_cell_is_a_mismatch(layout, scored):
    spec, ref, fast, _ = scored
    path = layout.runs / fast.run_id / "manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    manifest["experiment"]["cell_id"] = "000000000000"
    path.write_text(json.dumps(manifest), "utf-8")
    progress = {
        c["run_id"]: c for c in layout.client().get("/api/experiments/sc").json()["progress"]
    }
    one = progress[fast.run_id]
    assert one["run_mismatch"] is True and one["run_present"] is False and one["done"] == 0
    assert progress[ref.run_id]["run_mismatch"] is False


# --- prompts of an experiment (Task 3) ------------------------------------------------------


def cells_by_run(body):
    return {c["run_id"]: c for c in body["cells"]}


def assert_offsets_index_kept_text(cell):
    for word in cell["words"]:
        assert cell["kept_text"][word["char_start"] : word["char_end"]] == word["word"], word


def test_prompt_list_counts_done_cells(layout, scored):
    response = layout.client().get("/api/experiments/sc/prompts")
    assert response.status_code == 200
    entries = response.json()
    assert [e["sample_id"] for e in entries] == IDS
    assert [e["n_cells_done"] for e in entries] == [2, 2, 0]
    assert entries[0]["preview"] == "Prompt de prueba it-a." and entries[0]["tags"] == []


def test_prompt_compare_cells_and_words(layout, scored):
    spec, ref, fast, _ = scored
    body = layout.client().get("/api/experiments/sc/prompts/it-a").json()
    assert body["sample_id"] == "it-a" and body["text"] == "Prompt de prueba it-a."
    assert body["tags"] == []
    cells = cells_by_run(body)
    assert [c["run_id"] for c in body["cells"]] == [ref.run_id, fast.run_id]  # spec order
    for cell, want in ((cells[ref.run_id], ref), (cells[fast.run_id], fast)):
        assert cell["cell_id"] == want.cell_id and cell["setting"] == want.slug
        assert cell["model"] == QWEN and cell["seed"] == 0 and cell["tag"] is None
        assert cell["included"] is True and cell["done"] is True
        assert cell["words_status"] == "scored"
        assert "<|stop|>" not in cell["kept_text"]  # the text before the first stop token
        assert cell["totals"]["n_generated"] > 0 and cell["totals"]["nfe_decode"] == 10
        assert cell["totals"]["kept_tokens_per_reveal_fwd"] > 0
        assert len(cell["words"]) == 6
        assert set(cell["words"][0]) == {
            "char_start",
            "char_end",
            "word",
            "oov",
            "dup",
            "co_revealed",
            "pair_co_revealed",
            "min_conf",
            "pieces",
            "excluded",
        }
        assert_offsets_index_kept_text(cell)
    broken = cells[fast.run_id]["words"]
    assert any(w["dup"] for w in broken) and any(w["oov"] for w in broken)
    assert not any(w["dup"] for w in cells[ref.run_id]["words"])
    # A prompt no cell decoded yet: every cell is there, not done, with nulls.
    body = layout.client().get("/api/experiments/sc/prompts/it-c").json()
    assert len(body["cells"]) == 2
    for cell in body["cells"]:
        assert cell["done"] is False and cell["included"] is True
        assert cell["kept_text"] is None and cell["totals"] is None and cell["words"] is None
        assert cell["words_status"] == "unscored"


def test_prompt_words_offsets_skip_text_after_the_stop(layout):
    """A token after the stop (the writer never emits one) is cut, and offsets still index into
    kept_text, not output_text."""
    spec = layout.write_spec()
    ref, _ = expand(spec)[:2]
    manifest = make_manifest(
        ref.run_id,
        experiment={"name": spec.name, "cell_id": ref.cell_id, "spec_sha": spec.spec_sha},
        count={"rule": "top-k-schedule", "params": {"steps": 64}},
        regime={"block_size": 32, "max_new_tokens": 64, "steps": 64},
    )
    result = make_result(
        toks("Hola", (["mun", "do"], [1, 1]), "bien"), sample_id="it-a", after_stop=[(" basura", 9)]
    )
    write_run(layout.runs / ref.run_id, manifest, [result])
    score_experiment(spec, runs_dir=layout.runs, results_root=layout.results)
    cell = cells_by_run(layout.client().get("/api/experiments/sc/prompts/it-a").json())[ref.run_id]
    assert cell["kept_text"] == "Hola mundo bien" and cell["words_status"] == "scored"
    assert [w["word"] for w in cell["words"]] == ["Hola", "mundo", "bien"]
    assert_offsets_index_kept_text(cell)


def test_prompt_words_null_when_unscored(layout):
    spec = layout.write_spec()
    layout.write_runs(spec)  # decoded, never scored
    body = layout.client().get("/api/experiments/sc/prompts/it-a").json()
    for cell in body["cells"]:
        assert cell["done"] is True and cell["kept_text"]
        assert cell["words"] is None and cell["words_status"] == "unscored"


def test_prompt_words_stale_when_the_trace_changed(layout, scored):
    spec, ref, fast, _ = scored
    path = layout.runs / ref.run_id / "samples" / "it-a" / "result.json"
    path.write_text(json.dumps(sample("it-a", broken=True)), "utf-8")  # re-decoded, not re-scored
    cells = cells_by_run(layout.client().get("/api/experiments/sc/prompts/it-a").json())
    assert cells[ref.run_id]["words_status"] == "stale" and cells[ref.run_id]["words"] is None
    assert cells[ref.run_id]["kept_text"]  # the current text is still served
    assert cells[fast.run_id]["words_status"] == "scored"


def test_prompt_cell_with_a_corrupt_result_carries_an_error(layout, scored):
    spec, ref, fast, _ = scored
    path = layout.runs / ref.run_id / "samples" / "it-a" / "result.json"
    path.write_text("{not json", "utf-8")
    response = layout.client().get("/api/experiments/sc/prompts/it-a")
    assert response.status_code == 200
    cells = cells_by_run(response.json())
    assert cells[ref.run_id]["error"] and cells[ref.run_id]["kept_text"] is None
    assert cells[fast.run_id]["error"] is None and cells[fast.run_id]["words"]


def test_prompt_sample_dir_linked_outside_the_run_is_not_read(layout, scored):
    spec, ref, fast, _ = scored
    outside = layout.root / "elsewhere"
    shutil.copytree(layout.runs / ref.run_id / "samples" / "it-a", outside)
    target = layout.runs / ref.run_id / "samples" / "it-a"
    shutil.rmtree(target)
    make_directory_link(target, outside)
    response = layout.client().get("/api/experiments/sc/prompts/it-a")
    assert response.status_code == 200
    cell = cells_by_run(response.json())[ref.run_id]
    assert cell["kept_text"] is None and cell["words"] is None
    assert "outside" in cell["error"]


def test_prompt_words_stale_when_rows_name_another_cell(layout, scored):
    spec, ref, fast, _ = scored
    path = layout.results / "sc" / "metrics" / f"{ref.run_id}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    path.write_text(
        "".join(json.dumps({**r, "cell_id": "000000000000"}) + "\n" for r in rows), "utf-8"
    )
    bump(path)
    cell = cells_by_run(layout.client().get("/api/experiments/sc/prompts/it-a").json())[ref.run_id]
    assert cell["words_status"] == "stale" and cell["words"] is None


def test_prompt_cell_of_another_run_or_outside_the_limit_is_not_done(layout, scored):
    spec, ref, fast, _ = scored
    path = layout.runs / fast.run_id / "manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    manifest["experiment"]["cell_id"] = "000000000000"
    path.write_text(json.dumps(manifest), "utf-8")
    client = layout.client()
    cells = cells_by_run(client.get("/api/experiments/sc/prompts/it-a").json())
    assert cells[fast.run_id]["done"] is False and cells[fast.run_id]["words"] is None
    assert cells[ref.run_id]["done"] is True
    entries = client.get("/api/experiments/sc/prompts").json()
    assert [e["n_cells_done"] for e in entries] == [1, 1, 0]
    # limit: 1 keeps one item (it-a); it-b's result.json is outside the cell.
    layout.write_spec(name="lim")
    lim_path = layout.configs / "lim.yaml"
    data = yaml.safe_load(lim_path.read_text("utf-8"))
    data["cells"][0]["limit"] = 1
    lim_path.write_text(yaml.safe_dump(data), "utf-8")
    bump(lim_path)
    layout.write_runs(load_spec(lim_path))
    body = client.get("/api/experiments/lim/prompts/it-b").json()
    assert body["cells"] and all(not c["included"] and not c["done"] for c in body["cells"])
    assert all(c["kept_text"] is None for c in body["cells"])
    assert client.get("/api/experiments/lim/prompts/it-a").json()["cells"][0]["done"] is True


def test_metrics_index_invalidates_on_change(layout, scored):
    spec, ref, fast, _ = scored
    client = layout.client()
    cells = cells_by_run(client.get("/api/experiments/sc/prompts/it-c").json())
    assert cells[ref.run_id]["words"] is None
    add_sample(layout, ref, "it-c")
    score_experiment(spec, runs_dir=layout.runs, results_root=layout.results)
    bump(layout.results / "sc" / "metrics" / f"{ref.run_id}.jsonl")
    cells = cells_by_run(client.get("/api/experiments/sc/prompts/it-c").json())
    assert cells[ref.run_id]["words_status"] == "scored" and len(cells[ref.run_id]["words"]) == 6
    assert_offsets_index_kept_text(cells[ref.run_id])
    # The older samples are still found through the rebuilt index.
    cells = cells_by_run(client.get("/api/experiments/sc/prompts/it-a").json())
    assert cells[ref.run_id]["words_status"] == "scored"


def test_metrics_index_reads_one_sample_slice(tmp_path, monkeypatch):
    """Byte offsets over non-ASCII rows; built once per file version, rebuilt on a change."""
    path = tmp_path / "m.jsonl"
    rows = [
        {"sample_id": "a", "kind": "sample", "kept_text": "ñandú"},
        {"sample_id": "a", "kind": "word", "word": "ñandú"},
        {"sample_id": "b", "kind": "sample", "kept_text": "x"},
    ]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    builds = []
    real = bench_api._index_bytes
    monkeypatch.setattr(bench_api, "_index_bytes", lambda d: builds.append(1) or real(d))
    index = MetricsIndex()
    assert index.rows(path, "a") == rows[:2]
    assert index.rows(path, "b") == rows[2:]
    assert index.rows(path, "c") is None
    assert len(builds) == 1
    path.write_text(json.dumps({"sample_id": "c", "kind": "sample"}) + "\n", "utf-8")
    bump(path)
    assert index.rows(path, "a") is None and index.rows(path, "c") == [
        {"sample_id": "c", "kind": "sample"}
    ]
    assert len(builds) == 2
    assert index.rows(tmp_path / "missing.jsonl", "a") is None


def test_metrics_index_skips_unparseable_lines_everywhere(tmp_path):
    """One rule for the index pass and the served slice: an unparseable line is skipped, so a
    corrupt line inside a sample's rows drops that line only."""
    path = tmp_path / "m.jsonl"
    good = [
        {"sample_id": "a", "kind": "sample", "kept_text": "x y"},
        {"sample_id": "a", "kind": "word", "word": "x"},
        {"sample_id": "a", "kind": "word", "word": "y"},
    ]
    lines = [json.dumps(good[0]), json.dumps(good[1]), "{corrupt", json.dumps(good[2]), "[1]"]
    path.write_text("\n".join(lines) + "\n", "utf-8")
    assert MetricsIndex().rows(path, "a") == good


def test_metrics_index_releases_the_file_before_serving(tmp_path, monkeypatch):
    """The file is read whole and closed before indexing (Windows opens without
    FILE_SHARE_DELETE, so a held handle would make the scorer's os.replace fail); a cache hit
    re-stats the path and opens nothing."""
    path = tmp_path / "m.jsonl"
    rows = [{"sample_id": "a", "kind": "sample"}, {"sample_id": "b", "kind": "sample"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    index = MetricsIndex()
    opened = []
    real_open = type(path).open

    def tracking_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        opened.append(handle)
        return handle

    real_index = bench_api._index_bytes

    def index_closed(data):
        assert all(h.closed for h in opened), "the file is still open while indexing"
        return real_index(data)

    monkeypatch.setattr(type(path), "open", tracking_open)
    monkeypatch.setattr(bench_api, "_index_bytes", index_closed)
    assert index.rows(path, "a") == rows[:1]
    assert len(opened) == 1 and opened[0].closed
    assert index.rows(path, "b") == rows[1:]
    assert len(opened) == 1  # served from the cached bytes
    os.replace(_write(tmp_path / "new.jsonl", [{"sample_id": "c"}]), path)  # nothing holds it
    bump(path)
    assert index.rows(path, "c") == [{"sample_id": "c"}]


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    return path


def test_prompt_metrics_file_outside_results_is_an_error(layout, scored):
    spec, ref, fast, _ = scored
    metrics = layout.results / "sc" / "metrics"
    outside = layout.root / "elsewhere-metrics"
    shutil.copytree(metrics, outside)
    shutil.rmtree(metrics)
    make_directory_link(metrics, outside)
    response = layout.client().get("/api/experiments/sc/prompts/it-a")
    assert response.status_code == 200
    for cell in response.json()["cells"]:
        assert cell["words"] is None and cell["kept_text"]  # the text is still served
        assert cell["error"] and "outside" in cell["error"]


def test_unknown_prompt_404(layout, scored):
    client = layout.client()
    assert client.get("/api/experiments/sc/prompts/nope").status_code == 404
    assert client.get("/api/experiments/sc/prompts/bad%20id").status_code == 400
    assert client.get("/api/experiments/nope/prompts").status_code == 404
    assert client.get("/api/experiments/nope/prompts/it-a").status_code == 404
    assert client.get("/api/experiments/bad%20id/prompts").status_code == 400
    # An orphan has no dataset to list prompts from; an invalid spec is a conflict.
    shutil.copytree(layout.results / "sc", layout.results / "gone")
    assert client.get("/api/experiments/gone/prompts").status_code == 404
    (layout.configs / "broken.yaml").write_text("name: [unclosed\n", encoding="utf-8")
    assert client.get("/api/experiments/broken/prompts").status_code == 409
    assert client.get("/api/experiments/broken/prompts/it-a").status_code == 409


# --- fix wave: finalize marker, scorer staleness, containment per root -----------------------


def write_failed(layout, name="sc", **fields):
    body = {"reason": "tokenizer offline", "at": "2026-10-26T12:00:00+00:00", "spec_sha": "x"}
    path = layout.results / name / FINALIZE_FAILED_NAME
    path.write_text(json.dumps({**body, **fields}), "utf-8")
    return path


def test_failed_finalize_marker_is_a_stale_reason_with_report_and_csv_only(layout, scored):
    client = layout.client()
    assert client.get("/api/experiments/sc").json()["stale"] is False
    write_failed(layout)
    body = client.get("/api/experiments/sc").json()
    assert body["report_available"] is True and body["stale"] is True
    assert any("tokenizer offline" in r and "2026-10-26" in r for r in body["stale_reasons"])
    assert "finalize_failed" in body["stale_checks"]
    assert by_name(client.get("/api/experiments").json())["sc"]["stale"] is True
    # CSV-only mode (no report.json): the marker still makes it stale
    (layout.results / "sc" / "report.json").unlink()
    body = client.get("/api/experiments/sc").json()
    assert body["report_available"] is False and body["summary"]
    assert body["stale"] is True and any("tokenizer offline" in r for r in body["stale_reasons"])
    assert "finalize_failed" in body["stale_checks"]
    # an unreadable marker is stale too, never an error
    (layout.results / "sc" / FINALIZE_FAILED_NAME).write_text("{not json", "utf-8")
    body = client.get("/api/experiments/sc").json()
    assert body["stale"] is True and any(FINALIZE_FAILED_NAME in r for r in body["stale_reasons"])


def test_scorer_version_mismatch_is_stale_in_report_and_csv_modes(layout, scored, monkeypatch):
    client = layout.client()
    assert "scorer" in client.get("/api/experiments/sc").json()["stale_checks"]
    monkeypatch.setattr(bench_api, "SCORER", "broken_words@2")
    body = client.get("/api/experiments/sc").json()
    assert body["stale"] is True
    assert any("broken_words@1" in r and "broken_words@2" in r for r in body["stale_reasons"])
    assert by_name(client.get("/api/experiments").json())["sc"]["stale"] is True
    (layout.results / "sc" / "report.json").unlink()
    body = client.get("/api/experiments/sc").json()
    assert body["report_available"] is False and body["stale"] is True
    assert any("broken_words@2" in r for r in body["stale_reasons"])
    assert "scorer" in body["stale_checks"]
    monkeypatch.undo()
    assert client.get("/api/experiments/sc").json()["stale"] is False


def test_configs_spec_linked_outside_is_not_listed(layout, scored):
    outside = layout.root / "elsewhere-spec.yaml"
    outside.write_text((layout.configs / "sc.yaml").read_text("utf-8").replace("sc", "esc", 1))
    link = layout.configs / "esc.yaml"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("cannot create a file symlink here")
    client = layout.client()
    assert [e["name"] for e in client.get("/api/experiments").json()] == ["sc"]
    assert client.get("/api/experiments/esc").status_code == 404


def test_results_experiment_dir_linked_outside_is_not_read(layout, scored):
    outside = layout.root / "elsewhere-results"
    shutil.copytree(layout.results / "sc", outside)
    shutil.rmtree(layout.results / "sc")
    make_directory_link(layout.results / "sc", outside)
    layout.write_spec(name="sc")  # keep the spec, so the name is not just an orphan
    client = layout.client()
    assert client.get("/api/experiments/sc").status_code == 404
    listing = client.get("/api/experiments").json()
    assert all(e["report_available"] is False for e in listing)
    assert not any(e["name"] == "sc" and e["scored"] for e in listing)


def test_run_dir_linked_outside_is_treated_as_absent(layout, scored):
    spec, ref, fast, _ = scored
    outside = layout.root / "elsewhere-run"
    shutil.copytree(layout.runs / ref.run_id, outside)
    shutil.rmtree(layout.runs / ref.run_id)
    make_directory_link(layout.runs / ref.run_id, outside)
    client = layout.client()
    progress = {p["run_id"]: p for p in client.get("/api/experiments/sc").json()["progress"]}
    assert (
        progress[ref.run_id]["done_source"] == "report" and not progress[ref.run_id]["run_present"]
    )
    assert progress[fast.run_id]["done_source"] == "runs"
    cells = cells_by_run(client.get("/api/experiments/sc/prompts/it-a").json())
    assert cells[ref.run_id]["done"] is False and cells[ref.run_id]["kept_text"] is None


def test_prompt_flores_item_serves_the_v1_rows_on_the_uncut_text(layout):
    """The viewer reads broken_words@1 rows, which are scored on the text cut at the stop only
    (the FLORES newline cut is a broken_words@2 and chrF++ rule): a flores- item with text after
    a newline stays `scored` and offsets index that uncut kept_text."""
    write_dataset(layout.datasets / "data.jsonl", ["flores-es-0000"])
    spec = layout.write_spec()
    ref, _ = expand(spec)[:2]
    manifest = make_manifest(
        ref.run_id,
        experiment={"name": spec.name, "cell_id": ref.cell_id, "spec_sha": spec.spec_sha},
        count={"rule": "top-k-schedule", "params": {"steps": 64}},
        regime={"block_size": 32, "max_new_tokens": 64, "steps": 64},
    )
    result = make_result(toks("Hola", "mundo.\nAdemás", "explico"), sample_id="flores-es-0000")
    write_run(layout.runs / ref.run_id, manifest, [result])
    score_experiment(spec, runs_dir=layout.runs, results_root=layout.results)
    url = "/api/experiments/sc/prompts/flores-es-0000"
    cell = cells_by_run(layout.client().get(url).json())[ref.run_id]
    assert "Además explico" in cell["kept_text"] and cell["words_status"] == "scored"
    assert_offsets_index_kept_text(cell)


def test_missing_dataset_serves_the_committed_report(layout, scored):
    """A spec whose dataset file is not on this machine (a gated dataset) is dataset_missing, not
    invalid_spec: the committed report.json is served as it is, without live progress."""
    spec, ref, fast, report = scored
    body = {
        "name": "gated",
        "description": "gated data",
        "dataset": str(layout.datasets / "gated" / "missing.jsonl"),
        "max_new_tokens": 64,
        "seeds": [0],
        "cells": [{"model": QWEN, "rate": {"kind": "steps_fraction", "values": [1]}}],
    }
    (layout.configs / "gated.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
    shutil.copytree(layout.results / "sc", layout.results / "gated")
    (layout.configs / "empty-gated.yaml").write_text(
        yaml.safe_dump({**body, "name": "empty-gated"}), encoding="utf-8"
    )
    client = layout.client()
    entries = by_name(client.get("/api/experiments").json())
    gated = entries["gated"]
    assert gated["status"] == "dataset_missing"
    assert gated["report_available"] is True and gated["n_cells"] == 2
    assert gated["description"] == "two cells"  # from the committed report
    assert "missing.jsonl" in gated["spec_error"]
    empty = entries["empty-gated"]
    assert empty["status"] == "dataset_missing" and empty["n_cells"] == 0
    assert empty["description"] == "gated data"  # read from the YAML alone
    detail = client.get("/api/experiments/gated").json()
    assert detail["status"] == "dataset_missing" and detail["summary"]
    assert detail["per_sample"] == report["per_sample"]
    assert detail["web_approval"]["approved_by"] == "Franco"
    assert client.get("/api/experiments/gated/prompts").status_code == 409
