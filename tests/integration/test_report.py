"""results/<exp>/report.json: the one file the benchmark viewer reads, and finalize-on-run.
Hand-built experiment as in test_score.py; no model, no tokenizer, no network."""

import csv
import json
import math
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from dllm_planners.analysis.aggregate import (
    PER_SAMPLE_COLUMNS,
    SUMMARY_COLUMNS,
    aggregate,
)
from dllm_planners.analysis.paired import PAIRED_COLUMNS
from dllm_planners.analysis.report import FINALIZE_FAILED_NAME
from dllm_planners.bench import execute
from dllm_planners.bench.execute import run
from dllm_planners.bench.spec import expand
from dllm_planners.metrics.broken_words import SCORER, score_experiment, spec_cells
from tests.integration.test_bench import QWEN, load_bench_cli
from tests.integration.test_bench import make_spec as make_run_spec
from tests.integration.test_score import IDS, make_spec, sample
from tests.support.bench_fakes import CountingLoader
from tests.support.word_traces import make_manifest, write_run


@pytest.fixture
def experiment(tmp_path):
    spec = make_spec(tmp_path)
    runs = tmp_path / "runs"
    ref, fast = expand(spec)
    for cell, broken, steps in ((ref, False, 64), (fast, True, 32)):
        manifest = make_manifest(
            cell.run_id,
            experiment={"name": spec.name, "cell_id": cell.cell_id, "spec_sha": spec.spec_sha},
            count={"rule": "top-k-schedule", "params": {"steps": steps}},
            regime={"block_size": 32, "max_new_tokens": 64, "steps": steps},
        )
        write_run(runs / cell.run_id, manifest, [sample(i, broken) for i in IDS[:2]])
    return spec, runs, tmp_path / "results", ref, fast


def build(spec, runs, results):
    score_experiment(spec, runs_dir=runs, results_root=results)
    return finalize_aggregate(spec, runs, results)


def finalize_aggregate(spec, runs, results):
    aggregate("sc", results_root=results, cells=spec_cells(spec), spec=spec, runs_dir=runs)
    return json.loads((results / "sc" / "report.json").read_text("utf-8"))


def read_failed(results, name="sc"):
    return json.loads((results / name / FINALIZE_FAILED_NAME).read_text("utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def same(csv_value, json_value):
    if csv_value == "":
        return json_value is None
    try:
        return math.isclose(float(csv_value), json_value, rel_tol=1e-5, abs_tol=1e-12)
    except (TypeError, ValueError):
        return str(json_value) == csv_value


def test_report_matches_csv_rows(experiment):
    spec, runs, results, ref, fast = experiment
    report = build(spec, runs, results)
    assert report["report_version"] == 1
    for name, rows in (("summary", report["summary"]), ("paired", report["paired"])):
        csv_rows = read_csv(results / "sc" / f"{name}.csv")
        assert len(rows) == len(csv_rows) > 0
        for c, j in zip(csv_rows, rows, strict=True):
            assert list(c) == list(j)
            for column in c:
                assert same(c[column], j[column]), (name, column, c[column], j[column])
    summary = {r["setting"]: r for r in report["summary"]}
    assert isinstance(summary[fast.slug]["oov_rate"], float)
    assert summary[ref.slug]["oov_rate_co"] is None  # undefined: null, not 0 or ""
    exp = report["experiment"]
    assert exp["name"] == "sc" and exp["spec_sha"] == spec.spec_sha
    assert exp["dataset_sha"] == spec.dataset_sha and exp["n_items"] == 3
    assert exp["max_new_tokens"] == 64 and exp["dataset_name"] == "data"
    prov = report["provenance"]
    assert prov["scorer"] == SCORER and prov["generated_at"]
    assert {c["run_id"]: c["git_sha"] for c in prov["cells"]} == {
        ref.run_id: "a" * 40,
        fast.run_id: "a" * 40,
    }
    assert report["provisional"]["reviewed"] is False and report["provisional"]["notes"]
    assert report["provisional"]["metric"] == SCORER
    json.dumps(report, allow_nan=False)  # strict JSON


def test_report_has_per_sample_rates(experiment):
    spec, runs, results, ref, fast = experiment
    report = build(spec, runs, results)
    rows = report["per_sample"]
    assert len(rows) == 4 and {r["run_id"] for r in rows} == {ref.run_id, fast.run_id}
    one = next(r for r in rows if r["run_id"] == fast.run_id and r["sample_id"] == "it-a")
    assert set(one) == {
        "run_id",
        "sample_id",
        "n_kept",
        "n_kept_fwds",
        "n_words",
        "oov_rate",
        "oov_type_rate",
        "dup_rate",
        "combined_rate",
        "combined_type_rate",
        "kept_tokens_per_reveal_fwd",
    }
    # fast sample: 6 words, golaro OOV of 4 scored multi-token words, 2 broken of 6
    assert one["n_words"] == 6 and one["oov_rate"] == pytest.approx(1 / 4)
    assert one["combined_rate"] == pytest.approx(2 / 6)
    assert one["n_kept"] == 10 and one["n_kept_fwds"] == 6
    assert one["kept_tokens_per_reveal_fwd"] == pytest.approx(10 / 6)


def test_report_marks_partial_cells(experiment):
    spec, runs, results, ref, fast = experiment
    (runs / fast.run_id / "samples" / "it-b" / "result.json").unlink()
    report = build(spec, runs, results)
    cells = {c["run_id"]: c for c in report["cells"]}
    assert cells[ref.run_id]["done"] == 2 and cells[ref.run_id]["total"] == 3
    assert cells[fast.run_id]["done"] == 1 and cells[fast.run_id]["scored"] is True
    assert cells[fast.run_id]["cell_id"] == fast.cell_id and cells[fast.run_id]["seed"] == 0
    assert cells[fast.run_id]["model"] == "qwen3-0.6b-mdlm" and cells[fast.run_id]["setting"]
    # a cell whose metrics file is missing is not scored; a cell with no run directory is not done
    (results / "sc" / "metrics" / f"{ref.run_id}.jsonl").unlink()
    for path in sorted((runs / fast.run_id).rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    (runs / fast.run_id).rmdir()
    report = finalize_aggregate(spec, runs, results)
    cells = {c["run_id"]: c for c in report["cells"]}
    assert cells[ref.run_id]["done"] == 2 and cells[ref.run_id]["scored"] is False
    assert cells[fast.run_id]["done"] == 0
    prov = {c["run_id"]: c for c in report["provenance"]["cells"]}
    assert prov[fast.run_id]["git_sha"] is None


def test_run_finalizes_and_swallows_scorer_errors(tmp_path, monkeypatch, capsys):
    spec = make_run_spec(tmp_path, [QWEN], ids=["it-a", "it-b"], name="fin")
    results = tmp_path / "results"
    kwargs = {"runs_dir": tmp_path / "runs", "loader": CountingLoader(), "results_root": results}
    report = run(spec, **kwargs)
    assert report.decoded == 4 and (results / "fin" / "report.json").is_file()
    assert (results / "fin" / "summary.csv").is_file()
    data = json.loads((results / "fin" / "report.json").read_text("utf-8"))
    assert {c["done"] for c in data["cells"]} == {2}
    # a scorer failure is printed, never raised, and never deletes the report (it marks it)
    before = (results / "fin" / "report.json").read_bytes()

    def boom(*_a, **_k):
        raise RuntimeError("scorer exploded")

    monkeypatch.setattr(execute, "score_experiment", boom)
    report = run(spec, **kwargs)
    assert report.stopped_by == "done"
    assert "scorer exploded" in capsys.readouterr().err
    assert (results / "fin" / "report.json").read_bytes() == before
    assert "scorer exploded" in read_failed(results, "fin")["reason"]
    # a --max-hours stop also finalizes
    monkeypatch.undo()
    stopped = run(
        make_run_spec(tmp_path, [QWEN], ids=["it-a", "it-b"], name="fin2"),
        runs_dir=tmp_path / "runs",
        loader=CountingLoader(),
        results_root=results,
        max_hours=0,
    )
    assert stopped.stopped_by == "max_hours" and (results / "fin2" / "report.json").is_file()


def test_run_without_results_root_does_not_finalize(tmp_path):
    spec = make_run_spec(tmp_path, [QWEN], ids=["it-a"], name="nofin")
    run(spec, runs_dir=tmp_path / "runs", loader=CountingLoader())
    assert not (tmp_path / "results").exists()


def test_cli_report_and_no_report_flag(experiment, capsys):
    spec, runs, results, ref, fast = experiment
    cli = load_bench_cli()
    args = ["report", str(spec.path), "--runs-dir", str(runs), "--results-dir", str(results)]
    assert cli.main(args) == 0
    assert (results / "sc" / "report.json").is_file()
    assert "report.json" in capsys.readouterr().out
    parser = cli.build_parser()
    assert parser.parse_args(["run", str(spec.path)]).no_report is False
    assert parser.parse_args(["run", str(spec.path), "--no-report"]).no_report is True


def test_failed_finalize_keeps_the_report_and_marks_it(tmp_path, monkeypatch, capsys):
    spec = make_run_spec(tmp_path, [QWEN], ids=["it-a"], name="stale")
    results = tmp_path / "results"
    kwargs = {"runs_dir": tmp_path / "runs", "loader": CountingLoader(), "results_root": results}
    run(spec, **kwargs)
    report = results / "stale" / "report.json"
    before = report.read_bytes()
    assert not (results / "stale" / FINALIZE_FAILED_NAME).exists()

    def boom(*_a, **_k):
        raise RuntimeError("scorer exploded")

    monkeypatch.setattr(execute, "score_experiment", boom)
    assert execute.finalize(spec, runs_dir=tmp_path / "runs", results_root=results) is None
    err = capsys.readouterr().err
    assert "scorer exploded" in err and "removed" not in err
    assert report.read_bytes() == before
    failed = read_failed(results, "stale")
    assert set(failed) == {"reason", "at", "spec_sha"}
    assert "scorer exploded" in failed["reason"] and failed["spec_sha"] == spec.spec_sha
    assert datetime.fromisoformat(failed["at"]).utcoffset() == timedelta(0)
    # a successful finalize removes the marker
    monkeypatch.undo()
    assert execute.finalize(spec, runs_dir=tmp_path / "runs", results_root=results) == report
    assert not (results / "stale" / FINALIZE_FAILED_NAME).exists()


def deny_on(monkeypatch, method, name):
    """Make Path.<method> raise PermissionError for files called `name` only."""
    original = getattr(Path, method)

    def guarded(self, *args, **kwargs):
        if self.name == name:
            raise PermissionError(f"{name} is locked")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, method, guarded)


def test_marker_io_errors_never_change_the_run_outcome(tmp_path, monkeypatch, capsys):
    spec = make_run_spec(tmp_path, [QWEN], ids=["it-a"], name="locked")
    results = tmp_path / "results"
    kwargs = {"runs_dir": tmp_path / "runs", "loader": CountingLoader(), "results_root": results}
    first = run(spec, **kwargs)
    report = results / "locked" / "report.json"
    before = report.read_bytes()
    capsys.readouterr()

    def boom(*_a, **_k):
        raise RuntimeError("scorer exploded")

    # the failure marker cannot be written: printed, not raised, same result as the decode's
    with monkeypatch.context() as inner:
        inner.setattr(execute, "score_experiment", boom)
        deny_on(inner, "write_text", FINALIZE_FAILED_NAME)
        again = run(spec, **kwargs)
    assert (again.decoded, again.stopped_by) == (0, first.stopped_by)
    err = capsys.readouterr().err
    assert "scorer exploded" in err and "PermissionError" in err
    assert report.read_bytes() == before
    # the marker cannot be removed after a good finalize: printed, not raised
    marker = results / "locked" / FINALIZE_FAILED_NAME
    marker.write_text("{}", "utf-8")
    with monkeypatch.context() as inner:
        deny_on(inner, "unlink", FINALIZE_FAILED_NAME)
        again = run(spec, **kwargs)
    assert again.stopped_by == "done"
    assert "PermissionError" in capsys.readouterr().err and marker.exists()
    marker.unlink()

    # a report that cannot be replaced (os.replace denied) leaves it and the outcome alone;
    # the good finalize above rewrote it (new generated_at), so compare against those bytes
    before = report.read_bytes()

    def locked(*_a, **_k):
        raise PermissionError("report.json is locked")

    with monkeypatch.context() as inner:
        inner.setattr("os.replace", locked)
        again = run(spec, **kwargs)
    assert again.stopped_by == "done"
    assert report.read_bytes() == before
    assert "locked" in read_failed(results, "locked")["reason"]


def test_finalize_refuses_mismatched_runs_like_the_report_cli(experiment, capsys):
    spec, runs, results, ref, fast = experiment
    cli = load_bench_cli()
    args = ["report", str(spec.path), "--runs-dir", str(runs), "--results-dir", str(results)]
    assert cli.main(args) == 0 and (results / "sc" / "report.json").is_file()
    before = (results / "sc" / "report.json").read_bytes()
    capsys.readouterr()
    manifest_path = runs / fast.run_id / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["experiment"]["cell_id"] = "000000000000"
    manifest_path.write_text(json.dumps(manifest), "utf-8")
    lines = []
    assert execute.finalize(spec, runs_dir=runs, results_root=results, log=lines.append) is None
    err = capsys.readouterr().err
    assert "belongs to another cell" in "\n".join(lines) and fast.run_id in "\n".join(lines)
    assert "finalize failed" in err and "removed" not in err
    assert (results / "sc" / "report.json").read_bytes() == before
    assert "another cell" in read_failed(results, "sc")["reason"]
    # the CLI applies the same rule: exit 1, report untouched
    assert cli.main(args) == 1
    assert (results / "sc" / "report.json").read_bytes() == before


def test_finalize_logs_missing_runs_and_still_reports(experiment):
    spec, runs, results, ref, fast = experiment
    shutil.rmtree(runs / fast.run_id)
    lines = []
    path = execute.finalize(spec, runs_dir=runs, results_root=results, log=lines.append)
    assert path is not None and any(fast.run_id in line for line in lines)
    assert any("no run directory yet" in line for line in lines)
    cells = {c["run_id"]: c for c in json.loads(path.read_text("utf-8"))["cells"]}
    assert cells[fast.run_id]["done"] == 0 and cells[ref.run_id]["done"] == 2


def test_cli_aggregate_takes_runs_dir(experiment):
    spec, runs, results, ref, fast = experiment
    cli = load_bench_cli()
    score_experiment(spec, runs_dir=runs, results_root=results)
    args = ["aggregate", str(spec.path), "--results-dir", str(results), "--runs-dir", str(runs)]
    assert cli.main(args) == 0
    data = json.loads((results / "sc" / "report.json").read_text("utf-8"))
    assert {c["done"] for c in data["cells"]} == {2}  # status read from the given runs dir
    assert data["provenance"]["cells"][0]["git_sha"] == "a" * 40


def is_rate_column(name):
    """A column that holds a rate or a ratio (not an id, a count or a decoding setting)."""
    if name.endswith("_n") or name.startswith("n_"):
        return False
    return "rate" in name or name.startswith(("kept_tokens", "generated_tokens"))


def test_definitions_match_the_column_lists_both_ways(experiment):
    spec, runs, results, ref, fast = experiment
    report = build(spec, runs, results)
    defs = report["definitions"]
    assert defs["chart_x_axis"] == "kept_tokens_per_reveal_fwd"
    assert "realized" in defs["chart_x_axis_note"]
    assert "generated_tokens_per_decode_nfe" in defs["chart_x_axis_note"]
    tables = {
        "summary": SUMMARY_COLUMNS,
        "paired": PAIRED_COLUMNS,
        "per_sample": PER_SAMPLE_COLUMNS,
    }
    for table, columns in tables.items():
        assert all(list(r) == list(columns) for r in report[table]), table
        defined = defs["columns"][table]
        # every rate column has a definition, and every definition is an actual column
        assert {c for c in columns if is_rate_column(c)} <= set(defined), table
        assert set(defined) <= set(columns), sorted(set(defined) - set(columns))
        for column, d in defined.items():
            assert set(d) == {"aggregation", "numerator", "denominator", "ci"}, column
            assert all(isinstance(v, str) and v for v in d.values()), column
    summary = defs["columns"]["summary"]
    assert (
        "kept_tokens_per_reveal_fwd_lo" not in summary
        and summary["kept_tokens_per_reveal_fwd"]["ci"] == "none"
    )
    assert "pooled rates" in summary["oov_diff"]["aggregation"]


# --- finalize and `report` never shrink committed results ------------------------------------

COMMITTED = ("summary.csv", "paired.csv", "report.json")


def snapshot(results):
    return {name: (results / "sc" / name).read_bytes() for name in COMMITTED}


def report_args(spec, runs, results, *extra):
    return [
        "report",
        str(spec.path),
        "--runs-dir",
        str(runs),
        "--results-dir",
        str(results),
        *extra,
    ]


def test_fresh_clone_without_runs_cannot_overwrite_the_committed_results(experiment, capsys):
    spec, runs, results, ref, fast = experiment
    build(spec, runs, results)
    before = snapshot(results)
    shutil.rmtree(runs)  # a fresh clone: results/ is committed, runs/ is not
    shutil.rmtree(results / "sc" / "metrics")  # metrics/ is not committed either
    capsys.readouterr()
    assert load_bench_cli().main(report_args(spec, runs, results)) == 1
    err = capsys.readouterr().err
    assert "--allow-shrink" in err and "fewer" in err
    assert snapshot(results) == before
    # `report` decoded nothing new: the committed report is still right, so it is not flagged
    assert not (results / "sc" / FINALIZE_FAILED_NAME).exists()


def test_partial_runs_cannot_overwrite_the_committed_results(experiment, capsys):
    spec, runs, results, ref, fast = experiment
    build(spec, runs, results)
    before = snapshot(results)
    cli = load_bench_cli()
    # a whole cell missing here
    shutil.rmtree(runs / fast.run_id)
    assert cli.main(report_args(spec, runs, results)) == 1
    assert fast.run_id in capsys.readouterr().err
    assert snapshot(results) == before
    # one cell with fewer samples than the report scored
    write_run(
        runs / fast.run_id,
        make_manifest(
            fast.run_id,
            experiment={"name": spec.name, "cell_id": fast.cell_id, "spec_sha": spec.spec_sha},
            count={"rule": "top-k-schedule", "params": {"steps": 32}},
            regime={"block_size": 32, "max_new_tokens": 64, "steps": 32},
        ),
        [sample(IDS[0], True)],
    )
    assert cli.main(report_args(spec, runs, results)) == 1
    assert "1 sample(s) here, 2 scored" in capsys.readouterr().err
    assert snapshot(results) == before
    # the explicit override writes it, and a good finalize clears the marker
    assert cli.main(report_args(spec, runs, results, "--allow-shrink")) == 0
    data = json.loads((results / "sc" / "report.json").read_text("utf-8"))
    assert {c["run_id"]: c["n_scored"] for c in data["cells"]}[fast.run_id] == 1
    assert not (results / "sc" / FINALIZE_FAILED_NAME).exists()


def test_equal_or_growing_coverage_is_not_a_shrink(experiment):
    spec, runs, results, ref, fast = experiment
    build(spec, runs, results)
    assert execute.finalize(spec, runs_dir=runs, results_root=results) is not None
    sdir = runs / ref.run_id / "samples" / IDS[2]
    sdir.mkdir(parents=True)
    (sdir / "steps.jsonl").write_text("", "utf-8")
    (sdir / "result.json").write_text(json.dumps(sample(IDS[2], False)), "utf-8")
    assert execute.finalize(spec, runs_dir=runs, results_root=results) is not None


def test_run_finalize_refuses_a_shrink_and_allow_shrink_overrides(experiment, monkeypatch, capsys):
    spec, runs, results, ref, fast = experiment
    build(spec, runs, results)
    before = snapshot(results)
    shutil.rmtree(runs / fast.run_id)
    monkeypatch.setattr(execute, "_run", lambda *_a, **_k: execute.RunReport(0, 0, "done"))
    capsys.readouterr()
    outcome = run(spec, runs_dir=runs, results_root=results)
    assert outcome.stopped_by == "done"  # the decode's outcome, whatever finalize did
    assert "--allow-shrink" in capsys.readouterr().err
    assert snapshot(results) == before
    # after a decode the report may miss the new samples: `run` flags it stale
    assert "--allow-shrink" in read_failed(results)["reason"]
    run(spec, runs_dir=runs, results_root=results, allow_shrink=True)
    assert snapshot(results)["summary.csv"] != before["summary.csv"]


def test_cli_allow_shrink_flag_on_report_and_run(experiment):
    spec = experiment[0]
    parser = load_bench_cli().build_parser()
    for command in ("report", "run"):
        assert parser.parse_args([command, str(spec.path)]).allow_shrink is False
        assert parser.parse_args([command, str(spec.path), "--allow-shrink"]).allow_shrink is True
