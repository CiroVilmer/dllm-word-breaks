"""score -> aggregate -> export-annotation over a hand-built experiment: two cells (a
one-token-per-step reference and a co-revealing setting) with run directories laid out like the
bench writes them. No model, no tokenizer, no network."""

import csv
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import yaml

from dllm_planners.analysis.aggregate import aggregate, export_annotation
from dllm_planners.bench.spec import expand, load_spec
from dllm_planners.metrics.broken_words import SCORER, score_experiment, spec_cells
from tests.support.bench_fakes import write_dataset
from tests.support.word_traces import make_manifest, make_result, toks, write_run

ROOT = Path(__file__).resolve().parents[2]
IDS = ["it-a", "it-b", "it-c"]


def make_spec(tmp_path):
    dataset = tmp_path / "data.jsonl"
    write_dataset(dataset, IDS)
    body = {
        "name": "sc",
        "dataset": str(dataset),
        "max_new_tokens": 64,
        "seeds": [0],
        "cells": [
            {
                "model": "qwen3-0.6b-mdlm",
                "block_size": 32,
                "rate": {"kind": "steps_fraction", "values": [1, 2]},
            }
        ],
    }
    path = tmp_path / "sc.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return load_spec(path)


def sample(item_id, broken: bool):
    """Six words; with `broken`, one co-revealed OOV word and one co-revealed dup."""
    if broken:
        tokens = toks(
            "El",
            (["equ", "ipo"], [1, 1]),
            (["equ", "ipo"], [1, 2]),
            (["gol", "aro"], [3, 3]),
            (["gan", "ó"], [4, 5]),
            "hoy",
            fwd0=0,
        )
    else:
        tokens = toks(
            "El",
            (["equ", "ipo"], [1, 2]),
            (["gan", "ó"], [3, 4]),
            "un",
            (["parti", "do"], [5, 6]),
            "hoy",
            fwd0=0,
        )
    return make_result(tokens, sample_id=item_id, nfe_decode=10)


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


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_score_writes_one_jsonl_per_run(experiment):
    spec, runs, results, ref, fast = experiment
    report = score_experiment(spec, runs_dir=runs, results_root=results)
    assert report.scored == [ref.run_id, fast.run_id] and report.n_samples == 4
    path = results / "sc" / "metrics" / f"{fast.run_id}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    assert all(r["scorer"] == SCORER for r in rows)
    word = next(r for r in rows if r["kind"] == "word")
    for key in ("run_id", "cell_id", "sample_id", "model", "setting", "seed", "experiment"):
        assert key in word
    assert word["cell_id"] == fast.cell_id and word["setting"] == fast.slug
    assert word["model"] == "qwen3-0.6b-mdlm" and word["seed"] == 0
    assert {r["sample_id"] for r in rows} == {"it-a", "it-b"}


def test_score_ignores_in_flight_tmp_sample_dirs(experiment):
    spec, runs, results, ref, fast = experiment
    done = runs / fast.run_id / "samples"
    shutil.copytree(done / "it-a", done / "it-c.tmp")
    report = score_experiment(spec, runs_dir=runs, results_root=results)
    assert report.n_samples == 4
    path = results / "sc" / "metrics" / f"{fast.run_id}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    assert {r["sample_id"] for r in rows} == {"it-a", "it-b"}


def test_score_skips_missing_and_foreign_runs(experiment, tmp_path):
    spec, runs, results, ref, fast = experiment
    manifest = json.loads((runs / fast.run_id / "manifest.json").read_text("utf-8"))
    manifest["experiment"]["cell_id"] = "000000000000"
    (runs / fast.run_id / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    report = score_experiment(spec, runs_dir=runs, results_root=results)
    assert report.scored == [ref.run_id] and report.mismatched == [fast.run_id]
    report = score_experiment(spec, runs_dir=tmp_path / "empty", results_root=results)
    assert report.scored == [] and report.missing == [ref.run_id, fast.run_id]


def test_aggregate_and_export_read_only_current_cells(experiment):
    spec, runs, results, ref, fast = experiment
    score_experiment(spec, runs_dir=runs, results_root=results)
    metrics = results / "sc" / "metrics"
    # a cell no longer in the spec, and a file of the right run id with another cell's rows
    rows = (metrics / f"{fast.run_id}.jsonl").read_text("utf-8")
    (metrics / "sc-old-cell-s0.jsonl").write_text(
        rows.replace(fast.run_id, "sc-old-cell-s0").replace(fast.slug, "oldslug"), "utf-8"
    )
    foreign = rows.replace(fast.cell_id, "ffffffffffff")
    (metrics / f"{fast.run_id}.jsonl").write_text(foreign, "utf-8")
    cells = spec_cells(spec)
    settings = {r["setting"] for r in read_csv(aggregate("sc", results_root=results, cells=cells))}
    assert settings == {ref.slug}
    export_annotation("sc", n_flagged=5, n_random=5, results_root=results, cells=cells)
    keys = read_csv(results / "sc" / "annotation_key.csv")
    assert keys and {k["run_id"] for k in keys} == {ref.run_id}
    # a refused cell's old metrics file is deleted by the next score
    score_experiment(spec, runs_dir=runs, results_root=results)  # restores fast's file
    manifest = json.loads((runs / fast.run_id / "manifest.json").read_text("utf-8"))
    manifest["experiment"]["cell_id"] = "000000000000"
    (runs / fast.run_id / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    score_experiment(spec, runs_dir=runs, results_root=results)
    assert not (metrics / f"{fast.run_id}.jsonl").exists()


def test_cli_score_reports_scorer_errors(experiment, capsys):
    spec, runs, results, ref, fast = experiment
    path = runs / ref.run_id / "samples" / "it-a" / "result.json"
    result = json.loads(path.read_text("utf-8"))
    result["totals"]["words_out"] = 999
    path.write_text(json.dumps(result), "utf-8")
    cli = load_bench_cli()
    args = ["score", str(spec.path), "--runs-dir", str(runs), "--results-dir", str(results)]
    assert cli.main(args) == 1
    assert "score failed" in capsys.readouterr().err


def test_aggregate_summary(experiment):
    spec, runs, results, ref, fast = experiment
    score_experiment(spec, runs_dir=runs, results_root=results)
    path = aggregate("sc", results_root=results)
    assert path == results / "sc" / "summary.csv"
    rows = {r["setting"]: r for r in read_csv(path)}
    assert set(rows) == {ref.slug, fast.slug}
    f, r = rows[fast.slug], rows[ref.slug]
    assert f["model"] == "qwen3-0.6b-mdlm" and f["seed"] == "0" and f["n_samples"] == "2"
    # fast: per sample 6 words, multi-token: equipo x2, golaro, ganó = 4 (golaro OOV, co-revealed)
    assert int(f["n_words"]) == 12 and int(f["n_multi_token"]) == 8
    assert float(f["oov_rate"]) == pytest.approx(2 / 8)
    # co-revealed multi-token words: equipo(1,1), golaro(3,3) -> 1 of 2 OOV per sample
    assert float(f["oov_rate_co"]) == pytest.approx(0.5)
    assert float(f["oov_rate_not"]) == pytest.approx(0.0)
    assert float(f["oov_diff"]) == pytest.approx(0.5)
    assert float(f["dup_rate"]) == pytest.approx(2 / 10)
    assert float(f["dup_rate_co"]) == pytest.approx(1.0)  # only equipo-equipo shares a fwd
    assert float(f["combined_rate"]) == pytest.approx(4 / 12)
    # generated tokens (stop token included) / decode NFE (10 per sample), pooled
    n_gen = len(sample("x", True)["tokens"])
    assert float(f["generated_tokens_per_decode_nfe"]) == pytest.approx(n_gen / 10)
    assert "tokens_per_step" not in f
    # identical prompts: every bootstrap replicate is the point estimate
    assert float(f["oov_rate_lo"]) == pytest.approx(0.25) == float(f["oov_rate_hi"])
    assert float(r["oov_rate"]) == 0.0 and float(r["combined_rate"]) == 0.0
    assert r["oov_rate_co"] == ""  # no co-revealed word in the reference: undefined, not 0


def test_aggregate_writes_the_paired_contrast(experiment):
    spec, runs, results, ref, fast = experiment
    score_experiment(spec, runs_dir=runs, results_root=results)
    aggregate("sc", results_root=results, cells=spec_cells(spec))
    (row,) = read_csv(results / "sc" / "paired.csv")
    assert row["status"] == "ok"
    assert row["reference_setting"] == ref.slug and row["parallel_setting"] == fast.slug
    assert row["reference_run_id"] == ref.run_id and row["parallel_run_id"] == fast.run_id
    assert row["n_prompts"] == "2" and row["identical_outputs"] == "0"
    # per prompt: fast 1 OOV (golaro) of 4 scored multi-token words, reference 0 of 3
    assert float(row["d_oov_rate"]) == pytest.approx(1 / 4)
    assert float(row["d_oov_rate_lo"]) == pytest.approx(1 / 4) == float(row["d_oov_rate_hi"])


def test_cli_aggregate_reports_unpaired_cells(experiment, capsys):
    spec, runs, results, ref, fast = experiment
    score_experiment(spec, runs_dir=runs, results_root=results)
    (results / "sc" / "metrics" / f"{ref.run_id}.jsonl").unlink()
    cli = load_bench_cli()
    assert cli.main(["aggregate", str(spec.path), "--results-dir", str(results)]) == 0
    out = capsys.readouterr().out
    assert "paired.csv" in out and f"{fast.slug}: no_reference" in out


def test_kept_tokens_per_reveal_fwd_counts_pre_stop_tokens_and_distinct_forwards(tmp_path):
    # 5 kept tokens revealed at forwards 0, 0, 1, 2, 2 (3 distinct); the stop token and the token
    # after it, revealed at forwards of their own, must not count; nfe_decode (99) is not used.
    result = make_result(
        [("a", 0), ("b", 0), ("c", 1), ("d", 2), ("e", 2)],
        after_stop=[("zzz", 50)],
        nfe_decode=99,
    )
    spec = make_spec(tmp_path)
    cell = expand(spec)[0]
    manifest = make_manifest(
        cell.run_id,
        experiment={"name": spec.name, "cell_id": cell.cell_id, "spec_sha": spec.spec_sha},
    )
    write_run(tmp_path / "runs" / cell.run_id, manifest, [result])
    results = tmp_path / "results"
    score_experiment(spec, runs_dir=tmp_path / "runs", results_root=results)
    row = read_csv(aggregate("sc", results_root=results, cells=spec_cells(spec)))[0]
    assert float(row["kept_tokens_per_reveal_fwd"]) == pytest.approx(5 / 3, rel=1e-5)
    assert float(row["generated_tokens_per_decode_nfe"]) == pytest.approx(7 / 99, rel=1e-5)


def test_kept_tokens_per_reveal_fwd_is_one_token_per_forward_for_the_reference(experiment):
    spec, runs, results, ref, fast = experiment
    score_experiment(spec, runs_dir=runs, results_root=results)
    rows = {r["setting"]: r for r in read_csv(aggregate("sc", results_root=results))}
    # fast sample: 10 tokens before the stop, revealed at 6 distinct forwards
    assert float(rows[fast.slug]["kept_tokens_per_reveal_fwd"]) == pytest.approx(10 / 6, rel=1e-5)
    # reference sample: 9 tokens at 7 distinct forwards
    assert float(rows[ref.slug]["kept_tokens_per_reveal_fwd"]) == pytest.approx(9 / 7, rel=1e-5)


def test_combined_rate_counts_a_word_once_and_duplicate_rates_have_cis(tmp_path):
    # "golaro golaro": the second word is OOV and a duplicate of the first: 2 broken words of 3
    # words (not 3). "gol aro" pieces revealed together so both are co-revealed.
    tokens = toks((["gol", "aro"], [1, 1]), (["gol", "aro"], [1, 1]), "hoy")
    spec = make_spec(tmp_path)
    cell = expand(spec)[0]
    manifest = make_manifest(
        cell.run_id,
        experiment={"name": spec.name, "cell_id": cell.cell_id, "spec_sha": spec.spec_sha},
    )
    results_ = [make_result(tokens, sample_id=i) for i in IDS[:2]]
    write_run(tmp_path / "runs" / cell.run_id, manifest, results_)
    results = tmp_path / "results"
    score_experiment(spec, runs_dir=tmp_path / "runs", results_root=results)
    row = read_csv(aggregate("sc", results_root=results, cells=spec_cells(spec)))[0]
    assert float(row["combined_rate"]) == pytest.approx(4 / 6)
    assert float(row["dup_rate"]) == pytest.approx(0.5)  # 2 of 4 pairs (golaro-golaro, per sample)
    for name in ("dup_rate", "dup_rate_co", "dup_rate_not"):
        assert f"{name}_lo" in row and f"{name}_hi" in row
    # identical prompts: every replicate equals the point estimate
    assert float(row["dup_rate_lo"]) == pytest.approx(0.5) == float(row["dup_rate_hi"])
    assert float(row["dup_rate_co_lo"]) == pytest.approx(float(row["dup_rate_co"]))
    assert row["dup_rate_not_lo"] != "" or row["dup_rate_not"] == ""


def test_export_annotation_is_blinded_and_joinable(experiment):
    spec, runs, results, ref, fast = experiment
    score_experiment(spec, runs_dir=runs, results_root=results)
    path = export_annotation("sc", n_flagged=3, n_random=3, results_root=results)
    rows = read_csv(path)
    assert list(rows[0]) == ["key", "word", "context", "label"]
    assert len(rows) == 6 and all(r["label"] == "" for r in rows)
    text = path.read_text("utf-8")
    for leak in ("qwen3", ref.slug, fast.slug, ref.run_id, "flagged", "oov"):
        assert leak not in text
    assert "<|" not in text  # stop-token text names the model family
    key = {k["key"]: k for k in read_csv(results / "sc" / "annotation_key.csv")}
    assert set(key) == {r["key"] for r in rows}
    strata = [key[r["key"]]["stratum"] for r in rows]
    assert strata.count("flagged") == 3 and strata.count("random") == 3
    for r in rows:
        k = key[r["key"]]
        assert k["word"] == r["word"] and r["word"] in r["context"]
        assert {"run_id", "sample_id", "position", "model", "setting", "seed"} <= set(k)
    assert path.read_text("utf-8") == export_annotation(
        "sc", n_flagged=3, n_random=3, results_root=results
    ).read_text("utf-8")


def test_export_annotation_writes_the_pool_sizes_per_stratum_and_condition(experiment):
    spec, runs, results, ref, fast = experiment
    score_experiment(spec, runs_dir=runs, results_root=results)
    export_annotation("sc", n_flagged=3, n_random=3, results_root=results)
    pools = read_csv(results / "sc" / "annotation_pools.csv")
    assert list(pools[0]) == ["stratum", "model", "setting", "seed", "pool_size", "n_selected"]
    by = {(p["stratum"], p["setting"]): p for p in pools}
    assert set(by) == {(st, s) for st in ("flagged", "random") for s in (ref.slug, fast.slug)}
    # fast, per sample: golaro (OOV) and the second equipo (dup) are flagged, ganó is not
    assert int(by["flagged", fast.slug]["pool_size"]) == 4
    assert int(by["flagged", ref.slug]["pool_size"]) == 0
    assert int(by["random", fast.slug]["pool_size"]) == 4
    assert int(by["random", ref.slug]["pool_size"]) == 6  # equipo, ganó, partido, per sample
    # n_selected matches what the key file holds, and sums to what was asked
    keys = read_csv(results / "sc" / "annotation_key.csv")
    for (stratum, setting), row in by.items():
        chosen = sum(1 for k in keys if k["stratum"] == stratum and k["setting"] == setting)
        assert int(row["n_selected"]) == chosen
    for stratum in ("flagged", "random"):
        assert sum(int(by[stratum, s]["n_selected"]) for s in (ref.slug, fast.slug)) == 3
    # the pools file names the conditions: it must stay out of the repo like the key
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "results/*/annotation_pools.csv" in gitignore


def load_bench_cli():
    script = ROOT / "scripts" / "bench.py"
    module_spec = importlib.util.spec_from_file_location("bench_cli", script)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_cli_score_aggregate_export(experiment, capsys):
    spec, runs, results, ref, fast = experiment
    cli = load_bench_cli()
    common = ["--runs-dir", str(runs), "--results-dir", str(results)]
    assert cli.main(["score", str(spec.path), *common]) == 0
    assert "scored 2 run(s)" in capsys.readouterr().out
    assert cli.main(["aggregate", str(spec.path), "--results-dir", str(results)]) == 0
    assert (results / "sc" / "summary.csv").is_file()
    args = ["export-annotation", str(spec.path), "--flagged", "2", "--random", "2"]
    assert cli.main([*args, "--results-dir", str(results)]) == 0
    assert len(read_csv(results / "sc" / "annotation.csv")) == 4
