"""score -> aggregate -> export-annotation with `broken_words@2` over a hand-built experiment with
Spanish and English items, plus the guarantee that v2 never touches the v1 files. Fake lexicon;
no dictionaries, no model, no network."""

import csv
import json

import pytest
import yaml

from dllm_planners.analysis import broken_words_v2 as agg2
from dllm_planners.analysis.aggregate import aggregate
from dllm_planners.bench.spec import expand, load_spec
from dllm_planners.metrics import broken_words_v2 as v2
from dllm_planners.metrics.broken_words import score_experiment as score_v1
from dllm_planners.metrics.broken_words import spec_cells
from tests.integration.test_score import load_bench_cli
from tests.support.fake_lexicon import fake_lexicon
from tests.support.word_traces import make_manifest, make_result, toks, write_run

LEX = fake_lexicon()
ITEMS = {"es-a": "es", "es-b": "es", "en-a": "en"}


def make_spec(tmp_path, items=ITEMS):
    dataset = tmp_path / "data.jsonl"
    lines = [
        json.dumps(
            {
                "id": item_id,
                "lang": lang,
                "text": f"Prompt {item_id}.",
                "chat": True,
                "source": "test",
                "license": "CC0",
                "author": "test",
            }
        )
        for item_id, lang in items.items()
    ]
    dataset.write_text("\n".join(lines) + "\n", encoding="utf-8")
    body = {
        "name": "sc2",
        "dataset": str(dataset),
        "max_new_tokens": 64,
        "seeds": [0],
        "cells": [
            {
                "model": "qwen3-0.6b-mdlm",
                "block_size": 32,
                "rate": {"kind": "steps_fraction", "values": [1]},
            }
        ],
    }
    path = tmp_path / "sc2.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return load_spec(path)


SAMPLES = {
    # 4 words, 1 multi-token: a duplicate (single-token) and a non-word (multi-token)
    "es-a": toks("el", "equipo", "equipo", (["part", "ícul"], [3, 3])),
    # 4 words, 1 multi-token, nothing broken; económ is in the lexicon at tau 1.5 only
    "es-b": toks("la", "casa", "grande", (["econ", "óm"], [3, 3])),
    # 3 words, 2 multi-token: a foreign word and a non-word
    "en-a": toks("the", (["gran", "de"], [1, 2]), (["photo", "synthes"], [3, 3])),
}


@pytest.fixture
def experiment(tmp_path):
    spec = make_spec(tmp_path)
    (cell,) = expand(spec)
    manifest = make_manifest(
        cell.run_id,
        experiment={"name": spec.name, "cell_id": cell.cell_id, "spec_sha": spec.spec_sha},
        count={"rule": "top-k-schedule", "params": {"steps": 64}},
        regime={"block_size": 32, "max_new_tokens": 64, "steps": 64},
    )
    results_list = [make_result(t, sample_id=sid) for sid, t in SAMPLES.items()]
    runs = tmp_path / "runs"
    write_run(runs / cell.run_id, manifest, results_list)
    return spec, runs, tmp_path / "results", cell


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_v2_rows_go_to_their_own_folder_with_the_dataset_language(experiment):
    spec, runs, results, cell = experiment
    report = v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    assert report.scored == [cell.run_id] and report.n_samples == 3
    path = results / "sc2" / "metrics" / "broken_words@2" / f"{cell.run_id}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    assert {r["sample_id"]: r["lang"] for r in rows} == ITEMS
    assert not (results / "sc2" / "metrics" / f"{cell.run_id}.jsonl").exists()


def test_v1_files_are_identical_with_and_without_v2_rows(experiment):
    spec, runs, results, cell = experiment
    score_v1(spec, runs_dir=runs, results_root=results)
    aggregate(spec.name, results_root=results, cells=spec_cells(spec))
    before = {p.name: p.read_bytes() for p in (results / "sc2").glob("*.csv")}
    v1_rows = (results / "sc2" / "metrics" / f"{cell.run_id}.jsonl").read_bytes()
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    aggregate(spec.name, results_root=results, cells=spec_cells(spec))
    aggregate(spec.name, results_root=results)  # ad-hoc mode (no cells) too
    after = {p.name: p.read_bytes() for p in (results / "sc2").glob("*.csv")}
    assert after == before
    assert (results / "sc2" / "metrics" / f"{cell.run_id}.jsonl").read_bytes() == v1_rows


def test_aggregate_v2_rates_per_language_and_tau(experiment):
    spec, runs, results, cell = experiment
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    path = agg2.aggregate_v2(spec.name, results_root=results, cells=spec_cells(spec))
    rows = {(r["lang"], r["tau"]): r for r in read_csv(path)}
    assert set(rows) == {("en", "1.5"), ("en", "2"), ("es", "1.5"), ("es", "2")}
    es15, es20, en15 = rows["es", "1.5"], rows["es", "2"], rows["en", "1.5"]
    # es at 1.5: 8 words, 2 multi-token, 2 broken (dup + non-word), 1 of them multi-token
    assert (es15["n_words"], es15["n_multi_token"], es15["n_broken"]) == ("8", "2", "2")
    assert es15["broken_per_100_words"] == "25" and es15["broken_per_100_multi"] == "50"
    assert (es15["n_duplicate"], es15["n_non_word"], es15["n_truncation"]) == ("1", "1", "1")
    assert es15["broken_per_100_words_lo"] != ""
    # at tau 2.0 "económ" is a non-word (truncation of "económico") too
    assert es20["n_broken"] == "3" and es20["broken_per_100_multi"] == "100"
    # en: 3 words, 2 multi-token, 1 broken (photosynthes), 1 foreign (grande)
    assert (en15["n_words"], en15["n_broken"], en15["n_foreign"]) == ("3", "1", "1")
    assert en15["broken_per_100_multi"] == "50"


def test_english_sheet_has_the_v1_columns_and_its_own_label_help(experiment):
    spec, runs, results, cell = experiment
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    path = agg2.export_annotation_v2(spec.name, "en", 5, 5, results_root=results)
    assert path.name == "annotation_v2_en.csv"
    sheet = read_csv(path)
    assert list(sheet[0]) == ["key", "word", "context", "label"]
    assert sorted(r["word"] for r in sheet) == ["grande", "photosynthes"]  # flagged + foreign
    key = read_csv(results / "sc2" / "annotation_key_v2_en.csv")
    assert {r["word"]: (r["stratum"], r["reason"]) for r in key} == {
        "photosynthes": ("flagged", "non_word"),
        "grande": ("random", "foreign"),
    }
    labels = (results / "sc2" / "annotation_labels_v2_en.txt").read_text("utf-8")
    assert "(e.g. Spanish) where English is expected" in labels
    pools = read_csv(results / "sc2" / "annotation_pools_v2_en.csv")
    assert {(r["stratum"], r["pool_size"]) for r in pools} == {
        ("flagged", "1"),
        ("flagged_other", "0"),
        ("random", "1"),
    }


def test_single_token_duplicates_are_their_own_flagged_stratum(experiment):
    spec, runs, results, cell = experiment
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    agg2.export_annotation_v2(spec.name, "es", 10, 10, results_root=results)
    key = read_csv(results / "sc2" / "annotation_key_v2_es.csv")
    strata = {(r["word"], r["position"]): r["stratum"] for r in key}
    assert strata[("equipo", "2")] == "flagged_other"  # single-token duplicate
    assert strata[("partícul", "3")] == "flagged"
    assert strata[("económ", "3")] == "random"
    pools = read_csv(results / "sc2" / "annotation_pools_v2_es.csv")
    assert {(r["stratum"], r["pool_size"]) for r in pools} == {
        ("flagged", "1"),
        ("flagged_other", "1"),
        ("random", "1"),
    }


def test_summary_counts_duplicates_that_start_a_sentence(tmp_path):
    rows = v2.score_sample(
        make_result(toks("cost", "each.", "Each", "team", "team")),
        make_manifest(),
        lang="en",
        lexicon=LEX,
    )
    (summary,) = [s for s in agg2.summary_rows_v2(rows) if s["tau"] == 1.5]
    assert summary["n_duplicate"] == 2 and summary["n_duplicate_sentence_start"] == 1


def test_v2_keys_and_pools_are_gitignored():
    from tests.integration.test_score import ROOT

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "results/*/annotation_key_v2_*.csv" in gitignore
    assert "results/*/annotation_pools_v2_*.csv" in gitignore


def test_cli_metric_v2_is_opt_in(experiment, capsys, monkeypatch):
    spec, runs, results, cell = experiment
    monkeypatch.setattr(v2, "get_lexicon", lambda: LEX)
    cli = load_bench_cli()
    common = ["--runs-dir", str(runs), "--results-dir", str(results)]
    assert cli.main(["score", str(spec.path), *common]) == 0  # default: v1 only
    assert not (results / "sc2" / "metrics" / "broken_words@2").exists()
    assert cli.main(["score", str(spec.path), "--metric", "broken_words@2", *common]) == 0
    assert (results / "sc2" / "metrics" / "broken_words@2" / f"{cell.run_id}.jsonl").is_file()
    agg = ["aggregate", str(spec.path), "--results-dir", str(results)]
    assert cli.main([*agg, "--metric", "broken_words@2"]) == 0
    assert (results / "sc2" / agg2.SUMMARY_NAME).is_file()
    assert not (results / "sc2" / "summary.csv").exists()
    exp = ["export-annotation", str(spec.path), "--flagged", "2", "--random", "2"]
    assert cli.main([*exp, "--metric", "broken_words@2", "--lang", "es", *common[2:]]) == 0
    assert (results / "sc2" / "annotation_v2_es.csv").is_file()
    assert not (results / "sc2" / "annotation.csv").exists()
    with pytest.raises(SystemExit):
        cli.main([*exp, "--metric", "broken_words@2", *common[2:]])  # --lang missing
    with pytest.raises(SystemExit):
        cli.main([*exp, "--lang", "es", *common[2:]])  # --lang without v2


def test_missing_language_is_a_score_error(experiment, capsys):
    spec, runs, results, cell = experiment
    with pytest.raises(ValueError, match="language"):
        v2.score_run(runs / cell.run_id, langs={"es-a": "es"}, lexicon=LEX)


def test_primary_tau_outside_taus_end_to_end_through_the_cli(experiment, capsys, monkeypatch):
    spec, runs, results, cell = experiment
    monkeypatch.setattr(v2, "get_lexicon", lambda: LEX)
    cli = load_bench_cli()
    res = ["--results-dir", str(results)]
    score = ["score", str(spec.path), "--metric", "broken_words@2", "--runs-dir", str(runs)]
    assert cli.main([*score, *res, "--tau", "1.8", "--taus", "1.5"]) == 0
    path = results / "sc2" / "metrics" / "broken_words@2" / f"{cell.run_id}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    words = [r for r in rows if r["kind"] == "word"]
    assert {k for r in words for k in r["by_tau"]} == {"1.5", "1.8"}
    assert cli.main(["aggregate", str(spec.path), "--metric", "broken_words@2", *res]) == 0
    summary = read_csv(results / "sc2" / agg2.SUMMARY_NAME)
    es18 = next(r for r in summary if r["lang"] == "es" and r["tau"] == "1.8")
    assert es18["n_broken"] == "3"  # "económ" (Zipf 1.62) is a non-word at 1.8
    exp = ["export-annotation", str(spec.path), "--flagged", "5", "--random", "5"]
    exp += ["--metric", "broken_words@2", "--lang", "es", *res]
    assert cli.main([*exp, "--tau", "1.8"]) == 0
    key = read_csv(results / "sc2" / "annotation_key_v2_es.csv")
    assert {r["tau"] for r in key} == {"1.8"} and "económ" in {r["word"] for r in key}
    capsys.readouterr()
    assert cli.main([*exp, "--tau", "1.7"]) == 1  # not scored at 1.7: a clear error
    assert "not scored at tau 1.7" in capsys.readouterr().err


def _three_language_run(tmp_path, items):
    tmp_path.mkdir(parents=True, exist_ok=True)
    spec = make_spec(tmp_path, items)
    (cell,) = expand(spec)
    manifest = make_manifest(
        cell.run_id,
        experiment={"name": spec.name, "cell_id": cell.cell_id, "spec_sha": spec.spec_sha},
        count={"rule": "top-k-schedule", "params": {"steps": 64}},
        regime={"block_size": 32, "max_new_tokens": 64, "steps": 64},
    )
    runs, results = tmp_path / "runs", tmp_path / "results"
    samples = {**SAMPLES, "ja-a": toks("el", "agua")}
    write_run(
        runs / cell.run_id,
        manifest,
        [make_result(samples[sid], sample_id=sid) for sid in items],
    )
    return spec, cell, runs, results


def _rows(results, cell):
    path = results / "sc2" / "metrics" / "broken_words@2" / f"{cell.run_id}.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_unsupported_language_items_are_skipped_and_the_others_scored(tmp_path):
    """Nemotron experiment B holds nine languages in one spec, three of them (ja, zh, th) without
    word boundaries: those items get no row and are counted; the other languages score as they
    would without them (final review B, Important 1)."""
    items = {"es-a": "es", "es-b": "es", "en-a": "en", "ja-a": "ja"}
    spec, cell, runs, results = _three_language_run(tmp_path / "with", items)
    report = v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    assert report.scored == [cell.run_id] and report.n_samples == 3
    assert report.skipped == {"ja": 1}
    rows = _rows(results, cell)
    assert {r["sample_id"]: r["lang"] for r in rows} == ITEMS  # no row of ja-a
    # the scored rows are the ones a spec without the ja item gives
    other, ocell, oruns, oresults = _three_language_run(tmp_path / "without", ITEMS)
    v2.score_experiment(other, runs_dir=oruns, results_root=oresults, lexicon=LEX)
    volatile = {"run_id", "cell_id", "setting", "experiment"}

    def strip(rs):
        return [{k: v for k, v in r.items() if k not in volatile} for r in rs]

    assert strip(rows) == strip(_rows(oresults, ocell))


def test_a_single_unsupported_item_still_raises(tmp_path):
    """Called on one run without `skipped`, ja stays an error: no zero-word rows are written for
    a language the metric cannot read."""
    spec, cell, runs, results = _three_language_run(tmp_path, {"es-a": "es", "ja-a": "ja"})
    langs = {"es-a": "es", "ja-a": "ja"}
    with pytest.raises(ValueError, match="no whitespace word boundaries"):
        v2.score_run(runs / cell.run_id, langs=langs, meta={}, lexicon=LEX)


def test_an_unknown_language_still_writes_nothing(tmp_path):
    spec = make_spec(tmp_path, {"es-a": "es", "xx-a": "xx"})
    (cell,) = expand(spec)
    runs, results = tmp_path / "runs", tmp_path / "results"
    old = results / "sc2" / "metrics" / "broken_words@2" / f"{cell.run_id}.jsonl"
    old.parent.mkdir(parents=True)
    old.write_text("previous\n", encoding="utf-8")
    with pytest.raises(ValueError, match="xx-a.*nothing was written"):
        v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    assert old.read_text(encoding="utf-8") == "previous\n"


def test_a_labelled_v2_sheet_gives_weighted_gate_estimates(experiment):
    from dllm_planners.analysis.validation import cells_from_sheet, gate_estimates

    spec, runs, results, cell = experiment
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    out = results / "sc2"
    sheet = agg2.export_annotation_v2(spec.name, "es", 10, 10, results_root=results)
    rows = read_csv(sheet)
    key = {r["key"]: r for r in read_csv(out / "annotation_key_v2_es.csv")}
    for r in rows:  # a human who agrees with the metric
        r["label"] = "broken" if key[r["key"]]["stratum"].startswith("flagged") else "ok"
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cells = cells_from_sheet(
        sheet, out / "annotation_key_v2_es.csv", out / "annotation_pools_v2_es.csv"
    )
    est = gate_estimates(cells, n_resamples=50)
    assert est.precision == 1.0 and est.recall == 1.0 and est.unestimable == []


def _strip_stamp(results, cell):
    path = results / "sc2" / "metrics" / "broken_words@2" / f"{cell.run_id}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    for row in rows:
        row.pop("words", None)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_fresh_v2_rows_carry_the_word_definition_stamp(experiment):
    spec, runs, results, cell = experiment
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    rows = list(v2.read_scored_rows("sc2", results, spec_cells(spec)))
    assert rows and {r["words"] for r in rows} == {v2.WORDS_STAMP} == {"letters+nlcut+det2"}


def test_unstamped_v2_rows_are_refused_by_every_reader(experiment):
    spec, runs, results, cell = experiment
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    _strip_stamp(results, cell)
    with pytest.raises(ValueError, match=r"score --metric broken_words@2"):
        list(v2.read_scored_rows("sc2", results, spec_cells(spec)))
    with pytest.raises(ValueError, match="rescore"):
        agg2.aggregate_v2("sc2", results_root=results, cells=spec_cells(spec))
    with pytest.raises(ValueError, match="rescore"):
        agg2.export_annotation_v2("sc2", "es", 5, 5, results_root=results)


def test_v2_rows_with_another_word_definition_are_refused(experiment):
    spec, runs, results, cell = experiment
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    path = results / "sc2" / "metrics" / "broken_words@2" / f"{cell.run_id}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    rows[0]["words"] = "whitespace"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="whitespace"):
        list(v2.read_scored_rows("sc2", results, spec_cells(spec)))


def test_rows_of_the_first_detector_are_refused_not_mixed(experiment):
    spec, runs, results, cell = experiment
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    path = results / "sc2" / "metrics" / "broken_words@2" / f"{cell.run_id}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    for r in rows:
        r["words"] = "letters+nlcut"  # the stamp before detector det2 (2026-11-10)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match=r"letters\+nlcut'"):
        list(v2.read_scored_rows("sc2", results, spec_cells(spec)))
    with pytest.raises(ValueError, match="rescore"):
        agg2.aggregate_v2("sc2", results_root=results, cells=spec_cells(spec))


def test_items_reader_refuses_unstamped_rows(experiment):
    from dllm_planners.analysis import items

    spec, runs, results, cell = experiment
    v2.score_experiment(spec, runs_dir=runs, results_root=results, lexicon=LEX)
    _strip_stamp(results, cell)
    with pytest.raises(ValueError, match="rescore"):
        items.broken_words_by_sample(
            v2.read_scored_rows("sc2", results, {cell.run_id: cell.cell_id})
        )
