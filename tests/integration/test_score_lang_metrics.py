"""score -> aggregate with `language_fidelity@1` and `grammar@1` over a hand-built experiment with
Spanish and English items (fake identifier, fake checker: no model file, no Java), the CLI
wiring, and the guarantee that neither touches the broken-word files."""

import json

import pytest

from dllm_planners.analysis.aggregate import aggregate
from dllm_planners.analysis.grammar import aggregate_grammar
from dllm_planners.analysis.language_fidelity import aggregate_language_fidelity
from dllm_planners.bench.spec import expand
from dllm_planners.metrics import grammar
from dllm_planners.metrics import language_fidelity as lf
from dllm_planners.metrics.broken_words import score_experiment as score_v1
from dllm_planners.metrics.broken_words import spec_cells
from tests.integration.test_score import load_bench_cli
from tests.integration.test_score_v2 import make_spec, read_csv
from tests.support.fake_checker import FakeChecker, match
from tests.support.fake_identifier import FakeIdentifier
from tests.support.word_traces import make_manifest, make_result, toks, write_run

ES = "el perro corre muy rápido por el parque"
EN = "the dog runs very fast in the park"
ITEMS = {"es-a": "es", "es-b": "es", "en-a": "en"}
SAMPLES = {
    "es-a": toks(*ES.split()),  # passes
    "es-b": toks(*f"{ES}\n{EN}".split(" ")),  # one Spanish line, one English line: fails
    "en-a": toks(*"the dog 16".split()),  # no line of 5 words: skipped
}
CHECKER = {
    "es": [match("ES_G", "GRAMMAR", 0, 2), match("ES_T", "TYPOS", 3, 5)],
    "en": [match("EN_C", "CONFUSED_WORDS", 0, 3)],
}


@pytest.fixture
def experiment(tmp_path):
    spec = make_spec(tmp_path, ITEMS)
    (cell,) = expand(spec)
    manifest = make_manifest(
        cell.run_id,
        experiment={"name": spec.name, "cell_id": cell.cell_id, "spec_sha": spec.spec_sha},
        count={"rule": "top-k-schedule", "params": {"steps": 64}},
        regime={"block_size": 32, "max_new_tokens": 64, "steps": 64},
    )
    runs = tmp_path / "runs"
    write_run(
        runs / cell.run_id, manifest, [make_result(t, sample_id=s) for s, t in SAMPLES.items()]
    )
    return spec, runs, tmp_path / "results", cell


def test_fidelity_rows_per_sample_with_the_dataset_language(experiment):
    spec, runs, results, cell = experiment
    report = lf.score_experiment(
        spec, runs_dir=runs, results_root=results, identifier=FakeIdentifier.by_words()
    )
    assert report.scored == [cell.run_id] and report.n_samples == 3
    path = results / "sc2" / "metrics" / lf.SCORER / f"{cell.run_id}.jsonl"
    rows = {r["sample_id"]: r for r in map(json.loads, path.read_text("utf-8").splitlines())}
    assert {s: r["lang"] for s, r in rows.items()} == ITEMS
    assert rows["es-a"]["response_pass"] is True
    assert rows["es-b"]["response_pass"] is False and rows["es-b"]["line_acc"] == 0.5
    assert rows["en-a"]["skipped"] is True


def test_fidelity_summary_per_language_reading_and_subset(experiment):
    spec, runs, results, _ = experiment
    lf.score_experiment(
        spec, runs_dir=runs, results_root=results, identifier=FakeIdentifier.by_words()
    )
    path = aggregate_language_fidelity(spec.name, results_root=results, cells=spec_cells(spec))
    rows = {(r["lang"], r["reading"], r["subset"]): r for r in read_csv(path)}
    assert set(rows) == {
        (lang, reading, subset)
        for lang in ("es", "en")
        for reading in ("strip_math", "lcb")
        for subset in ("all", "same_lang")
    }
    es = rows["es", "strip_math", "all"]
    assert (es["n_samples"], es["n_evaluated"], es["n_pass"]) == ("2", "2", "1")
    assert es["lpr"] == "0.5" and es["line_acc_mean"] == "0.75"
    assert es["n_lines"] == "3" and es["line_pass_rate"] == "0.666667"
    assert json.loads(es["fail_labels"]) == {"en": 1}
    assert es["n_requests_other_lang"] == "0"
    en = rows["en", "strip_math", "all"]
    assert (en["n_skipped"], en["n_evaluated"], en["lpr"]) == ("1", "0", "")


def test_items_requesting_another_language_are_left_out_of_same_lang(experiment):
    spec, runs, results, cell = experiment
    requested = {"es-b": ("en", "ifeval_doc"), "es-a": ("es", "ifeval_doc")}
    lf.score_experiment(
        spec,
        runs_dir=runs,
        results_root=results,
        identifier=FakeIdentifier.by_words(),
        requested=requested,
    )
    path = results / "sc2" / "metrics" / lf.SCORER / f"{cell.run_id}.jsonl"
    by_id = {r["sample_id"]: r for r in map(json.loads, path.read_text("utf-8").splitlines())}
    assert by_id["es-b"]["requests_other_lang"] is True and by_id["es-b"]["requested_lang"] == "en"
    assert by_id["es-a"]["requests_other_lang"] is False
    assert by_id["en-a"]["requested_lang_source"] is None
    out = aggregate_language_fidelity(spec.name, results_root=results, cells=spec_cells(spec))
    rows = {(r["lang"], r["reading"], r["subset"]): r for r in read_csv(out)}
    every, same = rows["es", "strip_math", "all"], rows["es", "strip_math", "same_lang"]
    assert (every["n_samples"], every["n_requests_other_lang"], every["lpr"]) == ("2", "1", "0.5")
    assert (same["n_samples"], same["n_requests_other_lang"], same["lpr"]) == ("1", "0", "1")


def test_requested_languages_of_a_dataset_file(tmp_path):
    """IFEval items read from a dataset file get `requested_lang` through `doc_loader` (lm-eval
    in real use), at the revision in their `source`."""
    from dllm_planners.data.io import read_dataset
    from tests.unit.test_response_language import DOCS, REV

    base = {"task": "ifeval", "source": f"google/IFEval@{REV}:x.jsonl", "license": "x"}
    rows = [
        {**base, "id": "ifeval-en-0000", "lang": "en", "text": "Write a poem.", "doc_id": 0},
        {**base, "id": "ifeval-en-0002", "lang": "en", "text": "Write a list.", "doc_id": 2},
    ]
    dataset = tmp_path / "data.jsonl"
    lines = [json.dumps({**r, "author": "t", "chat": True}) for r in rows]
    dataset.write_text("\n".join(lines) + "\n", encoding="utf-8")
    items, _ = read_dataset(dataset)
    got = lf.requested_languages(items, doc_loader=lambda task, rev: DOCS)
    assert got == {"ifeval-en-0000": ("vi", "ifeval_doc"), "ifeval-en-0002": (None, "ifeval_doc")}


def test_grammar_rows_and_summary(experiment):
    spec, runs, results, cell = experiment
    checker = FakeChecker(CHECKER)
    grammar.score_experiment(spec, runs_dir=runs, results_root=results, checker=checker)
    assert sorted(lang for _, lang in checker.calls) == ["en", "es", "es"]
    path = aggregate_grammar(spec.name, results_root=results, cells=spec_cells(spec))
    rows = {(r["lang"], r["category_set"]): r for r in read_csv(path)}
    assert set(rows) == {(lang, s) for lang in ("es", "en") for s in ("per_language", "literal")}
    es, en = rows["es", "per_language"], rows["en", "per_language"]
    # es: 8 + 16 words, one GRAMMAR match per sample counted, the TYPOS ones not
    assert (es["n_words"], es["n_matches"], es["n_counted"]) == ("24", "4", "2")
    assert float(es["counted_per_100_words"]) == pytest.approx(200 / 24)
    assert json.loads(es["category_counts"]) == {"GRAMMAR": 2, "TYPOS": 2}
    assert es["counted_categories"] == (
        "AGREEMENT_NOUNS,AGREEMENT_VERBS,CONFUSIONS,CONFUSIONS2,GRAMMAR"
    )
    assert es["lt_language"] == "es"
    assert rows["es", "literal"]["counted_categories"] == "CONFUSED_WORDS,GRAMMAR"
    # en: "the dog 16" has 2 words (the number has no letter), one CONFUSED_WORDS match
    assert (en["n_words"], en["n_counted"], en["counted_per_100_words"]) == ("2", "1", "50")
    assert en["lt_language"] == "en-US"


def test_grammar_literal_reading_recounts_the_stored_matches(experiment):
    spec, runs, results, _ = experiment
    checker = FakeChecker({"es": [match("A", "AGREEMENT_NOUNS", 0, 2)]})
    grammar.score_experiment(spec, runs_dir=runs, results_root=results, checker=checker)
    path = aggregate_grammar(spec.name, results_root=results, cells=spec_cells(spec))
    rows = {(r["lang"], r["category_set"]): r for r in read_csv(path)}
    assert rows["es", "per_language"]["n_counted"] == "2"  # one per Spanish sample
    assert rows["es", "literal"]["n_counted"] == "0"


def test_unsupported_language_writes_nothing(tmp_path):
    spec = make_spec(tmp_path, {"fr-a": "fr", "es-a": "es"})
    results = tmp_path / "results"
    with pytest.raises(ValueError, match="fr-a"):
        lf.score_experiment(
            spec, runs_dir=tmp_path / "runs", results_root=results, identifier=FakeIdentifier({})
        )
    with pytest.raises(ValueError, match="fr-a"):
        grammar.score_experiment(
            spec, runs_dir=tmp_path / "runs", results_root=results, checker=FakeChecker({})
        )
    assert not results.exists()


def test_broken_word_files_are_identical_with_and_without_the_new_rows(experiment):
    spec, runs, results, cell = experiment
    score_v1(spec, runs_dir=runs, results_root=results)
    aggregate(spec.name, results_root=results, cells=spec_cells(spec))
    before = {p.name: p.read_bytes() for p in (results / "sc2").glob("*.csv")}
    v1_rows = (results / "sc2" / "metrics" / f"{cell.run_id}.jsonl").read_bytes()
    lf.score_experiment(
        spec, runs_dir=runs, results_root=results, identifier=FakeIdentifier.by_words()
    )
    grammar.score_experiment(spec, runs_dir=runs, results_root=results, checker=FakeChecker({}))
    aggregate(spec.name, results_root=results, cells=spec_cells(spec))
    aggregate(spec.name, results_root=results)  # ad-hoc mode (no cells) too
    after = {p.name: p.read_bytes() for p in (results / "sc2").glob("*.csv")}
    assert after == before
    assert (results / "sc2" / "metrics" / f"{cell.run_id}.jsonl").read_bytes() == v1_rows


def test_cli_score_and_aggregate_the_new_metrics(experiment, monkeypatch, capsys):
    spec, runs, results, _ = experiment
    monkeypatch.setattr(lf, "get_identifier", FakeIdentifier.by_words)
    monkeypatch.setattr(grammar, "LanguageToolChecker", lambda: FakeChecker(CHECKER))
    cli = load_bench_cli()
    common = ["--runs-dir", str(runs), "--results-dir", str(results)]
    for metric, summary in (
        (lf.SCORER, "summary_language_fidelity.csv"),
        (grammar.SCORER, "summary_grammar.csv"),
    ):
        assert cli.main(["score", str(spec.path), *common, "--metric", metric]) == 0
        assert cli.main(["aggregate", str(spec.path), *common, "--metric", metric]) == 0
        assert (results / "sc2" / summary).is_file()
    assert not (results / "sc2" / "summary.csv").exists()
    assert "scored 1 run(s), 3 sample(s)" in capsys.readouterr().out


def test_cli_rejects_tau_and_annotation_for_the_new_metrics(experiment, capsys):
    spec, runs, results, _ = experiment
    cli = load_bench_cli()
    common = ["--runs-dir", str(runs), "--results-dir", str(results)]
    args = ["score", str(spec.path), *common, "--metric", lf.SCORER, "--tau", "2"]
    assert cli.main(args) == 1
    assert "--tau and --taus need" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(
            ["export-annotation", str(spec.path), "--results-dir", str(results)]
            + ["--flagged", "1", "--random", "1", "--metric", grammar.SCORER]
        )


def test_fidelity_without_the_model_fails_before_writing(experiment, monkeypatch, tmp_path):
    spec, runs, results, _ = experiment

    def missing():
        raise FileNotFoundError("fastText model not found; run fetch_lid.py first")

    monkeypatch.setattr(lf, "get_identifier", missing)
    cli = load_bench_cli()
    common = ["--runs-dir", str(runs), "--results-dir", str(results)]
    assert cli.main(["score", str(spec.path), *common, "--metric", lf.SCORER]) == 1
    assert not results.exists()


def test_cli_grammar_without_java_exits_1_and_writes_nothing(experiment, monkeypatch, capsys):
    from dllm_planners.metrics import languagetool

    spec, runs, results, _ = experiment
    monkeypatch.setattr(languagetool, "installed", lambda dest=None: True)
    monkeypatch.setattr(
        languagetool, "java_status", lambda: (False, "no `java` on the PATH (needs Java >= 17)")
    )
    cli = load_bench_cli()
    common = ["--runs-dir", str(runs), "--results-dir", str(results)]
    assert cli.main(["score", str(spec.path), *common, "--metric", grammar.SCORER]) == 1
    assert "no `java` on the PATH" in capsys.readouterr().err
    assert not results.exists()
