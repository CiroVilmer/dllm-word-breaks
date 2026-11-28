"""The nine-language MGSM chain on the CPU stub (Launch prep 1, requirement 4; deferred before
checkpoint 2): a `nemo-b-mgsm11`-like spec with the `langs` key over bn, de and ja (ja has no
whitespace word boundaries) -> Nemotron stub bench run (AR and PARD, batched) -> `broken_words@2`
score and aggregate -> items rows (`mgsm_final_correct`) -> `scripts/nemotron_report.py
--no-figures`. The decoded text is the stub's, so no score is asserted, only that every language
flows through every stage. No weights, no lexicon files, no network, no GPU."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("lm_eval")

from dllm_planners.analysis.broken_words_v2 import aggregate_v2  # noqa: E402
from dllm_planners.analysis.items import (  # noqa: E402
    build_item_rows,
    items_csv_has_columns,
    read_items_csv,
    write_items_csv,
)
from dllm_planners.analysis.nemotron import BW_LANGS  # noqa: E402
from dllm_planners.bench.execute import run  # noqa: E402
from dllm_planners.bench.spec import expand, load_spec  # noqa: E402
from dllm_planners.metrics.broken_words import spec_cells  # noqa: E402
from dllm_planners.metrics.broken_words_v2 import UNSUPPORTED_LANGS  # noqa: E402
from dllm_planners.metrics.broken_words_v2 import score_experiment as score_v2  # noqa: E402
from tests.integration.test_bench_nemotron_stub import (  # noqa: E402,F401
    AR,
    DLLM,
    MAX_NEW,
    NemTok,
    stub_weights,
)
from tests.integration.test_items_e2e import toy_task  # noqa: E402
from tests.support.fake_lexicon import fake_lexicon  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("bn", "de", "ja")
OTHER_LANG = "es"  # in the dataset, outside `langs`: must not reach any table
DOCS = ({"question": "Q0", "answer_number": 18}, {"question": "Q1", "answer_number": 3})
SPEC_NAME = "nemo-b-mgsm11-cpu"
DATASET = "mgsm11-cot-0shot-v1-main"


def _items():
    out = []
    for lang in (*LANGS, OTHER_LANG):
        for n, doc in enumerate(DOCS):
            out.append(
                {
                    "id": f"mgsm-{lang}-{n:04d}",
                    "lang": lang,
                    # distinct prompt lengths, so the padded batches mix them
                    "text": "x" * (4 + 3 * n + len(out)),
                    "chat": True,
                    "source": "test@" + "b" * 40 + ":toy",
                    "license": "CC0",
                    "author": "test",
                    "tags": [lang],
                    "pair": f"mgsm-{n:04d}",
                    "answer": str(doc["answer_number"]),
                    "task": f"toy_mgsm_{lang}",
                    "doc_id": n,
                }
            )
    return out


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nine")
    pytest.importorskip("torch")
    mp = pytest.MonkeyPatch()
    # the stub weights of tests/integration/test_bench_nemotron_stub.py, applied by hand (the
    # imported autouse fixture is function-scoped)
    from dllm_planners.models import nemotron, nemotron_ar, nemotron_batch
    from tests.integration.test_bench_nemotron_stub import Model

    def fake_load(entry, dtype, *, device="cuda"):
        return Model(), NemTok()

    for module in (nemotron, nemotron_ar, nemotron_batch):
        mp.setattr(module, "load_nemotron", fake_load)
    mp.setattr("dllm_planners.bench.plan.default_tokenizer_loader", lambda _k, _e: NemTok())
    try:
        data = tmp / f"{DATASET}.jsonl"
        data.write_text(
            "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in _items()), "utf-8"
        )
        path = tmp / f"{SPEC_NAME}.yaml"
        body = {
            "name": SPEC_NAME,
            "dataset": str(data),
            "langs": list(LANGS),
            "max_new_tokens": MAX_NEW,
            "seeds": [0],
            "dtype": "fp16",
            "cells": [
                {
                    "model": AR,
                    "rate": {"kind": "autoregressive", "engine": "batched", "batch": [2]},
                },
                {
                    "model": DLLM,
                    "rate": {
                        "kind": "threshold-prefix",
                        "tau": [0.9],
                        "engine": "batched",
                        "batch": [2],
                    },
                },
            ],
        }
        path.write_text(yaml.safe_dump(body), encoding="utf-8")
        spec = load_spec(path)
        (tmp / "mgsm11-cot-0shot-v1.meta.json").write_text(
            json.dumps({"files": {data.name: {"sha256": spec.dataset_sha}}}), encoding="utf-8"
        )
        runs, results = tmp / "runs", tmp / "results"
        report = run(spec, runs_dir=runs, results_root=None)
        assert report.decoded == 2 * len(LANGS) * len(DOCS) and report.oom == ()
        # score broken_words@2, then aggregate it (what `bench.py score|aggregate --metric
        # broken_words@2` call), with the in-memory lexicon instead of the Hunspell files
        bw = score_v2(spec, runs_dir=runs, results_root=results, lexicon=fake_lexicon())
        assert bw.missing == [] and bw.mismatched == []
        summary = aggregate_v2(spec.name, results_root=results, cells=spec_cells(spec))
        configs = {f"toy_mgsm_{lang}": _toy(tmp, lang) for lang in LANGS}
        rows = build_item_rows(
            spec,
            runs_dir=runs,
            results_root=results,
            task_configs=configs,
            dims_for=_no_dims,
            datasets_dir=tmp,
        )
        yield {
            "tmp": tmp,
            "spec": spec,
            "bw": bw,
            "summary": summary,
            "report": rows,
            "csv": write_items_csv(results / SPEC_NAME / "items.csv", rows.rows),
        }
    finally:
        mp.undo()


def _no_dims(_key):
    raise ValueError("no architecture dims in this test")  # cost columns null, as without dims


def _toy(tmp, lang):
    docs = Path(tmp) / f"toy_{lang}.jsonl"
    docs.write_text("".join(json.dumps(d) + "\n" for d in DOCS), encoding="utf-8")
    cfg = toy_task(tmp, "es")  # the es toy task, re-pointed at this language's two documents
    cfg = {**cfg, "task": f"toy_mgsm_{lang}"}
    cfg["dataset_kwargs"] = {"data_files": {"test": str(docs)}}
    return cfg


def test_every_language_has_rows_and_the_restricted_one_has_none(chain):
    report = chain["report"]
    assert report.missing == [] and report.partial == []
    rows = report.rows
    assert {r["lang"] for r in rows} == set(LANGS)  # `langs` drops the extra dataset language
    cells = {c.run_id for c in expand(chain["spec"])}
    assert set(report.cells) == cells
    for lang in LANGS:
        for run_id in cells:
            got = [r for r in rows if r["lang"] == lang and r["run_id"] == run_id]
            assert len(got) == len(DOCS), (lang, run_id)
            assert all(r["benchmark"] == "mgsm" and r["quality_primary"] is not None for r in got)


def test_ja_has_null_word_break_columns_with_the_reason(chain):
    assert UNSUPPORTED_LANGS == ("ja", "zh", "th")
    rows = chain["report"].rows
    for r in rows:
        if r["lang"] == "ja":
            assert all(r[c] is None for c in ("bw_scorer", "bw_tau", "bw_words", "bw_broken"))
            assert r["out_words"] is None and r["nfe_gen_per_word"] is None
        else:
            assert r["bw_scorer"] == "broken_words@2" and r["bw_tau"] is not None
    assert chain["bw"].skipped == {"ja": 2 * len(DOCS)}  # one score row less per ja sample
    notes = chain["report"].warnings
    assert any("no rows in ja" in w and "no whitespace word boundaries" in w for w in notes)
    assert any("out_words and nfe_gen_per_word are null in ja" in w for w in notes)
    assert Path(chain["summary"]).is_file()


def test_final_answer_columns_are_present_for_every_language(chain):
    rows = chain["report"].rows
    assert all(r["mgsm_final_correct"] in (0.0, 1.0) for r in rows)
    assert all("mgsm_final_answer" in r for r in rows)
    assert items_csv_has_columns(chain["csv"], ["mgsm_final_answer", "mgsm_final_correct"])
    assert len(read_items_csv(chain["csv"])) == len(rows)


def _report_cli():
    spec = importlib.util.spec_from_file_location(
        "nemotron_report_cli", ROOT / "scripts" / "nemotron_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nemotron_report_without_figures_writes_t1_and_t3(chain, tmp_path, capsys):
    cost = tmp_path / "token_cost.csv"
    with cost.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["tokenizer_id", "models", "lang", "mean_ratio", "ci_lo", "ci_hi", "median"])
        for lang in LANGS:
            w.writerow(["nemotron", "nemotron-3b", lang, 1.5, 1.4, 1.6, 1.5])
    out = tmp_path / "report"
    code = _report_cli().main(
        [
            "--out-dir", str(out),
            "--items", str(chain["csv"]),
            "--token-cost", str(cost),
            "--n-resamples", "50",
            "--no-figures",
        ]
    )  # fmt: skip
    assert code == 0
    t1 = list(csv.DictReader((out / "T1_scores.csv").open(encoding="utf-8")))
    assert {r["lang"] for r in t1} == set(LANGS)
    assert {r["benchmark"] for r in t1} == {"mgsm"}
    for r in t1:
        assert r["primary_scorer"].startswith("final_answer")
        assert r["secondary_scorer"].startswith("flexible-extract")
        assert r["value"] != "" and r["secondary_value"] != ""
        assert r["secondary_n"] == r["n"]
    t3 = list(csv.DictReader((out / "T3_word_breaks.csv").open(encoding="utf-8")))
    t3_langs = {r["lang"] for r in t3}
    assert t3_langs == {lang for lang in LANGS if lang in BW_LANGS}  # no ja: no lexicon
    assert "ja" not in t3_langs
    assert (out / "T2_speed.csv").is_file() and (out / "T6_paired_differences.csv").is_file()
    t2 = list(csv.DictReader((out / "T2_speed.csv").open(encoding="utf-8")))
    ja_fpw = [r for r in t2 if r["lang"] == "ja" and r["metric"] == "forwards_per_word"]
    assert ja_fpw and all(r["value"] == "" and "no whitespace" in r["note"] for r in ja_fpw)


def test_nemotron_report_token_cost_is_optional(chain, tmp_path, capsys):
    """No --token-cost, or a file that does not exist (token_cost.py failed): T5 is absent with a
    reason and T1-T4 and T6 are written."""
    for tag, extra in (("none", []), ("missing", ["--token-cost", str(tmp_path / "nope.csv")])):
        out = tmp_path / f"report-{tag}"
        code = _report_cli().main(
            ["--out-dir", str(out), "--items", str(chain["csv"]), "--n-resamples", "20",
             "--no-figures", *extra]
        )  # fmt: skip
        assert code == 0
        err = capsys.readouterr().err
        assert "T5 and B3 absent" in err and (tag == "none" or "nope.csv" in err)
        for t in ("T1_scores", "T2_speed", "T3_word_breaks", "T4_length_cuts"):
            assert (out / f"{t}.csv").is_file(), (tag, t)
        assert (out / "T6_paired_differences.csv").is_file()
        assert not (out / "T5_token_cost.csv").exists()
        assert (out / "T5_token_cost.absent.txt").read_text().startswith("T5 absent: ")


def test_nemotron_report_refuses_an_items_csv_without_the_final_answer_column(chain, tmp_path):
    old = tmp_path / "old_items.csv"
    with chain["csv"].open(encoding="utf-8", newline="") as fh:
        table = list(csv.reader(fh))
    keep = [i for i, c in enumerate(table[0]) if not c.startswith("mgsm_final")]
    with old.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows([[r[i] for i in keep] for r in table])
    cost = tmp_path / "cost.csv"
    cost.write_text("tokenizer_id,lang,mean_ratio,ci_lo,ci_hi,median\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        _report_cli().main(
            ["--out-dir", str(tmp_path / "o"), "--items", str(old), "--token-cost", str(cost),
             "--no-figures"]
        )  # fmt: skip


def test_nemotron_report_accepts_an_old_flores_only_items_csv(chain, tmp_path):
    """A reference file built before the new columns and without MGSM rows is not refused."""
    rows = [
        {**r, "benchmark": "flores", "mgsm_final_answer": None, "mgsm_final_correct": None,
         "quality_primary": None, "chrf_stats": [60, 100, 40] * 8}
        for r in chain["report"].rows
    ]  # fmt: skip
    new = write_items_csv(tmp_path / "flores_items.csv", rows)
    with new.open(encoding="utf-8", newline="") as fh:
        table = list(csv.reader(fh))
    keep = [i for i, c in enumerate(table[0]) if not c.startswith("mgsm_final")]
    old = tmp_path / "old_flores_items.csv"
    with old.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows([[r[i] for i in keep] for r in table])
    cost = tmp_path / "cost.csv"
    cost.write_text("tokenizer_id,lang,mean_ratio,ci_lo,ci_hi,median\n", encoding="utf-8")
    code = _report_cli().main(
        ["--out-dir", str(tmp_path / "o"), "--items", str(old), "--token-cost", str(cost),
         "--n-resamples", "20", "--no-figures"]
    )  # fmt: skip
    assert code == 0
