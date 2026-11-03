"""End to end on CPU: benchmark-layout datasets (es + en, `pair`, `task`, `doc_id`) -> bench run
with a dLLM-like and an AR-like scripted fake cell -> quality (lm-eval replay on local toy tasks,
chrF++ on toy FLORES references) -> broken_words@2 on a fake lexicon -> per-item rows
(`analysis/items.py`, `bench.py rows`) -> one dLLM-AR and one es-en contrast
(`analysis/contrasts.py`). It exists to catch interface mismatches between packages built
separately: every id, language, pairing and column is asserted, not just "it ran"."""

import json
import math
from pathlib import Path

import pytest
import yaml

pytest.importorskip("lm_eval")
pytest.importorskip("sacrebleu")

from dllm_planners.analysis.contrasts import (  # noqa: E402
    bootstrap_contrast,
    broken_words_per_100,
    chrf_metric,
    difference,
    mean_metric,
    q_language_gap,
)
from dllm_planners.analysis.items import (  # noqa: E402
    RESULTS_COLUMNS_V0,
    ItemsError,
    build_item_rows,
    contrast_rows,
    read_items_csv,
    write_items_csv,
)
from dllm_planners.bench.execute import run  # noqa: E402
from dllm_planners.bench.spec import expand, load_spec  # noqa: E402
from dllm_planners.metrics.broken_words_v2 import rows_dir  # noqa: E402
from dllm_planners.metrics.broken_words_v2 import score_experiment as score_v2  # noqa: E402
from dllm_planners.speed.arch import dims_from_config  # noqa: E402
from dllm_planners.trace.io import read_steps  # noqa: E402
from tests.support.fake_lexicon import fake_lexicon  # noqa: E402
from tests.support.scripted import ScriptedLoader, ScriptedTokenizer, prompt_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DLLM, AR = "qwen3-0.6b-mdlm", "qwen3-0.6b-ar"
DLLM_SETTING, AR_SETTING = "steps32", "ar"
CELLS = [
    {"model": DLLM, "block_size": 32, "rate": {"kind": "steps_fraction", "values": [2]}},
    {"model": AR, "pairs_with": DLLM, "rate": {"kind": "autoregressive"}},
]

# --- MGSM-like: one toy lm-eval task per language, MGSM's filters --------------------------------
MGSM_DOCS = {
    "es": [
        {"question": "Q0", "answer_number": 18},
        {"question": "Q1", "answer_number": 3},
        {"question": "Q2 (not in the dataset)", "answer_number": 1},
    ],
    "en": [{"question": "Q0", "answer_number": 18}, {"question": "Q1", "answer_number": 3}],
}
CUE = {"es": "La respuesta es", "en": "The answer is"}
# item -> {model: output pieces}; scores are known: flexible-extract takes the last number
MGSM_SCRIPTS = {
    "mgsm-es-0000": {
        DLLM: ["ĠLa", "Ġrespuesta", "Ġes", "Ġ18."],
        AR: ["ĠLa", "Ġrespuesta", "Ġes", "Ġ18."],
    },
    "mgsm-es-0001": {
        DLLM: ["ĠLa", "Ġrespuesta", "Ġes", "Ġfotos", "is"],
        AR: ["ĠLa", "Ġrespuesta", "Ġes", "Ġ3."],
    },
    "mgsm-en-0000": {
        DLLM: ["ĠThe", "Ġanswer", "Ġis", "Ġ18."],
        AR: ["ĠThe", "Ġanswer", "Ġis", "Ġ5."],
    },
    "mgsm-en-0001": {
        DLLM: ["ĠThe", "Ġanswer", "Ġis", "Ġ3."],
        AR: ["ĠThe", "Ġanswer", "Ġis", "Ġ3."],
    },
}
MGSM_EXPECTED = {  # (model, item) -> exact_match,flexible-extract
    (DLLM, "mgsm-es-0000"): 1.0,
    (DLLM, "mgsm-es-0001"): 0.0,  # no number: extraction fails
    (DLLM, "mgsm-en-0000"): 1.0,
    (DLLM, "mgsm-en-0001"): 1.0,
    (AR, "mgsm-es-0000"): 1.0,
    (AR, "mgsm-es-0001"): 1.0,
    (AR, "mgsm-en-0000"): 0.0,
    (AR, "mgsm-en-0001"): 1.0,
}

# --- FLORES-like: no lm-eval task, a reference ---------------------------------------------------
FLORES_REFS = {
    "flores-es-0000": "El equipo ganó el partido.",
    "flores-es-0001": "La casa grande.",
    "flores-en-0000": "The team won the match.",
    "flores-en-0001": "The big house.",
}
FLORES_SCRIPTS = {
    "flores-es-0000": {
        DLLM: ["ĠEl", "Ġequipo", "Ġgan", "ó", "Ġel", "Ġpartido.", "\n", "ĠNota"],  # cut at \n
        AR: ["ĠEl", "Ġequipo", "Ġgan", "ó", "Ġel", "Ġpartido."],
    },
    "flores-es-0001": {
        DLLM: ["\n", "ĠLa", "Ġcasa"],
        AR: ["ĠLa", "Ġcasa", "Ġgrande."],
    },  # leading \n
    "flores-en-0000": {
        DLLM: ["ĠThe", "Ġteam", "Ġwon", "Ġthe", "Ġmatch."],
        AR: ["ĠThe", "Ġteam", "Ġwon"],
    },
    "flores-en-0001": {DLLM: ["ĠThe", "Ġbig", "Ġhouse."], AR: ["ĠThe", "Ġbig", "Ġhouse."]},
}


def _pieces():
    out = []
    for scripts in (MGSM_SCRIPTS, FLORES_SCRIPTS):
        for by_model in scripts.values():
            for pieces in by_model.values():
                out.extend(p for p in pieces if p not in out)
    return out


TOKENIZER = ScriptedTokenizer(_pieces())


def item_obj(item_id, lang, **fields):
    bench, _, number = item_id.split("-")
    return {
        "id": item_id,
        "lang": lang,
        "text": fields.pop("text"),
        "chat": True,
        "source": "test@" + "b" * 40 + ":toy",
        "license": "CC0",
        "author": "test",
        "tags": [lang, *fields.pop("tags", [])],
        "pair": f"{bench}-{number}",
        **fields,
    }


def write_jsonl(path, objs):
    path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in objs), "utf-8")
    return path


def mgsm_items():
    return [
        item_obj(
            f"mgsm-{lang}-{doc_id:04d}",
            lang,
            text=f"[{lang}] Pregunta {doc_id}: {doc['question']}",
            answer=str(doc["answer_number"]),
            task=f"toy_mgsm_{lang}",
            doc_id=doc_id,
        )
        for lang in ("es", "en")
        for doc_id, doc in enumerate(MGSM_DOCS[lang][:2])
    ]


def flores_items():
    out = []
    for item_id, ref in FLORES_REFS.items():
        lang = item_id.split("-")[1]
        src = "en" if lang == "es" else "es"
        out.append(
            item_obj(
                item_id,
                lang,
                text=f"[{src}->{lang}] traducir {item_id}",
                reference=ref,
                tags=[f"{src}-{lang}"],
                doc_id=int(item_id.split("-")[2]),
            )
        )
    return out


def toy_task(path_dir, lang):
    data = write_jsonl(path_dir / f"toy_{lang}.jsonl", MGSM_DOCS[lang])
    cue = CUE[lang]
    return {
        "task": f"toy_mgsm_{lang}",
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"test": str(data)}},
        "test_split": "test",
        "output_type": "generate_until",
        "doc_to_text": "{{question}}",
        "doc_to_target": "{{answer_number|string}}",
        "target_delimiter": " ",
        "generation_kwargs": {"until": ["Pregunta:", "<|im_end|>"], "do_sample": False},
        "filter_list": [
            {
                "name": "strict-match",
                "filter": [
                    {"function": "regex", "regex_pattern": cue + r" (\-?[0-9\.\,]+)"},
                    {"function": "take_first"},
                ],
            },
            {
                "name": "flexible-extract",
                "filter": [
                    {
                        "function": "regex",
                        "group_select": -1,
                        "regex_pattern": r"(-?[$0-9.,]{2,})|(-?[0-9]+)",
                    },
                    {"function": "take_first"},
                ],
            },
        ],
        "metric_list": [
            {
                "metric": "exact_match",
                "aggregation": "mean",
                "higher_is_better": True,
                "ignore_case": True,
                "ignore_punctuation": True,
            }
        ],
    }


def dims_for(model_key):
    path = ROOT / "tests" / "unit" / "data" / "model_configs" / f"{model_key}.json"
    return dims_from_config(json.loads(path.read_text(encoding="utf-8")))


def loader_for(items, scripts):
    by_model = {DLLM: {}, AR: {}}
    for item in items:
        for model, pieces in scripts[item["id"]].items():
            by_model[model][prompt_key(item["text"])] = TOKENIZER.encode_script(pieces)
    return ScriptedLoader(TOKENIZER, by_model)


@pytest.fixture(autouse=True)
def tokenizer_loads(monkeypatch):
    """Prompt checks and the AR `dllm-ids` route load only a tokenizer: the scripted one."""
    monkeypatch.setattr(
        "dllm_planners.bench.plan.default_tokenizer_loader", lambda _key, _entry: TOKENIZER
    )


def make_spec(tmp_path, name, dataset_name, items):
    data = write_jsonl(tmp_path / f"{dataset_name}.jsonl", items)
    path = tmp_path / f"{name}.yaml"
    body = {"name": name, "dataset": str(data), "max_new_tokens": 64, "seeds": [0], "cells": CELLS}
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return load_spec(path)


def decode_and_score_bw(spec, items, scripts, runs_dir, results_root):
    loader = loader_for(items, scripts)
    report = run(spec, runs_dir=runs_dir, loader=loader, results_root=None)
    assert report.decoded == 2 * len(items) and loader.calls == [DLLM, AR]
    bw = score_v2(spec, runs_dir=runs_dir, results_root=results_root, lexicon=fake_lexicon())
    assert bw.missing == [] and bw.mismatched == [] and bw.n_samples == 2 * len(items)


def by_key(rows):
    out = {(r["model"], r["item_id"]): r for r in rows}
    assert len(out) == len(rows), "duplicate (model, item) rows"
    return out


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    runs, results = tmp / "runs", tmp / "results"
    mp = pytest.MonkeyPatch()
    mp.setattr("dllm_planners.bench.plan.default_tokenizer_loader", lambda _k, _e: TOKENIZER)
    try:
        mgsm = make_spec(tmp, "e2e-mgsm", "mgsm-cot-0shot-v1-pilot", mgsm_items())
        flores = make_spec(tmp, "e2e-flores", "flores-plus-devtest-v1", flores_items())
        # decode everything first: lm-eval reseeds the global RNGs
        decode_and_score_bw(mgsm, mgsm_items(), MGSM_SCRIPTS, runs, results)
        decode_and_score_bw(flores, flores_items(), FLORES_SCRIPTS, runs, results)
        configs = {f"toy_mgsm_{lang}": toy_task(tmp, lang) for lang in ("es", "en")}
        mgsm_rows = build_item_rows(
            mgsm, runs_dir=runs, results_root=results, task_configs=configs, dims_for=dims_for
        )
        flores_rows = build_item_rows(
            flores, runs_dir=runs, results_root=results, dims_for=dims_for
        )
    finally:
        mp.undo()
    return {
        "tmp": tmp,
        "runs": runs,
        "results": results,
        "mgsm": mgsm,
        "flores": flores,
        "mgsm_report": mgsm_rows,
        "flores_report": flores_rows,
    }


def test_rows_cover_every_cell_and_item_with_the_dataset_identity(chain):
    for name, spec_key, items in (
        ("mgsm", "mgsm", mgsm_items()),
        ("flores", "flores", flores_items()),
    ):
        report = chain[f"{name}_report"]
        spec = chain[spec_key]
        assert report.missing == [] and report.warnings == []
        assert sorted(report.cells) == sorted(c.run_id for c in expand(spec))
        rows = by_key(report.rows)
        assert len(rows) == 2 * len(items)
        cells = {c.model: c for c in expand(spec)}
        for model in (DLLM, AR):
            for item in items:
                r = rows[(model, item["id"])]
                assert tuple(r) == RESULTS_COLUMNS_V0
                assert r["schema_version"] == "items/0"
                assert (r["run_id"], r["cell_id"]) == (cells[model].run_id, cells[model].cell_id)
                assert (r["lang"], r["pair"], r["doc_id"]) == (
                    item["lang"],
                    item["pair"],
                    item["doc_id"],
                )
                assert r["task"] == item.get("task")
                assert r["setting"] == (DLLM_SETTING if model == DLLM else AR_SETTING)
                assert r["paradigm"] == ("autoregressive" if model == AR else "full-diffusion")
                assert r["pairs_with"] == (DLLM if model == AR else None)
                assert r["dataset_revision"] == "b" * 40
                assert r["seed"] == 0 and isinstance(r["sample_seed"], int)
                assert r["run_mode"] == "trace" and r["batch_size"] == 1
                # placeholders of packages not built yet: null, never zero
                for col in (
                    "lang_fid_lines_eligible",
                    "lang_fid_lines_pass",
                    "lang_fid_response_pass",
                    "grammar_matches",
                    "timing_wall_s",
                    "timing_prefill_s",
                    "timing_decode_s",
                    "peak_mem_allocated_gib",
                    "peak_mem_reserved_gib",
                ):
                    assert r[col] is None, col
    mgsm = by_key(chain["mgsm_report"].rows)
    assert {r["benchmark"] for r in mgsm.values()} == {"mgsm"}
    assert {(r["prompt_condition"], r["n_shots"], r["split"]) for r in mgsm.values()} == {
        ("mgsm-cot-0shot", 0, "pilot")
    }
    flores = by_key(chain["flores_report"].rows)
    assert flores[(DLLM, "flores-es-0000")]["src_lang"] == "en"
    assert flores[(DLLM, "flores-en-0000")]["src_lang"] == "es"


def test_mgsm_quality_comes_from_the_replay_per_item(chain):
    rows = by_key(chain["mgsm_report"].rows)
    for key, expected in MGSM_EXPECTED.items():
        r = rows[key]
        assert r["quality_status"] == "scored", key
        assert r["quality_metric"] == "exact_match,flexible-extract"
        assert r["quality_primary"] == expected, key
        assert r["quality_metric_secondary"] == "exact_match,strict-match"
        assert r["quality_scorer"] == f"lm-eval@0.4.13:toy_mgsm_{key[1].split('-')[1]}"
    failed = rows[(DLLM, "mgsm-es-0001")]
    assert failed["extraction_failed"] is True and failed["extracted_answer"] == "[invalid]"
    ok = rows[(DLLM, "mgsm-es-0000")]
    assert ok["extraction_failed"] is False and ok["quality_secondary"] == 1.0
    assert ok["gold_answer"] == "18"
    assert all(r["chrf_stats"] is None for r in rows.values())


def test_flores_rows_carry_chrf_stats_and_the_newline_cut(chain):
    rows = by_key(chain["flores_report"].rows)
    cut = rows[(DLLM, "flores-es-0000")]
    assert cut["flores_newline_cut"] is True and cut["flores_empty"] is False
    assert cut["chrf_sentence"] == pytest.approx(100.0)  # "\n Nota" removed
    empty = rows[(DLLM, "flores-es-0001")]
    assert empty["flores_empty"] is True and empty["flores_newline_cut"] is True
    assert empty["chrf_sentence"] == 0.0
    assert sum(1 for r in rows.values() if r["flores_newline_cut"]) == 2
    for r in rows.values():
        assert r["quality_primary"] is None  # corpus metric: no per-item primary score
        assert r["quality_metric"] == "chrf++,corpus"
        assert len(r["chrf_stats"]) == chrf_metric().n_stats
        assert "nw:2" in r["chrf_signature"]


def test_broken_words_columns_match_the_v2_rows(chain):
    for name in ("mgsm", "flores"):
        spec, rows = chain[name], chain[f"{name}_report"].rows
        for r in rows:
            path = rows_dir(spec.name, chain["results"]) / f"{r['run_id']}.jsonl"
            v2 = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            sample = next(x for x in v2 if x["kind"] == "sample" and x["sample_id"] == r["item_id"])
            assert sample["lang"] == r["lang"]
            assert r["bw_words"] == sample["n_words"] and r["bw_words"] > 0
            assert r["bw_scorer"] == "broken_words@2" and r["bw_tau"] == 1.5
    mgsm = by_key(chain["mgsm_report"].rows)
    broken = mgsm[(DLLM, "mgsm-es-0001")]  # "fotosis": two pieces, in no lexicon
    assert (broken["bw_broken"], broken["bw_non_word"], broken["bw_multi"]) == (1, 1, 1)
    assert mgsm[(AR, "mgsm-es-0001")]["bw_broken"] == 0


def test_cost_columns_follow_the_trace(chain):
    for name in ("mgsm", "flores"):
        for r in chain[f"{name}_report"].rows:
            sdir = chain["runs"] / r["run_id"] / "samples" / r["item_id"]
            steps = read_steps(sdir)
            assert r["nfe_total"] == len(steps)
            assert r["nfe_prefill"] + r["nfe_decode"] + r["nfe_commit"] == r["nfe_total"]
            assert r["flops_total"] > 0 and r["bytes_total"] >= r["bytes_core"] > 0
            assert r["cost_bytes_per_param"] == 2.0  # the fakes report float16
            assert sum(v["n_forwards"] for v in r["cost_by_role"].values()) == r["nfe_total"]
            assert r["n_content"] <= r["n_generated"] <= r["n_revealed"]
            if r["paradigm"] == "autoregressive":
                assert r["nfe_prefill"] == 1 and r["nfe_total"] == r["n_generated"]
                assert r["tpf_raw"] == 1.0 and r["tpf_content"] == 1.0
                assert r["stopped_by"] == "stop_token"
            else:
                assert r["nfe_prefill"] == 0 and r["nfe_total"] == 32  # 64 / steps_fraction 2
                assert r["n_revealed"] == 64 and r["tpf_raw"] == 2.0
                assert r["tpf_content"] == pytest.approx(r["n_content"] / r["nfe_to_last_content"])
                assert r["nfe_to_last_content"] >= r["n_content_fwds"]
            assert r["truncated"] is False


def test_csv_round_trip_and_the_cli_write_the_same_rows(chain, monkeypatch, capsys):
    import importlib.util

    tmp = chain["tmp"]
    rows = chain["mgsm_report"].rows
    assert read_items_csv(write_items_csv(tmp / "mgsm.csv", rows)) == rows

    spec_mod = importlib.util.spec_from_file_location("bench_cli", ROOT / "scripts" / "bench.py")
    cli = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(cli)
    monkeypatch.setattr("dllm_planners.analysis.items.default_dims", dims_for)
    code = cli.main(
        [
            "rows",
            str(chain["flores"].path),
            "--runs-dir",
            str(chain["runs"]),
            "--results-dir",
            str(chain["results"]),
        ]
    )
    assert code == 0, capsys.readouterr().err
    written = read_items_csv(chain["results"] / "e2e-flores" / "items.csv")
    assert written == chain["flores_report"].rows


def test_contrasts_run_on_the_rows(chain):
    mgsm = chain["mgsm_report"].rows
    quality, dropped = contrast_rows(mgsm, "quality_primary")
    assert dropped == 0 and len(quality) == 8
    # dLLM - AR in Spanish, items paired by `pair`
    res = bootstrap_contrast(
        quality,
        difference((DLLM, DLLM_SETTING, "es"), (AR, AR_SETTING, "es")),
        mean_metric(),
        n_resamples=200,
        strict=True,
    )
    assert res.estimate == pytest.approx(0.5 - 1.0)
    assert all(not v for v in res.dropped.values()) and res.n_units == 2
    # es - en of the dLLM: the same pairs in both languages
    res = bootstrap_contrast(
        quality,
        difference((DLLM, DLLM_SETTING, "es"), (DLLM, DLLM_SETTING, "en")),
        mean_metric(),
        n_resamples=200,
        strict=True,
    )
    assert res.estimate == pytest.approx(0.5 - 1.0) and res.n_units == 2
    # the Q2.1 interaction over the four cells
    gap = q_language_gap(
        dllm_es=(DLLM, DLLM_SETTING, "es"),
        ar_es=(AR, AR_SETTING, "es"),
        dllm_en=(DLLM, DLLM_SETTING, "en"),
        ar_en=(AR, AR_SETTING, "en"),
    )
    res = bootstrap_contrast(quality, gap, mean_metric(), n_resamples=200, strict=True)
    assert res.estimate == pytest.approx((0.5 - 1.0) - (1.0 - 0.5))

    flores = chain["flores_report"].rows
    chrf, dropped = contrast_rows(flores, "chrf")
    assert dropped == 0
    res = bootstrap_contrast(
        chrf,
        difference((DLLM, DLLM_SETTING, "es"), (AR, AR_SETTING, "es")),
        chrf_metric(),
        n_resamples=200,
        strict=True,
    )
    assert math.isfinite(res.estimate) and res.estimate < 0  # the empty Spanish hypothesis
    assert res.cell_values[(AR, AR_SETTING, "es")] == pytest.approx(100.0)

    bw, dropped = contrast_rows(mgsm, "broken_per_100")
    assert dropped == 0
    res = bootstrap_contrast(
        bw,
        difference((DLLM, DLLM_SETTING, "es"), (DLLM, DLLM_SETTING, "en")),
        broken_words_per_100(),
        n_resamples=200,
        strict=True,
    )
    assert res.estimate > 0


def test_mismatches_fail_loudly(chain, tmp_path):
    spec, runs, results = chain["mgsm"], chain["runs"], chain["results"]
    # broken words scored in another language than the dataset item
    run_id = expand(spec)[0].run_id
    src = rows_dir(spec.name, results) / f"{run_id}.jsonl"
    copy = tmp_path / "results"
    dst = rows_dir(spec.name, copy) / f"{run_id}.jsonl"
    dst.parent.mkdir(parents=True)
    lines = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines()]
    for x in lines:
        if x["sample_id"] == "mgsm-es-0000":
            x["lang"] = "en"
    dst.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    configs = {f"toy_mgsm_{lang}": toy_task(tmp_path, lang) for lang in ("es", "en")}
    with pytest.raises(ItemsError, match="another language"):
        build_item_rows(
            spec, runs_dir=runs, results_root=copy, task_configs=configs, dims_for=dims_for
        )
    # a dataset whose name is not a benchmark dataset
    bad = make_spec(tmp_path, "e2e-bad", "es-handwritten-v1", mgsm_items())
    with pytest.raises(ValueError, match="benchmark dataset"):
        build_item_rows(bad, runs_dir=runs, results_root=results)
