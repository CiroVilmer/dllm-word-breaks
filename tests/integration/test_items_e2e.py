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
    LATE_COLUMNS,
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
from dllm_planners.scoring.flores import flores_cut  # noqa: E402
from dllm_planners.speed.arch import dims_from_config  # noqa: E402
from dllm_planners.speed.cost import kv_policy_for, read_sample_cost  # noqa: E402
from dllm_planners.tokenization.words import count_letter_words  # noqa: E402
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
    },  # leading newline, stripped before the cut (OD-74)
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


def make_spec(tmp_path, name, dataset_name, items, *, dataset=None, cells=CELLS):
    """A spec over `items` (written as `<dataset_name>.jsonl`), or over an existing `dataset`.
    For a toy dataset, its sha256 is recorded in a toy `<condition>-v1.meta.json` next to it
    (the rows check it like the committed metadata)."""
    data = dataset or write_jsonl(tmp_path / f"{dataset_name}.jsonl", items)
    path = tmp_path / f"{name}.yaml"
    body = {"name": name, "dataset": str(data), "max_new_tokens": 64, "seeds": [0], "cells": cells}
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    spec = load_spec(path)
    if dataset is None:
        cond = dataset_name.split("-v1")[0]
        meta = tmp_path / f"{cond}-v1.meta.json"
        files = json.loads(meta.read_text(encoding="utf-8"))["files"] if meta.is_file() else {}
        files[f"{dataset_name}.jsonl"] = {"sha256": spec.dataset_sha}
        meta.write_text(json.dumps({"files": files}), encoding="utf-8")
    return spec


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
            mgsm,
            runs_dir=runs,
            results_root=results,
            task_configs=configs,
            dims_for=dims_for,
            datasets_dir=tmp,
        )
        flores_rows = build_item_rows(
            flores, runs_dir=runs, results_root=results, dims_for=dims_for, datasets_dir=tmp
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
    # OD-74: a leading newline is stripped before the cut, so the item is scored, not empty
    lead = rows[(DLLM, "flores-es-0001")]
    assert lead["flores_empty"] is False and lead["flores_newline_cut"] is False
    assert 0.0 < lead["chrf_sentence"] < 100.0  # "La casa" vs "La casa grande."
    assert sum(1 for r in rows.values() if r["flores_newline_cut"]) == 1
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
            # generation cost without the prefill (comparisons across batch sizes use it)
            assert (
                r["nfe_gen"]
                == r["nfe_decode"] + r["nfe_commit"]
                == r["nfe_total"] - r["nfe_prefill"]
            )
            # \p{L}+ words of the cut output (spec-final §2.6), the denominator of nfe_gen_per_word
            result = json.loads((sdir / "result.json").read_text(encoding="utf-8"))
            run_manifest = json.loads((sdir.parents[1] / "manifest.json").read_text("utf-8"))
            stops = set(run_manifest["model"]["stop_ids"])
            stop = next((t for t in result["tokens"] if t["id"] in stops), None)
            text = result["output_text"][: stop["char_span"][0]] if stop else result["output_text"]
            if r["item_id"].startswith("flores-"):
                text = flores_cut(text)[0]  # OD-74: the first line after the stripped start
            assert r["out_words"] == count_letter_words(text)
            if r["out_words"]:
                assert r["nfe_gen_per_word"] == pytest.approx(r["nfe_gen"] / r["out_words"])
            else:
                assert r["nfe_gen_per_word"] is None
            # E3b arm columns: the AR loop is top-k k=1 (requested 1 per decode step, no
            # shortfall); the dLLM schedule has no k (null)
            assert r["grouping"] == {"rule": "co-reveal", "params": {}}
            if r["paradigm"] == "autoregressive":
                assert r["requested_total"] == r["nfe_decode"]
                assert r["shortfall_steps"] == r["shortfall_positions"] == 0
            else:
                assert r["requested_total"] is None and r["shortfall_steps"] is None
                assert r["shortfall_positions"] is None
            assert r["flops_total"] > 0 and r["bytes_total"] >= r["bytes_core"] > 0
            assert r["cost_bytes_per_param"] == 2.0  # the fakes report float16
            assert sum(v["n_forwards"] for v in r["cost_by_role"].values()) == r["nfe_total"]
            assert r["n_content"] <= r["n_generated"] <= r["n_revealed"]
            # the same numbers straight from speed/cost.py over the sample directory
            manifest = json.loads((sdir.parents[1] / "manifest.json").read_text(encoding="utf-8"))
            cost = read_sample_cost(
                sdir,
                dims_for(r["model"]),
                kv_policy_for(r["model"], paradigm=r["paradigm"]),
                manifest["model"]["stop_ids"],
            )
            assert r["flops_total"] == cost.flops.total
            assert (r["bytes_core"], r["bytes_total"]) == (cost.bytes.core, cost.bytes.total)
            assert (r["n_content"], r["n_generated"], r["n_revealed"]) == (
                cost.n_content,
                cost.n_generated,
                cost.n_revealed,
            )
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
            "--datasets-dir",
            str(tmp),
        ]
    )
    assert code == 0, capsys.readouterr().err
    written = read_items_csv(chain["results"] / "e2e-flores" / "items.csv")
    assert written == chain["flores_report"].rows


def test_rows_cli_refuses_to_shrink_and_never_writes_a_partial_cell(chain, monkeypatch, capsys):
    import importlib.util
    import shutil

    spec_mod = importlib.util.spec_from_file_location("bench_cli2", ROOT / "scripts" / "bench.py")
    cli = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(cli)
    monkeypatch.setattr("dllm_planners.analysis.items.default_dims", dims_for)
    work = chain["tmp"] / "shrink"
    runs, results = work / "runs", work / "results"
    shutil.copytree(chain["runs"], runs)
    shutil.copytree(chain["results"], results, dirs_exist_ok=True)
    spec = chain["flores"]
    args = ["rows", str(spec.path), "--runs-dir", str(runs), "--results-dir", str(results)]
    args += ["--datasets-dir", str(chain["tmp"])]
    out = results / spec.name / "items.csv"
    assert cli.main(args) == 0 and len(read_items_csv(out)) == 8
    before = out.read_bytes()
    ar = next(c for c in expand(spec) if c.model == AR)
    shutil.rmtree(runs / ar.run_id / "samples" / "flores-es-0000")  # the AR cell is now partial
    capsys.readouterr()
    assert cli.main(args) == 1
    err = capsys.readouterr().err
    assert "partial cell" in err and "would be lost" in err
    assert out.read_bytes() == before  # left as it was
    assert cli.main([*args, "--allow-shrink"]) == 0
    rows = read_items_csv(out)
    assert {r["model"] for r in rows} == {DLLM} and len(rows) == 4  # complete cells only
    shutil.rmtree(runs / ar.run_id)  # a cell without a run directory is refused too
    assert cli.main(args) == 1 and "no run directory" in capsys.readouterr().err


def test_rows_cli_complete_only_exports_complete_cells_and_lists_the_rest(
    chain, monkeypatch, capsys
):
    import importlib.util
    import shutil

    spec_mod = importlib.util.spec_from_file_location("bench_cli3", ROOT / "scripts" / "bench.py")
    cli = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(cli)
    monkeypatch.setattr("dllm_planners.analysis.items.default_dims", dims_for)
    work = chain["tmp"] / "complete-only"
    runs, results = work / "runs", work / "results"
    shutil.copytree(chain["runs"], runs)
    shutil.copytree(chain["results"], results, dirs_exist_ok=True)
    spec = chain["flores"]
    out = results / spec.name / "items.csv"
    out.unlink(missing_ok=True)  # no earlier export: nothing to lose
    args = ["rows", str(spec.path), "--runs-dir", str(runs), "--results-dir", str(results)]
    args += ["--datasets-dir", str(chain["tmp"])]
    ar = next(c for c in expand(spec) if c.model == AR)
    shutil.rmtree(runs / ar.run_id / "samples" / "flores-es-0000")  # the AR cell is partial
    capsys.readouterr()
    assert cli.main(args) == 1  # without the flag: refused, nothing written
    assert "partial cell" in capsys.readouterr().err and not out.exists()
    assert cli.main([*args, "--complete-only"]) == 0
    printed = capsys.readouterr().out
    assert "excluded 1 cell(s)" in printed and ar.run_id in printed and "partial cell" in printed
    rows = read_items_csv(out)
    assert {r["model"] for r in rows} == {DLLM} and len(rows) == 4  # a partial cell gets no rows
    before = out.read_bytes()
    # an existing export that holds more than the new rows would is never shrunk silently
    shutil.rmtree(runs / next(c for c in expand(spec) if c.model == DLLM).run_id / "samples")
    capsys.readouterr()
    assert cli.main([*args, "--complete-only"]) == 1
    assert out.read_bytes() == before


def test_unsupported_word_break_languages_give_null_columns_not_an_error(tmp_path):
    """A spec with a ja item beside es: `broken_words@2` writes no row for ja (no whitespace word
    boundaries), the items rows carry null word-break columns for it, one warning names the
    reason, and the es rows are the ones the es-only rows would have (final review B, 1)."""
    ref = {"flores-es-0000": FLORES_REFS["flores-es-0000"], "flores-ja-0000": "ja reference"}
    items = []
    for item_id, text in ref.items():
        lang = item_id.split("-")[1]
        items.append(
            item_obj(
                item_id,
                lang,
                text=f"[en->{lang}] traducir {item_id}",
                reference=text,
                tags=[f"en-{lang}"],
                doc_id=0,
            )
        )
    scripts = {
        "flores-es-0000": FLORES_SCRIPTS["flores-es-0000"],
        "flores-ja-0000": {DLLM: ["ĠThe", "Ġbig", "Ġhouse."], AR: ["ĠThe", "Ġbig", "Ġhouse."]},
    }
    runs, results = tmp_path / "runs", tmp_path / "results"
    spec = make_spec(tmp_path, "e2e-flores-ja", "flores-plus-devtest-v1", items)
    loader = loader_for(items, scripts)
    assert run(spec, runs_dir=runs, loader=loader, results_root=None).decoded == 4
    bw = score_v2(spec, runs_dir=runs, results_root=results, lexicon=fake_lexicon())
    assert bw.n_samples == 2 and bw.skipped == {"ja": 2}  # es x 2 cells; ja x 2 cells
    report = build_item_rows(
        spec, runs_dir=runs, results_root=results, dims_for=dims_for, datasets_dir=tmp_path
    )
    rows = by_key(report.rows)
    for model in (DLLM, AR):
        ja, es = rows[(model, "flores-ja-0000")], rows[(model, "flores-es-0000")]
        assert all(ja[c] is None for c in ("bw_scorer", "bw_tau", "bw_words", "bw_broken"))
        assert es["bw_scorer"] == "broken_words@2" and es["bw_words"] > 0
        # no word count in ja: the cost per word is null (not 0); the other columns are filled
        assert ja["out_words"] is None and ja["nfe_gen_per_word"] is None
        assert ja["nfe_gen"] > 0 and es["out_words"] > 0 and es["nfe_gen_per_word"] > 0
    notes = report.warnings
    assert any("no rows in ja" in w and "no whitespace word boundaries" in w for w in notes)
    assert any("out_words and nfe_gen_per_word are null in ja" in w for w in notes)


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
    assert math.isfinite(res.estimate) and res.estimate < 0  # the shortened Spanish hypothesis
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
            spec,
            runs_dir=runs,
            results_root=copy,
            task_configs=configs,
            dims_for=dims_for,
            datasets_dir=chain["tmp"],
        )
    # a dataset whose name is not a benchmark dataset
    bad = make_spec(tmp_path, "e2e-bad", "es-handwritten-v1", mgsm_items())
    with pytest.raises(ValueError, match="benchmark dataset"):
        build_item_rows(bad, runs_dir=runs, results_root=results)


def test_registered_task_path_on_the_real_mgsm_pilot(tmp_path, monkeypatch):
    """The path `bench.py rows` takes on real data: the committed MGSM pilot (its sha256 checked
    against datasets/mgsm-cot-0shot-v1.meta.json), registered lm-eval tasks pinned to the
    revision read from `DatasetItem.source`, both languages in one replay call. Needs the pinned
    MGSM files in the HF cache (skips otherwise); the Hub is forced offline."""
    import datasets.config
    import huggingface_hub.constants

    from dllm_planners.bench.spec import select_items
    from dllm_planners.data.benchmarks import REVISIONS
    from dllm_planners.scoring.lm_eval_replay import default_task_manager
    from tests.integration.test_score_lm_eval import _cached

    rev = REVISIONS["juletxara/mgsm"]
    files = [
        f"{lang}/{split}-00000-of-00001.parquet"
        for lang in ("es", "en")
        for split in ("test", "train")
    ]
    if not _cached("juletxara/mgsm", rev, files):
        pytest.skip("juletxara/mgsm (pinned revision) is not in the local HF cache")
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    default_task_manager()  # build the task index before the Hub is needed by nothing else

    dataset = ROOT / "datasets" / "mgsm-cot-0shot-v1-pilot.jsonl"
    cells = [{**c, "limit": 4} for c in CELLS]
    spec = make_spec(
        tmp_path, "e2e-real", "mgsm-cot-0shot-v1-pilot", None, dataset=dataset, cells=cells
    )
    chosen = select_items(spec.items, 4)
    assert sorted(i.lang for i in chosen) == ["en", "en", "es", "es"]
    assert len({i.pair for i in chosen}) == 2  # aligned pairs
    scripts, expected = {}, {}
    for n, item in enumerate(sorted(chosen, key=lambda i: i.id)):
        cue = CUE[item.lang].split()
        right = n != 0  # the first item (an en one) gets a wrong number
        number = item.answer if right else str(int(item.answer) + 1)
        pieces = [f"Ġ{w}" for w in cue] + [f"Ġ{number}."]
        scripts[item.id] = {DLLM: pieces, AR: pieces}
        expected[item.id] = 1.0 if right else 0.0
    tokenizer = ScriptedTokenizer(sorted({p for s in scripts.values() for p in s[DLLM]}))
    monkeypatch.setattr(
        "dllm_planners.bench.plan.default_tokenizer_loader", lambda _k, _e: tokenizer
    )
    by_model = {DLLM: {}, AR: {}}
    for item in chosen:
        for model, pieces in scripts[item.id].items():
            by_model[model][prompt_key(item.text)] = tokenizer.encode_script(pieces)
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=ScriptedLoader(tokenizer, by_model), results_root=None)
    report = build_item_rows(
        spec, runs_dir=runs, results_root=tmp_path / "results", dims_for=dims_for
    )
    assert report.partial == [] and report.missing == [] and len(report.rows) == 8
    for r in report.rows:
        assert r["quality_status"] == "scored"
        assert r["task"] == f"mgsm_native_cot_{r['lang']}"
        assert r["quality_scorer"] == f"lm-eval@0.4.13:{r['task']}"
        assert r["dataset_revision"] == rev
        assert r["quality_primary"] == expected[r["item_id"]], r["item_id"]
        assert r["quality_secondary"] == expected[r["item_id"]]  # the strict cue is there too
        assert r["eos_suppress"] is None  # no LLaDA suppression on these models


def test_mgsm_rows_get_the_final_answer_columns_and_nothing_else_changes(chain):
    from dllm_planners.scoring.extractors import final_answer, same_number
    from dllm_planners.trace import io as trace_io

    mgsm = chain["mgsm_report"].rows
    assert mgsm and all(r["mgsm_final_correct"] in (0.0, 1.0) for r in mgsm)
    for r in mgsm:
        result = trace_io.read_result(chain["runs"] / r["run_id"] / "samples" / r["item_id"])
        got = final_answer(result["output_text"])
        assert r["mgsm_final_answer"] == got
        assert r["mgsm_final_correct"] == float(same_number(got, float(r["gold_answer"])))
    # FLORES+ rows: the columns exist and are null
    assert all(
        r["mgsm_final_answer"] is None and r["mgsm_final_correct"] is None
        for r in chain["flores_report"].rows
    )
    # every other column keeps its place: the old column list is the new one minus the two
    assert tuple(c for c in RESULTS_COLUMNS_V0 if c not in LATE_COLUMNS) == tuple(
        c for c in tuple(mgsm[0]) if c not in LATE_COLUMNS
    )


def test_a_file_without_the_new_columns_still_reads_with_them_null(chain, tmp_path):
    import csv

    from dllm_planners.analysis.items import items_csv_has_columns

    rows = chain["mgsm_report"].rows
    path = write_items_csv(tmp_path / "new.csv", rows)
    assert items_csv_has_columns(path, LATE_COLUMNS)
    with path.open(encoding="utf-8", newline="") as fh:
        table = list(csv.reader(fh))
    keep = [i for i, c in enumerate(table[0]) if c not in LATE_COLUMNS]
    old = tmp_path / "old.csv"
    with old.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows([[row[i] for i in keep] for row in table])
    assert not items_csv_has_columns(old, LATE_COLUMNS)
    back = read_items_csv(old)
    assert len(back) == len(rows)
    for got, want in zip(back, rows, strict=True):
        assert {k: v for k, v in got.items() if k not in LATE_COLUMNS} == {
            k: v for k, v in want.items() if k not in LATE_COLUMNS
        }
        assert got["mgsm_final_correct"] is None and got["mgsm_final_answer"] is None
