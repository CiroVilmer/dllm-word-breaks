"""The Spanish fine-tune report layer (`analysis/ft_es.py`, plan 2026-12-02 Task 10): side-by-side
tables and paired differences, the Q2 verdict in proportions, the empty-output sensitivity, output
agreement, the blinded audit of discordant answers with its stratum-weighted correction, and the
FLORES+ rescoring on the extracted translation span (checked against the checkpoint-1 script's own
output on the same fixture). CPU only, no model, no dictionaries (fake lexicon), small resamples."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from dllm_planners.analysis import ft_es as F
from dllm_planners.scoring.flores import flores_text, score_hypotheses
from tests.support.fake_lexicon import fake_lexicon
from tests.support.word_traces import make_manifest, make_result, write_run

ROOT = Path(__file__).resolve().parents[2]
CP1 = ROOT / "reports" / "experiment_2_nemotron" / "checkpoint_1"
B = 200  # bootstrap resamples in tests (production default: 10,000)
M0, M1, M2 = F.ARM_MODELS["M0"], F.ARM_MODELS["M1"], F.ARM_MODELS["M2"]


def row(model: str, item: str, **cols):
    """A minimal items.csv-like row of the MGSM-es core cell."""
    base = {
        "model": model,
        "setting": F.CORE_SETTING,
        "benchmark": "mgsm",
        "lang": "es",
        "item_id": item,
        "run_id": f"run-{model}",
        "seed": 0,
        "mgsm_final_correct": 1.0,
        "mgsm_final_answer": 5.0,
        "quality_primary": 1.0,
        "tpf_content": 2.0,
        "n_content": 100,
        "nfe_total": 51,
        "nfe_gen": 50,
        "out_words": 40,
        "bw_broken": 0,
        "bw_words": 40,
        "truncated": False,
    }
    base.update(cols)
    return base


def kw():
    return {"n_resamples": B, "seed": 0}


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# --- Q2 ------------------------------------------------------------------------------------------


def test_q2_verdict_end_to_end_from_rows():
    items = [f"i{k:02d}" for k in range(10)]

    def rows_with(acc_m2: float, tpf_m2: float | None):
        out = [row(M1, i, mgsm_final_correct=1.0, tpf_content=2.0) for i in items]
        out += [row(M2, i, mgsm_final_correct=acc_m2, tpf_content=tpf_m2) for i in items]
        return out

    # every item gives the same M2 - M1, so every resample does: the CI bounds are the difference
    # itself, computed in floating point (0.95 summed ten times, over 10, minus 1 is not -0.05)
    within = F.q2(rows_with(0.95, 2.5), **kw())
    assert within["tpf_ci_lo"] > 0
    assert within["acc_ci_lo"] != -0.05 and math.isclose(within["acc_ci_lo"], -0.05)
    assert within["verdict"] == "more_tpf_quality_within_margin"
    loss = F.q2(rows_with(0.94, 2.5), **kw())
    assert loss["verdict"] == "more_tpf_quality_loss_not_ruled_out"
    # M2 has only empty outputs: no tokens per forward on any item, the CI is undefined
    undefined = F.q2(rows_with(0.95, None), **kw())
    assert undefined["verdict"] == "undefined"
    # the rule itself, at the edges
    assert F.q2_verdict((0.1, 0.3), (-0.05, 0.02)) == "more_tpf_quality_within_margin"
    assert F.q2_verdict((0.1, 0.3), (-0.0500001, 0.02)) == "more_tpf_quality_loss_not_ruled_out"
    assert F.q2_verdict((0.0, 0.3), (0.0, 0.1)) == "no_tpf_difference"
    assert F.q2_verdict((-0.2, 0.3), (0.0, 0.1)) == "no_tpf_difference"
    assert F.q2_verdict((-0.3, -0.1), (0.0, 0.1)) == "less_tpf"
    assert F.q2_verdict((float("nan"), 0.3), (0.0, 0.1)) == "undefined"
    assert F.q2_verdict((0.1, 0.3), (None, 0.1)) == "undefined"
    assert F.q2_verdict(None, (0.0, 0.1)) == "undefined"
    assert set(F.Q2_VERDICTS) == {
        "more_tpf_quality_within_margin",
        "more_tpf_quality_loss_not_ruled_out",
        "no_tpf_difference",
        "less_tpf",
        "undefined",
    }


# --- tables --------------------------------------------------------------------------------------


def test_differences_report_discordance_both_ways_and_denominators():
    items = [f"i{k:02d}" for k in range(8)]
    m1 = [1, 1, 1, 0, 0, 1, 1, 0]
    m2 = [1, 0, 0, 1, 0, 1, 1, 1]  # M2 only: i03, i07; M1 only: i01, i02
    rows = [row(M1, i, mgsm_final_correct=float(c)) for i, c in zip(items, m1, strict=True)]
    rows += [row(M2, i, mgsm_final_correct=float(c)) for i, c in zip(items, m2, strict=True)]
    rows[-1]["tpf_content"] = None  # an empty M2 output: no tokens per forward
    rows.append(row(M1, "i99"))  # unpaired: M2 has no row for it
    out = F.differences(rows, [("M2", "M1")], ["accuracy", "tpf"], **kw())
    acc = next(r for r in out if r["metric"] == "accuracy")
    assert acc["comparison"] == "M2 - M1" and (acc["a"], acc["b"]) == ("M2", "M1")
    assert acc["n_paired"] == 8 and acc["unpaired_b"] == 1 and acc["unpaired_a"] == 0
    assert (acc["a_only"], acc["b_only"]) == (2, 2)
    assert math.isclose(acc["value_a"], 5 / 8) and math.isclose(acc["value_b"], 5 / 8)
    assert math.isclose(acc["difference"], 0.0)
    assert acc["ci_lo"] <= 0 <= acc["ci_hi"]
    tpf = next(r for r in out if r["metric"] == "tpf")
    assert tpf["null_a"] == 1 and tpf["n_paired"] == 7 and tpf["a_only"] is None

    side = F.side_by_side(rows, ["M1", "M2"], ["accuracy"], **kw())
    assert len(side) == 1 and side[0]["metric"] == "accuracy"
    assert side[0]["M1_n"] == 9 and side[0]["M2_n"] == 8
    assert math.isclose(side[0]["M1"], 6 / 9) and math.isclose(side[0]["M2"], 5 / 8)
    assert side[0]["M1_ci_lo"] <= side[0]["M1"] <= side[0]["M1_ci_hi"]
    with pytest.raises(ValueError, match="lang"):
        F.differences([*rows, row(M1, "x", lang="en")], [("M2", "M1")], ["accuracy"], **kw())


def test_empty_output_sensitivity_counts_zero():
    items = [f"i{k}" for k in range(4)]
    rows = [row(M1, i, n_content=100, nfe_total=50, tpf_content=2.0) for i in items]
    rows += [row(M2, i, n_content=120, nfe_total=40, tpf_content=3.0) for i in items[:3]]
    rows.append(row(M2, "i3", n_content=0, nfe_total=40, tpf_content=None))
    out = F.empty_output_sensitivity(rows, pairs=[("M2", "M1")], **kw())
    arms = {r["cell"]: r for r in out if r["kind"] == "arm"}
    assert arms["M2"]["n_items"] == 4 and arms["M2"]["n_empty"] == 1
    assert arms["M1"]["n_empty"] == 0
    assert math.isclose(arms["M2"]["tpf"], 3.0) and arms["M2"]["tpf_n"] == 3
    # all items: the empty output counts 0 content tokens over its 40 forwards
    assert math.isclose(arms["M2"]["tpf_all_items"], (3 + 3 + 3 + 0) / 4)
    assert math.isclose(arms["M1"]["tpf_all_items"], 2.0)
    diff = next(r for r in out if r["kind"] == "difference")
    assert diff["comparison"] == "M2 - M1"
    assert diff["tpf_n_paired"] == 3 and diff["tpf_all_items_n_paired"] == 4
    assert math.isclose(diff["tpf_difference"], 1.0)
    assert math.isclose(diff["tpf_all_items_difference"], 0.25)


def test_agreement_uses_output_ids():
    def joined(model, item, ids, answer, text="same text"):
        r = row(model, item, mgsm_final_answer=answer)
        return {**r, "output_ids": ids, "output_text": text, "stop_ids": [11]}

    base = [
        joined(M0, "a", [1, 2, 11, 7], 5.0),
        joined(M0, "b", [1, 2, 11], 3.0),
        joined(M0, "c", [4, 11], None),
        joined(M0, "d", [9, 11], 1.0),
    ]
    other = [
        joined(M1, "a", [1, 2, 11, 8], 5.0),  # same content, other tokens after the stop
        joined(M1, "b", [1, 3, 11], 3.0),  # same text and answer, other token ids
        joined(M1, "c", [4, 11], None),  # identical, no answer in either
    ]
    out = F.agreement(base, other)
    assert out["n_paired"] == 3 and out["n_unpaired_base"] == 1 and out["n_unpaired_other"] == 0
    assert out["same_answer"] == 2 and out["both_no_answer"] == 1
    assert out["identical_output_ids"] == 1  # only "c"; "b" has the same text, other ids
    assert out["identical_content_ids"] == 2  # "a" and "c": equal through the first stop
    assert math.isclose(out["identical_output_ids_rate"], 1 / 3)


# --- audit ---------------------------------------------------------------------------------------


TAG = {M1: "alfa", M2: "beta"}  # output texts that do not name the model


def _audit_joined():
    """10 MGSM-es items in M1 and M2; i0-i2 discordant, i3-i9 concordant."""
    out = []
    for k in range(10):
        item = f"mgsm-es-{k:03d}"
        c1, c2 = (1.0, 0.0) if k < 2 else (0.0, 1.0) if k == 2 else (1.0, 1.0)
        for model, c in ((M1, c1), (M2, c2)):
            answer = float(k) if c == 1.0 else float(k + 100)
            r = row(model, item, mgsm_final_correct=c, mgsm_final_answer=answer, gold_answer=str(k))
            out.append(
                {
                    **r,
                    "prompt_text": f"Pregunta {k}",
                    "output_text": f"respuesta {TAG[model]} {k}",
                    "output_ids": [k, 11],
                    "stop_ids": [11],
                }
            )
    return out


def test_eval_audit_blinded_with_inclusion_probabilities(tmp_path):
    joined = _audit_joined()
    paths = F.export_eval_audit(
        joined,
        "M2",
        "M1",
        n_concordant=3,
        seed=0,
        out_dir=tmp_path / "sheet",
        key_dir=tmp_path / "key",
        is_ignored=lambda _p: True,
    )
    sheet = read_csv(paths.sheet)
    key = read_csv(paths.key)
    assert list(sheet[0]) == list(F.AUDIT_SHEET_FIELDS)
    assert len(sheet) == 6 and all(not r["human_answer_1"] for r in sheet)
    text = paths.sheet.read_text("utf-8")
    for leak in (M1, M2, "discordant", "concordant", "M1", "M2"):
        assert leak not in text
    assert paths.key.parent != paths.sheet.parent
    by_stratum = {s: [r for r in key if r["stratum"] == s] for s in ("discordant", "concordant")}
    assert sorted(r["item_id"] for r in by_stratum["discordant"]) == [
        "mgsm-es-000",
        "mgsm-es-001",
        "mgsm-es-002",
    ]
    assert len(by_stratum["concordant"]) == 3
    assert {float(r["inclusion_prob"]) for r in by_stratum["discordant"]} == {1.0}
    assert {float(r["inclusion_prob"]) for r in by_stratum["concordant"]} == {3 / 7}
    assert {r["output_1_cell"] for r in key} <= {"M1", "M2"}
    for r in key:  # each sheet row shows the two arms' outputs, in the key's order
        s = next(x for x in sheet if x["row_id"] == r["row_id"])
        k = int(r["item_id"][-3:])
        assert s["output_1"] == f"respuesta {TAG[F.ARM_MODELS[r['output_1_cell']]]} {k}"
        assert s["output_2"] == f"respuesta {TAG[F.ARM_MODELS[r['output_2_cell']]]} {k}"
    inclusion = json.loads(paths.inclusion.read_text("utf-8"))
    assert inclusion["strata"]["discordant"] == {"population": 3, "sampled": 3, "probability": 1.0}
    assert inclusion["strata"]["concordant"] == {
        "population": 7,
        "sampled": 3,
        "probability": 3 / 7,
    }
    assert (inclusion["a"], inclusion["b"], inclusion["seed"]) == ("M2", "M1", 0)
    # the same seed draws the same rows
    again = F.export_eval_audit(
        joined, "M2", "M1", n_concordant=3, seed=0, out_dir=tmp_path / "s2",
        key_dir=tmp_path / "k2", is_ignored=lambda _p: True,
    )  # fmt: skip
    assert again.key.read_text("utf-8") == paths.key.read_text("utf-8")
    # labels read back: the human answer of each output, mapped to its arm through the key. The
    # human reads what the extractor read, except on i2, where M2's answer is really k + 100
    auto = {(F.cell_label(r), r["item_id"]): r["mgsm_final_answer"] for r in joined}
    filled = []
    for s in sheet:
        r = next(x for x in key if x["row_id"] == s["row_id"])
        human = {c: auto[(c, r["item_id"])] for c in ("M1", "M2")}
        if r["item_id"] == "mgsm-es-002":
            human["M2"] = 102.0
        filled.append({**s, "human_answer_1": f"{human[r['output_1_cell']]:g}",
                       "human_answer_2": f"{human[r['output_2_cell']]:g}"})  # fmt: skip
    labelled = tmp_path / "labelled.csv"
    with labelled.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(F.AUDIT_SHEET_FIELDS))
        w.writeheader()
        w.writerows(filled)
    audit = F.read_audit_labels(labelled, paths.key)
    assert (audit.a, audit.b) == ("M2", "M1")
    got = {x["item_id"]: (x["stratum"], x["correct_a"], x["correct_b"]) for x in audit.labels}
    assert got["mgsm-es-000"] == got["mgsm-es-001"] == ("discordant", 0, 1)
    assert got["mgsm-es-002"] == ("discordant", 0, 0)  # the extractor had M2 right
    assert all(v == ("concordant", 1, 1) for i, v in got.items() if int(i[-3:]) > 2)
    assert audit.extraction_disagreements == {"M2": 1, "M1": 0}
    assert audit.inclusion["concordant"]["population"] == 7
    # refusals: a key folder git does not ignore, the sheet's own folder, existing files
    with pytest.raises(ValueError, match="ignore"):
        F.export_eval_audit(
            joined, "M2", "M1", out_dir=tmp_path / "s3", key_dir=tmp_path / "k3",
            is_ignored=lambda _p: False,
        )  # fmt: skip
    with pytest.raises(ValueError, match="apart"):
        F.export_eval_audit(
            joined, "M2", "M1", out_dir=tmp_path / "s4", key_dir=tmp_path / "s4",
            is_ignored=lambda _p: True,
        )  # fmt: skip
    with pytest.raises(FileExistsError):
        F.export_eval_audit(
            joined, "M2", "M1", n_concordant=3, out_dir=tmp_path / "sheet",
            key_dir=tmp_path / "k5", is_ignored=lambda _p: True,
        )  # fmt: skip


def test_audit_corrected_difference_weights_strata():
    labels = [{"stratum": "discordant", "correct_a": a, "correct_b": b}
              for a, b in ((1, 0), (1, 0), (1, 0), (0, 1))]  # fmt: skip
    labels += [
        {"stratum": "concordant", "correct_a": 1, "correct_b": 1},
        {"stratum": "concordant", "correct_a": 0, "correct_b": 1},
    ]
    inclusion = {
        "discordant": {"population": 4, "sampled": 4},
        "concordant": {"population": 96, "sampled": 2},
    }
    est, (lo, hi) = F.audit_corrected_difference(labels, inclusion, n_resamples=2000, seed=0)
    # sum of the discordant differences (2) plus 96/2 times the sampled concordant sum (-1), over
    # the 100 paired items; the unweighted mean of the six labels would be 1/6
    assert math.isclose(est, (2 + 48 * -1) / 100)
    assert lo < est < hi
    # the concordant draw of 2 out of 96 widens the interval: a fully labelled concordant
    # stratum with the same mean is narrower
    full = labels[:4] + [
        {"stratum": "concordant", "correct_a": int(k % 2 == 0), "correct_b": 1} for k in range(96)
    ]
    inc_full = {
        "discordant": {"population": 4, "sampled": 4},
        "concordant": {"population": 96, "sampled": 96},
    }
    est_f, (lo_f, hi_f) = F.audit_corrected_difference(full, inc_full, n_resamples=2000, seed=0)
    assert math.isclose(est_f, est)
    assert hi_f - lo_f < hi - lo
    with pytest.raises(ValueError, match="concordant"):
        F.audit_corrected_difference(labels[:4], inclusion, n_resamples=10)
    with pytest.raises(ValueError, match="labels"):
        F.audit_corrected_difference(labels[:5], inclusion, n_resamples=10)


# --- FLORES+ -------------------------------------------------------------------------------------

LEX = fake_lexicon()
# (item, lang, source, reference, tokens)
FLORES_ITEMS = [
    ("flores-es-0000", "es", "The team won.", "El equipo ganó.",
     [("**Spanish", 0), (" sentence:**", 1), ("\n", 2), ("El", 3), (" equipo", 4), (" ga", 5),
      ("nó.", 5)]),
    ("flores-es-0001", "es", "The big house.", "La casa grande.",
     [("Spanish", 0), (" sentence:", 1), (" La", 2), (" casa", 3), (" grande.", 4)]),
    ("flores-es-0002", "es", "Water rises.", "El agua sube.",
     [("El", 0), (" agua", 1), (" su", 2), ("bió.", 2), ("\n", 3), ("\n", 3), ("**Expl", 4),
      ("anation:**", 5), (" la", 6), (" part", 7), ("ícul", 7)]),
    ("flores-en-0000", "en", "El equipo ganó.", "The team won.",
     [("The", 0), (" team", 1), (" won.", 2)]),
    ("flores-en-0001", "en", "La casa grande.", "The big house.",
     [("**English", 0), (" sentence:**", 1), ("\n", 2), ("The", 3), (" big", 4), (" hou", 5),
      ("ze.", 6)]),
]  # fmt: skip
FLORES_CELLS = {  # cell -> (model, run id, experiment of its items.csv)
    "c-m0": (M0, "fx-m0", "fx-a"),
    "c-m1": (M1, "fx-m1", "fx-b"),
}


def _flores_fixture(root: Path):
    """Two runs (M0, M1) over five FLORES+ items, the dataset file and the items.csv files the
    checkpoint-1 script reads, and the joined rows `ft_es.flores_rescore` reads."""
    records = []
    for item, lang, source, ref, _ in FLORES_ITEMS:
        label = "English sentence" if lang == "es" else "Spanish sentence"
        target = "Spanish sentence" if lang == "es" else "English sentence"
        records.append(
            {"id": item, "lang": lang, "text": f"{label}: {source}\n{target}:", "source": "fx",
             "license": "x", "author": "x", "reference": ref, "pair": item.replace(f"-{lang}", "")}
        )  # fmt: skip
    gated = root / "datasets" / "gated"
    gated.mkdir(parents=True)
    with (gated / "flores-plus-devtest-v1-main.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    refs = {r["id"]: r["reference"] for r in records}
    joined = []
    for cell, (model, run_id, exp) in FLORES_CELLS.items():
        manifest = make_manifest(run_id, model_key=model)
        results = []
        for k, (item, _lang, _src, _ref, tokens) in enumerate(FLORES_ITEMS):
            toks = list(tokens)
            stop = True
            if cell == "c-m1" and k == 2:
                toks = toks[:5]  # M1 stops at the cap inside its first line
                stop = False
            if cell == "c-m1" and k == 3:
                toks = [("The", 0), (" teem", 1), (" won.", 1)]
            results.append(make_result(toks, sample_id=item, stop=stop))
        write_run(root / "runs" / run_id, manifest, results)
        official = score_hypotheses(
            {r["sample_id"]: flores_text(r, manifest).hypothesis for r in results}, refs
        )
        stats = {x.item_id: list(x.chrf_stats) for x in official.rows}
        items_rows = []
        for r in results:
            nfe_decode = r["totals"]["nfe_decode"]
            items_rows.append(
                {"item_id": r["sample_id"], "setting": F.CORE_SETTING,
                 "chrf_stats": json.dumps(stats[r["sample_id"]]), "nfe_decode": nfe_decode,
                 "nfe_commit": 0, "bw_words": 0, "bw_non_word": 0, "bw_splice": 0,
                 "out_words": 0}
            )  # fmt: skip
            rec = next(x for x in records if x["id"] == r["sample_id"])
            joined.append(
                {"model": model, "setting": F.CORE_SETTING, "benchmark": "flores",
                 "lang": rec["lang"], "item_id": r["sample_id"], "run_id": run_id,
                 "chrf_stats": stats[r["sample_id"]], "nfe_decode": nfe_decode, "nfe_commit": 0,
                 "nfe_gen": nfe_decode, "stopped_by": r["stopped_by"],
                 "truncated": r["stopped_by"] == "length", "result": r, "manifest": manifest,
                 "record": rec}
            )  # fmt: skip
        out = root / "results" / exp / "items.csv"
        out.parent.mkdir(parents=True)
        with out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(items_rows[0]))
            w.writeheader()
            w.writerows(items_rows)
    return joined


class _Lid:
    def predict(self, text):
        return ("es", 1.0)


def _run_checkpoint1(root: Path, monkeypatch) -> list[dict]:
    """Run `reports/experiment_2_nemotron/checkpoint_1/flores_rescore.py`'s own `main()` on the
    fixture (its paths, cells, lid model and lexicon pointed at the fixture) and read its summary
    CSV."""
    import dllm_planners.metrics.broken_words_v2 as bw

    monkeypatch.setattr(sys, "path", [str(CP1), *sys.path])
    monkeypatch.delitem(sys.modules, "flores_extract", raising=False)
    monkeypatch.setattr(bw, "is_flores_item", bw.is_flores_item)  # main() reassigns it
    monkeypatch.setattr(bw, "get_lexicon", lambda: LEX)
    spec = importlib.util.spec_from_file_location("_cp1_flores_rescore", CP1 / "flores_rescore.py")
    fr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fr)
    monkeypatch.delitem(sys.modules, "flores_extract", raising=False)
    monkeypatch.setattr(fr, "ROOT", root)
    monkeypatch.setattr(fr, "OUT", root / "cp1-out")
    monkeypatch.setattr(fr, "N_RES", 50)
    monkeypatch.setattr(fr, "get_identifier", lambda: _Lid())
    monkeypatch.setattr(
        fr,
        "CELLS",
        {c: ("main", run, exp, F.CORE_SETTING, c) for c, (_m, run, exp) in FLORES_CELLS.items()},
    )
    monkeypatch.setattr(fr, "CONTRASTS", [("fixture", "c-m1", "c-m0")])
    monkeypatch.setattr(
        sys, "argv", ["flores_rescore.py", "--cp1-runs", str(root / "none"),
                      "--ref-results", str(root / "none")]
    )  # fmt: skip
    fr.main()
    with (root / "cp1-out" / "flores_rescore.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_flores_rescore_matches_checkpoint1_helper_on_fixture(tmp_path, monkeypatch, capsys):
    joined = _flores_fixture(tmp_path)
    expected = _run_checkpoint1(tmp_path, monkeypatch)
    capsys.readouterr()
    cell_of = {M0: "c-m0", M1: "c-m1"}
    got = F.flores_rescore(joined, cell_key=lambda r: cell_of[r["model"]], lexicon=LEX, **kw())
    assert len(got) == len(expected) == 4
    for want in expected:
        mine = next(r for r in got if (r["cell"], r["lang"]) == (want["cell"], want["lang"]))
        assert mine["n"] == int(want["n"])
        for kind in ("first_line", "after_label_line", "inline_label", "no_translation"):
            assert mine[f"n_{kind}"] == int(want[f"n_{kind}"]), kind
        assert mine["n_changed"] == int(want["n_changed"])
        assert mine["n_span_cut"] == int(want["n_span_cut"])
        for col in ("chrf_official", "chrf_extracted", "wb_official", "wb_extracted",
                    "fpw_extracted"):  # fmt: skip
            assert f"{mine[col]:.4f}" == want[col], (want["cell"], want["lang"], col)
        assert mine["words_extracted"] == int(want["words_extracted"])
    # the fixture exercises what the comparison is about
    m1_es = next(r for r in got if (r["cell"], r["lang"]) == ("c-m1", "es"))
    assert m1_es["n_cap_hits"] == 1 and m1_es["n_span_cut"] == 1
    assert m1_es["n_after_label_line"] == 1 and m1_es["n_inline_label"] == 1
    assert any(r["wb_extracted"] > 0 for r in got)
    assert m1_es["chrf_extracted_ci_lo"] <= m1_es["chrf_extracted"] <= m1_es["chrf_extracted_ci_hi"]


def test_flores_extract_shim_still_importable(capsys):
    from dllm_planners.scoring import flores_extract as moved

    spec = importlib.util.spec_from_file_location("_cp1_flores_extract", CP1 / "flores_extract.py")
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    assert shim.extract is moved.extract and shim.clean is moved.clean
    assert shim.Extract is moved.Extract and shim._CASES is moved._CASES
    shim._selfcheck()
    assert "self-checks passed" in capsys.readouterr().out
    got = moved.extract("**Spanish sentence:**\nHoy tenemos ratones.")
    assert (got.kind, got.text) == ("after_label_line", "Hoy tenemos ratones.")


# --- CLI -----------------------------------------------------------------------------------------


def _load_script():
    spec = importlib.util.spec_from_file_location("_ft_report", ROOT / "scripts" / "ft_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _default_cells():
    return [  # (model, setting, accuracy pattern, tpf, adapter)
        (M0, F.CORE_SETTING, 0, 2.0, None),
        (M1, F.CORE_SETTING, 0, 2.2, None),
        (M2, F.CORE_SETTING, 1, 2.6, None),
        (f"{M1}-p50", F.CORE_SETTING, 0, 2.1, "art/ft/m1/ckpt-p50"),
        (M1, f"{F.CORE_SETTING}-cs1.15", 0, 2.4, None),
    ]


def _mgsm_fixture(root: Path, *, lang: str = "es", cells=None, drop=None, tag: str = "") -> Path:
    """MGSM (`lang`): runs of M0, M1, M2, the E7 checkpoint M1-p50 (adapter with step.json and a
    training log) and the D2 cell M1 at conf_scale 1.15, over 12 items, and their items.csv.
    `cells` replaces that list; `drop` = (cell index, item index) leaves one row out; `tag` lets
    a second fixture (another language) share the root."""
    from dllm_planners.analysis.items import RESULTS_COLUMNS_V0, write_items_csv
    from dllm_planners.data.io import read_dataset

    ds_dir = root / "datasets"
    ds_dir.mkdir(exist_ok=True)
    ds_path = ds_dir / f"mgsm-cot-0shot-v1-fx{tag}.jsonl"
    ids = [f"mgsm-{lang}-{k:03d}" for k in range(12)]
    with ds_path.open("w", encoding="utf-8") as fh:
        for k, i in enumerate(ids):
            rec = {"id": i, "lang": lang, "text": f"Pregunta {k}", "source": "fx",
                   "license": "x", "author": "x", "answer": str(k)}  # fmt: skip
            fh.write(json.dumps(rec) + "\n")
    _, ds_sha = read_dataset(ds_path)
    ckpt = root / "art" / "ft" / "m1" / "ckpt-p50"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "step.json").write_text(json.dumps({"step": 2, "horizon": 4}), "utf-8")
    (ckpt.parent / "log.jsonl").write_text(
        "".join(json.dumps({"kind": "train", "step": s, "tokens": 1000 * s}) + "\n"
                for s in (1, 2, 3)),
        "utf-8",
    )  # fmt: skip
    cells = _default_cells() if cells is None else cells
    rows = []
    for c, (model, setting, pattern, tpf, adapter) in enumerate(cells):
        run_id = f"fx{tag}-{c}"
        manifest = make_manifest(
            run_id, model_key=model,
            experiment={"name": "fx", "cell_id": f"c{c}", "spec_sha": "s"},
        )  # fmt: skip
        if adapter:
            manifest["model"]["adapter"] = {"path": adapter, "fingerprint": "f" * 64,
                                            "scope": "bidirectional", "step": 2}  # fmt: skip
        results = []
        for k, i in enumerate(ids):
            correct = 1.0 if (k % 3 or (pattern and k == 3)) else 0.0
            if pattern and k == 4:
                correct = 0.0
            answer = float(k) if correct else float(k + 100)
            res = make_result([("La", 0), (" respuesta", 1), (f" {answer:g}.", 2)], sample_id=i)
            results.append(res)
            if drop == (c, k):
                continue
            row = dict.fromkeys(RESULTS_COLUMNS_V0)
            row.update(
                schema_version="items/0", experiment="fx", spec_sha="s", cell_id=f"c{c}",
                run_id=run_id, model=model, setting=setting, seed=0, dataset=ds_path.stem,
                dataset_sha=ds_sha, benchmark="mgsm", item_id=i, pair=i, lang=lang,
                gold_answer=str(k), mgsm_final_answer=answer, mgsm_final_correct=correct,
                quality_primary=correct, n_content=4, nfe_total=3, nfe_gen=2, out_words=3,
                bw_broken=0, bw_words=3, truncated=False, stopped_by="stop_token",
                tpf_content=tpf + 0.01 * k,
            )  # fmt: skip
            rows.append(row)
        write_run(root / "runs" / run_id, manifest, results)
    return write_items_csv(root / "results" / f"fx{tag}" / "items.csv", rows)


def test_ft_report_cli_writes_tables_audit_and_corrected_q2(tmp_path, monkeypatch, capsys):
    items = _mgsm_fixture(tmp_path)
    script = _load_script()
    monkeypatch.setattr(F, "git_ignored", lambda _p: True)
    common = ["--items", str(items), "--runs-dir", str(tmp_path / "runs"),
              "--datasets-dir", str(tmp_path / "datasets"), "--artifacts-root", str(tmp_path),
              "--n-resamples", "100"]  # fmt: skip
    out = tmp_path / "out"
    assert script.main([*common, "--out-dir", str(out), "--audit-out", str(tmp_path / "audit"),
                        "--audit-key-dir", str(tmp_path / "audit-key")]) == 0  # fmt: skip
    capsys.readouterr()
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert manifest["seed"] == 0 and manifest["n_resamples"] == 100 and manifest["delta"] == 0.05
    assert manifest["inputs"]["items"][0]["sha256"] == script._sha256(items)
    assert {"sha", "dirty"} <= set(manifest["git"])
    for name in ("side_by_side", "differences", "empty_outputs", "agreement", "e7", "d2"):
        assert (out / f"mgsm-es_{name}.csv").is_file(), name
    e7 = read_csv(out / "mgsm-es_e7.csv")
    p50 = [r for r in e7 if r["cell"] == "M1-p50"]
    assert p50 and {r["tokens_seen"] for r in p50} == {"3000"} and p50[0]["horizon"] == "4"
    q2 = read_csv(out / "q2.csv")[0]
    assert q2["verdict"] in F.Q2_VERDICTS and float(q2["tpf_ci_lo"]) > 0
    assert q2["unpaired_m1"] == q2["unpaired_m2"] == "0"
    # label the sheet with what the extractor read: the corrected difference is then the
    # automatic one, and the corrected verdict sits next to the automatic verdict
    key_path = tmp_path / "audit-key" / F.AUDIT_KEY_NAME
    key = {r["row_id"]: r for r in read_csv(key_path)}
    sheet = read_csv(tmp_path / "audit" / "sheet.csv")
    for s in sheet:
        s["human_answer_1"] = key[s["row_id"]]["auto_answer_1"]
        s["human_answer_2"] = key[s["row_id"]]["auto_answer_2"]
    labelled = tmp_path / "labelled.csv"
    with labelled.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(F.AUDIT_SHEET_FIELDS))
        w.writeheader()
        w.writerows(sheet)
    out2 = tmp_path / "out2"
    assert script.main([*common, "--out-dir", str(out2), "--audit-labels", str(labelled),
                        "--audit-key", str(key_path)]) == 0  # fmt: skip
    capsys.readouterr()
    q2c = read_csv(out2 / "q2.csv")[0]
    assert math.isclose(float(q2c["acc_difference_human_corrected"]), float(q2c["acc_difference"]))
    assert q2c["verdict_human_corrected"] in F.Q2_VERDICTS
    assert q2c["extraction_disagreements_m1"] == q2c["extraction_disagreements_m2"] == "0"


# --- fix round 1 ---------------------------------------------------------------------------------


def test_audit_interval_keeps_the_audit_width_when_no_concordant_label_flips():
    # 200 items: 20 only M2 right, 10 only M1 right, 170 both right; the audit confirms the 30
    # discordant items and finds no flip among the 20 sampled concordant ones
    items = [f"i{k:03d}" for k in range(200)]
    rows = []
    for k, i in enumerate(items):
        m2, m1 = (1.0, 0.0) if k < 20 else (0.0, 1.0) if k < 30 else (1.0, 1.0)
        rows += [row(M2, i, mgsm_final_correct=m2), row(M1, i, mgsm_final_correct=m1)]
    auto = F.differences(rows, [("M2", "M1")], ["accuracy"], n_resamples=2000, seed=0)[0]
    labels = [{"stratum": "discordant", "correct_a": 1, "correct_b": 0}] * 20
    labels += [{"stratum": "discordant", "correct_a": 0, "correct_b": 1}] * 10
    labels += [{"stratum": "concordant", "correct_a": 1, "correct_b": 1}] * 20
    inclusion = {
        "discordant": {"population": 30, "sampled": 30},
        "concordant": {"population": 170, "sampled": 20},
    }
    est, (lo, hi) = F.audit_corrected_difference(labels, inclusion, n_resamples=2000, seed=0)
    assert math.isclose(est, auto["difference"]) and math.isclose(est, 0.05)
    # 0 flips in 20 do not rule out flips among the other 150 concordant items: the corrected
    # interval must be clearly wider than the automatic one, not about equal to it
    assert hi - lo > 1.4 * (auto["ci_hi"] - auto["ci_lo"])
    assert lo < auto["ci_lo"] and hi > auto["ci_hi"]


def _fill_sheet(paths, out: Path) -> Path:
    """The sheet labelled with what the extractor read (`none` where it read nothing)."""
    key = {r["row_id"]: r for r in read_csv(paths.key)}
    sheet = read_csv(paths.sheet)
    for s in sheet:
        for slot in ("1", "2"):
            s[f"human_answer_{slot}"] = key[s["row_id"]][f"auto_answer_{slot}"] or "none"
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(F.AUDIT_SHEET_FIELDS))
        w.writeheader()
        w.writerows(sheet)
    return out


def test_stale_audit_key_is_refused(tmp_path):
    joined = _audit_joined()
    inputs = [{"path": "items.csv", "sha256": "s1"}]
    paths = F.export_eval_audit(
        joined, "M2", "M1", n_concordant=3, out_dir=tmp_path / "s", key_dir=tmp_path / "k",
        is_ignored=lambda _p: True, inputs=inputs,
    )  # fmt: skip
    meta = json.loads(paths.inclusion.read_text("utf-8"))
    assert meta["discordant_items"] == ["mgsm-es-000", "mgsm-es-001", "mgsm-es-002"]
    assert meta["run_ids"] == {"M2": [f"run-{M2}"], "M1": [f"run-{M1}"]}
    assert meta["inputs"] == inputs
    audit = F.read_audit_labels(_fill_sheet(paths, tmp_path / "l.csv"), paths.key)
    F.check_audit_key(audit, joined, inputs=inputs)  # its own rows: accepted
    # another evaluation over the same 10 items (same count, same strata sizes): refused
    other_run = [{**r, "run_id": r["run_id"] + "-v2"} for r in joined]
    with pytest.raises(ValueError, match="runs"):
        F.check_audit_key(audit, other_run, inputs=inputs)
    with pytest.raises(ValueError, match="sha256"):
        F.check_audit_key(audit, joined, inputs=[{"path": "items.csv", "sha256": "s2"}])
    flipped = [
        {**r, "mgsm_final_correct": 0.0} if (r["item_id"], r["model"]) == ("mgsm-es-005", M2) else r
        for r in joined
    ]
    with pytest.raises(ValueError, match="discordant"):
        F.check_audit_key(audit, flipped, inputs=inputs)
    # a sampled concordant item now wrong in both arms: same discordant set, other key row
    drawn = next(r["item_id"] for r in read_csv(paths.key) if r["stratum"] == "concordant")
    both = [{**r, "mgsm_final_correct": 0.0} if r["item_id"] == drawn else r for r in joined]
    with pytest.raises(ValueError, match="automatic correctness"):
        F.check_audit_key(audit, both, inputs=inputs)


def test_audit_sheet_from_another_export_of_the_same_size_is_refused(tmp_path):
    # Row ids restart at r000 in every export: another seed gives a sheet of the same size and
    # the same ids, so only the per-row digest tells whose key a labelled sheet belongs to.
    joined = _audit_joined()
    first = F.export_eval_audit(
        joined, "M2", "M1", n_concordant=3, seed=0, out_dir=tmp_path / "s1",
        key_dir=tmp_path / "k1", is_ignored=lambda _p: True,
    )  # fmt: skip
    other = F.export_eval_audit(
        joined, "M2", "M1", n_concordant=3, seed=7, out_dir=tmp_path / "s2",
        key_dir=tmp_path / "k2", is_ignored=lambda _p: True,
    )  # fmt: skip
    first_ids = [r["row_id"] for r in read_csv(first.sheet)]
    assert first_ids == [r["row_id"] for r in read_csv(other.sheet)]  # same size, same ids
    assert read_csv(first.sheet) != read_csv(other.sheet)  # but other rows or arm order
    labelled = _fill_sheet(other, tmp_path / "l_other.csv")
    F.read_audit_labels(labelled, other.key)  # its own key accepts it
    with pytest.raises(ValueError, match="another export"):
        F.read_audit_labels(labelled, first.key)
    # a spreadsheet round trip that only changes whitespace is accepted
    rows = read_csv(labelled)
    for r in rows:
        r["output_1"] = r["output_1"].replace(" ", "  ") + " \r\n"
    spaced = tmp_path / "l_spaced.csv"
    with spaced.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(F.AUDIT_SHEET_FIELDS))
        w.writeheader()
        w.writerows(rows)
    F.read_audit_labels(spaced, other.key)


def test_audit_duplicate_row_ids_are_refused(tmp_path):
    paths = F.export_eval_audit(
        _audit_joined(), "M2", "M1", n_concordant=3, out_dir=tmp_path / "s",
        key_dir=tmp_path / "k", is_ignored=lambda _p: True,
    )  # fmt: skip
    labelled = _fill_sheet(paths, tmp_path / "l.csv")
    rows = read_csv(labelled)
    dup_sheet = tmp_path / "dup_sheet.csv"
    with dup_sheet.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(F.AUDIT_SHEET_FIELDS))
        w.writeheader()
        w.writerows(rows + [rows[0]])
    with pytest.raises(ValueError, match="repeats row ids"):
        F.read_audit_labels(dup_sheet, paths.key)
    key_rows = read_csv(paths.key)
    key_dir = tmp_path / "kdup"
    key_dir.mkdir()
    (key_dir / F.AUDIT_INCLUSION_NAME).write_text(paths.inclusion.read_text("utf-8"), "utf-8")
    with (key_dir / F.AUDIT_KEY_NAME).open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(F.AUDIT_KEY_FIELDS))
        w.writeheader()
        w.writerows(key_rows + [key_rows[0]])
    with pytest.raises(ValueError, match="repeats row ids"):
        F.read_audit_labels(labelled, key_dir / F.AUDIT_KEY_NAME)


def test_human_answer_parser_refuses_ambiguous_number_formats():
    where = "row r007 output 1"
    assert F._human_answer("1600", where) == 1600.0
    assert F._human_answer(" 3.5 ", where) == 3.5
    assert F._human_answer("-2", where) == -2.0
    assert F._human_answer("None", where) is None
    for bad in ("1.600", "1,600", "12.345.678", "1.600,5", "1,600.5"):
        with pytest.raises(ValueError, match=r"row r007 output 1: .*ambiguous"):
            F._human_answer(bad, where)
    for bad in ("3,5", "1e3", "3 500", "$40", "40 pesos"):
        with pytest.raises(ValueError, match=r"row r007 output 1: .*digits only"):
            F._human_answer(bad, where)
    assert "1600" in F.AUDIT_INSTRUCTIONS and "not 1.600" in F.AUDIT_INSTRUCTIONS


def test_q3_forgetting_rule_and_detection_limit():
    items = [f"mgsm-en-{k:03d}" for k in range(10)]

    def en(model, i, correct, ids):
        r = row(model, i, lang="en", mgsm_final_correct=correct, mgsm_final_answer=5.0)
        return {**r, "output_ids": ids, "stop_ids": [11]}

    rows = [en(M0, i, 1.0, [1, 11]) for i in items]
    rows += [en(M1, i, 0.95, [1, 11]) for i in items]  # the boundary, in floating point
    rows += [en(M2, i, 0.94, [2, 11]) for i in items]
    out = {r["comparison"]: r for r in F.q3(rows, **kw())}
    m1, m2 = out["M1 - M0"], out["M2 - M0"]
    assert m1["verdict"] == "no_detectable_forgetting" and math.isclose(m1["lower_bound"], -0.05)
    assert m2["verdict"] == "forgetting_not_ruled_out"
    assert m1["identical_output_ids_rate"] == 1.0 and m2["identical_output_ids_rate"] == 0.0
    assert m1["same_answer_rate"] == 1.0
    assert m1["worsened"] == 10 and m1["improved"] == 0
    # the detection limit is the half-width of the paired CI
    mixed = [en(M0, i, float(k % 2), [1, 11]) for k, i in enumerate(items)]
    mixed += [en(M1, i, float(k % 3 == 0), [1, 11]) for k, i in enumerate(items)]
    m = F.q3(mixed, arms=("M1",), **kw())[0]
    assert m["detection_limit"] > 0
    assert math.isclose(m["detection_limit"], (m["acc_ci_hi"] - m["acc_ci_lo"]) / 2)
    assert F.q3(rows[:10], arms=("M2",), **kw())[0]["verdict"] == "undefined"
    assert F.q3_verdict((float("nan"), 0.1)) == "undefined"
    assert F.q3_verdict((-0.05, 0.1)) == "no_detectable_forgetting"
    assert F.q3_verdict((-0.0500001, 0.1)) == "forgetting_not_ruled_out"


def _run_cli(tmp_path, capsys, monkeypatch, **fixture) -> tuple[int, str, Path]:
    items = _mgsm_fixture(tmp_path, **fixture)
    script = _load_script()
    monkeypatch.setattr(F, "git_ignored", lambda _p: True)
    out = tmp_path / "out"
    code = script.main(
        ["--items", str(items), "--runs-dir", str(tmp_path / "runs"), "--datasets-dir",
         str(tmp_path / "datasets"), "--artifacts-root", str(tmp_path), "--n-resamples", "50",
         "--out-dir", str(out)]
    )  # fmt: skip
    return code, capsys.readouterr().err, out


def test_ft_report_cli_writes_q3_for_mgsm_en(tmp_path, capsys, monkeypatch):
    code, _err, out = _run_cli(tmp_path, capsys, monkeypatch, lang="en")
    assert code == 0
    q3 = read_csv(out / "mgsm-en_q3.csv")
    assert [r["comparison"] for r in q3] == ["M1 - M0", "M2 - M0"]
    assert all(r["verdict"] in F.Q3_VERDICTS and r["detection_limit"] for r in q3)
    assert not (out / "q2.csv").exists()


def test_ft_report_cli_refuses_an_unrecognised_setting(tmp_path, capsys, monkeypatch):
    cells = _default_cells()
    cells[2] = (M2, f"{F.CORE_SETTING}-lb", 1, 2.6, None)
    code, err, out = _run_cli(tmp_path, capsys, monkeypatch, cells=cells)
    assert code == 1 and "unrecognised setting 'ptau0.9-b32-lb'" in err
    assert not out.exists()


def test_ft_report_cli_refuses_mgsm_es_without_m2(tmp_path, capsys, monkeypatch):
    cells = [c for c in _default_cells() if c[0] != M2]
    code, err, out = _run_cli(tmp_path, capsys, monkeypatch, cells=cells)
    assert code == 1 and "mgsm-es is incomplete (no M2 cell)" in err and not out.exists()


def test_ft_report_cli_refuses_mgsm_en_without_m1(tmp_path, capsys, monkeypatch):
    cells = [c for c in _default_cells() if c[0] not in (M1, f"{M1}-p50")]
    code, err, out = _run_cli(tmp_path, capsys, monkeypatch, lang="en", cells=cells)
    assert code == 1 and "mgsm-en is incomplete (no M1 cell)" in err and not out.exists()


def test_ft_report_cli_refuses_cells_over_different_items(tmp_path, capsys, monkeypatch):
    code, err, out = _run_cli(tmp_path, capsys, monkeypatch, drop=(2, 5))
    assert code == 1 and "mgsm-es: cells cover different item sets" in err
    assert not out.exists()


def _two_language_cli(tmp_path, monkeypatch, *, en_cells, es_cells=None):
    es = _mgsm_fixture(tmp_path, lang="es", cells=es_cells)
    en = _mgsm_fixture(tmp_path, lang="en", cells=en_cells, tag="-en")
    monkeypatch.setattr(F, "git_ignored", lambda _p: True)
    out = tmp_path / "out"
    code = _load_script().main(
        ["--items", str(es), str(en), "--runs-dir", str(tmp_path / "runs"), "--datasets-dir",
         str(tmp_path / "datasets"), "--artifacts-root", str(tmp_path), "--n-resamples", "50",
         "--out-dir", str(out)]
    )  # fmt: skip
    return code, out


def test_ft_report_writes_complete_spanish_when_english_has_only_m0(tmp_path, capsys, monkeypatch):
    """The worker's budget ran out after every Spanish cell with only English M0 done: the Spanish
    Q2 (checkpoint 1) is still written, the English group is listed as incomplete."""
    en_m0 = [c for c in _default_cells() if c[0] == M0]
    code, out = _two_language_cli(tmp_path, monkeypatch, en_cells=en_m0)
    err = capsys.readouterr().err
    assert code == 0, err
    assert "warning: mgsm-en is incomplete (no M1, M2 cell)" in err
    assert read_csv(out / "q2.csv")[0]["verdict"] in F.Q2_VERDICTS
    assert (out / "mgsm-es_side_by_side.csv").is_file()
    assert not list(out.glob("mgsm-en_*"))
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert manifest["incomplete_groups"] == [
        {
            "benchmark": "mgsm",
            "lang": "en",
            "group": "mgsm-en",
            "missing_arms": ["M1", "M2"],
            "tables": "none",
        }
    ]
    assert all(not o.startswith("mgsm-en") for o in manifest["outputs"])


def test_ft_report_exits_1_when_the_spanish_core_is_incomplete_but_writes_english(
    tmp_path, capsys, monkeypatch
):
    es_cells = [c for c in _default_cells() if c[0] != M2]
    code, out = _two_language_cli(
        tmp_path, monkeypatch, en_cells=_default_cells(), es_cells=es_cells
    )
    err = capsys.readouterr().err
    assert code == 1 and "mgsm-es is incomplete (no M2 cell)" in err
    assert (out / "mgsm-en_q3.csv").is_file() and not (out / "q2.csv").exists()
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert [g["group"] for g in manifest["incomplete_groups"]] == ["mgsm-es"]


def test_ft_report_refuses_an_adapter_replaced_under_the_same_model_key(
    tmp_path, capsys, monkeypatch
):
    """Checkpoint 3 pools its tau sweep with checkpoint 1's rows: two adapter fingerprints under
    one model key must be refused, not grouped as one model."""
    cells = [*_default_cells(), (f"{M1}-p50", f"{F.CORE_SETTING}", 0, 2.1, "art/ft/m1/ckpt-p50")]
    items = _mgsm_fixture(tmp_path, cells=cells)
    manifest_path = tmp_path / "runs" / "fx-5" / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["model"]["adapter"]["fingerprint"] = "a" * 64
    manifest_path.write_text(json.dumps(manifest), "utf-8")
    monkeypatch.setattr(F, "git_ignored", lambda _p: True)
    out = tmp_path / "out"
    code = _load_script().main(
        ["--items", str(items), "--runs-dir", str(tmp_path / "runs"), "--datasets-dir",
         str(tmp_path / "datasets"), "--artifacts-root", str(tmp_path), "--n-resamples", "50",
         "--out-dir", str(out)]
    )  # fmt: skip
    err = capsys.readouterr().err
    assert code == 1 and "refused:" in err and f"{M1}-p50" in err and "fingerprint" in err
    assert not out.exists()
    # a different base revision under one key is refused too
    manifest["model"]["adapter"]["fingerprint"] = "f" * 64
    manifest["model"]["revision"] = "other-rev"
    manifest_path.write_text(json.dumps(manifest), "utf-8")
    code = _load_script().main(
        ["--items", str(items), "--runs-dir", str(tmp_path / "runs"), "--datasets-dir",
         str(tmp_path / "datasets"), "--artifacts-root", str(tmp_path), "--n-resamples", "50",
         "--out-dir", str(out)]
    )  # fmt: skip
    assert code == 1 and "revision" in capsys.readouterr().err


def test_ft_report_refuses_a_stale_items_csv_over_a_regenerated_run(tmp_path, capsys, monkeypatch):
    """Replacing an adapter changes the cell id: an items.csv from the old cell joined to a run
    directory regenerated under the same run id must not pass on the new manifest."""
    items = _mgsm_fixture(tmp_path)
    manifest_path = tmp_path / "runs" / "fx-2" / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    assert manifest["experiment"]["cell_id"] == "c2"
    manifest["experiment"]["cell_id"] = "c2-regenerated"
    manifest_path.write_text(json.dumps(manifest), "utf-8")
    monkeypatch.setattr(F, "git_ignored", lambda _p: True)
    out = tmp_path / "out"
    code = _load_script().main(
        ["--items", str(items), "--runs-dir", str(tmp_path / "runs"), "--datasets-dir",
         str(tmp_path / "datasets"), "--artifacts-root", str(tmp_path), "--n-resamples", "50",
         "--out-dir", str(out)]
    )  # fmt: skip
    err = capsys.readouterr().err
    assert code == 1 and "refused:" in err and "fx-2" in err
    assert "'c2'" in err and "'c2-regenerated'" in err
    assert not out.exists()
    # a manifest without an experiment block cannot vouch for the row either
    del manifest["experiment"]
    manifest_path.write_text(json.dumps(manifest), "utf-8")
    code = _load_script().main(
        ["--items", str(items), "--runs-dir", str(tmp_path / "runs"), "--datasets-dir",
         str(tmp_path / "datasets"), "--artifacts-root", str(tmp_path), "--n-resamples", "50",
         "--out-dir", str(out)]
    )  # fmt: skip
    assert code == 1 and "None" in capsys.readouterr().err


def _flores_cli_fixture(root: Path, arms: tuple[str, ...]) -> Path:
    """Runs of `arms` over the FLORES_ITEMS and their items.csv, for the CLI (FLORES+ group)."""
    from dllm_planners.analysis.items import RESULTS_COLUMNS_V0, write_items_csv
    from dllm_planners.data.io import read_dataset

    records = []
    for item, lang, source, ref, _ in FLORES_ITEMS:
        label = "English sentence" if lang == "es" else "Spanish sentence"
        target = "Spanish sentence" if lang == "es" else "English sentence"
        records.append(
            {"id": item, "lang": lang, "text": f"{label}: {source}\n{target}:", "source": "fx",
             "license": "x", "author": "x", "reference": ref, "pair": item.replace(f"-{lang}", "")}
        )  # fmt: skip
    ds_path = root / "datasets" / "gated" / "flores-plus-devtest-v1-main.jsonl"
    ds_path.parent.mkdir(parents=True)
    with ds_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    _, ds_sha = read_dataset(ds_path)
    refs = {r["id"]: r["reference"] for r in records}
    rows = []
    for c, arm in enumerate(arms):
        model, run_id = F.ARM_MODELS[arm], f"fl-{arm}"
        manifest = make_manifest(
            run_id, model_key=model, experiment={"name": "fl", "cell_id": f"c{c}", "spec_sha": "s"}
        )
        results = [make_result(list(t), sample_id=i) for i, _l, _s, _r, t in FLORES_ITEMS]
        write_run(root / "runs" / run_id, manifest, results)
        official = score_hypotheses(
            {r["sample_id"]: flores_text(r, manifest).hypothesis for r in results}, refs
        )
        stats = {x.item_id: list(x.chrf_stats) for x in official.rows}
        for k, r in enumerate(results):
            row_ = dict.fromkeys(RESULTS_COLUMNS_V0)
            row_.update(
                schema_version="items/0", experiment="fl", spec_sha="s", cell_id=f"c{c}",
                run_id=run_id, model=model, setting=F.CORE_SETTING, seed=0,
                dataset=ds_path.stem, dataset_sha=ds_sha, benchmark="flores",
                item_id=r["sample_id"], pair=FLORES_ITEMS[k][0].rsplit("-", 1)[0],
                lang=FLORES_ITEMS[k][1], chrf_stats=stats[r["sample_id"]], n_content=7,
                nfe_total=4, nfe_gen=3, out_words=4, bw_broken=0, bw_words=4, truncated=False,
                stopped_by="stop_token", tpf_content=2.0 + 0.1 * c + 0.01 * k,
            )  # fmt: skip
            rows.append(row_)
    return write_items_csv(root / "results" / "fl" / "items.csv", rows)


def test_ft_report_flores_with_only_m0_and_m1_reports_the_arms_it_has(
    tmp_path, capsys, monkeypatch
):
    """The budget cut M2 in checkpoint 2: FLORES+ M0 and M1 keep their side-by-side table and the
    M1 - M0 difference; M2 is recorded as missing and the run still exits 0 (no MGSM-es)."""
    items = _flores_cli_fixture(tmp_path, ("M0", "M1"))
    script = _load_script()
    for name in ("flores_items", "flores_rescore", "flores_differences"):
        monkeypatch.setattr(F, name, lambda *a, **k: [])  # the dictionary-based rescore
    out = tmp_path / "out"
    code = script.main(
        ["--items", str(items), "--runs-dir", str(tmp_path / "runs"), "--datasets-dir",
         str(tmp_path / "datasets"), "--artifacts-root", str(tmp_path), "--n-resamples", "50",
         "--out-dir", str(out)]
    )  # fmt: skip
    err = capsys.readouterr().err
    assert code == 0, err
    assert "warning: flores-es is incomplete (no M2 cell)" in err
    assert (out / "flores-es_side_by_side.csv").is_file()
    diffs = read_csv(out / "flores-es_differences.csv")
    assert {r["comparison"] for r in diffs} == {"M1 - M0"}
    side = read_csv(out / "flores-es_side_by_side.csv")
    assert "M0_n" in side[0] and "M1_n" in side[0] and "M2_n" not in side[0]
    assert "chrf" in {r["metric"] for r in side}
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert {g["group"] for g in manifest["incomplete_groups"]} == {"flores-es", "flores-en"}
    assert all(g["missing_arms"] == ["M2"] and g["tables"] == "partial"
               for g in manifest["incomplete_groups"])  # fmt: skip
    assert manifest["exit_ok"] is True


@pytest.mark.parametrize("delta", [5, 5.0, 1.0, 0.0, -0.05, 1e9])
def test_delta_outside_zero_one_is_refused(delta, tmp_path, capsys):
    """delta is a proportion: `--delta 5` (meant as 5 pp) would read every loss as within margin."""
    with pytest.raises(ValueError, match="proportion"):
        F.q2_verdict((0.1, 0.3), (-0.5, 0.02), delta)
    with pytest.raises(ValueError, match="proportion"):
        F.q3_verdict((-0.5, 0.1), delta)
    with pytest.raises(SystemExit) as err:
        _load_script().main(
            ["--items", "x.csv", "--runs-dir", str(tmp_path), "--out-dir", str(tmp_path / "o"),
             "--delta", str(delta)]
        )  # fmt: skip
    assert err.value.code == 2
    assert "proportion" in capsys.readouterr().err
    assert F.q2_verdict((0.1, 0.3), (-0.05, 0.02), 0.05) == "more_tpf_quality_within_margin"
