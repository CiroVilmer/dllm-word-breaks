"""Gate statistics (analysis/ar_gate.py) and `scripts/ar_gate.py compare` on fake run dirs."""

import json
import math

import pytest

from dllm_planners.analysis.ar_gate import (
    binom_cdf,
    by_language,
    clopper_pearson_upper,
    decide,
    discordance,
    first_divergence,
    mcnemar,
    mcnemar_exact,
)


def test_binom_cdf_small_cases():
    assert binom_cdf(0, 3, 0.5) == pytest.approx(0.125)
    assert binom_cdf(1, 3, 0.5) == pytest.approx(0.5)
    assert binom_cdf(3, 3, 0.5) == 1.0 and binom_cdf(-1, 3, 0.5) == 0.0


def test_clopper_pearson_upper_known_values():
    # k = 0: the bound solves (1 - p)^n = alpha
    assert clopper_pearson_upper(0, 10) == pytest.approx(1 - 0.05 ** (1 / 10), abs=1e-9)
    assert clopper_pearson_upper(0, 400) == pytest.approx(1 - 0.05 ** (1 / 400), abs=1e-9)
    assert clopper_pearson_upper(10, 10) == 1.0
    up = clopper_pearson_upper(3, 50)
    assert binom_cdf(3, 50, up) == pytest.approx(0.05, abs=1e-9)
    with pytest.raises(ValueError):
        clopper_pearson_upper(1, 0)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(2 * 0.5**5)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) / 2**10)


def test_first_divergence():
    assert first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence([1, 2, 3], [1, 5, 3]) == 1
    assert first_divergence([1, 2], [1, 2, 3]) == 2


def test_discordance_and_decision():
    a = {f"x-es-{i}": [1, 2, 3] for i in range(100)}
    b = dict(a)
    b["x-es-0"] = [1, 9]
    b["x-es-1"] = [7]
    d = discordance(a, b)
    assert (d.n, d.discordant, d.first_divergence) == (100, 2, [0, 1])
    upper = clopper_pearson_upper(2, 100)
    assert decide(d, None, margin=upper + 1e-9).accept
    assert not decide(d, None, margin=upper - 1e-6).accept
    rep = discordance(a, {**a, "x-es-5": [0]})
    assert decide(d, rep, margin=upper - 0.01 + 1e-9).accept  # the floor of 1 % helps
    scores = mcnemar(
        {k: 1 for k in a},
        {k: 0 if k.endswith(("-0", "-1", "-2", "-3", "-4", "-5", "-6")) else 1 for k in a},
    )
    assert scores.losses == 7 and scores.wins == 0 and scores.p_value < 0.05
    assert not decide(d, None, margin=0.5, scores=scores).accept  # a direction: rejected
    with pytest.raises(ValueError):
        decide(d, None, margin=1.0)


def test_by_language():
    groups = by_language(["m-es-1", "m-en-2", "z"], None)
    assert groups == {"es": ["m-es-1"], "en": ["m-en-2"], "all": ["z"]}
    assert by_language(["z"], {"z": "es"}) == {"es": ["z"]}


def fake_run(root, name, outputs):
    run = root / name
    (run / "samples").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"model": {"stop_ids": [9]}}), "utf-8")
    for sid, ids in outputs.items():
        (run / "samples" / sid).mkdir()
        body = {"sample_id": sid, "output_ids": ids}
        (run / "samples" / sid / "result.json").write_text(json.dumps(body), "utf-8")
    return run


def test_compare_cli(tmp_path, capsys):
    cli = load_cli("ar_gate_cli")
    base = {f"m-{lang}-{i:03d}": [1, 2, 3] for lang in ("es", "en") for i in range(200)}
    cand = {**base, "m-es-000": [1, 4]}
    fake_run(tmp_path, "a", base)
    fake_run(tmp_path, "b", cand)
    out = tmp_path / "gate.json"
    args = [
        "compare",
        "--a",
        "a",
        "--b",
        "b",
        "--margin",
        "0.03",
        "--runs-dir",
        str(tmp_path),
        "--out",
        str(out),
    ]
    assert cli.main(args) == 0
    report = json.loads(out.read_text("utf-8"))
    assert report["pooled"]["discordant"] == 1 and report["decision"]["accept"]
    assert report["by_language"]["es"]["discordant"] == 1
    assert report["by_language"]["en"]["discordant"] == 0
    assert math.isclose(report["decision"]["d_ab_upper"], clopper_pearson_upper(1, 400))
    assert "ACCEPT" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["compare", "--a", "a", "--b", "b", "--runs-dir", str(tmp_path)])  # no margin


def load_cli(name):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[2] / "scripts" / "ar_gate.py"
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


REV = "b" * 40
# fake per-sample scores by (task, doc_id); FLORES-like chrF is not 0/1
FAKE_SCORES = {
    ("mgsm_native_cot_es", 4): {"exact_match,x": 1.0},
    ("mgsm_native_cot_es", 7): {"exact_match,x": 0.0},
    ("ifeval", 2): {"acc,none": True},
    ("ifeval_es", 1): {"acc,none": False},
    ("flores_x", 0): {"exact_match,x": 1.0},
    ("flores_x", 3): {"exact_match,x": 41.5},
}


def gate_items():
    from dllm_planners.data.schema import DatasetItem

    def item(i, lang, task, doc_id):
        return DatasetItem(
            id=i,
            lang=lang,
            text="t",
            chat=True,
            source=f"repo@{REV}:x",
            license="l",
            author="a",
            tags=(lang,),
            task=task,
            doc_id=doc_id,
        )

    return {
        "m-es-1": item("m-es-1", "es", "mgsm_native_cot_es", 4),
        "m-es-2": item("m-es-2", "es", "mgsm_native_cot_es", 7),
        "i-en-1": item("i-en-1", "en", "ifeval", 2),
        "i-es-1": item("i-es-1", "es", "ifeval_es", 1),
        "f-es-1": item("f-es-1", "es", "flores_x", 0),
        "f-es-2": item("f-es-2", "es", "flores_x", 3),
    }


def fake_scorer(calls):
    from types import SimpleNamespace

    def fake_score_results(task, pairs, *, key, revision):
        calls.append((task, revision, len(pairs)))
        docs = [d for (t, d) in FAKE_SCORES if t == task]
        return [
            SimpleNamespace(item_id=key(task, d, {}), scores=FAKE_SCORES[(task, d)]) for d in docs
        ]

    return fake_score_results


def test_score_plumbing(monkeypatch):
    """--score: items grouped by task with the revision from `source`, keyed by (task, doc_id);
    the longest --metric prefix wins; `ifeval=` also matches `ifeval_es` (IFEval_es is scorable
    since PR #17), so the pooled IFEval McNemar holds both languages."""
    cli = load_cli("ar_gate_cli2")
    items = gate_items()
    calls = []
    monkeypatch.setattr("dllm_planners.scoring.lm_eval_replay.score_results", fake_scorer(calls))
    pairs = {k: ({}, {}) for k in items if not k.startswith("f-")}
    metrics = cli.parse_metrics(["mgsm=nope", "mgsm_native_cot=exact_match,x", "ifeval=acc,none"])
    assert cli.metric_for("mgsm_native_cot_es", metrics) == "exact_match,x"
    assert cli.metric_for("ifeval_es", metrics) == "acc,none"
    assert cli.metric_for("mmlu_prox_lite_es_law", metrics) is None
    correct, notes = cli.score(pairs, items, metrics)
    assert correct == {"m-es-1": 1, "m-es-2": 0, "i-en-1": 1, "i-es-1": 0}
    assert sorted(calls) == [
        ("ifeval", REV, 1),
        ("ifeval_es", REV, 1),
        ("mgsm_native_cot_es", REV, 2),
    ]
    assert notes == []
    _, notes = cli.score(pairs, items, cli.parse_metrics(["mmlu=exact_match,x"]))
    assert any("no --metric" in n for n in notes)


def test_score_skips_a_whole_task_with_a_non_binary_value(monkeypatch):
    """A task enters McNemar whole or not at all: one non-0/1 value drops every item of it."""
    cli = load_cli("ar_gate_cli3")
    items = gate_items()
    monkeypatch.setattr("dllm_planners.scoring.lm_eval_replay.score_results", fake_scorer([]))
    pairs = {k: ({}, {}) for k in ("m-es-1", "m-es-2", "f-es-1", "f-es-2")}
    correct, notes = cli.score(pairs, items, cli.parse_metrics(["exact_match,x"]))
    assert correct == {"m-es-1": 1, "m-es-2": 0}  # flores_x: none of its items, not just one
    assert any("flores_x" in n and "not 0/1" in n for n in notes)


def test_compare_refuses_a_partial_candidate(tmp_path, capsys):
    """A 100 items, B 16 (an unfinished run): refused unless --allow-partial, and then never
    ACCEPT. A repeat that is a subset of its partner is fine; one with extra items is not."""
    cli = load_cli("ar_gate_cli4")
    base = {f"m-es-{i:03d}": [1, 2] for i in range(100)}
    fake_run(tmp_path, "a", base)
    fake_run(tmp_path, "b", {k: base[k] for k in list(base)[:16]})
    args = ["compare", "--a", "a", "--b", "b", "--margin", "0.5", "--runs-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as err:
        cli.main(args)
    assert "different items" in str(err.value.code)
    out = tmp_path / "p.json"
    assert cli.main([*args, "--allow-partial", "--out", str(out)]) == 0
    report = json.loads(out.read_text("utf-8"))
    assert report["decision"]["partial"] and not report["decision"]["accept"]
    assert len(report["only_in_a"]) == 84
    assert "PARTIAL" in capsys.readouterr().out
    fake_run(tmp_path, "full", base)
    fake_run(tmp_path, "rep", {k: base[k] for k in list(base)[:40]})
    fake_run(tmp_path, "rep_extra", {**{k: base[k] for k in list(base)[:5]}, "x-es-999": [1]})
    ok = ["compare", "--a", "a", "--b", "full", "--margin", "0.05", "--runs-dir", str(tmp_path)]
    assert cli.main([*ok, "--rep-a", "a", "--rep-b", "rep", "--out", str(out)]) == 0
    report = json.loads(out.read_text("utf-8"))
    assert report["repeat"]["n"] == 40 and report["decision"]["accept"]
    assert not report["decision"]["partial"]
    with pytest.raises(SystemExit) as err:
        cli.main([*ok, "--rep-a", "a", "--rep-b", "rep_extra"])
    assert "subset" in str(err.value.code)
