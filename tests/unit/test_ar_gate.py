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
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "ar_gate_cli", Path(__file__).resolve().parents[2] / "scripts" / "ar_gate.py"
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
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


def test_score_plumbing(monkeypatch):
    """--score: items grouped by task with the revision from `source`, keyed by (task, doc_id);
    a 0/1 metric is kept; IFEval_es is left out with a note."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    from dllm_planners.data.schema import DatasetItem

    spec = importlib.util.spec_from_file_location(
        "ar_gate_cli2", Path(__file__).resolve().parents[2] / "scripts" / "ar_gate.py"
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    rev = "b" * 40

    def item(i, task, doc_id):
        return DatasetItem(
            id=i,
            lang="es",
            text="t",
            chat=True,
            source=f"repo@{rev}:x",
            license="l",
            author="a",
            tags=("es",),
            task=task,
            doc_id=doc_id,
        )

    items = {
        "m-es-1": item("m-es-1", "mgsm_native_cot_es", 4),
        "m-es-2": item("m-es-2", "mgsm_native_cot_es", 7),
        "i-es-1": item("i-es-1", "ifeval_es", 1),
    }
    calls = []

    def fake_score_results(task, pairs, *, key, revision):
        calls.append((task, revision, len(pairs)))
        return [
            SimpleNamespace(item_id=key(task, 4, {}), scores={"exact_match,x": 1.0}),
            SimpleNamespace(item_id=key(task, 7, {}), scores={"exact_match,x": 0.0}),
        ]

    monkeypatch.setattr("dllm_planners.scoring.lm_eval_replay.score_results", fake_score_results)
    pairs = {k: ({}, {}) for k in items}
    correct, notes = cli.score(pairs, items, cli.parse_metrics(["exact_match,x"]))
    assert correct == {"m-es-1": 1, "m-es-2": 0}
    assert calls == [("mgsm_native_cot_es", rev, 2)]
    assert any("ifeval_es" in n for n in notes)
    # per task prefix: the longest prefix wins; a task with no metric is left out with a note
    metrics = cli.parse_metrics(["mgsm=nope", "mgsm_native_cot=exact_match,x", "ifeval=a,none"])
    assert cli.metric_for("mgsm_native_cot_es", metrics) == "exact_match,x"
    assert cli.metric_for("mmlu_prox_lite_es_law", metrics) is None
    correct, _ = cli.score(pairs, items, metrics)
    assert correct == {"m-es-1": 1, "m-es-2": 0}
    _, notes = cli.score(pairs, items, cli.parse_metrics(["mmlu=exact_match,x"]))
    assert any("no --metric" in n for n in notes)
