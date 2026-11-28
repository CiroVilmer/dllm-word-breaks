"""The L2R trace check (`analysis/l2r_check.py`, `scripts/check_l2r_trace.py`) on hand-made
steps.jsonl files: a correct decode step has `why == ["forced_leftmost"]` and
`chosen == [min(cand)]`; commit and prefill rows are not checked."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from dllm_planners.analysis import l2r_check as L
from dllm_planners.trace.manifest import SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[2]


def row(fwd, role, cand, chosen, why):
    return {
        "schema_version": SCHEMA_VERSION,
        "fwd": fwd,
        "role": role,
        "cand": cand,
        "chosen": chosen,
        "why": why,
    }


GOOD = [
    row(0, "prefill", [], [], []),
    row(1, "commit", [], [40], ["forced"]),  # not a decode row: never checked
    row(2, "decode", [41, 42, 43], [41], ["forced_leftmost"]),
    row(3, "decode", [42, 43], [42], ["forced_leftmost"]),
    row(4, "decode", [43], [43], ["forced_leftmost"]),
]


def write_sample(run: Path, sample_id: str, steps) -> None:
    sdir = run / "samples" / sample_id
    sdir.mkdir(parents=True)
    (sdir / "result.json").write_text("{}", encoding="utf-8")
    (sdir / "steps.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in steps), encoding="utf-8"
    )


def test_a_correct_l2r_step_is_one_chosen_position_the_minimum_with_forced_leftmost():
    assert [L.step_problem(r) for r in GOOD] == [None] * len(GOOD)
    # the commit row's `why` and chosen are not judged
    assert L.step_problem(row(1, "commit", [], [7, 8], ["whatever"])) is None


@pytest.mark.parametrize(
    "bad, needle",
    [
        (row(2, "decode", [41, 42], [41, 42], ["forced_leftmost"] * 2), "chosen [41, 42]"),
        (row(2, "decode", [41, 42], [42], ["forced_leftmost"]), "[min(cand)] = [41]"),
        (row(2, "decode", [41, 42], [41], ["gt_tau"]), "why ['gt_tau']"),
        (row(2, "decode", [41, 42], [41], ["forced_leftmost", "gt_tau"]), "why"),
        (row(2, "decode", [41, 42], [], []), "chosen []"),
        (row(2, "decode", [], [], []), "no candidates"),
        # why as a bare string is the wrong shape: the trace stores a list
        (row(2, "decode", [41], [41], "forced_leftmost"), "why"),
    ],
)
def test_a_decode_step_that_is_not_leftmost_is_a_problem(bad, needle):
    problem = L.step_problem(bad)
    assert problem is not None and needle in problem, problem


def test_minimum_is_judged_by_min_not_by_the_first_candidate():
    unordered = row(2, "decode", [43, 41, 42], [41], ["forced_leftmost"])
    assert L.step_problem(unordered) is None
    wrong = row(2, "decode", [43, 41, 42], [43], ["forced_leftmost"])
    assert "[min(cand)] = [41]" in L.step_problem(wrong)


def test_sample_problem_reports_the_first_bad_step_and_requires_a_decode_step():
    assert L.sample_problem(GOOD) == (3, None, None)
    bad = [*GOOD[:3], row(9, "decode", [42, 43], [43], ["forced_leftmost"]), GOOD[4]]
    n, problem, fwd = L.sample_problem(bad)
    assert (n, fwd) == (2, 9) and "[min(cand)] = [42]" in problem
    # a sample that stopped at prefill has no decode step: a valid stop, not a problem
    assert L.sample_problem(GOOD[:2]) == (0, None, None)


def test_check_run_takes_the_first_finished_sample_of_each_language(tmp_path):
    run = tmp_path / "run"
    write_sample(run, "mgsm-es-0003", GOOD)
    write_sample(run, "mgsm-es-0001", [*GOOD, row(5, "decode", [44, 45], [45], ["gt_tau"])])
    (run / "samples" / "mgsm-en-0000.tmp").mkdir()  # in flight: not a sample
    out = {v["lang"]: v for v in L.check_run(run, ["es", "en"])}
    assert out["es"]["sample"] == "mgsm-es-0001" and out["es"]["status"] == "fail"
    assert out["es"]["fwd"] == 5 and out["es"]["decode_steps"] == 4
    assert out["en"] == {"lang": "en", "status": "pending"}
    write_sample(run, "mgsm-en-0002", GOOD)
    out = {v["lang"]: v for v in L.check_run(run, ["en"])}
    assert out["en"]["status"] == "ok" and out["en"]["sample"] == "mgsm-en-0002"


def test_a_sample_that_stopped_at_prefill_is_skipped_not_failed(tmp_path):
    run = tmp_path / "run"
    stop_at_prefill = [row(0, "prefill", [], [], []), row(1, "commit", [], [40], ["forced"])]
    write_sample(run, "mgsm-es-0000", stop_at_prefill)
    out = L.check_run(run, ["es"])
    assert out == [{"lang": "es", "status": "no-decode-steps", "skipped": 1}]
    write_sample(run, "mgsm-es-0001", GOOD)
    out = L.check_run(run, ["es"])
    assert out == [
        {"lang": "es", "sample": "mgsm-es-0001", "decode_steps": 3, "skipped": 1, "status": "ok"}
    ]
    # a real violation after a skipped sample still fails
    bad = [row(2, "decode", [5, 6], [6], ["forced_leftmost"])]
    write_sample(run, "mgsm-en-0000", stop_at_prefill)
    write_sample(run, "mgsm-en-0001", bad)
    en = L.check_run(run, ["en"])[0]
    assert en["status"] == "fail" and en["sample"] == "mgsm-en-0001" and en["fwd"] == 2


def cli():
    spec = importlib.util.spec_from_file_location(
        "check_l2r_trace", ROOT / "scripts" / "check_l2r_trace.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_exit_codes_are_0_ok_1_fail_3_pending(tmp_path, capsys):
    run = tmp_path / "run"
    args = ["--run-dir", str(run), "--langs", "es", "en"]
    assert cli().main(args) == 3  # no samples directory yet
    assert "pending" in capsys.readouterr().out
    write_sample(run, "mgsm-es-0000", GOOD)
    assert cli().main(args) == 3
    out = capsys.readouterr().out
    assert "ok es: mgsm-es-0000, 3 decode steps checked" in out and "pending en" in out
    write_sample(run, "mgsm-en-0001", GOOD)
    assert cli().main(args) == 0
    capsys.readouterr()
    write_sample(run, "mgsm-ja-0001", [row(2, "decode", [5, 6], [6], ["forced_leftmost"])])
    assert cli().main([*args, "ja"]) == 1
    out = capsys.readouterr().out
    assert "FAIL ja: mgsm-ja-0001 after 1 decode steps, fwd 2" in out
