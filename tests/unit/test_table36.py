"""Table 36 reader: precision (plain Wilson), kappa, recall not estimated, absent row."""

import csv

import pytest

from dllm_planners.analysis import annotation as ann
from dllm_planners.analysis.table36 import table36
from dllm_planners.analysis.validation import wilson_interval
from tests.unit.test_annotation_sheet import pool


def write_labels(path, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["row_id", "label"])
        w.writerows(labels.items())


@pytest.fixture
def drawn(tmp_path):
    out = ann.draw_sheet(pool(20, 20), "es")
    ann.write_sheet(out, tmp_path / "key", "es")
    return out, tmp_path


def test_no_labels_gives_absent_rows(tmp_path):
    rows = table36(tmp_path / "human_labels", tmp_path / "key")
    assert [r["lang"] for r in rows] == ["es", "en"]
    for r in rows:
        assert r["precision"] == "absent: no human labels"
        assert r["recall"] == "not estimated"


def test_precision_wilson_and_kappa_and_recall(drawn):
    out, tmp = drawn
    flagged = [k["row_id"] for k in out["key"] if k["flagged"] == "yes"]
    first = {rid: ("broken" if i < 80 else "ok") for i, rid in enumerate(flagged)}
    first.update({k["row_id"]: "ok" for k in out["key"] if k["flagged"] == "no"})
    write_labels(tmp / "human_labels" / "annotation-es-labels.csv", first)
    row = table36(tmp / "human_labels", tmp / "key")[0]
    lo, hi = wilson_interval(80, 100)
    assert row["precision"] == pytest.approx(0.80)
    assert row["ci_lo"] == pytest.approx(lo, abs=1e-9) and round(lo, 3) == 0.711
    assert row["ci_hi"] == pytest.approx(hi)
    assert row["n_flagged"] == 100
    assert row["recall"] == "not estimated"
    assert table36(tmp / "human_labels", tmp / "key")[1]["precision"].startswith("absent")


def _double_labels(out, tmp, flips):
    """Labeller 1: broken on the 50 double flagged rows, ok on the 50 unflagged ones (the rest of
    the flagged rows broken too); labeller 2 agrees except for `flips` rows of each kind."""
    key = out["key"]
    first = {k["row_id"]: ("broken" if k["flagged"] == "yes" else "ok") for k in key}
    double = [k for k in key if k["in_second"] == "yes"]
    pos = [k["row_id"] for k in double if k["flagged"] == "yes"]
    neg = [k["row_id"] for k in double if k["flagged"] == "no"]
    assert len(pos) == len(neg) == 50
    second = {r: first[r] for r in pos + neg}
    for r in pos[:flips]:
        second[r] = "ok"
    for r in neg[:flips]:
        second[r] = "broken"
    write_labels(tmp / "human_labels" / "annotation-es-labels.csv", first)
    write_labels(tmp / "human_labels" / "annotation-es-second-labels.csv", second)
    return table36(tmp / "human_labels", tmp / "key")[0]


def test_kappa_45_5_5_45_is_0_8(drawn):
    row = _double_labels(*drawn, flips=5)
    assert row["kappa"] == pytest.approx(0.8)
    assert row["n_double"] == 100


def test_kappa_perfect_agreement_is_1(drawn):
    assert _double_labels(*drawn, flips=0)["kappa"] == pytest.approx(1.0)


def test_missing_second_labels_and_unknown_row(drawn):
    out, tmp = drawn
    first = {k["row_id"]: "broken" for k in out["key"] if k["flagged"] == "yes"}
    write_labels(tmp / "human_labels" / "annotation-es-labels.csv", first)
    row = table36(tmp / "human_labels", tmp / "key")[0]
    assert row["kappa"] == "absent: no second labels"
    assert row["precision"] == 1.0
    write_labels(tmp / "human_labels" / "annotation-es-labels.csv", {"wdeadbeef00": "ok"})
    with pytest.raises(ValueError, match="not in the key"):
        table36(tmp / "human_labels", tmp / "key")


def test_empty_label_file_is_absent(drawn):
    out, tmp = drawn
    write_labels(
        tmp / "human_labels" / "annotation-es-labels.csv", {k["row_id"]: "" for k in out["key"]}
    )
    assert table36(tmp / "human_labels", tmp / "key")[0]["precision"] == "absent: no human labels"


def test_label_files_without_key_raise(tmp_path):
    write_labels(tmp_path / "human_labels" / "annotation-es-labels.csv", {"w0": "ok"})
    with pytest.raises(ValueError, match="key missing"):
        table36(tmp_path / "human_labels", tmp_path / "key")


def test_duplicate_row_ids_in_a_label_file_raise(drawn):
    out, tmp = drawn
    rid = out["key"][0]["row_id"]
    path = tmp / "human_labels" / "annotation-es-labels.csv"
    path.parent.mkdir(parents=True)
    path.write_text(f"row_id,label\n{rid},ok\n{rid},broken\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate row_id"):
        table36(tmp / "human_labels", tmp / "key")


def test_second_labels_on_rows_outside_the_second_sheet_raise(drawn):
    out, tmp = drawn
    first = {k["row_id"]: "broken" for k in out["key"] if k["flagged"] == "yes"}
    write_labels(tmp / "human_labels" / "annotation-es-labels.csv", first)
    outside = next(k["row_id"] for k in out["key"] if k["in_second"] == "no")
    write_labels(tmp / "human_labels" / "annotation-es-second-labels.csv", {outside: "ok"})
    with pytest.raises(ValueError, match="not in the second sheet"):
        table36(tmp / "human_labels", tmp / "key")
