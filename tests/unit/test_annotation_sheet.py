"""Blinded annotation sheet across benchmarks (pure draw over synthetic word rows)."""

import csv
import re
from collections import Counter

from dllm_planners.analysis import annotation as ann

EXPS = ("mgsm", "flores", "ifeval")
SETTINGS = ("k1", "k4", "tau0.9")


def word(exp, setting, i, *, broken, multi=True, lang="es"):
    return {
        "kind": "word",
        "lang": lang,
        "skip": None,
        "experiment": exp,
        "model": "fast-dllm-v2-7b",
        "setting": setting,
        "seed": 0,
        "run_id": f"{exp}-{setting}",
        "sample_id": f"s{i // 5}",
        "position": i,
        "word": f"w{exp}{setting}{i}",
        "context": f"ctx [[w{exp}{setting}{i}]]",
        "multi_token": multi,
        "by_tau": {
            "1.5": {"broken": broken, "subtype": "non_word" if broken else None, "foreign": False}
        },
    }


def pool(n_flagged_per_cell, n_unflagged_per_cell, lang="es"):
    rows = []
    for e in EXPS:
        for s in SETTINGS:
            for i in range(n_flagged_per_cell):
                rows.append(word(e, s, i, broken=True, lang=lang))
            for i in range(1000, 1000 + n_unflagged_per_cell):
                rows.append(word(e, s, i, broken=False, lang=lang))
    return rows


def test_counts_second_and_blinding():
    out = ann.draw_sheet(pool(20, 20), "es")
    assert len(out["sheet"]) == 150
    assert Counter(k["flagged"] for k in out["key"]) == {"yes": 100, "no": 50}
    assert len(out["second"]) == 100
    in_second = [k for k in out["key"] if k["in_second"] == "yes"]
    assert Counter(k["flagged"] for k in in_second) == {"yes": 50, "no": 50}
    assert {s["row_id"] for s in out["second"]} == {k["row_id"] for k in in_second}
    assert tuple(out["sheet"][0]) == ("row_id", "word", "context")
    assert tuple(out["second"][0]) == ("row_id", "word", "context")
    key_ids = [k["row_id"] for k in out["key"]]
    assert [s["row_id"] for s in out["sheet"]] == key_ids
    assert len(set(key_ids)) == 150 and all(re.fullmatch(r"w[0-9a-f]{10}", k) for k in key_ids)
    assert [s["row_id"] for s in out["second"]] != [s["row_id"] for s in out["sheet"]][:100]
    assert out["shortfall"] == (
        "SHORTFALL lang=es flagged_requested=100 flagged_available=180 missing=0"
    )


def test_round_robin_balance_across_cells():
    out = ann.draw_sheet(pool(40, 40), "es")
    per_cell = Counter((k["experiment"], k["setting"]) for k in out["key"] if k["flagged"] == "yes")
    assert len(per_cell) == 9
    assert max(per_cell.values()) - min(per_cell.values()) <= 1
    per_cell_u = Counter(
        (k["experiment"], k["setting"]) for k in out["key"] if k["flagged"] == "no"
    )
    assert max(per_cell_u.values()) - min(per_cell_u.values()) <= 1


def test_shortfall_37_flagged():
    rows = pool(0, 20)
    flagged = [word("mgsm", "k1", i, broken=True) for i in range(37)]
    out = ann.draw_sheet(rows + flagged, "es")
    assert Counter(k["flagged"] for k in out["key"]) == {"yes": 37, "no": 50}
    assert (
        out["shortfall"]
        == "SHORTFALL lang=es flagged_requested=100 flagged_available=37 missing=63"
    )
    assert len(out["second"]) == 37 + 50


def test_single_token_duplicates_flagged_unflagged_needs_two_tokens():
    rows = [word("mgsm", "k1", i, broken=True, multi=False) for i in range(5)]
    rows += [word("mgsm", "k1", 100 + i, broken=False, multi=False) for i in range(5)]
    out = ann.draw_sheet(rows, "es")
    assert Counter(k["flagged"] for k in out["key"]) == {"yes": 5}
    assert all(k["multi_token"] == "no" for k in out["key"])


def test_seed_reproducible_and_second_rng_is_separate():
    rows = pool(20, 20)
    a, b = ann.draw_sheet(rows, "es", seed=0), ann.draw_sheet(rows, "es", seed=0)
    assert a == b
    assert [k["row_id"] for k in ann.draw_sheet(rows, "es", seed=1)["key"]] != [
        k["row_id"] for k in a["key"]
    ]
    c = ann.draw_sheet(rows, "es", n_double_flagged=10)
    assert c["sheet"] == a["sheet"]


def test_language_filter():
    rows = pool(5, 5, "es") + pool(5, 5, "en")
    out = ann.draw_sheet(rows, "en")
    assert len(out["sheet"]) == 90
    assert {k["experiment"] for k in out["key"]} == set(EXPS)


def test_top_up_keeps_existing_ids_and_completes_flagged(tmp_path):
    first = ann.draw_sheet(
        pool(0, 20) + [word("mgsm", "k1", i, broken=True) for i in range(30)], "es"
    )
    assert first["n_flagged_included"] == 30
    ann.write_sheet(first, tmp_path, "es")
    existing = ann.read_existing(tmp_path, "es")
    extra = [word("k8", "k8", i, broken=True) for i in range(200)]
    out = ann.top_up(existing, extra, "es")
    assert out["sheet"][:80] == existing["sheet"]
    assert [k["row_id"] for k in out["key"][:80]] == [k["row_id"] for k in existing["key"]]
    assert Counter(k["flagged"] for k in out["key"]) == {"yes": 100, "no": 50}
    assert len({k["row_id"] for k in out["key"]}) == 150
    assert out["shortfall"].endswith("flagged_available=230 missing=0")
    df = sum(k["flagged"] == "yes" and k["in_second"] == "yes" for k in out["key"])
    assert df == 50
    assert out["second"][: len(existing["second"])] == existing["second"]


def test_write_sheet_files(tmp_path):
    out = ann.draw_sheet(pool(1, 1), "es")
    p = ann.write_sheet(out, tmp_path, "es")
    assert p["sheet"].name == "annotation-es.csv"
    assert p["second"].name == "annotation-es-second.csv"
    assert p["key"].name == "annotation-es-key.csv"
    text = p["sheet"].read_text(encoding="utf-8")
    for needle in (*EXPS, "tau0.9", "flagged", "k4"):
        assert needle not in text.splitlines()[0]
    assert "mgsm" not in "".join(
        c for r in csv.DictReader(p["second"].open(encoding="utf-8")) for c in (r["row_id"],)
    )
    assert p["shortfall"].read_text("utf-8").startswith("SHORTFALL lang=es")
    header = p["key"].read_text("utf-8").splitlines()[0].split(",")
    assert header[:10] == [
        "row_id",
        "experiment",
        "model",
        "setting",
        "seed",
        "item",
        "flagged",
        "subtype",
        "multi_token",
        "in_second",
    ]


def test_top_up_tail_is_shuffled_and_second_extras_too(tmp_path):
    first = ann.draw_sheet(
        pool(0, 5) + [word("mgsm", "k1", i, broken=True) for i in range(30)], "es"
    )
    ann.write_sheet(first, tmp_path, "es")
    existing = ann.read_existing(tmp_path, "es")
    extra = [word("k8", "k8", i, broken=True) for i in range(200)]
    extra += [word("k8", "k8", 1000 + i, broken=False) for i in range(200)]
    out = ann.top_up(existing, extra, "es", n_unflagged=50)
    n_old = len(existing["sheet"])
    flag = {k["row_id"]: k["flagged"] for k in out["key"]}
    tail = [flag[s["row_id"]] for s in out["sheet"][n_old:]]
    assert set(tail) == {"yes", "no"}
    assert tail != sorted(tail) and tail != sorted(tail, reverse=True)
    new_second = [s["row_id"] for s in out["second"][len(existing["second"]) :]]
    assert new_second != [s["row_id"] for s in out["sheet"][n_old:] if s["row_id"] in new_second]
