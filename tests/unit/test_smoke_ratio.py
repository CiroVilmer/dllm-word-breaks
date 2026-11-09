"""Checkpoint 0 latency smoke (table 40) and memory summary (table 43): `analysis/smoke.py` and
`scripts/smoke_ratio.py`. Fixtures are real `run_speed_dllm` / `run_speed` / `memory_check` /
`memory_check_ar` outputs on CPU stubs (no weights, no GPU), with the script-level fields the
speed scripts merge in (`model`, `git`, `spec`, `bench_alignment`), written as JSON files."""

import csv
import importlib.util
import itertools
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch

from dllm_planners.analysis import smoke
from dllm_planners.analysis.smoke import memory_summary, smoke_table, write_literature_range
from dllm_planners.models.ar import PairSpec
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.speed.ar import memory_check_ar, run_speed
from dllm_planners.speed.dllm import memory_check, run_speed_dllm
from tests.support.stub_v2_batch import StubV2BatchModel
from tests.support.tiny_ar import tiny_ar_model

ROOT = Path(__file__).resolve().parents[2]
DLLM_KEY, AR_KEY = "fast-dllm-v2-7b", "qwen2.5-7b-instruct-ar"
PAIR = PairSpec(stop_ids=(5,), prompt="dllm-ids", dllm=DLLM_KEY)
MNT = 4
EARLY = datetime(2000, 1, 1, tzinfo=UTC)
DATASET = {"path": "datasets/mgsm-pilot.jsonl", "sha256": "ab" * 32, "overrides_spec": True}


def decode_text(ids):
    return " ".join(f"w{i}" for i in ids)


def prompts_for(lang, n):
    """`mgsm-<lang>-NNNN` -> prompt ids; the same lengths and ids in both languages."""
    out = {}
    for k in range(1, n + 1):
        gen = torch.Generator().manual_seed(k)
        out[f"mgsm-{lang}-{k:04d}"] = torch.randint(0, 50, (4 + k % 7,), generator=gen)
    return out


def _clock():
    counter = itertools.count()
    return lambda: float(next(counter))  # every timed call: wall 1 s


def _context():
    return {
        "git": {"sha": "0" * 40, "dirty": False},
        "spec": {"path": "x.yaml"},
        "bench_alignment": {},
    }


def dllm_file(adapter, lang, n, batch, finished_rows="keep"):
    out = run_speed_dllm(
        adapter, prompts_for(lang, n), batch=batch, max_new_tokens=MNT, tau=0.9,
        finished_rows=finished_rows, warmup=0, repeats=2, sync=lambda: None, clock=_clock(),
        decode_text=decode_text, lang=lang, dataset=DATASET,
    )  # fmt: skip
    return {**out, "model": DLLM_KEY, "dtype": "bfloat16", "seed": 0, **_context()}


def ar_file(model, lang, n, batch):
    out = run_speed(
        model, None, prompts_for(lang, n), model_key=AR_KEY, pair=PAIR, batch=batch,
        max_new_tokens=MNT, fixed_length=False, warmup=0, repeats=2, sync=lambda: None,
        clock=_clock(), decode_text=decode_text, lang=lang, dataset=DATASET,
    )  # fmt: skip
    return {**out, **_context()}


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


SIZES = {1: 50, 8: 48, 16: 48}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Real timing records: es and en at B 1 (50 items), 8 and 16 (48 items), both sides, plus a
    drop-mode dLLM file at en B 8. Dicts, keyed (side, lang, batch)."""
    adapter = FastDLLMv2BatchAdapter(StubV2BatchModel(seed=1), mask_id=63, stop_id=62, pad_id=61)
    model = tiny_ar_model("qwen2")
    out = {}
    for lang in ("es", "en"):
        for batch, n in SIZES.items():
            out[("dllm", lang, batch)] = dllm_file(adapter, lang, n, batch)
            out[("ar", lang, batch)] = ar_file(model, lang, n, batch)
    out[("drop", "en", 8)] = dllm_file(adapter, "en", 48, 8, finished_rows="drop")
    return out


def literature(tmp_path, *, lo=2.0, hi=3.0, batch=1, now=EARLY, name="lit.json", **kw):
    args = dict(
        source="arXiv 2509.26328", figure="Fig. 1(a)", gpu="A100", batch=batch,
        decoding_rule="not stated", ar_model="Qwen2.5-7B-Instruct", quantity="speedup",
        lo=lo, hi=hi, notes="secondhand, not verified", now=now,
    )  # fmt: skip
    args.update(kw)
    write_literature_range(tmp_path / name, **args)
    return tmp_path / name


def files(tmp_path, runs, *, skip=(), edit=None):
    """Write the 12 main files; `edit(key, obj)` may change a record before it is written."""
    paths = {"dllm": [], "ar": []}
    for (side, lang, batch), obj in runs.items():
        if side == "drop" or (side, lang, batch) in skip:
            continue
        obj = json.loads(json.dumps(obj))
        if edit is not None:
            edit((side, lang, batch), obj)
        paths[side].append(write(tmp_path / f"{side}-{lang}-b{batch}.json", obj))
    return paths


def table(tmp_path, runs, lit=None, **kw):
    lit = lit or literature(tmp_path)
    paths = files(tmp_path, runs, skip=kw.pop("skip", ()), edit=kw.pop("edit", None))
    return smoke_table(lit, paths["dllm"], paths["ar"], **kw)


def set_walls(obj, per_repeat):
    """Hand-made walls: the first batch of each repeat takes `per_repeat` seconds, the others 0,
    so the summed wall is exact in floating point (boundary tests compare it with == bounds)."""
    first = set()
    for b in obj["per_batch"]:
        b["wall_s"] = 0.0 if b["repeat"] in first else per_repeat
        first.add(b["repeat"])


# --- literature range ---------------------------------------------------------------------


def test_literature_range_record(tmp_path):
    rec = load(literature(tmp_path, lo=2.0, hi=2.5))
    assert rec["source"] == "arXiv 2509.26328" and rec["gpu"] == "A100" and rec["batch"] == 1
    assert rec["speedup"]["lo"] == 2.0 and rec["speedup"]["hi"] == 2.5
    assert rec["time_ratio"]["lo"] == pytest.approx(0.4) and rec["time_ratio"]["hi"] == 0.5
    assert rec["written_at_utc"] == "2000-01-01T00:00:00+00:00"
    assert "sha" in rec["git"]
    assert rec["decoding_rule"] == "not stated" and rec["notes"] == "secondhand, not verified"


def test_literature_time_ratio_input_derives_speedup(tmp_path):
    rec = load(literature(tmp_path, lo=0.4, hi=0.5, quantity="time-ratio"))
    assert rec["speedup"]["lo"] == 2.0 and rec["speedup"]["hi"] == 2.5


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"lo": 3.0, "hi": 2.0}, "lo"),
        ({"lo": 0.0, "hi": 2.0}, "positive"),
        ({"lo": -1.0, "hi": 2.0}, "positive"),
        ({"quantity": "tokens"}, "quantity"),
        ({"now": datetime(2000, 1, 1)}, "timezone"),
        ({"batch": 0}, "batch"),
        ({"gpu": "--"}, "no letter or digit"),
        ({"ar_model": "?"}, "no letter or digit"),
    ],
)
def test_literature_refusals(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        literature(tmp_path, **kw)
    assert not (tmp_path / "lit.json").exists()


def test_literature_refuses_existing_path(tmp_path):
    literature(tmp_path)
    with pytest.raises(FileExistsError):
        literature(tmp_path)


# --- table 40 -----------------------------------------------------------------------------


def test_six_rows_with_spec_item_counts(tmp_path, runs):
    rows = table(tmp_path, runs)
    assert [(r["lang"], r["batch"]) for r in rows] == [
        ("es", 1), ("es", 8), ("es", 16), ("en", 1), ("en", 8), ("en", 16),
    ]  # fmt: skip
    assert [r["n_items"] for r in rows] == [50, 48, 48, 50, 48, 48]
    assert all(r["status"] == "measured" for r in rows)
    for r in rows:
        assert r["dllm_tokens_per_forward"] > 0 and r["dllm_gen_forwards_per_word"] > 0
        assert r["dllm_decode_forwards_per_word"] > 0
        assert r["dllm_words_per_s"] > 0 and r["ar_tokens_per_s"] > 0


def test_prefill_and_batch_forwards_are_the_files_totals(tmp_path, runs):
    rows = table(tmp_path, runs)
    for r in rows:
        src = runs[("dllm", r["lang"], r["batch"])]
        assert r["dllm_prefill_forwards"] == src["prefill_forwards"] >= 0
        assert r["dllm_batch_forwards"] == src["counters"]["batch_fwd"] > 0
        # the files' own pairing: batch forwards are counted per call, prefill per row
        assert r["dllm_batch_forwards"] == sum(b["batch_fwd"] for b in src["per_batch"])

    # a record without them leaves the cells empty, never guessed
    def strip(key, obj):
        if key == ("dllm", "es", 1):
            obj.pop("prefill_forwards")
            obj.pop("counters")

    rows = table(tmp_path, runs, lit=tmp_path / "lit.json", edit=strip)
    es1 = next(r for r in rows if (r["lang"], r["batch"]) == ("es", 1))
    assert es1["dllm_prefill_forwards"] is None and es1["dllm_batch_forwards"] is None


def test_ratio_arithmetic_and_english_boundary(tmp_path, runs):
    def edit(key, obj):
        if key[2] == 1:
            set_walls(obj, 10.0 if key[0] == "dllm" else 25.0)

    lit = literature(tmp_path, lo=2.0, hi=2.5)
    rows = table(tmp_path, runs, lit=lit, edit=edit)
    en1 = next(r for r in rows if (r["lang"], r["batch"]) == ("en", 1))
    es1 = next(r for r in rows if (r["lang"], r["batch"]) == ("es", 1))
    for r in (en1, es1):
        assert r["dllm_wall_s"] == pytest.approx(10.0) and r["ar_wall_s"] == pytest.approx(25.0)
        assert r["speedup_ar_over_dllm"] == pytest.approx(2.5)
        assert r["time_ratio_dllm_over_ar"] == pytest.approx(0.4)
    assert en1["in_range"] is True  # 2.5 is the upper bound, inclusive
    assert en1["in_range_label"].startswith("descriptive")
    assert en1["lit_speedup_ar_over_dllm_lo"] == 2.0 and en1["lit_source"] == "arXiv 2509.26328"
    assert en1["lit_time_ratio_dllm_over_ar_hi"] == 0.5
    assert es1["in_range"] is None and es1["lit_speedup_ar_over_dllm_lo"] is None
    assert es1["mismatches"] == []
    for r in rows:
        if (r["lang"], r["batch"]) != ("en", 1):
            assert r["in_range"] is None


def test_wall_is_mean_over_repeats_of_summed_batch_walls(tmp_path, runs):
    def edit(key, obj):
        if key == ("dllm", "es", 16):
            for b in obj["per_batch"]:  # 3 batches per repeat
                b["wall_s"] = 1.0 if b["repeat"] == 0 else 3.0

    rows = table(tmp_path, runs, edit=edit)
    es16 = next(r for r in rows if (r["lang"], r["batch"]) == ("es", 16))
    assert es16["dllm_repeats"] == 2 and es16["dllm_wall_s"] == pytest.approx((3.0 + 9.0) / 2)


def test_english_just_outside_is_flagged_false_not_raised(tmp_path, runs):
    def edit(key, obj):
        if key[2] == 1:
            set_walls(obj, 10.0 if key[0] == "dllm" else 25.0)

    lit = literature(tmp_path, lo=2.0, hi=2.25)
    rows = table(tmp_path, runs, lit=lit, edit=edit)
    en1 = next(r for r in rows if (r["lang"], r["batch"]) == ("en", 1))
    assert en1["in_range"] is False and en1["in_range_label"].startswith("descriptive")


def test_spanish_rows_never_flagged(tmp_path, runs):
    rows = table(tmp_path, runs)
    for r in rows:
        if r["lang"] == "es":
            assert r["in_range"] is None and r["lit_speedup_ar_over_dllm_lo"] is None


def test_english_rows_carry_mismatches(tmp_path, runs):
    rows = table(tmp_path, runs, lit=literature(tmp_path, batch=1))
    en = [r for r in rows if r["lang"] == "en"]
    for r in en:
        text = " | ".join(r["mismatches"])
        assert "gpu" in text and "decoding rule" in text and "output length" in text
    assert not any("batch" in m for m in en[0]["mismatches"])  # B 1 = literature batch 1
    assert any("batch" in m for m in en[1]["mismatches"])


def test_closest_batch_picks_existing_row(tmp_path, runs):
    lit = literature(tmp_path, batch=64)
    rows = table(tmp_path, runs, lit=lit, skip={("dllm", "en", 16), ("ar", "en", 16)})
    en16 = next(r for r in rows if (r["lang"], r["batch"]) == ("en", 16))
    en8 = next(r for r in rows if (r["lang"], r["batch"]) == ("en", 8))
    assert en16["status"].startswith("absent") and en16["speedup_ar_over_dllm"] is None
    assert en8["in_range"] is not None and en8["lit_check_batch"] == 8
    assert len(rows) == 6


def test_missing_ar_side_is_absent_not_guessed(tmp_path, runs):
    rows = table(tmp_path, runs, skip={("ar", "es", 8)})
    es8 = next(r for r in rows if (r["lang"], r["batch"]) == ("es", 8))
    assert es8["status"] == "absent: no AR file"
    assert es8["speedup_ar_over_dllm"] is None and es8["ar_wall_s"] is None
    assert es8["dllm_wall_s"] is not None


def _refuses(tmp_path, runs, key, change, match):
    def edit(k, obj):
        if k == key:
            change(obj)

    with pytest.raises(ValueError, match=match):
        table(tmp_path, runs, edit=edit)


def relabel(obj, old, new):
    """Rename one item id everywhere in a record (item_ids, batches, per_batch ids), so the
    file stays self-consistent and only the cross-file comparison can catch it."""
    return json.loads(json.dumps(obj).replace(old, new))


@pytest.mark.parametrize(
    ("key", "change", "match"),
    [
        (("ar", "en", 8), lambda o: o.update(lang=None), "lang None; the smoke times one"),
        (("ar", "en", 8), lambda o: o.update(lang="es"), "two AR files for lang es batch 8"),
        (("ar", "es", 16), lambda o: o["item_ids"].__setitem__(0, "x"), "repeat 0 do not equal"),
        (("ar", "es", 1), lambda o: o.update(max_new_tokens=MNT + 1), "max_new_tokens differs"),
        (("dllm", "en", 8), lambda o: o.update(oom_at_batch=8), "OOM record"),
        (("ar", "en", 1), lambda o: o.update(kind="memory_check"), "a memory-check file"),
        (("dllm", "en", 1), lambda o: o.update(scope="ar-only"), "expected 'dllm-batched'"),
        (("ar", "en", 1), lambda o: o.update(scope="dllm-batched"), "expected 'ar-only'"),
        (("ar", "en", 1), lambda o: o.update(fixed_length=True), "fixed_length true"),
        (("dllm", "es", 8), lambda o: o.update(finished_rows="drop"), "set needs 'keep'"),
        (("dllm", "es", 8), lambda o: o.update(batch=4, batch_requested=4), "batch 4 is not one"),
        (("dllm", "es", 16), lambda o: o.update(batch_requested=32), "batch_requested 32"),
        (("ar", "es", 1), lambda o: o.pop("started_at_utc"), "started_at_utc: missing"),
        (("dllm", "es", 8), lambda o: o.update(block_cache=False), "diagnostic file"),
        (("dllm", "es", 1), lambda o: o.update(diagnostic="no-block-cache"), "diagnostic file"),
    ],
)
def test_table_refusals(tmp_path, runs, key, change, match):
    _refuses(tmp_path, runs, key, change, match)


def test_refuses_cross_side_item_ids(tmp_path, runs):
    """Each file is self-consistent; only the dLLM vs AR comparison of one cell differs."""
    paths = files(tmp_path, runs, skip={("ar", "es", 16)})
    bad = relabel(runs[("ar", "es", 16)], "mgsm-es-0001", "mgsm-es-0099")
    paths["ar"].append(write(tmp_path / "ar-es-b16-relabelled.json", bad))
    with pytest.raises(ValueError, match="item_ids differ"):
        smoke_table(literature(tmp_path), paths["dllm"], paths["ar"])


def test_relabelled_lang_cannot_pair_across_languages(tmp_path, runs):
    """An en AR file relabelled lang es lands in the es cell; its en ids are refused there.
    Differing lang (or realized batch) between sides cannot pair: the pairing key is
    (lang, realized batch)."""
    paths = files(tmp_path, runs, skip={("ar", "es", 8)})
    moved = json.loads(json.dumps(runs[("ar", "en", 8)]))
    moved["lang"] = "es"
    paths["ar"] = [p for p in paths["ar"] if p.name != "ar-en-b8.json"]
    paths["ar"].append(write(tmp_path / "ar-en-as-es.json", moved))
    with pytest.raises(ValueError, match="item_ids differ"):
        smoke_table(literature(tmp_path), paths["dllm"], paths["ar"])


def test_realized_batch_mismatch_cannot_pair(tmp_path, runs):
    """dLLM B 8 without an AR B 8 file: never paired with the AR B 16 file, the cell is absent."""
    rows = table(tmp_path, runs, skip={("ar", "es", 8)})
    es8 = next(r for r in rows if (r["lang"], r["batch"]) == ("es", 8))
    assert es8["status"] == "absent: no AR file" and es8["speedup_ar_over_dllm"] is None


def test_drop_ids_join_the_48_item_check(tmp_path, runs):
    """A drop file with a consistent id set that is not its keep file's set is refused before
    any pairing, naming the drop file and the main file."""
    paths = files(tmp_path, runs)
    drop = relabel(runs[("drop", "en", 8)], "mgsm-en-0048", "mgsm-en-0050")
    with pytest.raises(ValueError, match=r"drop item_ids .* lang en batch 8"):
        smoke_table(
            literature(tmp_path), paths["dllm"], paths["ar"],
            drop_files=[write(tmp_path / "drop.json", drop)],
        )  # fmt: skip


def test_refuses_drop_with_other_items(tmp_path, runs):
    paths = files(tmp_path, runs)
    drop = relabel(runs[("drop", "en", 8)], "mgsm-en-0001", "mgsm-en-0099")
    with pytest.raises(ValueError, match="drop item_ids are not the ids of the main file"):
        smoke_table(
            literature(tmp_path), paths["dllm"], paths["ar"],
            drop_files=[write(tmp_path / "drop.json", drop)],
        )  # fmt: skip


def test_refuses_short_last_batch(tmp_path, runs):
    """B 8 on 50 items: 6 full batches and one of 2."""
    adapter = FastDLLMv2BatchAdapter(StubV2BatchModel(seed=1), mask_id=63, stop_id=62, pad_id=61)
    bad = dllm_file(adapter, "es", 50, 8)
    paths = files(tmp_path, runs, skip={("dllm", "es", 8)})
    paths["dllm"].append(write(tmp_path / "bad.json", bad))
    with pytest.raises(ValueError, match="50 items are not a multiple of batch 8"):
        smoke_table(literature(tmp_path), paths["dllm"], paths["ar"])


def test_refuses_literature_written_after_timing(tmp_path, runs):
    lit = literature(tmp_path, now=datetime(2100, 1, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="must be written before any timing"):
        table(tmp_path, runs, lit=lit)


def test_refuses_duplicate_cell(tmp_path, runs):
    paths = files(tmp_path, runs)
    paths["ar"].append(write(tmp_path / "dup.json", runs[("ar", "es", 1)]))
    with pytest.raises(ValueError, match="two AR files for lang es batch 1"):
        smoke_table(literature(tmp_path), paths["dllm"], paths["ar"])


def _edit_where(pred, change):
    def edit(key, obj):
        if pred(key):
            change(obj)

    return edit


@pytest.mark.parametrize(
    ("pred", "change", "match"),
    [
        (
            lambda k: k == ("dllm", "es", 8),
            lambda o: o.update(model="fast-dllm-v2-1.5b"),
            "dLLM model: model differs",
        ),
        (
            lambda k: k == ("ar", "en", 16),
            lambda o: o.update(model="qwen3-8b-ar"),
            "AR model: model differs",
        ),
        (
            lambda k: k[0] == "ar",
            lambda o: o.update(pairs_with="fast-dllm-v2-1.5b"),
            "pairs_with 'fast-dllm-v2-1.5b' is not the dLLM model",
        ),
        (lambda k: k == ("dllm", "en", 1), lambda o: o.update(tau=0.7), "dLLM tau: tau differs"),
        (lambda k: k == ("dllm", "en", 1), lambda o: o.pop("model"), "model missing"),
    ],
)
def test_model_identity_refusals(tmp_path, runs, pred, change, match):
    with pytest.raises(ValueError, match=match):
        table(tmp_path, runs, edit=_edit_where(pred, change))


def test_drop_with_other_tau_refused(tmp_path, runs):
    paths = files(tmp_path, runs)
    drop = json.loads(json.dumps(runs[("drop", "en", 8)]))
    drop["tau"] = 0.5
    with pytest.raises(ValueError, match="dLLM tau: tau differs"):
        smoke_table(
            literature(tmp_path), paths["dllm"], paths["ar"],
            drop_files=[write(tmp_path / "drop.json", drop)],
        )  # fmt: skip


def test_model_columns(tmp_path, runs):
    rows = table(tmp_path, runs)
    assert {r["dllm_model"] for r in rows} == {DLLM_KEY}
    assert {r["ar_model"] for r in rows} == {AR_KEY} and {r["dllm_tau"] for r in rows} == {0.9}


def test_refuses_batch_8_and_16_on_different_items(tmp_path, runs):
    """B 16 files relabelled consistently (both sides): the 48 at B 16 are not the 48 at B 8."""

    def edit(key, obj):
        if key[1:] == ("es", 16):
            obj.clear()
            obj.update(relabel(runs[key], "mgsm-es-0001", "mgsm-es-0049"))

    with pytest.raises(ValueError, match="batch 8 and batch 16 item_ids are not the same set"):
        table(tmp_path, runs, edit=edit)


def test_refuses_batch_8_items_outside_batch_1(tmp_path, runs):
    def edit(key, obj):
        if key[1:] in (("en", 8), ("en", 16)):
            obj.clear()
            obj.update(relabel(runs[key], "mgsm-en-0001", "mgsm-en-0099"))

    with pytest.raises(ValueError, match="batch 8 item_ids are not a subset of the batch 1"):
        table(tmp_path, runs, edit=edit)


@pytest.mark.parametrize(
    ("lit_gpu", "measured", "mismatch"),
    [
        ("A100", "NVIDIA A100-SXM4-80GB", False),
        ("A10", "NVIDIA A100-SXM4-80GB", True),
        ("L4", "NVIDIA L4", False),
        ("L4", "NVIDIA L40S", True),
    ],
)
def test_gpu_matches_whole_tokens(tmp_path, runs, lit_gpu, measured, mismatch):
    def edit(key, obj):
        obj["env"] = {**obj["env"], "gpu": measured}

    rows = table(tmp_path, runs, lit=literature(tmp_path, gpu=lit_gpu), edit=edit)
    en1 = next(r for r in rows if (r["lang"], r["batch"]) == ("en", 1))
    assert any(m.startswith("gpu:") for m in en1["mismatches"]) is mismatch


@pytest.mark.parametrize(
    ("lit_model", "mismatch"),
    [("Qwen2.5-7B-Instruct", False), ("Qwen2.5-7B", False), ("Qwen2.5-7", True)],
)
def test_ar_model_matches_whole_tokens(tmp_path, runs, lit_model, mismatch):
    rows = table(tmp_path, runs, lit=literature(tmp_path, ar_model=lit_model))
    en1 = next(r for r in rows if (r["lang"], r["batch"]) == ("en", 1))
    assert any(m.startswith("AR model:") for m in en1["mismatches"]) is mismatch


def test_drop_sensitivity_columns_and_agreement(tmp_path, runs):
    lit = literature(tmp_path)
    paths = files(tmp_path, runs)
    drop = write(tmp_path / "drop-en-b8.json", runs[("drop", "en", 8)])
    report = {
        "comparison": "keep-vs-drop",
        "reference": {"path": str(tmp_path / "dllm-en-b8.json")},
        "other": {"path": str(drop)},
        "n_items": 48,
        "n_identical": 47,
        "share_identical": 47 / 48,
    }
    agree = write(tmp_path / "agree.json", report)
    rows = smoke_table(lit, paths["dllm"], paths["ar"], drop_files=[drop], drop_agreement=[agree])
    assert len(rows) == 6
    en8 = next(r for r in rows if (r["lang"], r["batch"]) == ("en", 8))
    assert en8["drop_wall_s"] > 0 and en8["drop_speedup_ar_over_dllm"] > 0
    assert en8["drop_share_identical"] == pytest.approx(47 / 48)
    assert all(r["drop_wall_s"] is None for r in rows if r is not en8)


def test_drop_refusals(tmp_path, runs):
    lit = literature(tmp_path)
    paths = files(tmp_path, runs)
    keep = write(tmp_path / "keep-as-drop.json", runs[("dllm", "en", 8)])
    with pytest.raises(ValueError, match="finished_rows"):
        smoke_table(lit, paths["dllm"], paths["ar"], drop_files=[keep])
    drop = write(tmp_path / "drop-en-b8.json", runs[("drop", "en", 8)])
    stray = write(
        tmp_path / "agree.json",
        {"comparison": "keep-vs-drop", "reference": {"path": "x.json"}, "other": {"path": "y"}},
    )
    with pytest.raises(ValueError, match="matches no"):
        smoke_table(lit, paths["dllm"], paths["ar"], drop_files=[drop], drop_agreement=[stray])


# --- memory summary (table 43) ------------------------------------------------------------


@pytest.fixture(scope="module")
def memory_runs():
    adapter = FastDLLMv2BatchAdapter(StubV2BatchModel(seed=1), mask_id=63, stop_id=62, pad_id=61)
    prompts = {**prompts_for("es", 10), **prompts_for("en", 10)}
    d = memory_check(adapter, prompts, batch=16, max_new_tokens=MNT, dataset=DATASET)
    a = memory_check_ar(
        tiny_ar_model("qwen2"), prompts, model_key=AR_KEY, pair=PAIR, batch=16,
        max_new_tokens=MNT, dataset=DATASET,
    )  # fmt: skip
    return {**d, "model": DLLM_KEY, **_context()}, {**a, **_context()}


def _mem(memory_runs, *, dllm=None, ar=None):
    d, a = (json.loads(json.dumps(x)) for x in memory_runs)
    if dllm:
        dllm(d)
    if ar:
        ar(a)
    return d, a


@pytest.fixture(scope="module")
def memory_runs8():
    """The fallback pair: the 8 longest prompts, both sides."""
    adapter = FastDLLMv2BatchAdapter(StubV2BatchModel(seed=1), mask_id=63, stop_id=62, pad_id=61)
    prompts = {**prompts_for("es", 10), **prompts_for("en", 10)}
    d = memory_check(adapter, prompts, batch=8, max_new_tokens=MNT, dataset=DATASET)
    a = memory_check_ar(
        tiny_ar_model("qwen2"), prompts, model_key=AR_KEY, pair=PAIR, batch=8,
        max_new_tokens=MNT, dataset=DATASET,
    )  # fmt: skip
    return {**d, "model": DLLM_KEY, **_context()}, {**a, **_context()}


OOM = {"oom": True, "reached_cap": False, "new_tokens": None}


def test_memory_both_fit_gives_16(memory_runs):
    d, a = _mem(memory_runs)
    assert d["reached_cap"] and a["reached_cap"]
    out = memory_summary(d, a, max_new_tokens=MNT)
    assert out["global_batch"] == 16 and out["status"] == "fits"
    assert out["measured_batches"] == [16]
    assert [r["side"] for r in out["rows"]] == ["dllm", "ar"]
    assert {"peak_allocated_gib", "peak_reserved_gib", "batch"} <= set(out["rows"][0])


def test_memory_16_fits_wins_over_8(memory_runs, memory_runs8):
    (d16, a16), (d8, a8) = _mem(memory_runs), _mem(memory_runs8)
    out = memory_summary([d16, d8], [a8, a16], max_new_tokens=MNT)
    assert out["global_batch"] == 16 and out["measured_batches"] == [16, 8]
    assert [r["batch"] for r in out["rows"]] == [16, 16, 8, 8]


def test_memory_one_oom_at_16_without_8_pair_is_none(memory_runs):
    d, a = _mem(memory_runs, ar=lambda o: o.update(OOM))
    out = memory_summary(d, a, max_new_tokens=MNT)
    assert out["global_batch"] is None and out["status"] == "none fits"
    assert "OOM at batch 16" in out["reason"]
    assert (
        "batch 16 does not fit; spec fallback is 8, not measured: run the batch-8 memory check "
        "(--batch 8)" in out["reason"]
    )
    assert out["not_measured_batches"] == [8]
    assert out["rows"][-1]["batch"] == 8 and out["rows"][-1]["status"] == "not measured"


def test_memory_cap_not_reached_at_16_without_8_pair_is_none(memory_runs):
    d, a = _mem(memory_runs, dllm=lambda o: o.update(reached_cap=False))
    out = memory_summary(d, a, max_new_tokens=MNT)
    assert out["global_batch"] is None and "reached_cap false at batch 16" in out["reason"]


def test_memory_oom_at_16_and_8_pair_fits_gives_8(memory_runs, memory_runs8):
    d16, a16 = _mem(memory_runs, ar=lambda o: o.update(OOM))
    d8, a8 = _mem(memory_runs8)
    out = memory_summary([d16, d8], [a16, a8], max_new_tokens=MNT)
    assert out["global_batch"] == 8 and out["fits"] == {"16": False, "8": True}
    assert "OOM at batch 16" in out["reason"]


def test_memory_8_pair_alone(memory_runs8):
    d8, a8 = _mem(memory_runs8)
    out = memory_summary(d8, a8, max_new_tokens=MNT)
    assert out["global_batch"] == 8 and out["measured_batches"] == [8]
    assert len(out["ids"][8]) == 8
    assert out["reason"].startswith("batch 16 not measured")
    assert out["not_measured_batches"] == [16]
    absent = [r for r in out["rows"] if r["status"] == "not measured"]
    assert [(r["batch"], r["side"]) for r in absent] == [(16, "dllm+ar")]
    md = smoke.render_table43_memory(out)
    assert "batch 16 not measured" in md and "| dllm+ar | not measured |" in md


def test_memory_16_and_8_both_fit_reports_nothing_missing(memory_runs, memory_runs8):
    """16 fits and 8 was also run: 16 wins, nothing reported as not measured."""
    (d16, a16), (d8, a8) = _mem(memory_runs), _mem(memory_runs8)
    out = memory_summary([d16, d8], [a16, a8], max_new_tokens=MNT)
    assert out["not_measured_batches"] == [] and "not measured" not in out["reason"]


def test_memory_16_fits_alone_reports_nothing_missing(memory_runs):
    out = memory_summary(*_mem(memory_runs), max_new_tokens=MNT)
    assert out["not_measured_batches"] == [] and out["reason"].startswith("both fit at batch 16")


def test_memory_neither_fits(memory_runs, memory_runs8):
    d16, a16 = _mem(memory_runs, dllm=lambda o: o.update(OOM))
    d8, a8 = _mem(memory_runs8, ar=lambda o: o.update(reached_cap=False))
    out = memory_summary([d16, d8], [a16, a8], max_new_tokens=MNT)
    assert out["global_batch"] is None and out["status"] == "none fits"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda o: o["ids"].__setitem__(0, "mgsm-es-0099"), "ids differ"),
        (lambda o: o.update(kind=None), "not a memory-check file"),
        (lambda o: o.update(scope="dllm-batched"), "expected 'ar-only'"),
        (lambda o: o.update(batch=4, batch_requested=4), "one batch of 16 or 8"),
        (lambda o: o.update(batch_requested=32), "one batch of 16 or 8"),
        (lambda o: o.update(lang="es"), "lang must be unset"),
        (lambda o: o.update(max_new_tokens=MNT + 1), "runs to the"),
        (lambda o: o.update(pairs_with="fast-dllm-v2-1.5b"), "is not the dLLM model"),
    ],
)
def test_memory_refusals(memory_runs, change, match):
    d, a = _mem(memory_runs, ar=change)
    with pytest.raises(ValueError, match=match):
        memory_summary(d, a, max_new_tokens=MNT)


def test_memory_refuses_unpaired_batches_and_model_change(memory_runs, memory_runs8):
    (d16, a16), (d8, a8) = _mem(memory_runs), _mem(memory_runs8)
    with pytest.raises(ValueError, match="do not pair by batch"):
        memory_summary(d16, a8, max_new_tokens=MNT)
    with pytest.raises(ValueError, match="two dLLM memory files at batch 16"):
        memory_summary([d16, d16], a16, max_new_tokens=MNT)
    a8["model"] = "qwen3-8b-ar"
    with pytest.raises(ValueError, match="the ar memory files name different models"):
        memory_summary([d16, d8], [a16, a8], max_new_tokens=MNT)


def test_memory_default_cap_is_1280(memory_runs):
    """The spec's IFEval cap: a check at another cap is refused by default."""
    d, a = _mem(memory_runs)
    with pytest.raises(ValueError, match="1280"):
        memory_summary(d, a)
    d, a = _mem(memory_runs, dllm=lambda o: o.update(max_new_tokens=1280),
                ar=lambda o: o.update(max_new_tokens=1280))  # fmt: skip
    for o in (d, a):
        o["new_tokens"] = [1280] * len(o["new_tokens"])
    assert memory_summary(d, a)["global_batch"] == 16


# --- CLI ----------------------------------------------------------------------------------


def load_main():
    spec = importlib.util.spec_from_file_location(
        "smoke_ratio", ROOT / "scripts" / "smoke_ratio.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def test_cli_end_to_end(tmp_path, runs, memory_runs, capsys):
    main = load_main()
    lit = tmp_path / "out" / "literature-range.json"
    args = [
        "literature", "--out", str(lit), "--source", "arXiv 2509.26328", "--figure", "Fig. 1(a)",
        "--gpu", "A100", "--batch", "1", "--rule", "not stated", "--ar-model",
        "Qwen2.5-7B-Instruct", "--quantity", "speedup", "--lo", "100", "--hi", "200",
        "--notes", "secondhand",
    ]  # fmt: skip
    assert main(args) == 0
    # the CLI stamps the real time: back-date it so the stub runs come after it
    rec = load(lit)
    rec["written_at_utc"] = "2000-01-01T00:00:00+00:00"
    write(lit, rec)
    assert main(args) == 1  # existing path
    assert "error:" in capsys.readouterr().err

    paths = files(tmp_path, runs)
    csv_out, md_out = tmp_path / "out" / "table40.csv", tmp_path / "out" / "table40.md"
    cmd = ["table", "--literature", str(lit), "--dllm", *map(str, paths["dllm"])]
    cmd += ["--ar", *map(str, paths["ar"]), "--out-csv", str(csv_out), "--out-md", str(md_out)]
    assert main(cmd) == 0  # out of range is reported, never an error (Ciro decision 1)
    with csv_out.open(encoding="utf-8", newline="") as h:
        assert len(list(csv.DictReader(h))) == 6
    md = md_out.read_text(encoding="utf-8")
    assert "descriptive" in md and "arXiv 2509.26328" in md
    assert "speedup (t_AR / t_dLLM)" in md and "time ratio (t_dLLM / t_AR)" in md
    assert "dLLM prefill fwd (total)" in md and "dLLM batch fwd (total)" in md
    assert f"dLLM {DLLM_KEY}" in md and f"AR {AR_KEY}" in md
    with csv_out.open(encoding="utf-8", newline="") as h:
        header = next(csv.reader(h))
    assert {"speedup_ar_over_dllm", "time_ratio_dllm_over_ar", "dllm_model", "ar_model"} <= set(
        header
    )
    assert {"dllm_prefill_forwards", "dllm_batch_forwards"} <= set(header)
    assert "speedup" not in header and "time_ratio" not in header

    d, a = memory_runs
    dm, am = write(tmp_path / "dm.json", d), write(tmp_path / "am.json", a)
    mcsv, mmd = tmp_path / "out" / "mem.csv", tmp_path / "out" / "mem.md"
    mem = ["memory", "--dllm", str(dm), "--ar", str(am), "--out-csv", str(mcsv)]
    mem += ["--out-md", str(mmd), "--max-new-tokens", str(MNT)]
    assert main(mem) == 0
    text = mmd.read_text(encoding="utf-8")
    assert "global batch: 16" in text and "measured batches: 16" in text
    with mcsv.open(encoding="utf-8", newline="") as h:
        assert {r["model"] for r in csv.DictReader(h)} == {DLLM_KEY, AR_KEY}
    assert main([*mem[:-2], "--max-new-tokens", "1280"]) == 1


def test_module_exports():
    assert smoke.SMOKE_BATCHES == (1, 8, 16)
