"""Per-item results rows (`analysis/items.py`): the frozen v0 column list, the typed CSV round
trip (null stays null, 0 stays 0, False stays False), the dataset-name table and the adapter to
`analysis/contrasts.py` rows. The chain from real bench runs is tested end to end in
`tests/integration/test_items_e2e.py`."""

import pytest

from dllm_planners.analysis.items import (
    COLUMN_TYPES,
    RESULTS_COLUMNS_V0,
    RESULTS_SCHEMA_VERSION,
    content_counts,
    contrast_rows,
    dataset_condition,
    read_items_csv,
    write_items_csv,
)

# Frozen: changing this list (names or order) is a new schema version, never an edit of v0.
FROZEN_V0 = (
    "schema_version",
    "experiment",
    "spec_sha",
    "cell_id",
    "run_id",
    "model",
    "model_revision",
    "paradigm",
    "pairs_with",
    "setting",
    "rate_kind",
    "planner",
    "count_rule",
    "grouping_rule",
    "k",
    "tau",
    "steps",
    "block_size",
    "max_new_tokens",
    "tag",
    "temperature",
    "top_p",
    "seed",
    "sample_seed",
    "dataset",
    "dataset_sha",
    "dataset_revision",
    "benchmark",
    "prompt_condition",
    "n_shots",
    "split",
    "task",
    "doc_id",
    "item_id",
    "pair",
    "lang",
    "src_lang",
    "chat",
    "prompt_tokens",
    "git_sha",
    "git_dirty",
    "dtype",
    "run_mode",
    "batch_size",
    "stopped_by",
    "truncated",
    "quality_status",
    "quality_note",
    "quality_scorer",
    "quality_metric",
    "quality_primary",
    "quality_metric_secondary",
    "quality_secondary",
    "gold_answer",
    "extracted_answer",
    "extraction_failed",
    "lm_eval_until_hit",
    "ifeval_inst_n",
    "ifeval_inst_strict_followed",
    "ifeval_inst_loose_followed",
    "chrf_stats",
    "chrf_sentence",
    "chrf_signature",
    "flores_newline_cut",
    "flores_newline_chars_dropped",
    "flores_empty",
    "bw_scorer",
    "bw_tau",
    "bw_words",
    "bw_multi",
    "bw_broken",
    "bw_broken_multi",
    "bw_non_word",
    "bw_splice",
    "bw_duplicate",
    "bw_truncation",
    "bw_foreign",
    "lang_fid_lines_eligible",
    "lang_fid_lines_pass",
    "lang_fid_response_pass",
    "grammar_matches",
    "n_generated",
    "n_content",
    "n_revealed",
    "words_out",
    "nfe_total",
    "nfe_prefill",
    "nfe_decode",
    "nfe_commit",
    "n_content_fwds",
    "nfe_to_last_content",
    "tpf_content",
    "tpf_raw",
    "flops_total",
    "bytes_core",
    "bytes_total",
    "cost_by_role",
    "cost_bytes_per_param",
    "timing_wall_s",
    "timing_prefill_s",
    "timing_decode_s",
    "peak_mem_allocated_gib",
    "peak_mem_reserved_gib",
)


def test_v0_columns_are_frozen():
    assert RESULTS_SCHEMA_VERSION == "items/0"
    assert RESULTS_COLUMNS_V0 == FROZEN_V0
    assert len(set(RESULTS_COLUMNS_V0)) == len(RESULTS_COLUMNS_V0)
    assert set(COLUMN_TYPES) == set(RESULTS_COLUMNS_V0)


def _row(**values):
    row = dict.fromkeys(RESULTS_COLUMNS_V0)
    row.update(schema_version=RESULTS_SCHEMA_VERSION, experiment="e", item_id="mgsm-es-0001")
    row.update(values)
    return row


def test_csv_round_trip_keeps_null_zero_and_false_apart(tmp_path):
    rows = [
        _row(
            quality_primary=0.0,
            extraction_failed=False,
            nfe_commit=0,
            chrf_stats=[1, 2, 0],
            cost_by_role={"decode": {"n_forwards": 3}},
            tau=0.9,
            git_dirty=True,
        ),
        _row(item_id="mgsm-es-0002"),  # every other value null
    ]
    path = write_items_csv(tmp_path / "items.csv", rows)
    back = read_items_csv(path)
    assert back == rows
    assert back[1]["quality_primary"] is None and back[0]["quality_primary"] == 0.0
    assert back[0]["extraction_failed"] is False and back[1]["extraction_failed"] is None
    assert back[0]["nfe_commit"] == 0 and isinstance(back[0]["nfe_commit"], int)
    assert not (tmp_path / "items.csv.tmp").exists()


def test_csv_refuses_empty_strings_wrong_columns_and_other_versions(tmp_path):
    with pytest.raises(ValueError, match="empty string"):
        write_items_csv(tmp_path / "a.csv", [_row(task="")])
    with pytest.raises(ValueError, match="columns"):
        write_items_csv(tmp_path / "b.csv", [{**_row(), "extra": 1}])
    with pytest.raises(ValueError, match="schema_version"):
        write_items_csv(tmp_path / "c.csv", [_row(schema_version="items/9")])
    with pytest.raises(TypeError, match="quality_primary"):
        write_items_csv(tmp_path / "d.csv", [_row(quality_primary="1")])
    path = write_items_csv(tmp_path / "e.csv", [_row()])
    text = path.read_text(encoding="utf-8").replace(",experiment,", ",experiment_x,", 1)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        read_items_csv(path)


def test_dataset_condition_table():
    assert dataset_condition("mgsm-cot-0shot-v1-pilot") == ("mgsm", "mgsm-cot-0shot", 0, "pilot")
    assert dataset_condition("mgsm-cot-8shot-v1-sub100") == ("mgsm", "mgsm-cot-8shot", 8, "sub100")
    assert dataset_condition("flores-plus-devtest-v1") == (
        "flores",
        "flores-plus-devtest",
        0,
        "full",
    )
    assert dataset_condition("mmluprox-lite-cot-0shot-v1-main")[0] == "mmluprox"
    for bad in ("es-handwritten-v1", "mgsm-cot-0shot", "mgsm-cot-4shot-v1"):
        with pytest.raises(ValueError, match="benchmark"):
            dataset_condition(bad)


def test_content_counts_tpf_inputs():
    # 3 content tokens revealed at fwds 0, 0, 2, then the stop (fwd 3) and a tail (fwd 4)
    result = {
        "output_ids": [5, 6, 7, 99, 8],
        "tokens": [
            {"id": t, "reveal_fwd": f}
            for t, f in zip([5, 6, 7, 99, 8], [0, 0, 2, 3, 4], strict=True)
        ],
    }
    steps = [{"fwd": f, "chosen": c} for f, c in [(0, [10, 11]), (1, []), (2, [12]), (3, [13, 14])]]
    c = content_counts(result, steps, {99})
    assert c == {
        "n_generated": 5,
        "n_content": 3,
        "n_revealed": 5,
        "n_content_fwds": 2,
        "nfe_to_last_content": 3,
    }
    empty = content_counts({"output_ids": [99], "tokens": [{"id": 99, "reveal_fwd": 0}]}, [], {99})
    assert empty["n_content"] == 0 and empty["n_content_fwds"] == 0
    assert empty["nfe_to_last_content"] == 0


def _cr(model, setting, lang, pair, seed, value, **extra):
    return _row(
        model=model,
        setting=setting,
        lang=lang,
        pair=pair,
        seed=seed,
        item_id=f"x-{lang}-{pair}",
        quality_primary=value,
        **extra,
    )


def test_contrast_rows_use_the_pair_as_item_and_keep_the_seed_out_of_the_cell():
    rows = [
        _cr("m", "k2", "es", "mgsm-0001", 0, 1.0),
        _cr("m", "k2", "es", "mgsm-0001", 1, 0.0),
        _cr("m", "k2", "en", "mgsm-0001", 0, 1.0),
        _cr("m", "k2", "en", "mgsm-0002", 0, None),  # not scored: dropped, counted
    ]
    out, dropped = contrast_rows(rows, "quality_primary")
    assert dropped == 1
    assert {r["cell"] for r in out} == {("m", "k2", "es"), ("m", "k2", "en")}
    assert {r["item"] for r in out} == {"mgsm-0001"}
    assert sorted(r["seed"] for r in out if r["cell"][2] == "es") == [0, 1]
    assert all(r["stats"] == (1.0,) or r["stats"] == (0.0,) for r in out)


def test_contrast_rows_pooled_stats():
    rows = [
        _row(model="m", setting="k1", lang="es", pair="p", seed=0, bw_broken=2, bw_words=40),
        _row(
            model="m",
            setting="k1",
            lang="es",
            pair="q",
            seed=0,
            chrf_stats=[1, 2, 3],
            ifeval_inst_n=3,
            ifeval_inst_strict_followed=2,
        ),
    ]
    bw, d1 = contrast_rows(rows, "broken_per_100")
    assert [r["stats"] for r in bw] == [(2.0, 40.0)] and d1 == 1
    chrf, _ = contrast_rows(rows, "chrf")
    assert [r["stats"] for r in chrf] == [(1.0, 2.0, 3.0)]
    inst, _ = contrast_rows(rows, "ifeval_inst_strict")
    assert [r["stats"] for r in inst] == [(2.0, 3.0)]
    with pytest.raises(ValueError, match="unknown"):
        contrast_rows(rows, "bleu")
