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

# Frozen: changing a name, its order or its type is a new schema version, never an edit of v0.
FROZEN_V0_TYPES = {
    "schema_version": "str",
    "experiment": "str",
    "spec_sha": "str",
    "cell_id": "str",
    "run_id": "str",
    "model": "str",
    "model_revision": "str",
    "paradigm": "str",
    "pairs_with": "str",
    "setting": "str",
    "rate_kind": "str",
    "planner": "str",
    "count_rule": "str",
    "grouping_rule": "str",
    "grouping": "json",
    "k": "int",
    "tau": "float",
    "steps": "int",
    "block_size": "int",
    "max_new_tokens": "int",
    "tag": "str",
    "eos_suppress": "bool",
    "temperature": "float",
    "top_p": "float",
    "seed": "int",
    "sample_seed": "int",
    "dataset": "str",
    "dataset_sha": "str",
    "dataset_revision": "str",
    "benchmark": "str",
    "prompt_condition": "str",
    "n_shots": "int",
    "split": "str",
    "task": "str",
    "doc_id": "int",
    "item_id": "str",
    "pair": "str",
    "lang": "str",
    "src_lang": "str",
    "chat": "bool",
    "prompt_tokens": "int",
    "git_sha": "str",
    "git_dirty": "bool",
    "dtype": "str",
    "run_mode": "str",
    "batch_size": "int",
    "stopped_by": "str",
    "truncated": "bool",
    "quality_status": "str",
    "quality_note": "str",
    "quality_scorer": "str",
    "quality_metric": "str",
    "quality_primary": "float",
    "quality_metric_secondary": "str",
    "quality_secondary": "float",
    "gold_answer": "str",
    "extracted_answer": "str",
    "extraction_failed": "bool",
    "mgsm_final_answer": "float",
    "mgsm_final_correct": "float",
    "lm_eval_until_hit": "str",
    "ifeval_inst_n": "int",
    "ifeval_inst_strict_followed": "int",
    "ifeval_inst_loose_followed": "int",
    "ifeval_has_language_instr": "bool",
    "ifeval_has_length_instr": "bool",
    "ifeval_core_inst_n": "int",
    "ifeval_core_inst_strict_followed": "int",
    "ifeval_core_inst_loose_followed": "int",
    "ifeval_core_prompt_strict": "float",
    "ifeval_core_prompt_loose": "float",
    "chrf_stats": "json",
    "chrf_sentence": "float",
    "chrf_signature": "str",
    "flores_newline_cut": "bool",
    "flores_newline_chars_dropped": "int",
    "flores_empty": "bool",
    "bw_scorer": "str",
    "bw_tau": "float",
    "bw_words": "int",
    "bw_multi": "int",
    "bw_broken": "int",
    "bw_broken_multi": "int",
    "bw_non_word": "int",
    "bw_splice": "int",
    "bw_duplicate": "int",
    "bw_truncation": "int",
    "bw_foreign": "int",
    "lang_fid_lines_eligible": "int",
    "lang_fid_lines_pass": "int",
    "lang_fid_response_pass": "bool",
    "grammar_matches": "int",
    "n_generated": "int",
    "n_content": "int",
    "n_revealed": "int",
    "words_out": "int",
    "out_words": "int",
    "nfe_total": "int",
    "nfe_prefill": "int",
    "nfe_decode": "int",
    "nfe_commit": "int",
    "nfe_gen": "int",
    "nfe_gen_per_word": "float",
    "n_content_fwds": "int",
    "nfe_to_last_content": "int",
    "tpf_content": "float",
    "tpf_raw": "float",
    "requested_total": "int",
    "shortfall_steps": "int",
    "shortfall_positions": "int",
    "flops_total": "int",
    "bytes_core": "float",
    "bytes_total": "float",
    "cost_by_role": "json",
    "cost_bytes_per_param": "float",
    "timing_wall_s": "float",
    "timing_prefill_s": "float",
    "timing_decode_s": "float",
    "peak_mem_allocated_gib": "float",
    "peak_mem_reserved_gib": "float",
}
FROZEN_V0 = tuple(FROZEN_V0_TYPES)


def test_v0_columns_are_frozen():
    assert RESULTS_SCHEMA_VERSION == "items/0"
    assert RESULTS_COLUMNS_V0 == FROZEN_V0
    assert len(set(RESULTS_COLUMNS_V0)) == len(RESULTS_COLUMNS_V0)
    assert COLUMN_TYPES == FROZEN_V0_TYPES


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
    assert empty["nfe_to_last_content"] is None  # no content token: not computed, not 0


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


def test_condition_table_equals_the_dataset_builders():
    from dllm_planners.analysis.items import CONDITIONS
    from dllm_planners.data.benchmarks import BUILDERS

    assert set(CONDITIONS) == set(BUILDERS)


def test_dataset_sha_is_checked_against_the_committed_metadata(tmp_path):
    import json

    from dllm_planners.analysis.items import check_dataset_meta
    from dllm_planners.data.io import read_dataset
    from dllm_planners.models.registry import ROOT

    _, sha = read_dataset(ROOT / "datasets" / "mgsm-cot-8shot-v1-pilot.jsonl")
    assert check_dataset_meta("mgsm-cot-8shot-v1-pilot", sha).name == "mgsm-cot-8shot-v1.meta.json"
    # the 8-shot pilot renamed as the 0-shot pilot: the name parses, the sha does not match
    assert dataset_condition("mgsm-cot-0shot-v1-pilot")[2] == 0
    with pytest.raises(ValueError, match="renamed or edited"):
        check_dataset_meta("mgsm-cot-0shot-v1-pilot", sha)
    with pytest.raises(ValueError, match="no recorded sha256"):
        check_dataset_meta("ifeval-v1-pilot", sha, tmp_path)  # no metadata file
    (tmp_path / "ifeval-v1.meta.json").write_text(json.dumps({"files": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no recorded sha256"):
        check_dataset_meta("ifeval-v1-pilot", sha, tmp_path)  # file not listed


def test_seeded_subsample_of_main_is_checked_against_its_own_meta_and_source(tmp_path):
    import importlib.util
    import json

    from dllm_planners.analysis.items import check_dataset_meta
    from dllm_planners.data.io import read_dataset
    from dllm_planners.models.registry import ROOT

    assert dataset_condition("mgsm-cot-0shot-v1-main-r50s0") == (
        "mgsm",
        "mgsm-cot-0shot",
        0,
        "main-r50s0",
    )
    spec = importlib.util.spec_from_file_location(
        "build_benchmarks_script", ROOT / "scripts" / "build_benchmarks.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    source = ROOT / "datasets" / "ifeval-v1-main.jsonl"
    (tmp_path / "ifeval-v1.meta.json").write_text(
        (ROOT / "datasets" / "ifeval-v1.meta.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    out = tmp_path / "ifeval-v1-main-r5s0.jsonl"
    assert script.cmd_subsample(source, 5, 0, out) == 0
    _, sha = read_dataset(out)
    got = check_dataset_meta("ifeval-v1-main-r5s0", sha, tmp_path)
    assert got.name == "ifeval-v1-main-r5s0.meta.json"
    with pytest.raises(ValueError, match="does not match"):
        check_dataset_meta("ifeval-v1-main-r5s0", "0" * 64, tmp_path)  # edited file
    meta = json.loads(got.read_text(encoding="utf-8"))
    meta["source_sha256"] = "1" * 64  # drawn from another file than the recorded -main
    got.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        check_dataset_meta("ifeval-v1-main-r5s0", sha, tmp_path)
    with pytest.raises(ValueError, match="no subsample metadata"):
        check_dataset_meta("ifeval-v1-main-r6s0", sha, tmp_path)


def test_contrast_rows_refuse_to_pool_benchmarks_conditions_or_experiments():
    rows = [
        _cr("m", "k2", "es", "p1", 0, 1.0, benchmark="mgsm", prompt_condition="mgsm-cot-0shot"),
        _cr(
            "m",
            "k2",
            "es",
            "p2",
            0,
            0.0,
            benchmark="flores",
            prompt_condition="flores-plus-devtest",
        ),
    ]
    with pytest.raises(ValueError, match="several benchmark"):
        contrast_rows(rows, "quality_primary")
    out, _ = contrast_rows(rows, "quality_primary", where=lambda r: r["benchmark"] == "mgsm")
    assert len(out) == 1
    keys = ("model", "setting", "lang", "benchmark", "prompt_condition")
    out, _ = contrast_rows(rows, "quality_primary", cell_keys=keys)
    assert {r["cell"][3] for r in out} == {"mgsm", "flores"}
    two_exp = [rows[0], {**rows[0], "experiment": "other", "pair": "p3"}]
    with pytest.raises(ValueError, match="several experiment"):
        contrast_rows(two_exp, "quality_primary")


def test_shrink_problems(tmp_path):
    from dllm_planners.analysis.items import ItemsReport, shrink_problems

    path = tmp_path / "items.csv"
    a, b = _row(run_id="r1", item_id="mgsm-es-0001"), _row(run_id="r1", item_id="mgsm-es-0002")
    assert shrink_problems(ItemsReport(rows=[a, b]), path) == []  # no file yet
    write_items_csv(path, [a, b])
    assert shrink_problems(ItemsReport(rows=[a, b]), path) == []
    lost = shrink_problems(ItemsReport(rows=[a]), path)
    assert len(lost) == 1 and "1 existing row(s) would be lost" in lost[0]
    gaps = shrink_problems(ItemsReport(rows=[a, b], missing=["r2"], partial=["r3"]), path)
    assert gaps == ["r2: no run directory", "r3: partial cell (no rows)"]
    path.write_text("old,header\n", encoding="utf-8")
    assert "cannot be compared" in shrink_problems(ItemsReport(rows=[a, b]), path)[0]
    # --complete-only: missing and partial cells are listed apart, not problems; lost rows still are
    from dllm_planners.analysis.items import excluded_cells

    gaps = ItemsReport(rows=[a, b], missing=["r2"], partial=["r3"])
    assert shrink_problems(gaps, tmp_path / "none.csv", complete_only=True) == []
    assert excluded_cells(gaps) == [
        "r2: no run directory",
        "r3: partial cell, not all its items are decoded",
    ]
    write_items_csv(path, [a, b])
    assert len(shrink_problems(ItemsReport(rows=[a]), path, complete_only=True)) == 1


def test_broken_words_tau_of_a_sample_without_words():
    from dllm_planners.analysis.items import broken_words_by_sample

    word = {
        "sample_id": "s1",
        "kind": "word",
        "tau": 2.0,
        "skip": None,
        "multi_token": False,
        "by_tau": {"2.0": {"broken": False, "subtype": None, "truncation": None, "foreign": None}},
    }
    rows = [
        {"sample_id": "s1", "kind": "sample", "lang": "es", "n_words": 1},
        word,
        {"sample_id": "s2", "kind": "sample", "lang": "es", "n_words": 0},
    ]
    out = broken_words_by_sample(rows)
    assert out["s2"]["bw_tau"] == 2.0 and out["s2"]["bw_words"] == 0
    assert broken_words_by_sample([rows[2]])["s2"]["bw_tau"] is None


def test_draft_schema_map_covers_the_draft_and_names_real_columns():
    from dllm_planners.analysis.items_draft_map import DRAFT_SCHEMA_MAP, NEW_IN_V0, STATUSES

    assert len(DRAFT_SCHEMA_MAP) == 145  # results-schema.md §4 (spec-claude draft)
    for name, (status, ours, _note) in DRAFT_SCHEMA_MAP.items():
        assert status in STATUSES, name
        if status in ("kept", "redefined", "renamed", "merged"):
            assert ours in RESULTS_COLUMNS_V0, name
        else:
            assert ours is None, name
        if status == "kept":
            assert ours == name, name
    referenced = {ours for _, ours, _ in DRAFT_SCHEMA_MAP.values() if ours}
    assert set(RESULTS_COLUMNS_V0) == referenced | set(NEW_IN_V0)
    assert not referenced & set(NEW_IN_V0)
    for same_name in ("experiment", "benchmark", "dtype", "bytes_total"):
        assert DRAFT_SCHEMA_MAP[same_name][0] == "redefined"


@pytest.mark.parametrize(
    ("by_role", "words", "nfe_gen", "per_word"),
    [
        # batched engine row: prefill is reported apart, never in the generation cost
        ({"prefill": 6, "decode": 20, "commit": 4}, 12, 24, 2.0),
        # the same row decoded alone: prefill 1, identical decode and commit -> same cost per word
        ({"prefill": 1, "decode": 20, "commit": 4}, 12, 24, 2.0),
        # AR loop row (k = 1): a prefill forward that forces token 1, then one forward per token
        ({"prefill": 1, "decode": 9}, 5, 9, 1.8),
        # a role absent from nfe_by_role ran 0 forwards (a number, not null)
        ({"prefill": 1}, 3, 0, 0.0),
        # no words (or none counted): the ratio is null, the count is not
        ({"prefill": 1, "decode": 4}, 0, 4, None),
        ({"prefill": 1, "decode": 4}, None, 4, None),
    ],
)
def test_generation_cost_columns(by_role, words, nfe_gen, per_word):
    from dllm_planners.analysis.items import generation_cost_columns

    got = generation_cost_columns(by_role, words)
    assert got == {"nfe_gen": nfe_gen, "nfe_gen_per_word": per_word}
    assert RESULTS_COLUMNS_V0.index("nfe_gen") > RESULTS_COLUMNS_V0.index("nfe_commit")
    assert "nfe_per_word" not in RESULTS_COLUMNS_V0  # the pooled contrast stat is not a column


def test_contrast_rows_nfe_gen_per_word_is_pooled_and_nfe_per_word_is_unchanged():
    rows = [
        _row(
            model="m",
            setting="k1",
            lang="es",
            pair="p",
            seed=0,
            nfe_total=30,
            nfe_gen=24,
            words_out=12,
            out_words=10,
        ),
        _row(model="m", setting="k1", lang="es", pair="q", seed=0, nfe_total=9, words_out=None),
    ]
    gen, dropped = contrast_rows(rows, "nfe_gen_per_word")  # nfe_gen / out_words (\p{L}+)
    assert [r["stats"] for r in gen] == [(24.0, 10.0)] and dropped == 1
    old, _ = contrast_rows(rows, "nfe_per_word")  # still nfe_total / words_out
    assert [r["stats"] for r in old] == [(30.0, 12.0)]


def test_row_batch_size_is_the_real_size_of_the_row_batch():
    """hf-generate rows at B > 1 carry the size of the batch they were generated in (from the
    manifest's recorded batches, a short last batch included); engine batched rows read
    `totals.batch`; loop rows are 1."""
    from dllm_planners.analysis.items import recorded_batch_sizes, row_batch_size

    gen = {
        "regime": {
            "engine": {
                "name": "hf-generate",
                "batch_size": 4,
                "batches": [["a", "b", "c", "d"], ["e"]],
            }
        }
    }
    sizes = recorded_batch_sizes(gen)
    assert row_batch_size({"sample_id": "b", "totals": {}}, sizes) == 4
    assert row_batch_size({"sample_id": "e", "totals": {}}, sizes) == 1
    batched = {"sample_id": "x", "totals": {"batch": {"batch_size": 3}}}
    assert row_batch_size(batched, {}) == 3
    assert recorded_batch_sizes({"regime": {}}) == {}
    assert row_batch_size({"sample_id": "a", "totals": {}}, {}) == 1


def _letters_result(pieces, ids, *, spans=True):
    """A result.json-like dict: tokens with char spans inside output_text."""
    text = "".join(pieces)
    tokens, start = [], 0
    for tid, piece in zip(ids, pieces, strict=True):
        tok = {"id": tid, "reveal_fwd": 0}
        if spans:
            tok["char_span"] = [start, start + len(piece)]
        tokens.append(tok)
        start += len(piece)
    return {"output_text": text, "tokens": tokens, "output_ids": list(ids)}


def test_items_out_words_and_shortfall_columns():
    from dllm_planners.analysis.items import grouping_column, out_words, shortfall_columns

    # out_words: \p{L}+ words before the first stop token (spec-final §2.6); a mask piece is
    # special and left out; digits and punctuation are not words
    res = _letters_result(
        ["paso", ":", " 3", " total", ".", "<stop>", " más"], [1, 2, 3, 4, 5, 99, 6]
    )
    assert out_words(res, stop_ids={99}, special_ids={99, 98}) == 2
    masked = _letters_result(["hola", "<|mask|>", " mundo"], [1, 98, 2])
    assert out_words(masked, stop_ids={99}, special_ids={99, 98}) == 2
    no_spans = _letters_result(["hola"], [1], spans=False)
    assert out_words(no_spans, stop_ids={99}, special_ids={99}) is None  # not computed, not 0
    assert out_words(_letters_result([], []), stop_ids={99}, special_ids={99}) == 0

    def step(role, requested=None, shortfall=None, legacy=False):
        row = {"role": role}
        if not legacy:
            row.update(requested=requested, shortfall=shortfall)
        return row

    arm = [step("prefill"), step("decode", 4, 0), step("decode", 4, 2), step("decode", 3, 1)]
    arm.append(step("commit"))
    assert shortfall_columns(arm) == {
        "requested_total": 11,
        "shortfall_steps": 2,
        "shortfall_positions": 3,
    }
    nulls = dict.fromkeys(("requested_total", "shortfall_steps", "shortfall_positions"))
    assert shortfall_columns([step("decode", legacy=True)] * 3) == nulls  # old traces
    assert shortfall_columns([step("decode"), step("decode")]) == nulls  # threshold: no k
    assert shortfall_columns([step("decode", 4, 0), step("decode")]) == nulls  # mixed: no total
    assert shortfall_columns([]) == nulls
    zero = shortfall_columns([step("decode", 2, 0)])
    assert zero == {"requested_total": 2, "shortfall_steps": 0, "shortfall_positions": 0}

    planner = {"grouping": {"rule": "shifted-boundary", "params": {"shift": 1}}}
    assert grouping_column(planner) == {"rule": "shifted-boundary", "params": {"shift": 1}}
    assert grouping_column({"grouping": {"rule": "co-reveal"}}) == {
        "rule": "co-reveal",
        "params": {},
    }
    assert grouping_column({}) is None


def test_nfe_gen_per_word_uses_out_words():
    from dllm_planners.analysis.items import CONTRAST_STATS, generation_cost_columns

    assert CONTRAST_STATS["nfe_gen_per_word"] == ("nfe_gen", "out_words")
    assert CONTRAST_STATS["nfe_per_word"] == ("nfe_total", "words_out")  # unchanged
    got = generation_cost_columns({"prefill": 1, "decode": 20, "commit": 4}, out_words=8)
    assert got == {"nfe_gen": 24, "nfe_gen_per_word": 3.0}


def test_out_words_equals_the_speed_scripts_word_count():
    r"""Items `out_words` (char spans of the trace) and the speed scripts' `count_words` (decoded
    ids) count the same `\p{L}+` words on the same output."""
    from dllm_planners.analysis.items import out_words
    from dllm_planners.speed.dllm import count_words

    table = {1: "¿Cómo", 2: " están", 3: "?", 4: " Hay", 5: " 3", 6: "cm", 98: "<m>", 99: "<s>"}
    ids = [1, 2, 3, 98, 4, 5, 6, 99]
    res = _letters_result([table[i] for i in ids], ids)
    decode = lambda xs: "".join(table[i] for i in xs)  # noqa: E731
    special = {98, 99}
    assert out_words(res, stop_ids={99}, special_ids=special) == 4
    assert count_words(decode, ids, frozenset(special)) == 4  # Cómo, están, Hay, cm


def test_out_words_applies_the_flores_cut_only_when_asked():
    # OD-74 / spec-final 2.6: the first line after the stripped start, as broken_words@2 counts
    res = _letters_result(
        ["\n", "Hola", " mundo.\nAdemás", " explico", "<stop>", " x"], [5, 1, 2, 3, 99, 4]
    )
    from dllm_planners.analysis.items import out_words

    kw = {"stop_ids": {99}, "special_ids": {99}}
    assert out_words(res, **kw) == 4
    assert out_words(res, newline=True, **kw) == 2  # straddling token cut at the newline
    assert out_words(_letters_result(["\n\nHola", " mundo"], [1, 2]), newline=True, **kw) == 2
    no_spans = _letters_result(["hola"], [1], spans=False)
    assert out_words(no_spans, newline=True, **kw) is None


def test_out_words_by_language_final_review_b():
    """Words per language: es and en keep `\\p{L}+` (values pinned, experiment 1 must not move),
    bn and te take the `broken_words@2` word (the vowel signs are not `\\p{L}`), ja, th and zh
    have no word count (null, never 0)."""
    from dllm_planners.analysis.items import generation_cost_columns, out_words

    kw = {"stop_ids": {99}, "special_ids": {99}}
    es = _letters_result(["¿Cómo", " están", "?", " Hay", " 3", "cm"], [1, 2, 3, 4, 5, 6])
    en = _letters_result(["The", " team", " won", " 3", " games", "."], [1, 2, 3, 4, 5, 6])
    for lang in (None, "es", "en", "de", "fr", "ru", "sw"):
        assert out_words(es, lang=lang, **kw) == 4
        assert out_words(en, lang=lang, **kw) == 4
    te = _letters_result(["నేను", " ఇంటికి", " వెళ్తున్నాను"], [1, 2, 3])
    bn = _letters_result(["আমি", " বাংলায়", " কথা", " বলি"], [1, 2, 3, 4])
    assert out_words(te, lang="te", **kw) == 3
    assert out_words(bn, lang="bn", **kw) == 4
    # `\p{L}+` alone splits Telugu and Bengali words at the vowel signs [measured: 2026-11-28]
    assert out_words(te, **kw) == 11
    assert out_words(bn, **kw) == 6
    ja = _letters_result(["これは", "テスト", "です"], [1, 2, 3])
    for lang in ("ja", "th", "zh"):
        assert out_words(ja, lang=lang, **kw) is None
    # the cost per word of such a row is null, not 0
    assert generation_cost_columns({"decode": 20}, None)["nfe_gen_per_word"] is None
