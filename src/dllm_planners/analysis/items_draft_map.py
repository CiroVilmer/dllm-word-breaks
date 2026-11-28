"""How the v0 results rows (`analysis/items.py`) relate to the one-shot draft schema
`specs/comparison_experiment/spec-claude/results-schema.md` (§4, 145 columns; a draft, not the
contract). Machine-readable so a test can check it covers every draft column and names only
real v0 columns. Not reviewed by a human.

Statuses:
- `kept`: same name, same meaning;
- `redefined`: same name (or the obvious successor), a DIFFERENT meaning or value set (see
  the note);
- `renamed`: same meaning, our name;
- `merged`: folded into a generic column (the note says which);
- `deferred`: not in v0; needs a package that does not exist yet (timing, batch, exposure, E3b
  arms, language fidelity values) or a join on `run_id` with the manifest / registry;
- `dropped`: not stored because it is derivable from stored columns.
"""

from __future__ import annotations

STATUSES = ("kept", "redefined", "renamed", "merged", "deferred", "dropped")

# draft column -> (status, our column or None, note)
DRAFT_SCHEMA_MAP: dict[str, tuple[str, str | None, str]] = {
    # 4.1 identity and condition
    "schema_version": ("redefined", "schema_version", "value 'items/0', not 'results/1'"),
    "row_id": ("deferred", None, "the key is (run_id, item_id) while run_mode is only 'trace'"),
    "experiment": (
        "redefined",
        "experiment",
        "the spec name (repo convention), NOT the draft's stage label e0/pilot/e2/e3a/e3b",
    ),
    "spec_name": ("renamed", "experiment", "spec `name`"),
    "spec_sha256": ("renamed", "spec_sha", ""),
    "run_id": ("kept", "run_id", ""),
    "cell_id": ("kept", "cell_id", ""),
    "benchmark": (
        "redefined",
        "benchmark",
        "values mgsm, mmluprox, ifeval, flores (the dataset id prefixes), not mmlu_prox_lite / "
        "flores_plus",
    ),
    "benchmark_condition": (
        "renamed",
        "prompt_condition",
        "the dataset condition name, e.g. mgsm-cot-8shot",
    ),
    "item_id": ("kept", "item_id", ""),
    "parallel_id": ("renamed", "pair", "DatasetItem.pair, e.g. mgsm-0042"),
    "split_role": ("renamed", "split", "pilot / main / subN / full, from the dataset file name"),
    "in_q29_subsample": ("deferred", None, "derivable: split == 'sub100' files"),
    "in_timing_subsample": ("deferred", None, "no timing subsample exists yet"),
    "lang": ("kept", "lang", "output language"),
    "src_lang": ("kept", "src_lang", ""),
    "model_key": ("renamed", "model", "registry key"),
    "model_hf_id": ("deferred", None, "manifest model.hf_id (join on run_id)"),
    "paradigm": ("kept", "paradigm", ""),
    "family": ("deferred", None, "not defined in code; paradigm covers full vs block vs AR"),
    "model_cell": ("deferred", None, "spec.md cell names are not in code; use model + setting"),
    "pair_id": ("deferred", None, "derivable from pairs_with (AR rows) and the registry pairs"),
    "pair_type": ("deferred", None, "registry/spec metadata, not in code"),
    "pair_role": ("deferred", None, "derivable: paradigm == autoregressive"),
    "planner_count_rule": ("renamed", "count_rule", "manifest planner.count.rule"),
    "planner_grouping_rule": ("renamed", "grouping_rule", "manifest planner.grouping.rule"),
    "planner_published_name": ("deferred", None, "published planners (E3a-2) not built"),
    "planner_params": ("merged", "k", "k, tau and steps columns; other parameters deferred"),
    "speed_point": (
        "renamed",
        "setting",
        "the bench cell slug without the seed (k2, steps32, tau0.9, ar, plus -noeos/-tag)",
    ),
    "is_primary_point": ("deferred", None, "the primary point is a spec decision, not in code"),
    "k_tokens_per_step": ("renamed", "k", ""),
    "tau": ("kept", "tau", ""),
    "block_size": ("kept", "block_size", "manifest regime.block_size"),
    "sub_block_size": ("deferred", None, "no cache modes yet"),
    "sub_block_cache": ("deferred", None, "no cache modes yet"),
    "eos_suppress": (
        "kept",
        "eos_suppress",
        "from manifest regime.begin_suppress_ids; null for models without it. The `tag` also "
        "carries the `noeos` marker",
    ),
    "max_new_tokens": ("kept", "max_new_tokens", ""),
    "n_shots": ("kept", "n_shots", "from the dataset condition"),
    "chat_template": ("renamed", "chat", "manifest prompt.chat"),
    "prompt_route": ("deferred", None, "manifest regime.prompt_source (AR only)"),
    "decoding": ("dropped", None, "derivable from temperature"),
    "temperature": ("kept", "temperature", ""),
    "top_p": ("kept", "top_p", ""),
    "top_k_sampling": ("deferred", None, "Dream sampling detail, manifest"),
    "seed": ("kept", "seed", "cell seed"),
    "sample_seed": ("kept", "sample_seed", "result.json seed"),
    "run_mode": ("kept", "run_mode", "always 'trace' in v0"),
    "batch_size": ("kept", "batch_size", "real size of the row's batch; 1 for the loop engine"),
    "batch_id": ("deferred", None, "batch mode not built"),
    "batch_slot": ("deferred", None, "batch mode not built"),
    "repeat_idx": ("deferred", None, "timing mode not built"),
    "is_warmup": ("deferred", None, "timing mode not built"),
    "forced_length": ("deferred", None, "batch mode not built"),
    "prompt_len_bucket": ("deferred", None, "batch mode not built"),
    # 4.2 provenance
    "git_sha": ("kept", "git_sha", ""),
    "git_dirty": ("kept", "git_dirty", ""),
    "model_revision": ("kept", "model_revision", ""),
    "dataset_hf_id": ("deferred", None, "inside DatasetItem.source"),
    "dataset_revision": ("kept", "dataset_revision", "parsed from DatasetItem.source"),
    "dataset_sha256": ("renamed", "dataset_sha", ""),
    "gpu_name": ("deferred", None, "manifest hardware (join on run_id)"),
    "gpu_exclusive": ("deferred", None, "manifest hardware"),
    "nvidia_smi_snapshot": ("deferred", None, "not recorded yet"),
    "driver_version": ("deferred", None, "manifest hardware"),
    "cuda_version": ("deferred", None, "manifest versions"),
    "dtype": (
        "redefined",
        "dtype",
        "the effective torch dtype string, e.g. 'torch.bfloat16', not 'bfloat16'",
    ),
    "attn_impl": ("deferred", None, "manifest dtype.attn_impl"),
    "python_version": ("deferred", None, "manifest versions"),
    "torch_version": ("deferred", None, "manifest versions"),
    "transformers_version": ("deferred", None, "manifest versions"),
    "scorer_versions": ("merged", "quality_scorer", "quality_scorer, chrf_signature, bw_scorer"),
    "metric_versions": ("merged", "bw_scorer", "bw_scorer and quality_metric"),
    "manifest_path": ("dropped", None, "runs/<run_id>/manifest.json"),
    "trace_path": ("dropped", None, "runs/<run_id>/samples/<item_id>/"),
    "written_at_utc": ("deferred", None, "file mtime; not stored"),
    # 4.3 status and validity
    "status": (
        "merged",
        "quality_status",
        "quality status only (scored / unsupported / no_scorer); no decode-error or OOM rows",
    ),
    "exclusion_reason": ("deferred", None, "no exclusion rules implemented"),
    "stopped_by": ("kept", "stopped_by", ""),
    "truncated": ("kept", "truncated", "stopped_by == 'length'"),
    "bw_metric_valid": ("deferred", None, "the broken-word gate has not run"),
    # 4.4 quality
    "score_primary": (
        "redefined",
        "quality_primary",
        "null for FLORES (corpus metric: use chrf_stats), not the sentence chrF++",
    ),
    "gold_answer": ("kept", "gold_answer", ""),
    "extracted_answer": ("kept", "extracted_answer", ""),
    "mgsm_flexible_correct": ("merged", "quality_primary", "quality_metric names the metric"),
    "mgsm_strict_correct": ("merged", "quality_secondary", ""),
    "mgsm_extraction_failed": ("merged", "extraction_failed", ""),
    "mmlu_lmeval_correct": ("merged", "quality_primary", ""),
    "mmlu_symmetric_correct": ("deferred", None, "the symmetric regex scorer is not built"),
    "mmlu_extraction_failed": ("merged", "extraction_failed", ""),
    "ifeval_prompt_strict": ("merged", "quality_primary", ""),
    "ifeval_prompt_loose": ("merged", "quality_secondary", ""),
    "ifeval_inst_n": ("kept", "ifeval_inst_n", ""),
    "ifeval_inst_strict_followed": ("kept", "ifeval_inst_strict_followed", ""),
    "ifeval_inst_loose_followed": ("kept", "ifeval_inst_loose_followed", ""),
    "chrf_stats": ("kept", "chrf_stats", "24 counts, sacrebleu layout"),
    "ifeval_has_language_instr": ("kept", "ifeval_has_language_instr", ""),
    "ifeval_has_length_instr": ("kept", "ifeval_has_length_instr", ""),
    # 4.5 language and form
    "out_words": (
        "kept",
        "out_words",
        "\\p{L}+ words before the stop token (spec-final §2.6; plan 2026-11-08 Task 8), special "
        "tokens left out",
    ),
    "out_chars": ("deferred", None, "not stored (no output text in the rows)"),
    "out_tokens_content": ("renamed", "n_content", ""),
    "out_tokens_raw": ("renamed", "n_revealed", "distinct revealed positions, not n_generated"),
    "multi_token_words": (
        "deferred",
        None,
        "bw_multi counts only the multi-token words broken_words@2 scores",
    ),
    "tokens_per_word": ("dropped", None, "n_content / out_words"),
    "lang_fid_lines_eligible": ("kept", "lang_fid_lines_eligible", "null until built"),
    "lang_fid_lines_pass": ("kept", "lang_fid_lines_pass", "null until built"),
    "lang_fid_response_pass": ("kept", "lang_fid_response_pass", "null until built"),
    "bw_scored_words": ("renamed", "bw_words", ""),
    "bw_scored_multitoken": ("renamed", "bw_multi", ""),
    "bw_broken": ("kept", "bw_broken", ""),
    "bw_nonword": ("renamed", "bw_non_word", ""),
    "bw_splice": ("kept", "bw_splice", ""),
    "bw_duplicate": ("kept", "bw_duplicate", ""),
    "bw_truncation_sublabel": ("renamed", "bw_truncation", ""),
    "bw_foreign": ("kept", "bw_foreign", ""),
    "bw_zipf_tau": ("renamed", "bw_tau", "the primary tau the rows were scored at"),
    "grammar_matches": ("kept", "grammar_matches", "null until built"),
    # 4.6 exposure and planner validity
    # renamed exp_multitoken_words -> exp_multipiece_words in spec-final (deviation log P22)
    "exp_multipiece_words": ("deferred", None, "exposure columns not built"),
    "exp_cocommitted_words": ("deferred", None, "exposure columns not built"),
    "exp_cross_edge_words": ("deferred", None, "exposure columns not built"),
    "steps_total": ("merged", "nfe_decode", "nfe_decode / nfe_total"),
    "shortfall_steps": (
        "redefined",
        "shortfall_steps",
        "decode steps with shortfall > 0, shortfall = requested - revealed and requested = "
        "min(k, candidates) (plan 2026-11-08 global constraints), not 'fewer than k eligible'; "
        "null without k and in older traces",
    ),
    "shortfall_positions": (
        "redefined",
        "shortfall_positions",
        "sum of shortfall over decode steps (requested = min(k, candidates), not k); null "
        "without k and in older traces",
    ),
    # 4.7 cost
    "prompt_tokens": ("kept", "prompt_tokens", ""),
    "nfe_total": ("kept", "nfe_total", ""),
    "nfe_prefill": ("kept", "nfe_prefill", ""),
    "nfe_decode": ("kept", "nfe_decode", ""),
    "nfe_commit": ("kept", "nfe_commit", ""),
    "nfe_to_last_content": ("kept", "nfe_to_last_content", "null without content tokens"),
    "tpf_content": ("kept", "tpf_content", "n_content / nfe_to_last_content"),
    "tpf_raw": ("kept", "tpf_raw", "n_revealed / nfe_total"),
    "forwards_per_word": ("dropped", None, "nfe_total / out_words"),
    "flops_total": ("kept", "flops_total", ""),
    "flops_per_out_token": ("dropped", None, "flops_total / n_content"),
    "flops_per_word": ("dropped", None, "flops_total / out_words"),
    "bytes_total": (
        "redefined",
        "bytes_total",
        "weights + KV read/write + kv_copy + activations; bytes_core leaves out the last two",
    ),
    "arith_intensity": ("dropped", None, "flops_total / bytes_core or bytes_total"),
    # 4.8 timing and memory
    "wall_s": ("renamed", "timing_wall_s", "null: timing mode not built"),
    "prefill_s": ("renamed", "timing_prefill_s", "null"),
    "decode_s": ("renamed", "timing_decode_s", "null"),
    "batch_wall_s": ("deferred", None, "batch mode not built"),
    "peak_mem_allocated_gib": ("kept", "peak_mem_allocated_gib", "null"),
    "peak_mem_reserved_gib": ("kept", "peak_mem_reserved_gib", "null"),
    "gpu_kernel_s": ("deferred", None, "profile mode not built"),
    "gpu_kernel_share": ("deferred", None, "profile mode not built"),
    "timing_valid": ("deferred", None, "timing mode not built"),
}

# v0 columns with no draft counterpart, and the same-name column whose meaning the draft lacks
NEW_IN_V0_NOTES: dict[str, str] = {
    "tag": "the spec tag read back from the slug, INCLUDING the `noeos` marker (k2-noeos -> noeos)",
    "nfe_gen": "nfe_decode + nfe_commit (prefill left out); the pooled numerator of the contrast "
    "stat nfe_gen_per_word (Ciro, 2026-11-07)",
    "nfe_gen_per_word": "nfe_gen / out_words (\\p{L}+ words), null without words: the cost per "
    "word for comparisons across batch sizes, against batch-1 or LLaDA cells (the draft's "
    "forwards_per_word was nfe_total / out_words, which includes the batch-dependent prefill)",
    "words_out": "\\S+ words before the stop token (totals.words_out, the trace's own count); "
    "kept next to out_words, it is the denominator of the contrast stat nfe_per_word",
    "requested_total": "sum over decode steps of requested = min(k, candidates) (top-k); the "
    "denominator a shortfall share needs; null without k and in older traces",
    "grouping": "the manifest's planner.grouping as JSON {rule, params}: grouping_rule plus "
    "the rule's parameters (e.g. shifted-boundary's shift)",
}
NEW_IN_V0: tuple[str, ...] = (
    "pairs_with",
    "rate_kind",
    "planner",
    "steps",
    "tag",
    "dataset",
    "task",
    "doc_id",
    "quality_note",
    "mgsm_final_answer",
    "mgsm_final_correct",
    "quality_metric",
    "quality_metric_secondary",
    "lm_eval_until_hit",
    "ifeval_core_inst_n",
    "ifeval_core_inst_strict_followed",
    "ifeval_core_inst_loose_followed",
    "ifeval_core_prompt_strict",
    "ifeval_core_prompt_loose",
    "chrf_sentence",
    "chrf_signature",
    "flores_newline_cut",
    "flores_newline_chars_dropped",
    "flores_empty",
    "bw_broken_multi",
    "n_generated",
    "nfe_gen",
    "nfe_gen_per_word",
    "words_out",
    "requested_total",
    "grouping",
    "n_content_fwds",
    "bytes_core",
    "cost_by_role",
    "cost_bytes_per_param",
)
