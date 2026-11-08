# E3b Grouping Arms, PARD and the Masked-Word Rule Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the E3b grouping arms (`one-per-word`, `random-paced`, `no-adjacent-pair`, `shifted-boundary` placebo), the PARD count rule, and the masked-word rule (OD-51), with a per-step shortfall report. All of them must run on the batched Fast-dLLM v2 decoder and on batch-1 `decode()`, through the bench, and be measured by the downstream metrics.

**Architecture:**
- A grouping rule returns `Units` plus optional pairwise **conflicts**. `TopK` picks greedily in score order and skips any unit that conflicts with one already chosen. That single mechanism expresses both "one piece per word" and "no adjacent pair".
- A word id per masked candidate comes from rule R3, applied to predicted tokens through a precomputed `PieceTable`. It is a new optional `StepView.word`, filled by both `StepView` builders.
- PARD is a new count rule, `threshold-prefix`.
- `random-paced` draws from a stateless generator seeded by (sample seed, decode-forward index), so batch composition never changes its draws.
- `Choice`/`Selection`/`StepRecord`/`StepRow` gain `requested` and `shortfall`.
- The bench gets a `grouping:` key and a `threshold-prefix` rate kind. Existing cell ids do not move.

**Tech Stack:** Python, PyTorch, transformers 4.57.6 (tokenizer only, CPU tests), `regex` if already installed (else `unicodedata`), pytest, ruff. No new dependency.

**Spec:**
- `vault/10-research/investigations/2026-11-08-e3b-arms-pard-word-rule.md`: decisions and Ciro's choices of 2026-11-08.
- `specs/comparison_experiment/spec-final/spec.md` §6.0 (arm definitions) and §2.6 (word = `\p{L}+`).
- `specs/comparison_experiment/worker/prompt-final.md`: Checkpoints 0 (check c), 2 and 3; tables 38 and 43; plot 34.
- PARD: arXiv 2607.24306 §4, definition of U^{AR-C} (unnumbered, after Eq. 2); §5.2 tau 0.9 (no official code exists).

## Global Constraints

**Process**
- Branch `cv/feat-e3b-arms` from `main`, in its own worktree.
- PR with one human review: this changes shared contracts (planner interface, trace schema, bench spec format, metric word definition).
- Conventional Commits, no AI co-author trailer.

**What must not change**
- `decode()` behaviour for every existing planner.
- Existing cell ids.
- `broken_words@1`.
- The h001 results.
- The batched decoder's existing tests.

**Names (ADR-0001 style, never letters)**
- Grouping rules: `one-per-word`, `random-paced`, `no-adjacent-pair`, `shifted-boundary`.
- Count rule: `threshold-prefix` (published name "PARD", 2607.24306).

**Decided by Ciro, 2026-11-08** (items marked *Controller ruling* are NOT Ciro's decisions: they were fixed by the controller while implementing, are pending Ciro's sign-off, and are listed in the "Adenda de implementación" of the spec note; ADR-0014 carries the same labels)
- **Word of a masked candidate: R3 on predicted tokens.** A position joins the word of its left neighbour iff all four hold:
  - its token's raw piece does not start with `Ġ`;
  - the left neighbour's decoded text does not end with a newline;
  - its decoded text's first non-space character is a letter;
  - the left neighbour's decoded text ends with a letter.

  A position whose decoded text has no letter belongs to no word. Letter means Unicode category L*, which is the same `\p{L}+` word as §2.6. A decoded text equal to U+FFFD (partial UTF-8) counts as a letter, and this choice is documented.
- **`one-per-word`:** candidates in score order, skipping a candidate whose word already has a piece chosen this step, until k or none left (spec §6.0).
- **`random-paced`:**
  - c_t = the count `one-per-word` would reveal from the same view.
  - Reveal c_t positions drawn uniformly without replacement from co-reveal's top-k set.
  - The generator is `torch.Generator().manual_seed(hash64(sample_seed, nfe_decode))`, with a fixed, documented hash. It is a pure function of the inputs.
  - A missing seed raises an error.
- **`no-adjacent-pair`:** candidates in score order, skipping a candidate at token distance 1 from a position already chosen this step (revealed tokens do not count), until k.
- **`shifted-boundary` placebo:**
  - The word starts of R3's predicted segmentation move one token right. Ciro's wording: starts over the window's candidates, dropped when they fall outside the sub-block, and words merged (with a count) when two starts collide. *Controller rulings, pending Ciro's sign-off, that replace those details:* the real starts come from the WHOLE active window (revealed tokens and candidates, `StepView.window_word_starts`), including a word that began left of the window; there are no merges (see below); a shifted start after the last candidate is dropped.
  - *Controller ruling:* candidates with no word (`StepView.word == -1`) stay out of every fake word, as in `one-per-word`.
  - Each candidate gets the id of the nearest fake start at or before it. Candidates before the first fake start share the group of the left-context word.
  - *Controller ruling:* shifting distinct starts by one is injective, so merges cannot occur and no merge count is kept; starts shifted beyond the last candidate are dropped.
  - Then `one-per-word` runs on that segmentation.
- **PARD (`threshold-prefix`):**
  - Scan the step's candidates, which are the active sub-block's masked positions, in ascending position.
  - Take the leading run with `conf > tau` (strict).
  - If it is empty, take the leftmost candidate.
  - Default tau 0.9 [sourced: 2607.24306 §5.2].
  - It refuses `view.score` and conflicts.
- **SetCommit is out.** The E3b k is undecided, so k is a parameter (no default arm k).

- *Controller ruling, pending Ciro's sign-off:* added tokens of the tokenizer (special, mask marker, `<|im_start|>`, `<tool_call>`, `<|fim_*|>`) count as no-word in R3, a deviation from the verbatim rule (`tokenization/piece_table.py`).

**Shortfall definition (this plan pins it)**
- `requested = min(k, n_candidates)` for `top-k`.
- `shortfall = requested − revealed`.
- So `co-reveal` and plain top-k always have shortfall 0, and the arms report what their constraint removed.
- Rules with no k (`threshold`, `threshold-prefix`, schedules) record `requested=None`, `shortfall=None`.

**Check c:** at k = 1 every arm selects exactly what `co-reveal` selects, on any view. This is tested on batch 1 and on the batched loop.

**Word definition on the output side:** `\p{L}+` (§2.6), replacing `\S+` where Task 8 says. `broken_words@1` keeps `\S+`.

## Review Focus

1. **A sub-block whose candidates are all one long word.** Example: 6 masked pieces of one Spanish word with k = 4. `one-per-word` reveals 1, with shortfall 3, and the loop still progresses and ends. Tested in Task 4.
2. **Punctuation, digits and newlines between candidates.** `Ġpaso` `:` `Ċ` `3`: the colon, newline and digit are no-word and never block a letter word. Tested in Task 2.
3. **A word whose start is already revealed in an earlier sub-block, and whose continuation pieces are candidates now.** The candidates must get the revealed word's id through the left context. Tested in Task 2.
4. **`random-paced` reproducibility.** The same sample at B = 1 and inside a batch of 4 draws the same positions. Two different samples draw independently. Tested in Task 4.
5. **Old traces and specs.** `result.json` and `steps.jsonl` without `requested`/`shortfall` still validate. Committed specs keep their cell ids. Tested in Tasks 3 and 7.

---

### Task 1: ADR for the arm and PARD definitions

**Files:**
- Create: `vault/40-decisions/ADR-0014-e3b-arms-and-pard.md` (Spanish content, English frontmatter, `status: proposed`; Ciro approved the original definitions on 2026-11-08; the controller rulings in it are labelled and pending his sign-off; a person flips it to accepted)
- Modify: `vault/40-decisions/README.md` (index line, if the index lists ADRs)

**Interfaces:** Produces the names used by every later task.

- [ ] **Step 1:** Read `vault/_meta/conventions.md` (ADR template and rules) and `vault/40-decisions/ADR-0001-planner-naming.md`.
- [ ] **Step 2:** Write the ADR. It states that it supersedes ADR-0001 only on two points:
  - `one-per-word` uses score order;
  - `random-paced` is paced by `one-per-word`, with a seeded stateless RNG, and is an active control.

  It also adds the names `no-adjacent-pair`, `shifted-boundary` (placebo) and `threshold-prefix` (published name PARD). Each definition comes verbatim from Global Constraints with its source. Do not edit ADR-0001; add a "superseded in part by ADR-0014" note only if `conventions.md` allows notes on provisional ADRs.
- [ ] **Step 3:** Commit `docs(vault): ADR-0014 E3b arm definitions and PARD (proposed)`.

### Task 2: Piece table and the R3 word rule

**Files:**
- Create: `src/dllm_planners/tokenization/piece_table.py`
- Create: `src/dllm_planners/tokenization/predicted_words.py`
- Test: `tests/unit/test_predicted_words.py`, `tests/unit/test_piece_table.py`

**Interfaces:**
- Produces `PieceTable` (frozen dataclass of 1-D bool tensors of length V): `space_start`, `first_is_letter`, `last_is_letter`, `ends_newline`, `has_letter`.
  - `PieceTable.from_tokenizer(tokenizer) -> PieceTable` is built once per tokenizer, from `convert_ids_to_tokens` (`Ġ`) and `decode([id], clean_up_tokenization_spaces=False)`.
  - `.to(device) -> PieceTable`.
- Produces `word_ids(tokens: Tensor[L], positions: Tensor[n], table: PieceTable, *, mask_id: int) -> Tensor[n]` (int64).
  - `tokens` is the row canvas, with candidates' predicted tokens already written in place of masks. The caller passes a copy.
  - The function returns for each position the absolute position of its word's first token, or −1 (`NO_WORD`) for a no-letter token.
  - The walk goes left through `tokens` while R3's join condition holds, stopping at the prompt start or at a `mask_id`.

- [ ] **Step 1: Write the failing tests.** They use a tiny fake tokenizer whose pieces are given as strings:

```python
def test_r3_joins_continuation_pieces():          # ["ĠCu","Ã¡nt","os"] -> one word id (pos of "ĠCu")
def test_r3_punctuation_digits_newline_no_word(): # ["Ġpaso",":","Ċ","3","ĠTotal"] -> [p,-1,-1,-1,p4]
def test_r3_newline_breaks_word():                # ["Ġab","Ċ","cd"] -> cd starts its own word
def test_r3_left_context_word_revealed_earlier(): # word start revealed at pos 30, candidates at 32,33 join id 30
def test_r3_stops_at_mask():                      # a mask to the left ends the walk
def test_r3_replacement_char_counts_as_letter():  # decoded "�" -> joins, documented
def test_r3_agrees_with_letter_segmentation_oracle():  # on 40 es+en strings tokenized by the fake tokenizer,
    # word_ids over all positions == word starts of \p{L}+ runs mapped by char offsets
def test_piece_table_from_real_qwen_tokenizer_if_cached():  # skip if not in HF cache (local_files_only);
    # spot-check: "Ġel" space_start, "anto" not; "Ċ" ends_newline; table length == len(tokenizer)
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/unit/test_predicted_words.py tests/unit/test_piece_table.py -v`
- [ ] **Step 3: Implement both modules.** The module docstrings carry the R3 rule verbatim, the `[medido]` oracle agreement figures from the spec note (100 % / 100 %, 300 prompts per language, with the circularity caveat), and the fact that it is untested under prediction noise (Task 9 measures that).
- [ ] **Step 4: Run them and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5:** Commit `feat(tokenization): piece table and the R3 masked-word rule (OD-51)`.

### Task 3: Planner contract: word ids, conflicts, requested and shortfall

**Files:**
- Modify: `src/dllm_planners/decoding/types.py`
  - `StepView.word: Tensor | None = None` (int64 `[n]`, −1 = no word);
  - `Units.conflicts: tuple[tuple[int, int], ...] = ()` (unit-id pairs that cannot both be chosen);
  - `Choice.requested: int | None = None`;
  - `Selection.requested: int | None = None`, `Selection.shortfall: int | None = None`;
  - `DecodeState.seed: int | None = None`.
- Modify: `src/dllm_planners/decoding/planners/count.py`. `TopK.choose` honours conflicts: greedy in score order (stable, the same tie order as today), skipping any unit that conflicts with a chosen one. It returns `requested = min(k, n_units)`. Every other count rule raises `ValueError` if `units.conflicts` is non-empty.
- Modify: `src/dllm_planners/decoding/planners/planner.py`. `select` copies `requested` and computes `shortfall = requested − len(chosen units)` when `requested` is not None.
- Modify: `src/dllm_planners/decoding/records.py`. `StepRecord.requested: int | None = None`, `StepRecord.shortfall: int | None = None`. Fill them in `loop.py` `_decode_record` and in `batch_loop.py` where decode records are built.
- Modify: `src/dllm_planners/trace/schema.py`. `StepRow.requested` and `StepRow.shortfall` are optional, default None, with descriptions. Regenerate `web/openapi.json` and the web types.
- Modify: `src/dllm_planners/decoding/loop.py` and `batch_loop.py`.
  - `decode(..., seed: int | None = None)` sets `DecodeState.seed`.
  - `decode_batch(..., seeds: Sequence[int] | None = None)` sets each row's `DecodeState.seed`.
  - Both pass `state.counters.nfe_decode` exactly as today.
- Test: `tests/unit/test_planner_contract.py`

- [ ] **Step 1: Write the failing tests.**

```python
def test_topk_without_conflicts_unchanged():      # same unit ids and order as before on random + tied scores (tests/support/ties.py)
def test_topk_skips_conflicting_units():           # scores [.9,.8,.7,.6], conflicts {(0,1)}, k=2 -> units 0,2; requested 2
def test_topk_requested_is_min_k_n():              # 3 units, k=4 -> requested 3
def test_selection_shortfall():                    # conflicts remove 1 of k=2 -> shortfall 1
def test_other_count_rules_refuse_conflicts():     # Threshold, ScheduledTopK, DreamScheduledTopK raise
def test_steprow_old_rows_validate():              # a steps.jsonl row without requested/shortfall validates
def test_decode_records_requested_and_shortfall(): # decode() on the fake adapter with top-k: StepRecord.requested == min(k,n), shortfall 0
def test_decode_batch_passes_row_seeds():          # a spy planner sees state.seed == seeds[i] per row
```

- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement the changes.** Run the full suite: every existing test must still pass unchanged.
- [ ] **Step 4:** Run `uv run python scripts/export_openapi.py` and `pnpm --dir web gen:types`, then `pnpm --dir web test`.
- [ ] **Step 5:** Commit `feat(decoding): planner contract for word ids, unit conflicts, requested and shortfall`.

### Task 4: The four grouping rules and check c

**Files:**
- Modify: `src/dllm_planners/decoding/planners/grouping.py`. Add `OnePerWord`, `NoAdjacentPair`, `ShiftedBoundary`, `RandomPaced`.
- Modify: `src/dllm_planners/decoding/planners/planner.py`. `build_planner(count, grouping=..., *, tau, k, ...)` accepts the four names. `random-paced` and the word rules require `count == "top-k"` and raise otherwise. `describe()` puts grouping params (for example `{"shift": 1}`) in the manifest.
- Test: `tests/unit/test_grouping_arms.py`, `tests/integration/test_arms_check_c.py`

**Interfaces:**
- **`OnePerWord.units`:** one unit per candidate, scored by `conf` (or `score`). Conflicts are all pairs of candidates with the same `view.word` ≥ 0. It raises if `view.word is None`.
- **`NoAdjacentPair.units`:** one unit per candidate. Conflicts are pairs whose positions differ by 1.
- **`ShiftedBoundary.units`:** computes the fake segmentation from `view.window_word_starts` (shifted by one) and `view.word` as in Global Constraints. Conflicts are pairs inside each fake word. It reports no merge count: shifting distinct starts by one is injective, so merges cannot occur; starts shifted beyond the last candidate are dropped. For a detail channel, add `Units.detail: dict = {}`, which `Planner.select` merges into `Selection.detail`.
- **`RandomPaced`:** implemented as a planner-level rule, because it needs both selections:
  1. Compute `one_per_word` = `TopK(k)` over `OnePerWord` units, giving c_t.
  2. Compute `co` = `TopK(k)` over `CoReveal` units.
  3. Draw c_t of `co`'s units with `torch.randperm` on a generator seeded by `hash64(state.seed, state.counters.nfe_decode)`.
  4. Return those units as the choice, with `requested = min(k, n)`.

  Use `hash64` = `hashlib.blake2b(f"{seed}:{nfe}".encode(), digest_size=8)` read as a little-endian int and masked to 63 bits (`torch.Generator.manual_seed` takes a non-negative int64); the concrete hash is an implementation choice (Ciro asked for a fixed, documented one). It raises if `state.seed is None`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_one_per_word_one_piece_per_word():        # 6 candidates in 2 words, k=4 -> 2 revealed, shortfall 2
def test_one_per_word_long_word_progress():        # Review Focus 1: 6 pieces one word, k=4 -> 1 revealed
def test_no_adjacent_pair():                       # positions 10..13 all top, k=4 -> 10,12 (score-order greedy)
def test_shifted_boundary_segmentation_and_merges(): # hand-built view: fake starts, drop past window (no merges: the shift is injective)
def test_random_paced_count_equals_one_per_word(): # c_t equals OnePerWord's revealed count on 50 random views
def test_random_paced_subset_of_coreveal_topk():
def test_random_paced_reproducible_batch_vs_b1():  # Review Focus 4: same seed+nfe -> same draw; other seed differs
def test_random_paced_requires_seed():
def test_word_rules_require_word_ids():            # view.word None -> ValueError
@pytest.mark.parametrize("arm", ["one-per-word","random-paced","no-adjacent-pair","shifted-boundary"])
def test_check_c_k1_equals_coreveal_unit(arm):     # 200 random views incl. ties: identical positions to co-reveal
@pytest.mark.parametrize("arm", [...])
def test_check_c_k1_decode_and_batch(arm):         # whole decode() and decode_batch (B=3, stub) runs at k=1: tokens == co-reveal's
```

- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement the rules.** Docstrings quote spec §6.0 for each arm and cite ADR-0014.
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5:** Commit `feat(planners): one-per-word, random-paced, no-adjacent-pair and shifted-boundary arms`.

### Task 5: PARD count rule (`threshold-prefix`)

**Files:**
- Modify: `src/dllm_planners/decoding/planners/count.py`. Add `ThresholdPrefix(tau: float)`, `name = "threshold-prefix"`, `published_name = "PARD"`.
- Modify: `planner.py`. `build_planner("threshold-prefix", tau=...)` works with `co-reveal` only.
- Test: `tests/unit/test_threshold_prefix.py`

- [ ] **Step 1: Write the failing tests.**

```python
def test_prefix_of_accepted():          # conf by ascending pos [.95,.97,.5,.99] tau .9 -> first two
def test_strict_greater():              # conf == tau not accepted
def test_fallback_leftmost_not_argmax(): # [.3,.8,.5] -> pos 0 (Threshold would pick pos 1)
def test_revealed_positions_not_in_scan(): # candidates [10,12,13] (11 revealed), conf [.95,.95,.2] -> 10,12
def test_refuses_score_and_conflicts():
def test_k1_like_behaviour_documented(): # all conf <= tau -> exactly one reveal per step (leftmost)
def test_decode_batch_with_threshold_prefix_runs(): # stub, B=3, keep; terminates; nfe recorded; requested None
```

- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement the rule.** The docstring cites 2607.24306 §4, definition of U^{AR-C} (unnumbered, after Eq. 2) and §5.2 (tau 0.9), states that no official code exists, and labels the sub-block scope a `[hypothesis]` (from App. D.3).
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5:** Commit `feat(planners): threshold-prefix count rule (PARD, 2607.24306)`.

### Task 6: Fill `StepView.word` in both builders

**Files:**
- Modify: `src/dllm_planners/models/fast_dllm_v2.py`. Add `forward_window` and the optional constructor arg `piece_table: PieceTable | None = None`. When set, compute `word` on a copy of the window canvas with the candidates' argmax written in.
- Modify: `src/dllm_planners/models/fast_dllm_v2_batch.py` and `src/dllm_planners/decoding/batch_loop.py` `_row_view`, the same way per row.
- Modify: the loaders `load_fast_dllm_v2` and `load_fast_dllm_v2_batch`, which build the `PieceTable` from the tokenizer once. Other adapters keep `word=None`; the word arms refuse them with a clear error.
- Test: `tests/integration/test_step_view_word.py`

- [ ] **Step 1: Write the failing tests.**

```python
def test_batch1_and_batched_word_ids_agree():      # same stub logits, B=1: StepView.word identical in both builders
def test_word_none_without_piece_table():          # existing behaviour unchanged (bit-stable tokens)
def test_word_uses_predicted_tokens_not_masks():
def test_one_per_word_end_to_end_on_stub():        # decode_batch B=3, k=4: no step reveals two candidates with the same word id
```

- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement.** Batch-1 tokens with `piece_table=None` stay bit-identical; this is asserted by the existing suite.
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5:** Commit `feat(models): word ids of masked candidates in both StepView builders`.

### Task 7: Bench, run config and agreement

**Files:**
- Modify: `src/dllm_planners/runs/config.py`.
  - `RunConfig.grouping: str = "co-reveal"`.
  - `RunConfig.planner` Literal gains `"threshold-prefix"`.
  - `validate_config` allows the word arms only with `top-k` and with Fast-dLLM v2 models.
  - `build_planner_for` passes grouping.
  - Add both new fields to `OMIT_WHEN_DEFAULT` in `bench/spec.py`.
- Modify: `src/dllm_planners/bench/spec.py`.
  - Group-level key `grouping: <name>`, allowed with `topk` only.
  - New rate kind `{kind: threshold-prefix, tau: [0.9]}`, slug `ptau0.9`.
  - Grouping slug suffix `-g<short>`: `opw`, `rp`, `nap`, `sb`.
- Modify: `src/dllm_planners/bench/execute.py`. Pass `seed=sample_seed(...)` to `decode()` and `seeds=[sample_seed(cell_seed, item) for item in batch]` to `decode_batch`.
- Modify: `src/dllm_planners/analysis/batch_agreement.py`. The planner comparison includes the grouping rule, defaulting to `co-reveal` when absent on either side.
- Modify: `AGENTS.md` (bench command comment), `ARCHITECTURE.md` (planners, bench).
- Test: `tests/integration/test_bench_arms.py`

- [ ] **Step 1: Write the failing tests.**

```python
def test_existing_cell_ids_unchanged():            # Review Focus 5: every committed spec under configs/experiments
def test_grouping_slug_and_cell():                 # topk k=4 grouping one-per-word engine batched -> k4-gopw-b16
def test_grouping_rejected_with_threshold():
def test_threshold_prefix_rate_kind():             # slug ptau0.9; planner describe() names threshold-prefix
def test_run_batched_arm_cell_on_stub():           # bench run on the stub loader: samples written, StepRow requested/shortfall present
def test_random_paced_seeds_from_sample_seed():    # resume gives identical draws
def test_agreement_refuses_different_grouping():
```

- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5:** Commit `feat(bench): grouping key and threshold-prefix rate kind`.

### Task 8: Output-side word definition `\p{L}+` and arm columns

**Files:**
- Modify: `src/dllm_planners/tokenization/words.py`. Add `WordMap.from_token_ids(..., scheme: Literal["nonspace", "letters"] = "nonspace")`. `letters` uses `\p{L}+` runs (U+FFFD counts as a letter, the same rule as Task 2). The default is unchanged, so `broken_words@1` and `totals.words_out` do not move.
- Modify: `src/dllm_planners/metrics/broken_words_v2.py`, `src/dllm_planners/analysis/items.py`, `src/dllm_planners/speed/dllm.py`, `src/dllm_planners/speed/ar.py`. Use `scheme="letters"` for:
  - the `broken_words@2` word segmentation;
  - a new items column `out_words` (the spec-final name), which is the denominator of `nfe_gen_per_word`;
  - the speed scripts' `words`.

  Before changing `broken_words@2`, run `git grep -l "broken_words@2" -- results/`:
  - If no committed results use it, change `@2` in place, following the items/0 precedent, and say so in the module docstring.
  - Otherwise stop and report NEEDS_CONTEXT.
- Modify: `src/dllm_planners/analysis/items.py`. New columns `requested_total`, `shortfall_steps` (steps with shortfall > 0), `shortfall_positions` (sum of shortfall) and `grouping`. Use the deferred names in `analysis/items_draft_map.py`, and fix the stale `exp_multitoken_words` → `exp_multipiece_words` there.
- Test: `tests/unit/test_letter_words.py`, extend `tests/unit/test_items_rows.py`

- [ ] **Step 1: Write the failing tests.**

```python
def test_letters_scheme_splits_punctuation():      # "paso: 3 total." -> ["paso","total"]
def test_nonspace_default_unchanged():             # broken_words@1 golden rows unchanged
def test_items_out_words_and_shortfall_columns():
def test_nfe_gen_per_word_uses_out_words():
def test_speed_words_letters_scheme_both_sides():
```

- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement.** Update the `broken_words@2` docs and `ARCHITECTURE.md`.
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5:** Commit `feat(metrics): \p{L}+ word definition for broken_words@2, items and speed; arm shortfall columns`.

### Task 9: R3 agreement under prediction noise (measurement tool)

**Files:**
- Create: `src/dllm_planners/analysis/word_rule_agreement.py`
- Create: `scripts/word_rule_agreement.py`
- Modify: `AGENTS.md` (command line)
- Test: `tests/unit/test_word_rule_agreement.py`

**Interfaces:** `word_rule_agreement(run_dirs, piece_table) -> dict`. For every decode step of every sample, it recomputes R3 word ids from the step's candidate predictions (`StepRow.cand`, `tok`) plus the revealed canvas at that step, and compares them with the final output's `\p{L}+` segmentation (Task 8) for those positions. It reports token agreement and wrong-join / wrong-split rates per language (from the manifest or dataset language), and the share of steps where an R3 error changed `one-per-word`'s conflict set. CPU only, no model.

- [ ] **Step 1: Write the failing tests.**

```python
def test_agreement_one_when_predictions_equal_final():
def test_detects_wrong_join_from_bad_prediction():
def test_per_language_split():
```

- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5:** Commit `feat(analysis): R3 word-rule agreement under prediction noise`.

### After Task 9 (human)

- Review the PR. Its description links the spec note, ADR-0014 and every ruling.
- On the L4: in checkpoint 0, run `scripts/word_rule_agreement.py` on the pilot traces before checkpoint 2 starts. If R3's agreement is poor, the arms' word ids are unreliable and Ciro decides.
