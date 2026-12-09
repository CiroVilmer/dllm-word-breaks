# Paper gap runs: analysis fixed before launch (H2, H4, H3 deviation, H7 reading)

**Status: draft**, 2026-12-09. Written by Claude Code with Ciro, before any of these cells ran. It is frozen when Ciro approves the launch (run plan: `vault/30-experiments/2026-12-09-paper-gap-runs-plan.md`); a change after that is a dated deviation in section 7. Research note: `vault/10-research/investigations/2026-12-09-paper-gap-runs.md` (Spanish). Gap list: `vault/10-research/investigations/2026-12-09-paper-contribution-plan.md` §7. **No human has reviewed this file.**

Labels follow `AGENTS.md`: [measured] by us, [sourced] from a paper section we read, [hypothesis] otherwise.

## 1. Rules for every new cell

- These cells feed the paper (framing A), so each one's analysis is fixed here, as in the checkpoint preregistrations. Reviewers will read them as confirmatory.
- No change to decoding code: the cells reuse existing planners (count rule × grouping rule) and engines.
- Fixed conditions, as in the experiments they extend: bf16, greedy, seed 0, `max_new_tokens` 512, MGSM native CoT 0-shot, 200 problems per language.
- **Machine.** Every new cell runs on one new GCP L4 VM (`g2-standard-8`, Standard provisioning, us-central1) in project `dllm-planners-baltasar`, called "the new VM" below. On 2026-12-09 billing was disabled in the projects of `dllm-research-l4` (checkpoints 0-1) and `fs-l4` (checkpoints 2-4, Nemotron, ft-es) [measured: `gcloud billing projects describe`]; Ciro chose Baltasar's project, with Baltasar's agreement. So every comparison with an earlier cell is also a comparison across machines. Sections 2 and 4 measure that instead of assuming it.
- The word-break metric (`broken_words@2`, detector det2, Zipf τ 1.5, "word_break" = non_word + splice per 100 words, duplicates excluded) has no human validation. Every word-break number carries "metric unvalidated" until table 36 exists (H1), and outside Spanish and English it stays unvalidated.
- Bootstrap: paired over items with `analysis/contrasts.py`, 10,000 resamples, seed 0, percentile CIs.

## 2. H2: cross-VM replicates (two cells)

**Why.** Checkpoint 1 ran on Ciro's VM (`dllm-research-l4`); checkpoints 2 to 4 ran on `fs-l4` [measured: `launch-env.txt` of each checkpoint]. Two paper contrasts pair cells from the two machines:
- R3: the grouping arms (checkpoint 2) minus co-reveal top-k k = 2 (checkpoint 1), on MGSM and IFEval. The pooled one-per-word contrast is −4.92 [−5.97, −3.92] word breaks per 100 words in Spanish, MGSM alone −2.37 [measured: `checkpoint-2/plots/data/contrasts.csv`].
- R4: PARD (checkpoint 3) minus threshold τ = 0.9 (checkpoint 1) on MGSM.

Checkpoint 4's PARD replicate matched 400 / 400, but both of its runs were on `fs-l4`, so token identity between the two VMs was never measured [measured: `checkpoint-4/RESULT.md`, Failures]. Neither VM is reachable now (section 1), so the replicates run on a third machine, the new VM.

**The cells.** `configs/experiments/gap-h2-mgsm.yaml`, Fast-dLLM v2 7B, MGSM main (es and en, 200 pairs), engine `batched`, batch 16, finished rows `keep`:
1. **co-reveal top-k k = 2** (count rule top-k × grouping co-reveal): a replicate of checkpoint 1's `k2-b16` cell (`dllm-research-l4`), the reference the arms are measured against. Same `cell_id` (`7b62fe0222d0`) [measured].
2. **PARD** (count rule threshold-prefix × co-reveal, τ = 0.9): a replicate of checkpoint 4's `ptau0.9-b16` cell (`fs-l4`), itself token-identical to checkpoint 3's. Same `cell_id` (`0d793a8c7ca8`) [measured].

**Why these two and no other** (Ciro, 2026-12-09: no IFEval, no reruns of planners without a stated need). The question is whether different L4 VMs compute the same tokens. Every planner runs the same forward kernels on the same weights, so one cell per old machine tests that machine against the new one. If the new VM matches both originals, the two old VMs agree with each other through it. That transitive step, and "a machine difference would show up in any planner's forwards", are a [hypothesis]. k = 2 is cheaper than the other checkpoint 1 cells in these contrasts (MGSM: 1,079 s against 1,863 for k = 1 and 1,369 for threshold) [measured: `checkpoint-1/COST.md`].

**Code between the runs.** From `6276f06` (checkpoint 1) and `add67c9` (checkpoint 4) to `HEAD`, the Fast-dLLM v2 path is unchanged. The changes in `decoding/`, `tokenization/` and the model registry concern Nemotron and adapters only, and `uv.lock` only adds packages (accelerate, peft, mcp and others), with torch and transformers unchanged [measured: `git diff --stat` and the lockfile diff, 2026-12-09]. A mismatch can still come from the machine, the image or driver of the new VM, or an added package (e.g. accelerate on the load path) [hypothesis]. This design does not separate them.

**Comparison.** On the laptop, after the run directories are copied back (the checkpoint 1 cell is in `../dllm-planners-analysis/runs/`, the checkpoint 4 cell in `runs/`):

```
uv run python scripts/batch_agreement.py --replicate \
  --reference ../dllm-planners-analysis/runs/cp1-main-mgsm-fast-dllm-v2-7b-k2-b16-s0 \
  --other runs/gap-h2-mgsm-fast-dllm-v2-7b-k2-b16-s0 --json results/paper-gaps/h2/replicate-k2.json
uv run python scripts/batch_agreement.py --replicate \
  --reference runs/cp4-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0 \
  --other runs/gap-h2-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0 --json results/paper-gaps/h2/replicate-pard.json
```

Reported per cell: identical items / 400, per language (from the report's per-item maps, as in checkpoint 4), and the median first-difference position.

**Readings, fixed now:**

| Result | It says | What changes in the paper |
|---|---|---|
| Both 400 / 400 | The new VM reproduced both old machines token for token on these cells [measured]. So the two old VMs agree on them; for other planners and IFEval this is a [hypothesis] by the argument above | Nothing numeric. The paper states both replicates and their n |
| One or both below 400 | The machines (or the environment) change tokens | Report each n identical and the first-difference positions. Side by side: R3's MGSM one-per-word − co-reveal contrast with checkpoint 1's reference and with the k = 2 replicate as reference; R4's MGSM PARD − threshold contrast as published; each replicate − original difference in score and word breaks (es and en). R3 and R4 carry a stated limitation. **No further cell is run by this preregistration**: rerunning threshold τ = 0.9 or IFEval is a new decision for Ciro |

**What it does not show.** The noise from a change of batch composition (section 5), and whether IFEval outputs (up to 1,280 tokens) would also match.

**Cost.** ~0.7 L4-hours: 1,079 s (k = 2, checkpoint 1) and 1,130 s (PARD, checkpoint 4) measured, plus ~150 s of model load [hypothesis: same machine type]. Stop rule: `bench.py run --max-hours 1.0`.

## 3. H4: the word-break rise in five languages

**Why.** R2 compares two languages. A reviewer can ask whether the excess rise is about Spanish or about how many words split into several tokens. Two languages do not make a trend.

### 3.1 Cells

| Spec | Model | Languages | Cells | Status |
|---|---|---|---|---|
| `gap-h4-nemo-mgsm5.yaml` | Nemotron-Labs-Diffusion-3B, batched 32 padded | es, en, de, fr, ru (200 problems each, 1,000 items) | co-reveal top-k k = 1, k = 4 | approved for GPU (Ciro, 2026-12-09) |
| `gap-h4-v2-mgsm5.yaml` | Fast-dLLM v2 7B, batched 16 | the same | the same | approved for GPU (Ciro, 2026-12-09, after section 3.10) |

- **Dataset:** `datasets/mgsm11-cot-0shot-v1-main.jsonl`, `langs: [es, en, de, fr, ru]`. The same 200 problem ids (`pair`) in every language; the es and en rows equal `mgsm-cot-0shot-v1-main.jsonl` [measured: 400 / 400 rows identical, 2026-12-09].
- **Why these languages.** de, fr and ru are the MGSM languages with a whitespace word boundary, a Hunspell dictionary (`scripts/fetch_dictionaries.py`) and Latin or Cyrillic script. bn has no dictionary; ja, zh and th have no spaces between words; sw and te gave capped or truncated outputs in the Nemotron experiment [measured: Nemotron checkpoint 2 RESULT.md].
- **Spread of multi-token words.**
  - In Nemotron's own outputs, τ 1.5 [measured: `summary_broken_words_v2.csv` of `nemo-a-mgsm` and `nemo-b-mgsm11`]: en 7 %, fr 20 %, es 24 %, de 31 %, ru 58 %.
  - On the 200 MGSM questions [measured: `evidence/h4_word_mix/mgsm_fertility.txt`]:

    | Words | Tokenizer | en | fr | es | de | ru |
    |---|---|---|---|---|---|---|
    | Multi-token | Qwen2.5 | 4.0 % | 27.8 % | 32.6 % | 35.7 % | 52.5 % |
    | Multi-token | Nemotron | 6.0 % | 15.8 % | 23.4 % | 25.7 % | 50.0 % |
    | 3 or more tokens | Qwen2.5 | 0.9 % | 7.5 % | 9.8 % | 16.4 % | 32.6 % |
    | 3 or more tokens | Nemotron | 1.1 % | 3.2 % | 6.2 % | 9.5 % | 22.0 % |

  - Both tokenizers rank the languages the same way, with Spanish in the middle.

### 3.2 Outcome

Per language L and setting: word breaks per 100 words, the word_break metric, as table 37 computes it (ratio of sums over items; `analysis/table37.py`). Then:
- **Δ_L** = rate_L(k = 4) − rate_L(k = 1): the rise, per language;
- **C_L** = Δ_L − Δ_en for L ∈ {es, de, fr, ru}: the rise beyond English. For L = es this is table 37's quantity on MGSM for this model.

### 3.3 Test

- C_L by paired bootstrap over the problem id: the five language versions of a problem are drawn together. 10,000 resamples, seed 0.
- Labels with `decide_family`: margin 1 word break per 100 words (table 37's), precedence no-first (table 37's), direction positive, **Holm over the four languages within each model** (family of 4).
- **The claim per language:** "the rise from k = 1 to k = 4 is larger in L than in English" only with label "yes" after Holm.

### 3.4 The fertility reading (descriptive, not tested)

- m_L = the share of multi-token words in L's k = 1 outputs, the same cell's `n_multi_token / n_words`. Secondary: the share of words with 3 or more tokens (it separates the languages more, section 3.1) and the token cost ratio of `results/nemotron/token_cost/token_cost.csv`.
- **Figure:** Δ_L (with its 95 % CI) against m_L, one point per language, one panel per model.
- **Word-mix decomposition** (descriptive, the co-metric that answers "Spanish or fertility?"):
  - Per language and setting, word breaks per 100 words within each token-count group: 1, 2 and 3 or more tokens per word. The groups use each word's `n_tokens` from the per-word `broken_words@2` rows. Single-token words never broke in the cells checked [measured: `evidence/h4_word_mix/`].
  - For C_L: a Kitagawa-Oaxaca split into a **composition** part ("L has more multi-token words") and a **within-group** part ("L breaks more at equal token count"). Each part is reported signed, in word breaks per 100 words, with a paired item bootstrap CI. It is computed twice: once with English's group rates as the reference, once with L's.
  - **The share** (composition / C_L) is reported only for a language whose C_L is labelled "yes" (95 % CI above 0). Bootstrap draws with C_L ≤ 0 are counted and reported, never dropped silently. When C_L is not "yes", only the two signed parts are reported: a share of an absent or reversed excess has no reading.
  - The reading: a within-group part whose CI excludes 0 on the positive side means L's break rate **rises** more than English's from k = 1 to k = 4 after accounting for word mix. It is a statement about the rise, not about which language breaks more. That level claim uses the setting-specific group rates (k = 4 and k = 1 separately), reported next to it. A within-group part near 0 means the excess rise is what L's answer word mix predicts.
  - Prototype: `evidence/h4_word_mix/decompose.py`. On existing cells at k = 4 vs k = 1 [measured, exploratory, 200 pairs, 2,000 resamples], the share explained for es is: Fast-dLLM v2 0.39 [0.29, 0.80] (English reference) to 0.94 [0.90, 0.96] (Spanish reference); Nemotron (AR standing in for k = 1) 0.59 [0.43, 0.80] to 0.88 [0.83, 0.94].
- **Also:** the rise per 100 *multi-token* words, k = 4 minus k = 1 (`broken_per_100_multi`, all subtypes, descriptive). It is less diluted than the per-word rate when a cell degenerates into repetition.
- Spearman ρ between Δ_L and m_L over the 5 languages is printed as a description. Five languages are a chosen set, not a sample of languages, so no p-value is reported.

**Readings, fixed now** (per model):

| Labels of C_L (after Holm) | It says | It does not say |
|---|---|---|
| "yes" for de, fr and ru | The excess rise is not specific to Spanish: every tested language with more multi-token words than English shows it | That fertility causes it (the languages differ in more than fertility), or that the detector is equally sensitive across languages |
| "yes" for some of de, fr, ru | Per language, as labelled; whether the "yes" languages are the high-m_L ones is read off the figure | A general rule |
| "yes" for none of de, fr, ru | On this model the excess rise is shown in Spanish only (if es is "yes") | That fertility is ruled out: a smaller rise can also come from the detector or from the model's ability in L |

- In every row, the paper keeps the causal claim (pieces of one word revealed together) where R3 tested it: Spanish, Fast-dLLM v2.
- A "no" label (90 % CI inside ±1) is written "no excess rise of 1 or more per 100 words", never "no excess rise".

### 3.5 Batch-composition replicate (H7, no new cell)

- On Nemotron, the es and en k = 4 cells of this spec repeat `nemo-a-mgsm`'s `k4-b32` cell: same prompts. Three things change: the machine (the new VM instead of `fs-l4`), the batch composition (five languages sorted by prompt length instead of two), and the code revision. `nemo-a-mgsm` ran at commit `9f8992b`. Since then the Nemotron batch decoder gained conf_scale, adapters and an opt-in row compaction (`git diff 9f8992b HEAD`: `models/nemotron_batch.py` +387/−35 lines, `bench/execute.py`, `uv.lock` additions) [measured]. The defaults are meant to leave the decode unchanged [hypothesis, untested for this cell]. So this is a joint machine, revision and batch replicate: a token difference cannot be attributed to any one of them. Both commits are reported, and section 4's ft-es replicate (same Nemotron weights, fixed batches) helps separate the machine.
- Reported: identical items / 400 (`batch_agreement.py --replicate --intersect`, same batch size 32; the item ids match), and both word-break rates and scores side by side with their difference.
- It bounds how much the outputs move between two runs that differ in machine, batch composition and code revision: the run-to-run variation that a second greedy seed cannot show (section 5).
- `gap-h4-v2-mgsm5`'s es and en cells repeat checkpoint 1's k = 1 and k = 4 cells (table 37's MGSM row) with another batch composition, **on another VM** (the new VM instead of `dllm-research-l4`) and at another commit. It is a cross-VM, changed-batch replicate, read together with H2: a cross-VM comparison at fixed batches, where the software environment also changed (section 2).

### 3.6 Scores (descriptive)

MGSM accuracy per language at k = 1 and k = 4, with `final_answer` (primary, as in the Nemotron experiment) and `flexible-extract` (secondary), side by side. Neither extractor is validated (H5). A language whose k = 4 accuracy collapses has its word breaks measured on degraded text: its score sits next to Δ_L.

### 3.7 Predictions, written before running (Claude Code's, all [hypothesis])

- **P1.** On Nemotron, C_es "yes": the k = 4 rate in Spanish (2.78 per 100 words in `nemo-a-mgsm`) is far above English (0.49) [measured], and k = 1 should be near the AR floor.
- **P2.** C_de and C_ru "yes". C_fr smaller than C_es (fewer multi-token words), label uncertain.
- **P3.** Δ_ru is the largest point estimate; ρ(Δ_L, m_L) > 0.
- **P4.** The es/en k = 4 replicate (section 3.5) is not token-identical on all 400 items, but its word-break rates stay within ±0.5 per 100 words of `nemo-a-mgsm`'s.
- **P5** (a question-based forecast). These are Nemotron's k = 4 rates per token-count group in `nemo-a-mgsm`, applied to the word mix of each language's MGSM **questions**. They predict k = 4 word breaks per 100 words of fr 1.2-1.8, es 1.9-2.9, de 2.8-4.1, ru 6.0-8.6. The range comes from using the Spanish or the English group rates [hypothesis: computed by a subagent, `evidence/h4_word_mix/`]. The answers' word mix can differ from the questions', so P5 is only a forecast. The claim about breaks at equal token count uses the observed answer word mix (section 3.4), never this forecast.

### 3.8 Limitations, stated now

- **Detector.** det2 is unvalidated outside es and en. Its floor without co-reveal differs by language: Nemotron AR, non_word + splice per 100 words: en 0.01, fr 0.05, es 0.08, ru 0.40, de 0.48 [measured: `nemo-a-mgsm`, `nemo-b-mgsm11`]. The k = 4 − k = 1 difference removes each language's floor, but not a difference in the detector's sensitivity (German compounds, Russian morphology and dictionary coverage) [hypothesis].
- **Languages differ** in more than fertility: training data, the translation of the benchmark, baseline accuracy.
- **Russian on Nemotron:** the documented coverage differs by training stage [reported in `vault/10-research/investigations/2026-12-01-training-data-nemotron-fastdllm.md`, partly via subagent]. Russian is among the 15 languages of Nemotron Nano 2's pretraining data. It is absent from the Ministral 3 base card's list of 11 languages and from the 6 languages of Super's SFT. How much Russian the 3B model saw is unknown. So whether Δ_ru also reflects less training in Russian is unknown, and Δ_ru is not read as fertility alone.
- **Dilution.** When a cell degenerates into repetition, duplicates replace words and the per-word break rate falls. On Fast-dLLM v2 Spanish MGSM, k = 4 → k = 8: breaks 7.24 → 4.00 per 100 words while duplicates rise 11.9 → 59.9 [measured: checkpoint 1]. Duplicates per 100 words and the loop-sample rate are reported per language next to Δ_L, as in table 37.
- **One model** per spec, 200 problems, one seed, greedy.

### 3.9 Code, written before the data are read

- Table 37's code has es and en fixed (`analysis/table37.py`, `LANGS`). The H4 analysis generalizes it to a pair (L, en) and to a family of languages with Holm.
- Before any H4 number is read, a unit test checks that the generalized code, run with L = es on `results/cp1-main-mgsm/items.csv`, reproduces table 37's MGSM row: +6.26 [+4.95, +7.73] [measured: `checkpoint-1/tables/table37.md`]. Bootstrap stratification and draw order may make the interval differ in the second decimal; the test states its tolerance.

### 3.10 Fast-dLLM v2: approved

Ciro approved `gap-h4-v2-mgsm5.yaml` on 2026-12-09 after the evaluation below. Sections 3.2 to 3.9 apply to it unchanged, with its own family of four. Its es and en cells repeat checkpoint 1's k1-b16 and k4-b16 cells with another batch composition and on another VM: section 3.5 reads them together with H2.

**The evidence for the decision** (subagent, 2026-12-09, `evidence/h4_word_mix/`, exploratory):
- At equal tokens per word, Spanish breaks more than English: 1.8-2.3× on Fast-dLLM v2 and 1.4-1.7× on Nemotron, at 2 and 3 tokens per word [measured].
- On v2, the word-mix share of the Spanish excess rise could be anywhere from 0.39 to 0.94, depending on the reference; on Nemotron, from 0.59 to 0.88. The CIs overlap (section 3.4).
- **For running v2** [hypothesis]:
  - The headline is v2's. The part of its Spanish excess that word mix does not explain may be larger than Nemotron's, and Nemotron's five-language trend cannot speak for it. v2 in de, fr and ru shows whether that extra also appears in other languages v2 was not adapted on.
  - Its es/en cells give a cross-VM, changed-batch replicate of table 37's MGSM row (section 3.5).
- **Against** [hypothesis]:
  - The difference from Nemotron rests on overlapping CIs.
  - v2's de, fr and ru ability is unmeasured. At k = 4 its Spanish accuracy is already 12 %, so a collapse in de, fr or ru would measure breaks on degraded text.
  - Cost ~1.9 L4-hours.

**Cost.** Nemotron: ~1.6 L4-hours. That is 1,000 samples at k = 1 × ~4.0-4.2 s, taking checkpoint 1's L2R cost (3.97 s/sample, one token per forward), plus 1,000 at k = 4 × ~1.3-1.6 s (checkpoint 1's k = 4: 1.33 s/sample), with mgsm11 slower by ×1.05-1.16 [measured: Nemotron COST.md files; the k = 1 figure is a hypothesis by analogy]. Stop rule: `bench.py run --max-hours 2.5`.

## 4. H3: ft-es checkpoint 3 as preregistered

The cells and the analysis are those of `specs/ft_es_experiment/preregistration.md` §3 (E2) and §5 (Q6): M0, M1 and M2 at PARD τ ∈ {0.7, 0.8, 0.95} on MGSM-es, with τ = 0.9 taken from checkpoint 1.
- **Execution (Ciro, 2026-12-09), on the new VM, without the worker.** The worker would need an API key typed on the new VM. Instead `specs/paper_gaps/run_gpu.sh` runs `ft-es-c3-tau.yaml` like the other gap specs (`bench.py run --max-hours 3.0`, then report, `broken_words@2` at τ 1.5 and 2.0, `rows`). The Q6 report is the worker's command, run on the laptop: `scripts/ft_report.py --items <τ 0.9 items> results/ft-es-c3-tau/items.csv --runs-dir runs --out-dir results/ft-es/checkpoint-3/tables/report-<UTC>`. The numbers are the same as through the worker. The `HUMAN_APPROVED` gate belongs to the worker and is not used; RESULT.md is written afterwards by Claude Code, under the worker prompt's rules of what it must not say. If the session stops before all 11 cells are done, the script writes no report: the reports are then run by hand with `rows --complete-only`, and the missing cells are listed as absent.
- **τ = 0.9 replicate** (Ciro, 2026-12-09). `configs/experiments/gap-h3-ftes-rep.yaml` reruns M0, M1 and M2 at τ = 0.9 on the new VM, with the same `cell_id`s as ft-es checkpoint 1 (`335791aa0556`, `6b6a1168690b`, `e7ceab68a4b8`) [measured]. Each is compared token by token with its checkpoint 1 original (`batch_agreement.py --replicate`). **Rule, fixed now:** if all three are 200 / 200 identical, Q6 uses checkpoint 1's τ = 0.9 rows (they are the same tokens). Otherwise Q6 uses this replicate's τ = 0.9 rows, so the whole curve comes from one machine, and both versions of the τ = 0.9 points are reported side by side. Cost ~0.45 L4-hours (3 × 512 s with load, ft-es checkpoint 1) [measured].
- **Same adapter implementation as checkpoint 1** (PEFT, as the bench loads it; no merged weights, no compaction). Checkpoint 3 measures score and tokens per forward, not wall clock, and its τ = 0.9 points come from checkpoint 1.
- **Extra M0 thresholds: approved (Ciro, 2026-12-09).** M0 at τ 0.6 and 0.55, two cells appended after the 9 preregistered cells of `ft-es-c3-tau.yaml`, so they run last. Declared as a deviation in `specs/ft_es_experiment/preregistration.md` §3 and in the worker prompt's checkpoint 3.
  - **The problem.** With the preregistered grid, M0's curve stops at about 3.03 tokens per forward (τ 0.7). That sits on the edge of M2's τ 0.9 point (3.08 [measured]). So "does lowering M0's threshold reach M2's speed at the same accuracy?" would rest on a boundary point, and that is the control R7 lacks.
  - **The estimate** [hypothesis: one-step counterfactual on the recorded traces, `evidence/h3_tau/`]. Tokens per forward:

    | τ | M0 | M2 |
    |---|---|---|
    | 0.6 | 3.45 (3.39-3.51) | |
    | 0.55 | 3.74 (3.66-3.81) | |
    | 0.5 | 4.07 | |
    | 0.9 | | 3.08 |
    | 0.8 | | 3.60-3.68 |
    | 0.7 | | 4.16-4.28 |

  - **Coverage.** With 0.6 and 0.55, M0's curve spans about 2.05 to 3.74 tokens per forward. That covers M2's τ 0.95, 0.9 and 0.8 points and all four M1 points; M2's τ 0.7 stays above it. τ 0.5 (Ciro finds it too low) would not reach M2's τ 0.7 either, so it is not proposed.
  - **Calibration** [measured]. At τ 0.9 the estimate reproduces `items.csv` exactly for M0, M1 and M2, and the actual conf_scale runs of M1 fall inside its range. Below τ 0.7 it is an extrapolation: output text and length are held fixed.
  - **Quality** below 0.7 is unknown for this model in Spanish. In English GSM8K, Makarov et al. report for NLD-3B with PARD's rule, block 32, accuracy 88.1 / 87.1 / 85.4 at τ 0.9 / 0.8 / 0.7 [read by a subagent: arXiv 2611.20693 Table 11, p. 16; recheck before citing]. A fall at 0.55 would itself show where a lower threshold stops being free.
  - **Cost:** about 0.29 L4-hours (M0's τ 0.9 cell took 512 s with load) [measured: ft-es checkpoint 1 COST.md].

## 5. H7: no new cell

- Under greedy decoding the seed does not change the tokens of top-k, threshold or PARD cells. Each sample's seed feeds only the RNG (`bench/execute.py`, `sample_seed`), which only the `random-paced` arm and sampling use. Batches are cut after sorting by prompt length, with no seed. A "second seed" would repeat the tokens on the same machine [hypothesis: by construction; checkpoint 4's PARD repeat gave 400 / 400 identical tokens [measured]].
- Between runs, what varies is the machine and the batch composition. In the pilot, B = 1 vs B = 16 flipped correctness on 24.5 % of Spanish MGSM items [measured: checkpoint 0].
- So H7 is read from H2 and section 4's replicate (other machine and environment, same batches) and from section 3.5 (other machine, other batches and another code revision, on both models). None of them isolates one cause. Sampling with temperature would change the decoder (Fast-dLLM v2 has no `sampling` key in the bench), so it is not proposed.
- **Open** (Ciro, 2026-12-09: to be discussed): whether this reading closes H7, or a dedicated run is added. No H7 cell is in this launch.

## 6. Gaps with no GPU cell

H1 (label the existing det2 sheets), H6 (FLORES+ extractor `scoring/flores_extract.py` as a secondary score next to the official cut, which stays primary; approved by Ciro, 2026-12-09) and the `rows` regeneration are in the run plan. H5 (extractor sheet) is open, to be discussed (Ciro, 2026-12-09). None adds a decoded cell.

## 7. Deviations

None from this file yet. The two extra M0 cells of H3 deviate from the ft-es preregistration, and are recorded there (section 4).

## 8. Not reviewed by a human

All of this file: the replicate arguments of sections 2 and 4, the cost projections, the readings and predictions of section 3, the H7 argument of section 5.
