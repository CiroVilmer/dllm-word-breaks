# Applied changes: Task 1, `spec-final/preregistration.md` (phase 2, 2026-11-02)

Applied to `spec-final/preregistration.md` only. Source: `task1-preregistration.md` (the proposal), adjusted by `01-ciro-decisions.md`. The provisional OD numbers were mapped once to Task 4's final numbers: OD-68→68, OD-69→48, OD-70→52, OD-71→70, OD-72→44, OD-73→33, OD-74→69, OD-75→49, OD-76→15, OD-77→71, OD-78→37, OD-79→72, OD-80→73, OD-81→74, OD-82→75. The file is not committed.

## Applied changes

| date | item | change | reason (review ID / proposal #) | approved by |
|---|---|---|---|---|
| 2026-11-02 | Header: approval line, status and labels | Approval recorded as Ciro's approval; the git SHA stays blank until the freeze commit. The pilot GPU job stays blocked until the SHA is written. | D5; P7 | Ciro, 2026-11-02 |
| 2026-11-02 | §1: freeze before the pilot | The file is frozen at approval, not after main-run data. Only the §7 values may be set by the pilot. | D5; P7 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.1: selection exceptions | Q3a.4 and Q3a.5 fix their planner choices from the full sample; no re-selection per resample. Interpolation is still repeated. | D4; P6, P16; items 7 and 8 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.1: Dream corpus seeds and timing seed | Corpus metrics sum the two seeds' sufficient statistics (OD-15). Dream timing uses seed 0 only (OD-34). | P17; item 10 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.2: one precedence table; unadjusted CI labels; open-interval margins | Inside (CI90, unadjusted) first; then Holm-adjusted Yes, Reverse, Inconclusive. Holm-TOST is sensitivity only. The planning caveat never changes a label. | D2; P1, P29, P30 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.1 labels; floor gate | Labels point to §2.2. Floor gate uses point estimates on the main E2 cells. The MMLU-ProX chance clause is deleted, because the gate is not checked on MMLU-ProX. | P12; P10; item 4 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.2 labels; secondary contrast | Labels point to §2.2. log(1 / content TPF) is a secondary with no decision value (OD-71). The primary stays forward passes per problem. | P12; P20 (T2) | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.3 labels; part (i) as a decision | Labels point to §2.2. Part (i), per-language speed, is a decision with family m = 12 (OD-68). The interaction G stays primary (OD-35). Resolves CONFLICT-2. | P18; item 5 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.4 outcome numerator | The decided numerator (forced-length output words, canonical tokens per word) is primary. Words before the first stop are a sensitivity. The EOS share is reported (DT3). Welch t replaces the 10-run bootstrap. Resolves CONFLICT-3. | P21 (modified), P27; items 13 and 14 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.4 labels | Open intervals; labels exclusive by the sign of R̂ and the CI. | P14; P30 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.6 bar | CI95 two-sided by design (not a non-inferiority test). Kernel time is the sum, with the overlap recorded in gpu_kernel_overlap_s; the union only if the overlap is material. | P5; item 12 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.9 labels | Labels point to §2.2. | P12 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3a.1 and Q3a.2 labels; Q3a.2 SD source | Labels point to §2.2. Q3a.2 planning SD from the pilot bootstrap SE. | P12; P15 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3a.3 exposure gate | E3b runs unless the upper bound of the 95% CI of exposure at k = 4 is below 10%. Decisive inputs are the main k = 4 cells (V2-k4, LL-k4). τ = 0.9 is descriptive. Resolves CONFLICT-1. | P9 (modified); item 3 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3a.4 labels | Top planner fixed from the full sample. Each other planner tested one-sided at α = 0.025/5, with the constant 5 as decided. Re-selection removed. Family m = 5 kept for the SDE rows. | D4; P6 (modified); item 7 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3a.5 outcome, English cost level, labels, sizing | Planners fixed from the full sample (no re-selection). English level defined by the top-k k = 2 and 4 anchor cells. Labels made exclusive by order. Sizing re-simulated with fixed planners (S2). | P16; item 8 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3b.1 guard and labels | Three guard states per benchmark (passed, harm shown, not shown), unadjusted, combined across guards. Not shown means not adopted, with no quality or cost claim. Guard reach is one-sided and unadjusted. | D3; P4; item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3b.2 labels | Ordered, exhaustive table; the old labels could co-occur. | P13 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3b.3 SD and ρ | ρ = 0.3–0.5 for the main planning SD; ρ = 0 is sensitivity. Stated in the Q3b.3 bullet and in §4. | P26; item 9 | Ciro, 2026-11-02 |
| 2026-11-02 | §4 formula, reaches and planning verdict | Primary No reach = unadjusted CI90 (2.93 × SD/√n); Holm-TOST is sensitivity; guard reach unadjusted (2.49 × SD/√n); planning verdict is a caveat only; ρ = 0 sensitivity added. | D2; P2, P3; item 9 | Ciro, 2026-11-02 |
| 2026-11-02 | §4 SDE table | Regenerated: unadjusted No reach, Holm-TOST sensitivity, corrected values (Q2.9, Q2.2, Q2.3 n−50, Q3a.4 IFEval, Q3b.1 guard, Q3b.3 ρ). The Q2.4 row with t(18) is in a note. | P3, P26, P27, P28 | Ciro, 2026-11-02 |
| 2026-11-02 | §4 recomputation rule; §4.2 variance sources | Planning-only; corrects the √(n_pilot/n_main) error; names a variance source per question; pooled ratios use the bootstrap SE. | P15; OD-69 bundle | Ciro, 2026-11-02 |
| 2026-11-02 | §5.1 leading whitespace | Stripped before the FLORES newline cut. | P25 (T7, DT7); OD-74 | Ciro, 2026-11-02 |
| 2026-11-02 | §5.2 and §5.3 flags | Truncation-gap flag (`truncated`) and MMLU-ProX extraction-gap flag (`mmlu_extraction_failed`, `mmlu_symmetric_correct`), each at 5 points. Neither changes a label. | P23, P24 (T5, T6; DT5, DT6); item 15 | Ciro, 2026-11-02 |
| 2026-11-02 | §5.8 pilot hold-out | Held out by default, fixed at approval. X14 not available after the pilot starts. | P11; item 1 | Ciro, 2026-11-02 |
| 2026-11-02 | §6 multiplicity | Q2.3 part (i) named as a decision with its own family. | P18; item 5 | Ciro, 2026-11-02 |
| 2026-11-02 | New §2.3 and §2.4 (DT1–DT7) | Design threats as expectations, flags and protocol. Column names follow task2-results-schema.md (timing_order, gpu_sm_clock_mhz, gpu_temp_c, engine, out_tokens_content, out_tokens_raw, truncated, mmlu_*). | P19, P21, P22, P23, P24; items 4 and 15 | Ciro, 2026-11-02 |
| 2026-11-02 | §7 pilot-settable values | The fixed list. E3a-2 cost target 0.292 forwards per token; grid closest in log space, tie to the smaller value; grid values still open before the pilot. Budget cuts use pilot timing and SD only. Stop rule in Spanish. Gates decided on main cells. Pre-approved branches listed. | P8, P10, P11; items 1, 2 and 4 | Ciro, 2026-11-02 |
| 2026-11-02 | §8 and §9 | Planning labels never make a result exploratory. Pilot-settable values limited to §7. | P2, P8 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3a.4 α: Bonferroni over the comparisons actually made | α = 0.025 / (K − 1) per comparison with the top planner, where K is the number of planners applicable at that model and level (6 for Fast-dLLM v2, so K − 1 = 5; 5 for LLaDA, so K − 1 = 4). Replaces the constant 5 in the labels, the family text and the SDE rows. The SDE row for LLaDA uses coefficient 3.339 (MGSM 6.7–10.6 pp, FLORES 0.42–0.84 chrF++; verdicts unchanged). The false-positive check was re-run at K − 1 (S3). | D4; item 7 as corrected by the coordinator (Bonferroni over comparisons made) | Ciro, 2026-11-02 (item 7, as corrected by the coordinator) |
| 2026-11-02 | DT4 clock columns named as in results-schema.md | The clock references use `gpu_sm_clock_mhz` and `gpu_mem_clock_mhz` (the record of the memory clock is added). Skipped columns are dropped: `power_state` is not cited, and `run_index` is not cited (`timing_order` is used). `order_seed` is not a column; the seed is recorded in the run manifest. All cited column names were checked against `spec-final/results-schema.md`: gpu_sm_clock_mhz, gpu_mem_clock_mhz, gpu_temp_c, timing_order, engine, out_tokens_content, out_tokens_raw, out_words, truncated, mmlu_lmeval_correct, mmlu_symmetric_correct, mmlu_extraction_failed, gpu_kernel_overlap_s. | Task 2 schema names (coordinator message, 2026-11-02) | Coordinator, 2026-11-02 (Task 2 schema names) |
| 2026-11-02 | Q3a.4 α label and K table | Label set to the shared form: α = 0.025 / (K − 1), with the orchestrator's reading of Ciro's item 7 and "confirmation pending". K per model added as a table: Fast-dLLM v2 K = 6 (5 if DUS does not apply); LLaDA K = 4; Dream K = 4 (tier 2); Nemotron as Fast-dLLM v2. The LLaDA rows now use K − 1 = 3 (coefficient 3.236; MGSM 6.5–10.2 pp, FLORES 0.41–0.81 chrF++; verdicts unchanged). This supersedes the earlier LLaDA K − 1 = 4 row. | Shared definitions (Q3a.4 α, K table) | Coordinator re-review fixes (`02-re-review-fixes.md`), 2026-11-02 |
| 2026-11-02 | Q3a.4 simulation sentence | Only the S3 numbers are cited (4.9 / 0.6 / 0.2 / 0.03 %, K = 2 to 6), as simulation on an assumed model. The 1.15 / 0.15 / 0.05 % set and the 'without Bonferroni' sentence are dropped. | Task 1, item 2 | Coordinator re-review fixes (`02-re-review-fixes.md`), 2026-11-02 |
| 2026-11-02 | Header: exactly what Ciro approved | Status line: decisions D1–D6 and the 23 items of `01-ciro-decisions.md`. Labels line: every other [proposed] item still needs approval at the freeze (H9), including the gate values (0.5 × floor, 10 % exposure, 70 % kernel share) and OD-28, OD-40, OD-49, OD-54. The D1–D6 legend points to the consolidated review §1. | Task 1, item 1 (blocker) | Coordinator re-review fixes (`02-re-review-fixes.md`), 2026-11-02 |
| 2026-11-02 | Decision references in the shared format | Every 'Ciro item N' is cited as Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item N). No bare 'item N' remains outside the mandated α label. | Shared definitions (decision references) | Coordinator re-review fixes (`02-re-review-fixes.md`), 2026-11-02 |
| 2026-11-02 | Review IDs replaced by review sections | R2 M1, R2 M3, R2 M6, R2 B3 are cited as the consolidated review §3.2; R2 minor as §3.1 (MMLU clause) and §3.4 (t vs z). No proposal-internal IDs remain. | Task 1, item 6; shared definitions | Coordinator re-review fixes (`02-re-review-fixes.md`), 2026-11-02 |
| 2026-11-02 | Floor gate | The point-estimate form and the absence of an MMLU-ProX clause are cited as decided (Ciro, 2026-11-02, item 4); the gate values stay [proposed, OD-33]. | Task 1, item 4 | Coordinator re-review fixes (`02-re-review-fixes.md`), 2026-11-02 |
| 2026-11-02 | Q3b.1 label names; pilot stop rule; freeze SHA | Checked, no change needed: the three labels are the shared names ('Yes, guard passed', 'Yes, quality harm shown', 'Yes, guard not shown'); the pilot stop rule is Spanish; the freeze SHA has one destination, the approval line. | Task 1, items 3, 5; shared definitions (freeze SHA) | Coordinator re-review fixes (`02-re-review-fixes.md`), 2026-11-02 |
| 2026-11-02 | §7 item 7: LLaDA E3a-2 status | Added the shared wording: LLaDA E3a-2 (49 h) is inside the 192 h tier-1 total; its status is deferred to the cut discussion (OD-46); cut X2 removes it. | Shared definitions (LLaDA E3a-2) | Coordinator re-review fixes (`02-re-review-fixes.md`), 2026-11-02 |

## Not applied in this file, and why

- **Item 2, grid values:** not chosen, as Ciro said. The rule and the 0.292 target are applied. The grid values stay open and must be fixed before the pilot (OD-70).
- **Item 7, constant:** superseded. The constant 5 was read as the fixed Bonferroni constant. The coordinator corrected it to K − 1, the comparisons actually made (row added above, S3).
- **Item 7 and item 8, simulation evidence:** the Q3a.5 sizing was re-run with planners fixed from the full sample (S2). The earlier sizing run, which re-selected planners, is superseded and not cited.
- **Item 2, 0.292 target derivation:** the per-budget-point target (top-k k = 2, 4, 8 rescaled to mean 0.292) is my reading of the decided mean. Task 3 P19 states only the mean. Flagged for confirmation.
- **Items 11, 16–18 and 19–23:** not in this file (cut list, LLaDA tokens per word, deviation log, decisions/03 items, planner naming, schema columns, dataset label). Other tasks apply them.
- **Column names:** `timing_order`, `gpu_sm_clock_mhz`, `gpu_temp_c`, `engine` and `gpu_kernel_overlap_s` are Task 2's proposed names. They exist in the schema only after Task 2 is applied.
- **Approval SHA:** blank until the freeze commit; the pilot is blocked until it is written.

## Simulations

Both use an assumed paired model: item effect plus planner noise (SD of a planner difference ≈ 0.40 on the MGSM scale). They are measured on the assumed model, not on data. The scripts below are quoted verbatim from the scratchpad, where they ran.

### S3. Q3a.4 with α = 0.025 / (K − 1) (sim_top_fixed_km1.py, the rule as corrected)
Seed 7, 4000 reps, n = 250, all K planners tied; one-sided α = 0.025 / (K − 1) per comparison with the fixed top planner (argmax of the full sample). Results: K = 2 (α = 0.0250, z = 1.960): 4.88%; K = 3 (α = 0.0125, z = 2.241): 0.55%; K = 4 (α = 0.0083, z = 2.394): 0.20%; K = 5 (α = 0.0063, z = 2.498): 0.03%; K = 6 (α = 0.0050, z = 2.576): 0.03%. MC SE at 5% ≈ 0.34 pp; below 0.1% the estimates rest on very few hits.

```python
# Sim A3 (Q3a.4, coordinator fix): fixed top = argmax of full sample; one-sided alpha = 0.025/(K-1) per comparison
# (Bonferroni over the K-1 comparisons made with the top planner). All K planners truly tied (equal means).
# Paired items: score = u_i + e_ik, e ~ N(0, 0.283) (SD of a difference ~0.40), n = 250. Seed 7, 4000 reps.
import numpy as np
from statistics import NormalDist
rng = np.random.default_rng(7)
n, reps, s = 250, 4000, 0.283
for K in [2, 3, 4, 5, 6]:
    alpha = 0.025 / (K - 1)
    z = NormalDist().inv_cdf(1 - alpha)
    hits = 0
    for _ in range(reps):
        x = rng.normal(0, s, (n, K)) + rng.normal(0, 0.25, (n, 1))
        top = int(np.argmax(x.mean(0)))
        ok = True
        for j in range(K):
            if j == top: continue
            dd = x[:, top] - x[:, j]
            if not (dd.mean() / (dd.std(ddof=1) / np.sqrt(n)) > z): ok = False; break
        hits += ok
    print(f"K={K} (K-1={K-1}): alpha={alpha:.5f} z={z:.3f}: P(false unique best | tie) = {hits/reps:.4f} (MC SE {np.sqrt(0.05*0.95/reps):.4f})")
```

### S1. Q3a.4: fixed top planner, false "unique best" under ties at the earlier constant 5 (superseded by S3 for the α rule; sim_top_fixed.py)

Seed 7, 4000 reps, n = 250, all planners tied. Result: at z = 1.96 (one-sided 0.025), K = 2: 4.88%, K = 3: 1.58%, K = 4: 0.67%, K = 6: 0.20%. At z = 2.576 (0.025/5), K = 2: 1.15%, K = 3: 0.15%, K = 4: 0.05%, K = 6: 0.00%. MC SE at 5% is about 0.34 pp.

```python
# Sim A2 (Q3a.4, D4): fixed top = argmax of full sample; "top ahead of j" iff lower bound z_top,j > z.
# All planners truly tied (equal means). Paired items: score = u_i + e_ik, e ~ N(0, 0.283) (SD of a difference ~0.40), n = 250.
# Reports P(some top-ahead claim "unique best") = P(all K-1 lower bounds > 0 | tie). Seed 7, reps 4000.
import numpy as np
from statistics import NormalDist
rng = np.random.default_rng(7)
n, reps, s = 250, 4000, 0.283
zs = [1.96, NormalDist().inv_cdf(1-0.025/5)]   # 1.96 = one-sided 0.025; 2.576 = 0.025/5 (Holm-type across m = 5 model x benchmark cells)
for K in [2, 3, 4, 6]:
    hits = {z: 0 for z in zs}
    for _ in range(reps):
        x = rng.normal(0, s, (n, K)) + rng.normal(0, 0.25, (n, 1))
        mu = x.mean(0); top = int(np.argmax(mu))
        zt = []
        for j in range(K):
            if j == top: continue
            dd = x[:, top] - x[:, j]
            zt.append(dd.mean() / (dd.std(ddof=1) / np.sqrt(n)))
        zt = np.array(zt)
        for z in zs:
            if np.all(zt > z): hits[z] += 1
    print(f"K={K}: P(false unique best | tie): z=1.96 -> {hits[zs[0]]/reps:.4f}; z={zs[1]:.3f} -> {hits[zs[1]]/reps:.4f}  (MC SE ~{np.sqrt(0.05*0.95/reps):.4f})")
```

### S2. Q3a.5: planners fixed from the full sample, the rule as applied (sim_regret_fixed.py)

Seed 3; percentile rule; labels as in the file. MGSM-like: n = 250, δ = 5 pp, 200 reps, B = 300. FLORES-like: n = 1012, δ = 2 chrF++, 60 reps, B = 200. Fractions of runs; MC SE = √(p(1 − p)/reps).

| scenario | MGSM-like: carries over | MGSM-like: does not carry over | MGSM-like: inconclusive | FLORES-like: carries over | FLORES-like: does not carry over | FLORES-like: inconclusive |
|---|---|---|---|---|---|---|
| tie | 0.35 (SE 0.034) | 0.07 | 0.58 | 1.00 | 0.00 | 0.00 |
| true regret = δ | 0.05 (SE 0.015) | 0.51 (SE 0.035) | 0.44 | 0.017 (SE 0.017) | 0.40 (SE 0.063) | 0.58 |
| true regret = 2δ | 0.00 | 0.98 (SE 0.010) | 0.02 | 0.00 | 1.00 | 0.00 |

```python
# Sim B3 (Q3a.5, Ciro item 8): planner choice fixed once from the full sample; bootstrap resamples only items.
# Labels as in the file: carries over if P95(R_b) < delta; does not carry over if P5(R_b) > 0 and R_hat >= delta; else inconclusive.
# Same generative model as sim_regret2.py (seed 3 here). R_hat = S_es(p*_es) - S_es(p*_en) with fixed choices.
import numpy as np
rng = np.random.default_rng(3)
def gen(mu, n, su, se):
    u = rng.normal(0, su, (n, 1))
    return mu[None, :] + u + rng.normal(0, se, (n, len(mu)))
def run(mu_es, mu_en, n, delta, su, se, reps, B):
    res = {"carries": 0, "not": 0, "incl": 0}
    for _ in range(reps):
        xes = gen(mu_es, n, su, se); xen = gen(mu_en, n, su, se)
        ps = int(np.argmax(xes.mean(0))); pn = int(np.argmax(xen.mean(0)))
        R_hat = xes[:, ps].mean() - xes[:, pn].mean()
        idx = rng.integers(0, n, (B, n))
        Rb = np.array([xes[idx[b], ps].mean() - xes[idx[b], pn].mean() for b in range(B)])
        p5, p95 = np.quantile(Rb, [0.05, 0.95])
        if p95 < delta: res["carries"] += 1
        elif p5 > 0 and R_hat >= delta: res["not"] += 1
        else: res["incl"] += 1
    return {k: round(v / reps, 3) for k, v in res.items()}
d = 0.05
for name, n, su, se, reps, B, dd in [("MGSM-like n250 delta 5pp", 250, 0.25, 0.283, 200, 300, 0.05),
                                     ("FLORES-like n1012 delta 2chrF", 1012, 10.0, 4.24, 60, 200, 2.0)]:
    mu_tie = np.zeros(4)
    if dd < 1: scale = 1.0
    else: scale = 1.0
    print(name)
    print(" tie        :", run(mu_tie, mu_tie, n, dd, su, se, reps, B))
    print(" regret=delta:", run(np.array([dd, 0, 0, 0]), np.array([0, dd, 0, 0]), n, dd, su, se, reps, B))
    print(" regret=2delta:", run(np.array([2*dd, 0, 0, 0]), np.array([0, 2*dd, 0, 0]), n, dd, su, se, reps, B))
```
