# Round 1 review: Section 2 (Background and Related Work), ARR reviewer

**Summary (five lines)**
1. Section 2 is short and clear. Its quoted numbers match their sources, and it cites the right neighbours. But it describes the two closest papers too thinly, and a reviewer who has read them will notice.
2. Makarov et al. already ran this paper's 2x2 (Threshold, one token by confidence, L2R, PARD at tau = 0.9) on Fast-dLLM v2 and NLD-3B. They concluded that order, not parallelism, costs accuracy, and that committing at the frontier keeps the speed. Section 2 gives only their wide-window numbers and none of these conclusions.
3. Xu and Cai already counted human-verified word-form errors on Fast-dLLM v2 at this paper's Threshold setting. Section 2 leaves out that measurement and their human check, and it presents 25.63% (a share of outputs) next to our rate per 100 words.
4. Several citations do not support their sentence: Kim et al. 2025a and Ni et al. for "score best close to left to right"; and Xu and Cai's call to separate tokenization from decoding order, which the text says Sections 4-5 answer although Limitation 6 says they cannot. Su et al.'s result that multilingual ability survives conversion is left out.
5. Scores: soundness 3, contribution relative to related work 2.5, experimental design 3, handling of limitations 2.5. Every fix is a rewording or a sentence built from sources already read; none needs a new run.

Scope: I judged `reviews/material/02-background.txt` against `bib/group{1,2,3}-reading.md`. For the closest neighbours I also read the papers themselves (listed at the end), because the reading logs cover only part of what matters for positioning. My extra readings have not been reviewed by a human.

---

## Scores (this section)

| Criterion | Score | One-line reason |
|---|---|---|
| Soundness | 3.0 | The quoted numbers are right (registry `lit.*` entries match the logs). Two citations don't support their sentence, one claim contradicts Limitation 6, and one quoted number has an ambiguous unit. |
| Contribution relative to related work | 2.5 | The real novelty is Spanish vs English word form, the grouping intervention with a placebo, the AR control on the same weights across languages, and the conversion gap. The order/frontier mechanism and "the frontier keeps the parallelism" belong to Makarov et al. and Hou and Kwok, and Section 2 does not say so. |
| Experimental design (as motivated here) | 3.0 | The 2x2 and the planners are well chosen, but Section 2 doesn't say they are Makarov's design. It also quotes a prior number from a setting other than the paper's, which hides a large discrepancy at the paper's own setting (W2). |
| Handling of limitations | 2.5 | Section 2 does not give the conditions of the prior numbers (window, unit, model). It hides that the closest prior metric was human-verified and ours isn't, and it frames NLD-3B vs Fast-dLLM v2 as joint training vs conversion. |

---

## Weaknesses, most damaging first

### W1. Makarov et al. ran the same square, on two of our three models, and reached our Section 5 conclusions in English (contribution)

What Section 2 says (lines 50-52): "Makarov et al. cross order with parallelism in several models; for Fast-dLLM v2 on GSM8K they report an order effect of +5.3 points and a parallelism effect of -1.9. Every task they run produces English text or code. We run the same square in Spanish and English and add word form as an outcome."

What the paper says. I read it from `literature/pdfs/2611.20693-fast-at-the-frontier-wrong-at.pdf`.
- The models are "Nemotron-Labs-Diffusion (NLD) 3B and 8B, LLaDA-8B and Fast-dLLM v2 7B" (§1). Two of our three models are among them.
- Their Table 1 defines VANILLA (threshold 0.9 with a most-confident fallback), ONE-PER-STEP, LEFT-TO-RIGHT and FRONTIER-ONLY, described as "Commit the confident positions in a row, starting at the frontier. If none exists, commit the frontier position (PARD; Hou and Kwok, 2026)." These are exactly our Threshold, Top-k k = 1, L2R and PARD.
- Their abstract: "committing only there, still several tokens per step, is about as fast as committing anywhere. The accuracy loss comes from committing tokens before the text to their left, and committing one token per step does not reduce it." These are the claims of our Section 5 ("A floor remains, and it is a matter of order", "PARD keeps the parallelism") and of contribution 2 in the Introduction.
- They borrow "frontier" from another paper: "Following Yeom et al. (2026), we call the leftmost masked position the frontier" (§1).
- Their tasks include WMT16 de->en (scored with chrF) on NLD-3B and LLaDA. So "Every task they run produces English text or code" is accurate, and it is worded with care.

Why a reviewer will object. Table 1 and the order-versus-parallelism framing come straight from a paper published three weeks before ours (`2026-12-09-paper-contribution-plan.md` §2 says so). Section 2 credits only "the same square". It never states the paper's conclusions, so Section 5's order mechanism and "the frontier keeps the parallelism" read as our own findings. A reviewer who knows Makarov et al. will write: "the mechanism is Makarov et al.; the new part is word form and Spanish." The paper is better off saying it first.

Fix (rewording, about three lines):
> Makarov et al. (2026) cross the same two choices on four models, including Fast-dLLM v2 and NLD-3B, with these four planners (their VANILLA, ONE-PER-STEP, LEFT-TO-RIGHT and FRONTIER-ONLY = PARD). They find, on English and code tasks, that committing ahead of the frontier costs accuracy, that one token per step does not recover it, and that committing only at the frontier keeps the tokens per pass. We ask whether the same holds for word form and in Spanish, where more tokens are pieces of a word.

Also cite Makarov et al. in the Table 1 caption ("the 2x2 of Makarov et al."). Credit "frontier" to Yeom et al. via Makarov, or at least to Makarov. In Section 5, reword the Section 5 headings so they say what we extend, not what we discovered. Example: "As Makarov et al. found for accuracy, the floor of word breaks is a matter of order".

### W2. The prior number quoted comes from a different window. At our own window, Makarov et al. report a much smaller English gap than ours (soundness, design)

Section 2 quotes +5.3 / -1.9 without conditions. The reading log (group1, Surprise 7) records that these come from Makarov's Table 2 at B = 128, "beyond the training block of 32". Our runs use Fast-dLLM v2's default decoder: block 32, sub-block 8.

At that default decoder, Makarov et al. report for Fast-dLLM v2 on GSM8K (App. C.4 and Table 6, which I read in the PDF): VANILLA (Threshold, tau 0.9) 84.8, FRONTIER-ONLY (PARD) 86.7, tokens per forward 2.85 vs 2.78. Strict left-to-right (sub-block 1) reaches 87.1. "FRONTIER-ONLY in the default decoder comes within 0.4 ... points of it at 2.8 times the TPF." That is PARD minus Threshold of about +1.9 points [reported by Makarov et al.].

Our Table 4 has PARD minus Threshold in English of +10.5 [+5.0, +16.0] on MGSM-en (n = 200). MGSM-en is not "another benchmark": Shi et al. built it from "the first 250 examples from the GSM8K official test example list" (group3 log). So our L2R and PARD English scores (83.0 and 83.5) sit 3-4 points below Makarov's (87.1 and 86.7). Our Threshold cell (73.0) sits about 12 points below theirs (84.8).

My hypothesis, not tested: the Threshold cell is low for reasons other than order. It ran on the other VM at batch 16, and App. D reports only 14 of 48 English outputs identical between batch 1 and 16 under Threshold. If so, the "order effect" in Table 4 is inflated. This is the known H2 gap, but the literature already contains the comparison that tests it. Section 2 hides that comparison by quoting the wide-window number.

Fix:
- Section 2: give the condition with the number: "at a 128-token window, four times the training block; at Fast-dLLM v2's default 8-token sub-block they report 84.8 for Threshold and 86.7 for PARD on GSM8K".
- Section 5: drop "on another benchmark" from the replication sentence (MGSM-en is a GSM8K subset; cite cobbe2021gsm8k, already in the bib). State that our English order effect is larger than Makarov's at the same window, and that the H2 rerun is what decides it.
- Do not call the English half a replication until H2 is in.

### W3. Xu and Cai is described too thinly: same model, same setting, human verification, and a different unit (soundness, honesty about the metric)

Section 2 (line 42): "report that raising parallelism from one to four tokens per step raises their rate from near zero to 25.63% on one benchmark."

The paper itself (Anthology PDF, read by me; group1 log agrees):
- 25.63% is "92 (25.63)" of the 359 ASSET test outputs (Table 5), with Dream-7B-Instruct at 128 steps. It is a share of outputs with at least one conflict, not a rate per 100 words. Printed next to our "word breaks per 100 words", the number invites a wrong comparison with our 10.57.
- §4.7 and App. D.2 (Table 13) evaluate Fast-dLLM v2-7B at "block size at 32 and confidence threshold at 0.9", varying the sub-block. At sub-block 8, our exact Threshold setting, they report "29 (8.08%)" of 359 ASSET outputs and 39 (13.00%) of 300 MED-EASi outputs. Their caption calls these "Human-verified SBC counts and rates".
- Their detection is a candidate filter, then an LLM judge, then two authors who check every judge-positive (§2.3).
- They also find model differences: "LLaDA variants remain at or below 2.80%, whereas Dream-7B-Instruct reaches verified SBC rates of 6.32%". This already shows, in English, that the model matters as well as the planner, which is what our Section 4 calls "a first sign".

Why it matters. The closest prior metric has human verification and ours does not. Section 2 hides that contrast, which matters for the known gap H1/H5. The same paper also offers a partial external check for our detector: a human-verified English rate for our exact decoder. A rough conversion, as a hypothesis: 8% of ~20-word outputs is about 0.4 breaks per 100 words. That is the same order as our English Threshold rate of 0.15-0.17, but only once output length is checked.

Fix (about two lines):
> Xu and Cai (2026) detect malformed word forms with an LLM judge and verify every flagged case by hand. With Dream-7B, 25.63% of 359 English simplification outputs contain one at four tokens per step, against near zero at one. With Fast-dLLM v2 at our Threshold setting, 8.08% do. They also find more such errors in Dream than in LLaDA.

Then add, in Section 3 or Limitations, one sentence comparing our English Threshold rate with their human-verified one. Name the unit and the conversion, and mark the comparison as indirect.

### W4. One claim contradicts the paper's own Limitation 6, and the quote is trimmed (overclaim)

Line 45: "Xu and Cai ... ask future work to separate the effects of tokenization and decoding order, which is the subject of Sections 4 and 5."

Their sentence (§5): "Future work should disentangle the overlapping effects of tokenization, architecture, training objectives, and decoding order." The paper drops two of the four factors. It then claims to separate tokenization from order, but Limitation 6 says: "We cannot separate the language from its tokenization with two languages." Sections 4-5 vary the language, which changes tokenization along with everything else, and they vary the decoding order with the tokenizer held fixed. They do not isolate tokenization.

Fix:
> Xu and Cai leave cross-lingual settings open and call for work that disentangles tokenization, architecture, training objectives and decoding order. We vary the language and the decoding order. Tokenization stays confounded with the language (Limitation 6).

### W5. "Converted" vs "jointly trained" is a false dichotomy as written (soundness, it carries RQ3 and the abstract)

Line 10: "Nemotron-Labs-Diffusion trains one set of weights with AR and diffusion objectives jointly." Section 2 groups Fast-dLLM v2 with the conversions (Gong, Wu, Tian) and NLD with joint training.

From the group1 log, Fu et al. §5.1: "continuous pretraining for 1T tokens in Stage 1 (pure AR) and 300B tokens in Stage 2 (joint AR and diffusion training)", starting "from the pretrained Ministral3 base models". So NLD is also converted from an AR model. The real differences are the size of the conversion (300B joint tokens after 1T AR, against about 1.31B diffusion-only tokens for Fast-dLLM v2, which is about 230 times fewer) and whether the AR objective stays on. Also, NLD's "AR reference" is the converted weights run in AR mode, not its source model. Any damage from conversion is therefore shared by both modes. The NLD comparison cannot show that "joint training did not" widen the gap (Conclusion); it only shows that diffusion decoding of these weights matches AR decoding of the same weights.

Fix. Line 10:
> Nemotron-Labs-Diffusion (Fu et al., 2026) also starts from an AR model (Ministral 3), but continues with 1T tokens of AR training and then 300B tokens of a joint AR and diffusion objective, so one set of weights runs in AR mode, diffusion mode, or self-speculation.

In the training paragraph, list NLD among the conversions and name the two levers (amount of data, AR objective kept). This sets up Limitation 8 and keeps the abstract's "converted vs jointly trained" from overreaching. The abstract and conclusion are outside my section, but they rest on this framing.

### W6. Su et al. is cited for the risk and not for its own result (selective citation)

Line 63: "Su et al. (2026) warn that the change of objective can discard knowledge the AR model had." The group3 log (Surprise 4) records that the same paper reports: "Despite no multilingual data in training, OPDLM retains substantial multilingual ability" (Table 3; MMMLU-lite, INCLUDE-lite, MT-AIME2024, MLogiQA). The warning is a motivating sentence, not a measurement. Leaving out the measured result makes the literature look more favourable to our RQ3 hypothesis than it is.

Fix:
> Su et al. (2026) warn that the change of objective can discard knowledge of the AR model, and report that their on-policy distillation keeps much of its multilingual ability without multilingual data.

This also prepares an honest reading of Section 6: a standard conversion on English-only data (Fast-dLLM v2) is the case where loss is expected. Optionally also give the scope of Vu et al. (mT5, summarization, full-model tuning, output in the wrong language), as the log notes.

### W7. Two citations do not support "current models score best close to left to right" (citation)

Line 48 cites kim2025trainworst, ni2026flexibilitytrap, zhao2026anyorder and li2026whyparallel.
- Kim et al. 2025a show that "a suitable strategy for adaptively choosing the token decoding order significantly enhances the capabilities of MDMs" (Sudoku "< 7% to ≈90%"; group2 log). That is adaptive order beating random order, on tasks where left to right is not natural. Makarov et al. (§7) cite it for exactly that: "Adaptive generation order also helps on Sudoku and planning tasks (Kim et al., 2025)." It does not support the sentence, and it leans against it.
- The group2 log (Surprise 7) already advises against citing Ni et al. for this claim: their evidence is Pass@k on math and code, and their remedy is applied at training time.
- Li et al. 2026a show convergence to left-to-right dynamics, not that left to right scores best.

Fix:
> A dLLM may commit tokens in any order, and an adaptive order beats a random one on puzzles (Kim et al., 2025a). On text, math and code, current models decode close to left to right and lose accuracy when they move away from it (Zhao and Guo, 2026; Li et al., 2026a). Ni et al. (2026) find that left-to-right order gives higher pass@k on math and code.

### W8. Prior word-aware and dependency-aware remedies are lumped together, so ONE-PER-WORD and NO-ADJACENT-PAIR look newer than they are (contribution)

- CoDiLA (Hersche et al.) states the hypothesis itself: the independence assumption "breaks down for local structures—such as multi-token words" (group2 log, Surprise 2). Our Introduction calls this "our starting hypothesis". It is asserted there, not measured.
- DUS (Luxembourg et al.) "enforces spacing to reduce conditional dependence" between "strongly coupled (typically nearby) indices" (group2 log). NO-ADJACENT-PAIR is a one-position version of that spacing. Section 5 presents it as "a rule that needs no word boundaries" and gives no credit.
- Lee and Choi propose a remedy as well as a count: "intent-triggered anchoring, a training-free decoding rule that completes a format unit once the model commits its first token" (their abstract, which I read). It is a decoding rule for multi-token units, the same kind of intervention as ONE-PER-WORD. Their broken-word count is "a proxy for broken words rather than a verified error label" (group2 log), the same kind of detector as ours.
- LSP (Li et al. 2026b) names "mid-word" commits as a harm. Its abstract claims "multilingual (CJK) tasks", although the group2 log found no CJK result in the body. A reviewer who has read only LSP's abstract may say non-English was already covered. A footnote would head that off.

Fix (one sentence after line 40):
> CoDiLA names multi-token words among the local structures that parallel commits break, DUS spaces out the positions a step commits, and Lee and Choi complete a multi-token unit once its first token is committed; none measures word form across languages. Our ONE-PER-WORD and NO-ADJACENT-PAIR rules (Section 5) are word-level and position-level members of this family.

What stays new, and should be said: a placebo boundary and a pace control, and the finding that repairing word form leaves accuracy unchanged. Nothing in the reading logs reports either.

### W9. Fayyaz and Rivera: right papers, slightly unfair framing, and "matched accuracy" claims more than Section 7 delivers

- "Their study has no AR run" (line 57) is true, but Fayyaz et al. explain why they don't need one for cost: "Because autoregressive models always cost one forward pass per token, the additional cost ... could be attributed entirely to the tokenizer" (group3 log). What they lack is a quality anchor, and Section 2 should say that. The log also records that their chrF++ falls with tokens per word (r = -0.81). That is the confounder our AR control addresses.
- "We add an AR control with the same weights and compare languages at matched accuracy (Section 7)" (line 59). In Section 7, accuracy is matched between PARD and AR within each language. The languages are not matched to each other (English 90.5, Swahili 10.5, Bengali 42.0 in Table 8), and the cross-language correlation of -0.66 is not quality-controlled. Fix: "We add the AR mode of the same weights as a control, so that within each language diffusion decoding is compared with AR decoding at the same accuracy."
- Rivera et al. compare four dLLMs with three AR models (Llama-3.1-8B, Gemma-3-12B, Qwen2.5-7B) in seven languages. They attribute the failures to confidence-based demasking: "early committed tokens override internal representations and discourage certain types of multi-token structures" (group2 log). That is an order mechanism across languages, close to our RQ2 reading. Saying only that they "do not vary the number of tokens per step" undersells them. Fix: add "and attribute their failures to confidence-ordered commits; they do not vary the tokens per step or measure word form".
- Also credit "double multilingual tax", Fayyaz's own term, if the sentence "For a dLLM the cost can compound" stays. That sentence restates their finding.

### W10. The Planners paragraph does not describe the planners the paper actually runs (soundness, clarity)

- Line 14: "Two choices describe every planner in this paper." Section 5 runs four grouping rules: ONE-PER-WORD, NO-ADJACENT-PAIR, RANDOM-PACED, SHIFTED-BOUNDARY. They add a third choice, a filter on which positions one step may commit together. LLaDA uses a schedule with a varying count per step (factsheet §3(e)). Fix: "Two choices describe the four main planners (Table 1); Section 5 adds a third, a filter on the positions a step may commit together."
- Line 17: "anywhere in the current block". For Fast-dLLM v2 the candidates are the 8-token sub-block (factsheet §2-3; Section 3 says so). Fix: "anywhere in the current window (the 8-token sub-block for Fast-dLLM v2, the 32-token block for NLD-3B)".
- Line 15: Threshold's fallback goes unstated, while PARD's is stated (line 19). Fast-dLLM §3.3: "If no token's confidence exceeds the threshold, we always unmask the token with the highest confidence" (group1 log). The asymmetry matters because Makarov's headline result is about fallback commits: they "make only 11–35% of all commits, yet these commits start 61–72% of the failures". Fix: add "and the most confident one when none passes".
- Table 1 caption: "Threshold is the parallel decoder of Fast-dLLM v2". Their main accuracy tables use threshold 1, which means no parallel decoding; 0.9 is the speed setting (group1 log, Surprise 3). Fix: "the threshold rule that Fast-dLLM v2 uses for parallel decoding (tau = 0.9)".
- Say that L2R is the diffusion model forced to commit left to right, not an AR model. Hou and Kwok call the same decoder "AR" (group1 log, Surprise 9), and readers of PARD will be confused otherwise.
- Hou and Kwok's headline result should appear here, because our Table 4 reproduces it in English: "outperforming Confidence Parallel by 4.4 ... points on Fast-dLLM v2" across six English benchmarks, with PARD trailing left-to-right sampling by 0.5 (group1 log).

### W11. The training paragraph leaves out the source of M2's loss and the closest training-side work (completeness)

The code docstring (`src/dllm_planners/training/losses.py`) says: "The PARD-branch loss is NVIDIA's self-speculation LoRA loss", with the AR-mode logits of the same weights as teacher. So M2 is (a) the training loss of Fu et al.'s self-speculation mode, applied to PARD states, and (b) a distillation from the AR mode on data the AR mode generated. Point (b) is close to Su et al.'s on-policy distillation. Section 2 cites only Najafgholizadeh ("in the spirit of training for the sampler one runs", Section 7).

Fix: in the training paragraph, cite Fu et al. for the self-speculation LoRA loss that M2 reuses. Add Whalen et al. 2026 (in the bib, uncited): losses that raise the accepted left-to-right prefix ("position-wise loss decay, a first-error focal term"). The group3 log notes that their setting is a speculative drafter. Fix the attribution in Section 7 to match.

### W12. Missing related work a reviewer may name

Already in `custom.bib` but uncited:
- zhong2026parallelism: measures how much parallelism and which order eight MDLMs actually use across 58 benchmarks. It fits the Order paragraph.
- zhang2026generationorder: an information-theoretic account of parallel-commit errors through total correlation within a block. It fits line 38.
- sakurai2026unmaskingpolicy: a controlled study of learned planners, including "unmasking many tokens at once can produce mutually inconsistent tokens".
- kocabay2026diffutron: a Turkish dLLM, the one non-English dLLM in the logs. A reviewer in the Multilinguality track will look for it.
- whalen2026speculate (see W11), and cobbe2021gsm8k (see W2).

Named in Makarov et al. §7 (not read by me; check before citing): other frontier-restricting policies (Fork-dLLM, Frković et al. 2026; RPD, He et al. 2026; frontier gating, Yeom et al. 2026), work on wide-window collapse (CD4LM, Liang et al. 2026), and adaptive count rules (EB-sampler, Ben-Hamu et al. 2025; APD, Israel et al. 2025). One sentence naming the frontier family would show that PARD was chosen from a family.

Named in Xu and Cai's related work (not read by me): Zheng et al. 2025, "Broken tokens? Your language model can secretly handle non-canonical tokenizations". It bears on whether pieces committed out of their canonical segmentation still decode to words.

NLD's third mode, self-speculation, is the NLD paper's default evaluation mode (group1 log). Makarov et al. call it "the fastest decoding policy we measured" (§4). Section 2 should mention it. Section 7 should say why PARD and not self-speculation is the diffusion decoder compared against AR.

### Minor
- Line 8: Fast-dLLM (v1) caches approximately, for models trained without blocks. The group1 log says "The KV cache is called 'approximate'". Cite Arriola et al. for exact block caching and Wu et al. 2025b for the approximate cache.
- Line 13: Peng et al.'s planner also chooses positions to re-mask (group2 log). Write "following Peng et al., without re-masking".
- Line 55: the text defines fertility, which the paper never reports, and leaves undefined the measure it does use (share of words with two or more tokens, Table 2 and abstract). Rust et al. define that one too: "the proportion of words where the tokenized word is continued across at least two sub-tokens" (group3 log). Define it, and drop or keep fertility. Rust et al. attribute both measures to Ács (2019).
- Line 62: in "the last three report English benchmarks only", the reader wonders about Deschenaux. Najafgholizadeh's evaluation is OpenWebText continuation judged by LLM raters, not benchmarks (group3 log). Write "the last three evaluate on English data only".
- Line 65: "Section 6 measures what a conversion costs in Spanish" should be "what one conversion (Qwen2.5-7B-Instruct to Fast-dLLM v2) cost in Spanish".

---

## Positioning check, neighbour by neighbour

| Paper | Section 2 says | Source says (log or PDF) | Risk | Fix |
|---|---|---|---|---|
| Makarov et al. | crosses order with parallelism; +5.3 / -1.9 on Fast-dLLM v2 GSM8K; English text or code | same four planners, including NLD-3B and Fast-dLLM v2; order, not parallelism, costs accuracy; the frontier keeps TPF; +5.3 / -1.9 at B = 128; at the default sub-block, 84.8 vs 86.7 | high: our Section 5 mechanism is theirs; our English gap is 5x theirs at the same window | W1, W2 |
| Xu and Cai | Australianways; 1 to 4 tokens/step, ~0 to 25.63%; English only | Dream-7B, 128 steps, 92/359 outputs; Fast-dLLM v2 at our setting 8.08%; human-verified; Dream > LLaDA | high: unit, missing same-model result, verification contrast | W3, W4 |
| Lee and Choi | OOV splices in English radiology reports | also a decoding rule for multi-token units; proxy detector like ours | medium | W8 |
| Hou and Kwok (PARD) | defines PARD | +4.4 over threshold on Fast-dLLM v2; 0.5 below L2R; "AR" means L2R | medium: our English PARD result reproduces theirs | W10 |
| Li et al. (LSP) | left-to-right prefix ending at a delimiter | also names "mid-word" harm; abstract claims CJK, body has none | medium: reviewer may read the abstract | W8 |
| Fayyaz et al. | 200 sentences, 25 languages, r = +0.65 over 20; no AR run; quality not held fixed | AR run unnecessary for cost by their argument; "double multilingual tax"; chrF++ falls with fertility | low-medium | W9 |
| Rivera et al. | 7 languages, idioms, tokens per step not varied | also AR models; blames confidence-based demasking | low-medium | W9 |
| Su et al. | conversion can discard AR knowledge | also: multilingual ability retained with no multilingual data | medium: selective | W6 |
| Kim et al. 2025a; Ni et al. | support "best close to L2R" | adaptive order beats random (Kim); Pass@k on math/code (Ni) | citation error | W7 |
| Fu et al. (NLD) | joint AR + diffusion | AR-initialized, 1T AR + 300B joint; tri-mode with self-speculation; source of M2's loss | high for RQ3 framing | W5, W11 |

All registry numbers in the section (`lit.xu.sbc`, `lit.makarov.order`, `lit.makarov.par`, `lit.fayyaz.*`) match their sources as quoted. The problems are missing conditions and units, not wrong values.

---

## Questions for the author response

1. At Fast-dLLM v2's default sub-block, Makarov et al. report 84.8 (Threshold) and 86.7 (PARD) on GSM8K. On MGSM-en, a 200-item subset of the GSM8K test set, you report 73.0 and 83.5. What explains the 10.5-point gap, against their 1.9? Will the H2 rerun on one machine settle it?
2. After Makarov et al., what in Section 5 is new for accuracy, as opposed to word form? Would you confine the order and frontier claims to word form and to Spanish?
3. Xu and Cai give a human-verified English rate for your exact Threshold configuration (8.08% of ASSET outputs). Have you compared your detector's English rate with it, after converting units?
4. Fast-dLLM v2 and NLD-3B both start from AR models. How do you separate "conversion" from "amount of continued training" and "AR objective kept", and why should the NLD comparison speak to joint training rather than to decoding mode?
5. Why PARD rather than LSP (ICLR 2026) or another frontier policy (Fork-dLLM, RPD, frontier gating)? Would a delimiter-bounded prefix change word form in Spanish?
6. How do you reconcile your conversion hypothesis with Su et al.'s report of multilingual retention after conversion?
7. NLD's default fast mode is self-speculation. Why is it not the diffusion decoder compared with AR in Section 7?

---

## What I read beyond the reading logs (not reviewed by a human)

- Makarov et al., local PDF `literature/pdfs/2611.20693-fast-at-the-frontier-wrong-at.pdf`: abstract, §1, §3 with Table 1, §4, §5 with Tables 2-3, §7, Limitations, App. C.4 and Table 6 (Fast-dLLM v2 and NLD-3B GSM8K rows).
- Xu and Cai, Anthology PDF 2026.findings-emnlp.812, downloaded to the scratchpad: abstract, §3 data, §4.2 with Table 5, §4.7, §5, Limitations, App. D.2 with Table 13.
- Lee and Choi, local PDF `literature/pdfs/2610.16516-...pdf`: abstract only.
- `src/dllm_planners/training/losses.py`: module docstring (source of the M2 loss).

Every number above taken from another paper is reported by that paper, not ours. The cross-paper comparisons in W2 and W3 are my hypotheses: different item sets, prompts and units. They are questions for the authors, not findings.
