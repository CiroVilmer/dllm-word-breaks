# Section 7 (RQ4), round 2: Newcomer

**Summary**
1. Both round-1 blockers are closed: the registered fine-tune verdicts are reported, and the Figure 4 caption fits the Swahili point.
2. I can follow the argument now, but no paragraph gives its result before its caveats.
3. New: the wall-clock sentence says "merged into the weights", but Appendix G describes a separate bf16 copy whose outputs differ from the evaluated M2.
4. New: the text calls a code-revision difference "run variation", and it puts the registered Spearman second, with no interval.
5. Consistency: "nine of the ten" counts Telugu, which the section drops everywhere else.

L numbers refer to lines of `reviews/material/07-rq4.txt`.

## Closure of round-1 items

| Round-1 item | Status | Evidence |
|---|---|---|
| B: verdicts; "same accuracy" | Closed | "so a quality loss is not ruled out" |
| B: caption vs Swahili | Closed | "except for Swahili (hollow marker, dagger)" |
| M: Fig. 4 legibility | Partly | x label fixed; nothing says why es/en are coloured, how (a) is ordered, why Telugu is out, or how to read (b) |
| M: AR mode; why clean | Closed | "causal attention… share weights, tokenizer" |
| M: hypothesis, registration | Closed | "we expected the saving to shrink" |
| M: what refutes "no loss" | Partly | Lower ends printed; L11 is unreadable |
| M: correlation intervals | Closed | "only the eleven-language interval excludes zero" |
| M: M0 at lower τ; remedy | Closed | "We have no M0 at a lower threshold" |
| M: word-break bridge | Partly | No base, no reading |
| M: M0 vs Fig. 4 cell | Partly | No cause given (N3) |
| M: passes ≠ time | Partly | Points to Fast-dLLM v2; never says NLD was untimed |
| M: terms | Partly | "merged" undefined; new jargon (N7) |
| M: Table 6 | Closed | n, τ, intervals, M2−M1 |
| M: "quarter of the data" | Closed | "After a quarter of the updates" |

Closed 8, partly 6, not closed 0.

## New problems

**N1 MAJOR. The caveats bury the results.** L34 opens the passes paragraph with an averaging definition and three pooled values that are never used again. L85 adds a pooled +0.68 to its first sentence. Move both to the Table 6 caption. Open the section with:
> With its weights fixed, NLD decoded by PARD shows no detectable accuracy loss against its own AR mode in the ten languages where it answers (pooled +0.5 [−1.2, +2.2] points; single languages allow losses of 6–10), using 0.42–0.70 of the AR passes. The share saved is smaller than in English in eight of the nine other languages, but its relation with token cost is too imprecise to call. A Spanish fine-tune raises tokens per pass from 2.27 to 3.08 (es) and 2.40 to 3.13 (en); neither registered accuracy check passes, and the lower-τ control is pending.

**N2 MAJOR. The wall-clock sentence (L94).** Appendix G says the timed model is "a precomputed copy of the weights with the adapter added in bfloat16" (hence 15.9 GiB). It also says engine choices move the ratio as much as the adapter (M0 with active rows only: 0.49). "Matches… on 123 of 200" leaves a doubt that the registry answers: 85.5% and 3.07 tokens per pass (`ft.clock.acc.merged.b32`, `ft.clock.tpf.merged.b32`). Fix:
> With the adapter added into a second bf16 copy of the weights, M2 takes 0.86 of M0's time at batch size 32 (15.9 against 10.0 GiB); this timed model differs from the evaluated M2 on 77 of 200 outputs, at 85.5% and 3.07 tokens per pass, and engine choices move the ratio as much as the adapter (Appendix G).

**N3 MAJOR. "Run variation" (Table 6 caption, L86, Limitations 5).** The registry note for `ft.m0repro.*` says the two runs "differ in code revision (git_sha) and spec". Section 3 reports a replicate that gave 400/400 identical outputs. Fix:
> M0 and the Spanish PARD cell of Table 23 share model, decoder and batch size but not code revision; 8 of 200 answers change (−2.0 points), cause not isolated.

Make the same change in Limitations 5.

**N4 MAJOR. The registered statistic comes second (L10, L44).** Spearman is promised, and then Pearson leads, and Pearson's is the only interval that excludes zero. Lead with Spearman (−0.51, −0.35) and give its interval, or say none was computed.

**N5 MINOR.** "Nine of the ten" (L36) includes Telugu (0.70, `nld.nfe.ratio.te`). Write "eight of the nine with usable outputs" here, in the Introduction and in the Conclusion.

**N6 MINOR. FLORES+ (L93).**
- Say en→es and give the base of +0.15 (1.52 → 1.67).
- Define "label line", and name the first-line cut as Section 3's scorer.
- Give the reason before "so we do not read its sign".

**N7 MINOR. Jargon.** For "self-speculation LoRA loss", write "trains the diffusion mode to predict what its AR mode predicts". Also replace "sampler", "PARD alignment", "learned parallelism" and "native scripts".

**N8 MINOR. Missing readings.**
- Word breaks: "0.21 → 0.17, no detectable rise".
- Logit scale: "rescaling confidence alone reaches M2's tokens per pass".
- Held-out loss: "rose slightly", not "did not fall".

**N9 MINOR. Read-twice sentences.**
- L91 reuses +0.68 for a different quantity; write "+0.68 of its final +0.81".
- L38: "2.52 [2.38, 2.67], above English's 2.43 in point estimate".
- L76 needs a bridge from the first half to the pilot.

**N10 MINOR. Figure 4.**
- English and Swahili are both hollow rings and nearly the same grey in grayscale (luma 134 against 138). Give Swahili a cross.
- Add "%" to "AR 90.5".

## Consistency

- Introduction: "saves fewer forward passes" → "a smaller share of"; "7,206 Spanish prompts" should match the section's 11,587 prompts and 7,206 examples.
- Limitations 9: "the only wall-clock pilot" contradicts Table 6's time row; write "the only comparison with an AR model".
- Limitations 5: see N3. Limitations 11 matches the section.

**Would move:** both pooled sets to the Table 6 caption; the wall-clock and FLORES+ detail to Appendix G.
