# Reading log, additions after review round 1 (2026-12-09)

Passages that the round-1 reviewers pointed to and that Claude Code then read in the PDF text
(pymupdf extraction). Verbatim; numbers are "reported by" the paper. Not reviewed by a human.

| key | source read | where | verbatim |
|---|---|---|---|
| makarov2026frontier | local PDF `literature/pdfs/2611.20693-*.pdf` | results table by window size (appendix), row "Fast-dLLM v2 GSM8K 8" | "Fast-dLLM v2 GSM8K 8 12 84.8 – 86.7 2.85 2.78" (columns: window, tokens per commit step, VANILLA, ONE-PER-STEP, FRONTIER-ONLY, tokens per forward of VANILLA and of FRONTIER-ONLY). Window 8 is the default sub-block of Fast-dLLM v2. |
| makarov2026frontier | same | appendix on the default decoder | "Strict left-to-right decoding (sub-block 1) reaches 87.1% on GSM8K and 67.2% on MATH-500, and FRONTIER-ONLY in the default decoder comes within 0.4 and 0.8 points of it at 2.8 times the TPF." |
| makarov2026frontier | same | Sec. 1 | "Following Yeom et al. (2026), we call the leftmost masked position the frontier." |
| makarov2026frontier | same | Table 2, window 128 | "Fast-dLLM v2 GSM8K 128 50 79.4 82.0 85.4" (VANILLA 79.4, ONE-PER-STEP 82.0, FRONTIER-ONLY 85.4): the +5.3 order effect and -1.9 parallelism effect of the main text are measured at this 128-token window. |
| xu2026subword | Anthology PDF `2026.findings-emnlp.812.pdf` | App. D.2, Table 13 | "Block Size Sub-block Size ASSET (359) MED-EASi (300) ... 32 8 29 (8.08%) 39 (13.00%) ... Table 13: Human-verified SBC counts and rates for Fast-dLLM v2-7B on the ASSET (359) and MED-EASi (300) test sets." The rate is a share of outputs with at least one conflict, not a rate per 100 words. |
| xu2026subword | same | abstract | "Under standard unmasking, LLaDA variants remain at or below 2.80%, whereas Dream-7B-Instruct reaches 6.32% on ASSET" and "increasing parallelism from 1 to 4 raises SBC rates from near zero to 25.63% on ASSET" (Dream unmasking, 128 denoising steps). |

Models of Makarov et al., as the round-1 ARR reviewer of Section 2 read them (Sec. 1 of the paper;
not re-read by Claude Code): "Nemotron-Labs-Diffusion (NLD) 3B and 8B, LLaDA-8B and Fast-dLLM v2 7B";
their four decoders VANILLA, ONE-PER-STEP, LEFT-TO-RIGHT and FRONTIER-ONLY correspond to our
Threshold, Top-k with k = 1, L2R and PARD.

## Added after review round 2 (2026-12-09)

| key | source read | where | verbatim |
|---|---|---|---|
| fu2026nemotron | local PDF `literature/pdfs/2607.05722-*.pdf` | section on the LoRA-enhanced self-speculation drafter (Sec. 3.3 by the paper's numbering, as cited by the round-2 evidence reviewer; the heading number was not recovered from the extracted text) | "We apply LoRA only to the o_proj layer of the attention module (rank 128, alpha = 512, ~36M trainable parameters / ~0.4% of the backbone), leaving the AR pathway unchanged. The training loss combines an LK-hybrid distribution-matching term [19] with a token-level cross-entropy term, both applied to the accepted prefix plus the first rejected position of each draft block" |
| fu2026nemotron | same | same | "The distribution-matching term adapts the LK-hybrid loss of [19] to a truncated top-K support. We retain the union of the top-K token indices ... Setting K = 200" |

Read by Claude Code in the PDF text (pymupdf). This supports crediting the form of the M2 loss of
our fine-tune (LK-hybrid plus cross-entropy on a prefix, top-K union with K = 200, teacher = the AR
pathway) to Fu et al.; our rank, target modules and data differ from theirs. Not reviewed by a human.
