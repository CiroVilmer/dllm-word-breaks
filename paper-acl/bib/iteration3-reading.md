# Reading log, iteration 3 (2026-12-10)

Passages read by Claude Code for the third iteration (REQUESTS.md, decisions 3 and 4). Verbatim.
arXiv HTML pages were downloaded with curl and converted to text locally (no summarizing fetcher);
the local PDF was extracted with pymupdf. Not reviewed by a human.

| key | source read | where | verbatim |
|---|---|---|---|
| nvidia2025nano2 | arXiv HTML 2508.14444v4 | Sec. 2.3 "Data Mixture and Ordering" | "Our multilingual data has fifteen languages: Arabic, Danish, German, Spanish, French, Italian, Portuguese, Dutch, Polish, Swedish, Thai, Chinese, Japanese, Korean, and Russian." |
| nvidia2025nano2 | same | Sec. 1 (release list) | "we are releasing the majority of our pre-training dataset in the Nemotron-Pre-Training-Dataset-v1 collection of more than 6 trillion tokens: Nemotron-CC-v2: Follow-up to Nemotron-CC (Su et al., 2025) with eight additional Common Crawl snapshots (2024-2025), synthetic rephrasing, deduplication, and synthetic Q&A data translated into 15 languages." |
| nvidia2025nano2 | same | Sec. 2.2.2, "Multilingual data" | "We translated the English Diverse QA data to fifteen languages (see Multilingual data) using Qwen3-30B-A3B (Yang et al., 2025)." |
| fu2026nemotron | local PDF 2607.05722 (see group1-reading.md) | Sec. 5.1 and reference [22] | "we adopt the pretraining dataset in [22]"; [22] is the Nemotron Nano 2 report (arXiv 2508.14444). The paper does not say which mixture or phase of that dataset it sampled. |
| nvidia2026super (not cited) | arXiv HTML 2604.12374v1 | Sec. 3.1.1, "Multilingual." | "We reuse the line-by-line translation pipeline from Nemotron 3 Nano, translating into six languages (German, Spanish, French, Italian, Japanese, and Chinese) using Qwen2.5-Instruct-14b." This is the SFT set that fu2026nemotron cites as [24]; kept here as evidence, not cited in the paper. |
| fayyaz2026diffusion | local PDF `literature/pdfs/2610.25835-dlm-speed-tasks-languages.pdf` | abstract | "we analyze two diffusion models across 10 tasks. We find that the number of forward passes per token depends heavily on the task. Text copied or lightly edited from the input is cheap, while open-ended writing is costly." |

## Added 2026-12-11 (batching and wall clock, for Limitations item "Passes are not time")

| key | source read | where | verbatim |
|---|---|---|---|
| peng2025efficiency | local PDF `literature/pdfs/2510.18480-how-efficient-are-dlms.pdf` (pymupdf) | abstract | "we demonstrate that AR models generally achieve higher throughput, while DLMs consistently lag. We also investigate acceleration strategies, finding that techniques like dual cache and parallel decoding mainly offer gains at small batch sizes, with their benefits diminishing upon scaling." |
| kim2025beyond | local PDF `literature/pdfs/2510.04146-perf-characterization-dlm-vs-arm.pdf` (pymupdf) | abstract | "We also examine batched inference and find that ARMs exhibit superior throughput as they benefit more from parallelism across sequences in the batch." |

## Our check of released weights (2026-12-11)

The AR baseline that wu2025fastdllmv2 trained on the conversion data (Table 1 rows
"Qwen2.5-7B-Nemo-FT", group1-reading.md item (e)) has no public release: the Hugging Face API
lists only `Efficient-Large-Model/Fast_dLLM_v2_1.5B` and `Fast_dLLM_v2_7B` from the authors'
organization, and searches for "Nemo-FT" and "Fast_dLLM" return no AR baseline. Section 3 says
"was not released" on this basis.

## Our own count (measured, not a reading)

The public Translated-Diverse-QA component of `nvidia/Nemotron-CC-v2` (revision `2669787c`) holds
47.9 million Spanish documents and 43.3 billion Spanish tokens [42.1, 45.0] with the NLD-3B
tokenizer, 7.7% of the component's tokens: `reports/experiment_2_nemotron/training_data/data/census_by_language.csv`
in the main checkout (run 2026-12-02; method in `vault/10-research/investigations/2026-12-01-training-data-nemotron-fastdllm.md`).
