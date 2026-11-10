# Table 40: latency smoke, Fast-dLLM v2 vs AR, by language and batch

speedup = t_AR / t_dLLM (above 1 when the dLLM is faster); time ratio = t_dLLM / t_AR = 1 / speedup (the spec's dLLM/AR time ratio). Wall = mean over repeats of the summed batch walls (time to finish the row's items). Prefill and batch forwards are totals over all rows and repeats of the file: prefill is reported apart from the decode + commit headline; batch forwards are the forwards the batches ran, counted once per batch call (not per row), so they are not comparable to the per-word figures. [measured]

models: dLLM fast-dllm-v2-7b (tau 0.9), AR qwen2.5-7b-instruct-ar

| lang | batch | status | n items | dLLM wall s | AR wall s | speedup (t_AR / t_dLLM) | time ratio (t_dLLM / t_AR) | dLLM words/s | AR words/s | dLLM tok/s | AR tok/s | dLLM tok/fwd | dLLM fwd/word (decode+commit) | dLLM fwd/word (decode) | dLLM prefill fwd (total) | dLLM batch fwd (total) | in range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| es | 1 | measured | 50 | 495.1 | 749.9 | 1.514 | 0.6603 | 11.89 | 6.419 | 25.56 | 16.55 | 1.728 | 1.245 | 1.176 | 50 | 7374 |  |
| es | 8 | measured | 48 | 180.6 | 182.3 | 1.01 | 0.9903 | 28.36 | 25.29 | 62.66 | 66.63 | 1.701 | 1.299 | 1.23 | 63 | 2037 |  |
| es | 16 | measured | 48 | 168.8 | 115.7 | 0.6856 | 1.459 | 32.4 | 40.15 | 71.51 | 103.3 | 1.734 | 1.273 | 1.203 | 79 | 1278 |  |
| en | 1 | measured | 50 | 349.9 | 778.6 | 2.225 | 0.4494 | 18.87 | 7.597 | 34.91 | 16.57 | 2.381 | 0.777 | 0.7193 | 50 | 5181 | no |
| en | 8 | measured | 48 | 125.8 | 153.7 | 1.222 | 0.8185 | 49.6 | 36.13 | 90.52 | 78.81 | 2.351 | 0.7764 | 0.7192 | 52 | 1405 |  |
| en | 16 | measured | 48 | 114.7 | 114.5 | 0.9977 | 1.002 | 53.78 | 49.25 | 101 | 106.7 | 2.435 | 0.7713 | 0.7126 | 68 | 858 |  |

## Literature case (English rows only)

- source: arXiv 2509.26328v1 (Wu et al., Fast-dLLM v2), p.1, Figure 1(b) batch size 1 bars, with the Figure 1(a) caption; GPU NVIDIA A100; batch 1; decoding rule: not stated; AR model Qwen2.5-7B-Instruct
- speedup (t_AR / t_dLLM) range 2.54 to 2.595 (time ratio t_dLLM / t_AR 0.3854 to 0.3937); written 2026-11-09T19:38:41+00:00; notes: Read by the worker from the PDF text layer on 2026-11-09. Fig. 1(b) (A100, GSM8K per Fig. 1(a)) prints throughput labels at batch size 1: Qwen-2.5-7B-Instruct 39.5 tokens/s, Fast-dLLM v2(7B) 102.5 tokens/s, so speedup = 102.5/39.5 = 2.595 (hi, computed from the printed bars). The Fig. 1(a) caption states 'Fast-dLLM v2 (7B) achieves 2.54x higher throughput than Qwen2.5-7B-Instruct' in A100 with no batch size (lo). Both are throughput ratios (tokens/s), not wall time for the same items; generation length and prompt set for Fig. 1 are not stated. Decoding rule not stated in Fig. 1; Sec. 4.1 says threshold 1 unless otherwise stated, while Fig. 4 reports 101.7 tokens/s at threshold 0.9 on GSM8K, close to the 102.5 bar, which suggests (hypothesis, unverified) threshold 0.9. Batch 4 in the same figure: 217.5 vs 113.2 tokens/s (1.92x), not used. Fig. 5 (A100/H100, threshold 0.9, sub-block cache) prints only 'Speedup: 1.5x' (A100) and '1.8x' (H100) at batch 64; not used because our batches are 1, 8, 16 and its per-batch values are only in the plot.
- [sourced, as typed into `scripts/smoke_ratio.py literature`; not verified by code]
- in range: descriptive: reported next to the literature range, never ends checkpoint 0 (Ciro decision 1, 2026-11-08)
- en batch 1 mismatches: gpu: literature NVIDIA A100, measured dLLM NVIDIA L4 / AR NVIDIA L4; decoding rule: literature 'not stated', measured 'threshold tau=0.9, sub-block cache on, finished_rows keep'; output length: not recorded in the literature range; measured mean output tokens per item dLLM 244.3, AR 258 (the smoke times the same items to completion, each model's own output length)
- en batch 8 mismatches: gpu: literature NVIDIA A100, measured dLLM NVIDIA L4 / AR NVIDIA L4; batch: literature 1, measured 8; decoding rule: literature 'not stated', measured 'threshold tau=0.9, sub-block cache on, finished_rows keep'; output length: not recorded in the literature range; measured mean output tokens per item dLLM 237.2, AR 252.3 (the smoke times the same items to completion, each model's own output length)
- en batch 16 mismatches: gpu: literature NVIDIA A100, measured dLLM NVIDIA L4 / AR NVIDIA L4; batch: literature 1, measured 16; decoding rule: literature 'not stated', measured 'threshold tau=0.9, sub-block cache on, finished_rows keep'; output length: not recorded in the literature range; measured mean output tokens per item dLLM 241.4, AR 254.4 (the smoke times the same items to completion, each model's own output length)

## Drop sensitivity (finished_rows drop)

- es batch 16: drop wall 140.1 s, speedup (t_AR / t_dLLM) 0.8257, keep-vs-drop identical 35/48
- en batch 16: drop wall 102.2 s, speedup (t_AR / t_dLLM) 1.12, keep-vs-drop identical 36/48
