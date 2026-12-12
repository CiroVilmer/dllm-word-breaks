# dllm-word-breaks

**English** · [Español](README.es.md)

Research at Universidad de San Andrés (UDESA) on **planners** for masked diffusion language models (dLLMs). A dLLM writes a sequence in denoising steps, and each step commits some of the tokens it predicts. A planner decides which positions to commit at each step. This repository holds the decoding harness, the experiment specs and their results, the paper that reports the study, and the notes behind it.

There is also a web app to browse decoding traces and results: [`web/`](web/)

## The question

Tokens committed in the same step are predicted without seeing each other. When two of them are pieces of one word, they may not fit together, and the output then contains a string that is not a word: a **word break**. Spanish words split into more tokens than English words do (the paper measures this on the FLORES+ references), so the study asks whether parallel decoding breaks more Spanish words than English ones, which planner choices cause it, and whether a change of planner reduces it.

## The study

The paper compares the same items in Spanish and English on three benchmarks: MGSM (math), FLORES+ (translation) and IFEval (instruction following).

- **Models.** Fast-dLLM v2 7B, a dLLM converted from Qwen2.5-7B-Instruct, is the main model. Qwen2.5-7B-Instruct, the autoregressive (AR) model it was converted from, is the control. Nemotron-Labs-Diffusion-3B, which decodes in AR or in diffusion mode, and LLaDA-8B add comparisons.
- **Planners.** Four planners in two families. Confidence order: top-k, which commits the k most confident positions per step (k = 1, 2 and 4 in the main results), and a threshold rule with tau = 0.9. Text order: L2R, which commits one position per step from the left, and PARD, which commits from the left, several tokens at a time when the model is confident.
- **Measures.** Word breaks per 100 words, from a rule-based detector that checks multi-token words against spelling dictionaries and a word-frequency list; benchmark accuracy; and tokens per forward pass, with forward passes counted inside the decoding loop.

## Findings

The results below are the paper's. The paper gives the intervals, the conditions and the analyses in [`paper-acl/sections/`](paper-acl/sections/).

- **Spanish breaks more words at one token per step.** With confidence order, Fast-dLLM v2 writes 2.36 word breaks per 100 Spanish words against 0.14 per 100 English words, at one token per step.
- **A fixed k = 4 widens the difference.** When k goes from 1 to 4, the Spanish rate rises 7.75 more per 100 words than the English rate. Both rates grow by a similar factor (4.48 and 4.28), so the larger Spanish rise comes from its higher rate at k = 1. The paper fixed this contrast before the main runs and treats it as exploratory. Under the threshold rule of the model's speed setting, the paper detects no such difference (+0.16 per 100 words).
- **Two decoding changes lower the Spanish rate.** At two tokens per step, a rule that never commits two pieces of one predicted word together leaves 3.91 Spanish breaks per 100 words, against 8.65 when the same rule follows word boundaries shifted by one token. Committing from the left brings Spanish breaks close to the level of the AR control. The paper hypothesizes that commit order is a second cause of the breaks.
- **Most of the Spanish MGSM gap is already there at one token per pass.** With one token per pass and left-to-right commits, Fast-dLLM v2 scores 18.5 points lower on MGSM in Spanish than in English (standard extractor). That gap is 10.0 to 15.0 points wider than the AR control's, depending on the answer extractor; the paper reads the sign of this widening, not its size.
- **Nemotron has a small gap in diffusion mode.** Nemotron-Labs-Diffusion-3B, trained for diffusion on far more data, has a small gap and no detectable accuracy loss in diffusion mode across ten languages.
- **A small Spanish fine-tune commits more tokens per pass.** Low-rank adapters trained on Spanish raise Nemotron's tokens per pass on MGSM by 36% in Spanish, and almost as much in English, with no detectable accuracy change. This is a pilot (one seed, one task, a protocol that was never frozen), and its checks do not rule out a quality loss.

The paper ends with three practices: evaluate in more than one language, report a word-form check beside accuracy, and vary the order of commits and the number of tokens per step separately when comparing planners.

## Limits

The paper's limitations section ([`paper-acl/sections/09-limitations.tex`](paper-acl/sections/09-limitations.tex)) lists more. The main ones:

- The word-break detector is rule-based and has not been checked against human labels. The paper treats the main contrast as exploratory for that reason.
- At k = 4 the second pass of each 8-position sub-block commits every position still masked. It is a probe of forced parallelism, not a decoder in use. The paper ran one threshold and one window for Fast-dLLM v2.
- The word-break study covers two languages, so it cannot separate Spanish from its tokenization. The word definition fails for Chinese, Japanese and Thai.
- Intervals cover item sampling only. Runs are greedy, with one seed.
- The compared models differ in size, source model, data and tokenizer, so each contrast mixes several differences.
- Forward passes are not time. In the one wall-clock comparison with an AR model (one run, 48 items, batch size 16), Fast-dLLM v2 with the threshold rule ran 1.00 times as fast as Qwen2.5-7B-Instruct in English and 0.69 times in Spanish.

## Repository

- **`src/dllm_planners/`**: the harness, one decode loop with model adapters, planners and per-step traces. Design, invariants and status are in [`ARCHITECTURE.md`](ARCHITECTURE.md).
- **`scripts/`**: command-line entry points for decoding, scoring, tables and figures. See [`scripts/README.md`](scripts/README.md).
- **`configs/`**: the model registry, with pinned Hugging Face revisions ([`configs/models.yaml`](configs/models.yaml)), and the experiment specs ([`configs/experiments/`](configs/experiments/)). The registry also holds the AR baselines (`paradigm: autoregressive`), which run in the same decode loop; [`scripts/speed_ar.py`](scripts/speed_ar.py) measures their wall clock.
- **`specs/`**: written specs of the experiments, including the preregistration of the fine-tune ([`specs/ft_es_experiment/preregistration.md`](specs/ft_es_experiment/preregistration.md)).
- **`results/`**: committed aggregates (CSV and JSON) and the records of the runs (logs, commands, agent transcripts), about 60 MB.
- **`paper-acl/`**: the paper in ACL format (LaTeX). The numbers in the text come from a registry generated by `analysis/`. See [`paper-acl/README.md`](paper-acl/README.md).
- **`reports/`**: reports in Spanish, one folder per experiment or analysis (`experiment_1`, `experiment_2_nemotron`, `experiment_3_ft_es`, `checkpoint_4`, `paper_gaps`).
- **`poster/`**: a poster of the project ([`poster/poster_dllm.pdf`](poster/poster_dllm.pdf)), with its LaTeX source in `poster/poster-latex/`.
- **`datasets/`**: the prompt and benchmark files, with their licenses in [`datasets/README.md`](datasets/README.md). FLORES+ is gated and is not in the repository; the README explains how to rebuild it with access.
- **Raw data.** The generations, per-step traces and per-item files of the first experiment are too large for git. They are in the Hugging Face dataset [CiroVil/dllm-planners-experiment-1](https://huggingface.co/datasets/CiroVil/dllm-planners-experiment-1). The page is public; the files need an access request.
- **`vault/`**: an Obsidian vault in Spanish with literature, hypotheses, decisions and logs. Open `vault/` as the vault and start at [`vault/README.md`](vault/README.md).
- **`literature/`**: the index of the papers the study reads, in [`literature/README.md`](literature/README.md). The PDFs are not in git.

## Quick start

Prerequisites:

- [`git`](https://git-scm.com/) and [`uv`](https://docs.astral.sh/uv/). uv installs the Python version pinned in [`.python-version`](.python-version) (3.11).
- An NVIDIA GPU with a driver that supports the CUDA build of PyTorch, for decoding. `scripts/run.py` requires CUDA. The tests and the table rebuilds run on CPU, but `uv sync` still installs the CUDA build of PyTorch on Linux and Windows, a large download.

```bash
git clone https://github.com/CiroVilmer/dllm-word-breaks.git
cd dllm-word-breaks
uv sync
uv run pytest                      # CPU only
```

Download the weights of a small model (about 3 GB in 16-bit precision, an estimate from the parameter count) and decode one prompt:

```bash
uv run python scripts/download_models.py fast-dllm-v2-1.5b
uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat --planner threshold --tau 0.9 --max-new-tokens 64
```

The run writes to `runs/<run_id>/`, which git ignores. For the other options, see [`scripts/README.md`](scripts/README.md).

To rebuild the PDF of the paper (needs a LaTeX distribution):

```bash
cd paper-acl
latexmk -pdf main.tex
```

The compiled paper is already in the repository as [`paper-acl/main.pdf`](paper-acl/main.pdf). The numbers it prints are committed in `paper-acl/generated/`. `analysis/build.py` rebuilds them from per-item files that are not all public: the Hugging Face dataset holds the first experiment only.

## Paper

*Parallel Decoding in Diffusion Language Models Breaks More Words in Spanish than in English: Causes and Remedies*, in ACL format, is a preprint. It is not peer reviewed or published. We wrote it with Claude Code as a writing and analysis assistant, over four iterations, and reviewed its text, numbers and analyses in each one. LLM judges reviewed the drafts along the way; their simulated reviews are in [`paper-acl/reviews/`](paper-acl/reviews/). Source: [`paper-acl/main.tex`](paper-acl/main.tex).

To cite the paper or this repository, use [`CITATION.cff`](CITATION.cff); GitHub turns it into the "Cite this repository" button.

## Team

Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door and Franco Sandri, Universidad de San Andrés (UDESA).

We thank Prof. Juan Wisznia, who supervised the project, for his guidance and support throughout.

## License

The code is under the Apache License 2.0 ([`LICENSE`](LICENSE)). The paper, reports, poster, figures and notes are under CC BY 4.0 ([`LICENSE-docs`](LICENSE-docs)). Datasets and third-party files keep their own licenses: see [`NOTICE`](NOTICE) and [`datasets/NOTICE`](datasets/NOTICE).
