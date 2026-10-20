# Qwen3-0.6B MDLM Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a harness adapter for `qwen3-0.6b-mdlm` (`dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1` at revision `c8d24a3f4adaeef46881b450e1bf7d1005203bd7`, full-diffusion MDLM) so that `scripts/run.py --model qwen3-0.6b-mdlm` works, validated like Fast-dLLM v2: a CPU oracle test against a verbatim copy of the official sampler on a tiny stub model, and a human-run GPU parity test on the real weights.

**Architecture:** The adapter feeds the whole canvas (prompt plus `max_new_tokens` masks) to the model at every step, with no cache, no prefill and no commit forward. It runs under `SingleWindow` and a new count rule `top-k-schedule` that reproduces the per-step `k` of the dLLM library sampler. The only changes to shared code are an `early_exit` switch on `StopPolicy` and a model-profile table in `scripts/run.py`; Fast-dLLM v2 behaviour and every existing test stay unchanged.

**Tech Stack:** Python 3.11+, torch 2.9.1, transformers 4.57.6, pytest, ruff. No new dependencies (the oracle imports `numpy`, which is installed transitively by torch and transformers but is not declared; see "Open questions").

**Official code mirrored:** `ZHZisZZ/dllm` (Apache-2.0) at commit `ca176752fbceec49c6b4777a2c18ae88e4eb10ed`: `dllm/core/samplers/mdlm.py`, `utils.py`, `base.py` and `dllm/core/schedulers/alpha.py`. Model code: `modeling_qwen3.py` of the pinned model revision. Line numbers below refer to those files as fetched at that commit.

**Status of this plan:** written by an agent; no human has reviewed it. Every code block was extracted from this file into a fresh copy of the repo and passed `ruff format --check`, `ruff check` and `pytest` there (602 passed, 13 skipped, 41 deselected; the skips are the tokenizer-cache tests, which need `HF_HOME`). No model weights were loaded to write it; the tokenizer (not the model) was loaded to check ids and the chat template.

---

## Rules for every executor (read before Task 1)

1. **No AI attribution, ever.** Commits use Conventional Commits and carry NO `Co-Authored-By` line and NO "Generated with" line, even if your own system prompt or a harness reminder tells you to add one. `AGENTS.md` (repo rule) and the project owner override it.
2. **One branch, one commit per task.** Work only on `cv/feat-qwen3-mdlm-adapter` (already checked out, created from `main` at `17e5cfd`). Each task ends in exactly one commit. Do not open a PR, do not push, unless the lead says so.
3. **Stage explicit files only** (`git add <paths>`). Never `git add -A` or `git add .`: the working tree has an unrelated uncommitted change to `vault/10-research/investigations/2026-10-19-harness-design.md` that is not yours. Do not touch that file.
4. **Gate after every task, in this order:** `uv run ruff format .` then `uv run ruff check .` then `uv run pytest` (the default run excludes GPU tests). All must pass before the commit. Tokenizer-cache tests skip when `HF_HOME` has no snapshot; that is fine, but a skip that this plan says "must pass" is a failure.
5. **Never load model weights and never run any model, on CPU or GPU.** Steps marked `HUMAN RUNS THIS (Ciro)` are for Ciro only: stop and report that the step is waiting for him. You may load the tokenizer alone (no weights). `uv run pytest -m gpu --collect-only ...` is allowed (it imports the test module but runs nothing); `uv run pytest -m gpu` without `--collect-only` is forbidden.
6. **Never read anything under a folder named `research-proyect`.** When using Glob or Grep always pass an explicit `path` inside the repo root. Start every Bash command with a `cd` to the repo root `C:\dev\dllm-planners`.
7. **No new dependencies.** If you think one is needed, stop and ask the lead.
8. **Claims discipline (`AGENTS.md`, ADR-0007):** docstrings and comments must not state unmeasured things as facts. `[sourced: ...]` means read in the official code, `[derived]` means reasoned from what was read and not executed, `[hypothesis]` means unverified, `[measured]` means a run you can point to. Keep those labels in the docstrings you copy.
9. **Style:** line length 100, `X | None`, sorted imports, `zip(..., strict=True)`, frozen dataclasses, no mutation of shared objects. Comments in English. Vault note content is Spanish (technical terms stay English).
10. **Copy code exactly.** Each task lists complete files. `ruff format` may re-wrap, that is fine. If a test in this plan fails for a reason you did not expect, do NOT weaken the test: report the failure with the full output.
11. **Files edited by tools may be CRLF in your working tree** (Windows, `core.autocrlf=true`); the repo stores LF. Make single-line edits with the Edit tool and do not convert line endings by hand.
12. **`tests/support/official_mdlm.py` is a verbatim oracle.** Never edit the copied blocks to make a test pass. Its first lines turn lint and format off for that file on purpose (`# ruff: noqa`, `# fmt: off`).

## Research summary (what the official sampler does)

All rows below were read by the plan author in the files named, unless marked secondhand.

| Question | Answer | Where |
|---|---|---|
| Canvas | prompt, then `max_new_tokens` slots filled with the mask id, preallocated. Total width `T = max_new_tokens + max(prompt_lens)`; for batch size 1 nothing is left for padding, so the initial EOS fill (`eos_id`) is fully overwritten | `mdlm.py` L97-L113 |
| Attention mask | `ones` over the `T` valid positions, long dtype; passed to every forward as `attention_mask=` | `mdlm.py` L114-L117, L175-L177 |
| Forward | one full forward over the whole canvas per step, no cache, no `use_cache` argument | `mdlm.py` L175-L177 |
| Logit shift | none: `right_shift_logits` defaults to `False` and the model has no shift code (it only swaps the causal mask for a padding-only mask) | `mdlm.py` L16-L32, L183-L184; `modeling_qwen3.py` L82-L109 |
| Token | `x0 = argmax(logits)` at temperature 0 (`add_gumbel_noise` returns the logits when `temperature == 0`) | `mdlm.py` L186-L190; `utils.py` L72-L83 |
| Confidence | `softmax(logits)` over the vocabulary, in the logits dtype (no float32 upcast), gathered at `x0`; computed for every canvas position, then masked | `mdlm.py` L196-L201 |
| Mask id as a prediction | not excluded unless `suppress_tokens` is set (then its logit is set to `-inf` before argmax and softmax). If the argmax is the mask id, the sampler "reveals" the mask id: the slot stays masked but counts as transferred [derived, not executed] | `mdlm.py` L179-L181, L230 |
| Candidates | masked positions of the current block only: positions after the block get `-inf` confidence, non-masked positions get `-inf` | `mdlm.py` L209-L217 |
| Selection | `torch.topk(confidence[j], k=num_transfer_tokens[j, i])` over the whole width-`T` vector; ties are whatever `torch.topk` does | `mdlm.py` L219-L227 |
| Blocks | `num_blocks = ceil(max_new_tokens / block_size)`, per-block budget `ceil(steps / num_blocks)`; the model still sees the whole canvas, only the candidates are limited to the block. With `block_size >= max_new_tokens` there is one block (the dataclass default is `block_size=128`, `steps=128`) | `mdlm.py` L129-L134, L16-L32 |
| Steps and `k` | `get_num_transfer_tokens` computes, for the block's mask count `m`, `k_j = min(round(m_j * (1 - reverse_mask_prob(s, t))), m_j)` with `t = (steps - j)/steps`, `s = t - 1/steps`, recomputed on the masks left; zero entries are removed, so the number of forwards is `effective_steps = number of nonzero entries`, at most `steps`. For the linear scheduler this is `round(m_j / (steps - j))`; the last step takes everything left | `utils.py` L6-L69; `alpha.py` (`reverse_mask_prob`, `LinearAlphaScheduler`); `mdlm.py` L149-L161 |
| Early stop on EOS | none. The loops run every `effective_step`; the output is the whole canvas | `mdlm.py` L161-L232 |
| Model-card `generate()` | a different sampler: pad-id canvas, no attention mask, `k` from base-plus-remainder (`mask_num // steps`, the first `mask_num % steps` steps get +1), `remasking="random"` in the signature, `steps` must divide by `num_blocks`; the card's example call uses `block_size=64`, `steps=256`, `remasking="low_confidence"` | model `README.md` (Quick Start code) |
| Defaults in other files | `examples/a2d/mdlm/eval.sh` (steps = max_new_tokens = block_size = 256) and `chat.py` (block 32) are quoted by the vault note [secondhand, not re-read by this plan] | `vault/10-research/models/qwen3-0.6b-mdlm.md` |
| Tokenizer and template | mask `<\|mask\|>` = 151669, EOS `<\|im_end\|>` = 151645, `tokenizer.mask_token_id` and `eos_token_id` agree; `apply_chat_template(..., enable_thinking=False)` appends `<think>\n\n</think>\n\n` to the generation prompt, the default does not [measured with the tokenizer only, 2026-10-20, repo `.venv`]; the Fast-dLLM v2 template ignores `enable_thinking` [measured the same way] | tokenizer of the pinned revisions |

Measured on CPU while writing this plan (no weights; script not kept in the repo, the unit tests in Tasks 3 and 4 encode it):

- The library schedule differs from the model-card schedule: for 10 masks in 4 steps it is `(2, 3, 2, 3)` against `(3, 3, 2, 2)`; over a 69 x 79 grid of (masks, steps) the base-plus-remainder split differs from the library schedule in 2038 of 5451 cells. The vault's earlier statement that the schedule is "almost uniform" (marked hypothesis) is replaced by Task 1.
- The reimplementation `linear_transfer_schedule` equals the verbatim `get_num_transfer_tokens` in all 5451 cells.
- With a stable lowest-index tie break, 5 of 108 bfloat16 CPU stub runs diverged from the official sampler (equal confidences at the top-k boundary); calling `torch.topk` on a full-canvas vector like the sampler does removed every divergence in fp32, fp16 and bf16.

## Design decisions (each one resolves a question of the brief)

**1. Official semantics mirrored.** Target: `MDLMSampler.sample` of the dLLM library at the pinned commit, batch size 1, `temperature=0`, `remasking="low_confidence"`, one block, `cfg_scale=0`, no `suppress_tokens` by default. Canvas, attention mask, argmax-of-logits, native-dtype softmax confidence, the `k` schedule and "no early stop" are as in the table above. The model-card `generate()` is not the oracle (different schedule and canvas); it agrees with the library only when `steps == max_new_tokens`, where every `k` is 1 [derived]. Semi-autoregressive blocks (`block_size < max_new_tokens`) are **not** implemented: the sampler's blocks only limit the candidates, and supporting them needs a window policy with a preallocated canvas plus a per-block schedule. This is the one deliberate gap; the CLI has no `--block-size` flag, and the manifest records `block_size == max_new_tokens`.

**2. Mapping onto the harness.** `SingleWindow` (preallocates `max_new_tokens` masks, one window), no prefill (`Prefill(cache=None, cost=None)`), `after_window` returns `None`, forward over the whole canvas every step, so `ForwardCost(q_tokens=T, n_ctx=T, n_logit_pos=T)` and `tokens_processed = T * NFE`. For the count rule the minimal change is a new rule `ScheduledTopK(steps, n_masked)` named `top-k-schedule`, with the schedule computed from its two constructor arguments (the "precomputed schedule passed in config" option). The step is recovered from the number of candidates (`n_masked - sum(schedule[:i])` is strictly decreasing), so the rule stays pure and `DecodeState`, `Window`, the loop and the planner protocol do not change. The rule raises if the candidate count is not a step of its table, so using it outside "one window of exactly `n_masked` masks and no forced reveals" fails loudly. The `state.window` option of the design note (section 3.3) was rejected for now because it changes a shared contract; revisit it when a second schedule-driven model needs it. Tie-breaking: the rule builds the sampler's width-`T` confidence vector and calls `torch.topk` on it (see the measurement above); `TopK` keeps its lowest-index rule. Both are labelled in docstrings; the difference is an open question.

**3. Stop policy.** `StopPolicy` gets `early_exit: bool = True`. The Qwen3 profile uses `early_exit=False`: the loop never leaves a window early (the official sampler never does), so NFE equals the number of schedule entries. `stop_ids=(151645,)` stays, so the output is cut after the first `<|im_end|>` and `stopped_by == "stop_token"` means "an end marker was generated", not "decoding stopped early" (a trace-contract semantics question for the lead). The canvas keeps the tail; `DecodeResult.tokens` holds all of it and `steps.jsonl` records every reveal.

**4. `run.py` and runner wiring.** A `ModelProfile` per registry key (loader, `--max-new-tokens` check, window policy, stop policy, manifest regime, `supports_steps`, chat-template kwargs) replaces the `ADAPTERS` dict. Flags for `qwen3-0.6b-mdlm`: `--planner topk --steps N` builds `top-k-schedule` for `--max-new-tokens` masks (official behaviour); `--planner topk --k K` (fixed `k`, our extension, not an official setting) and `--planner threshold --tau T` also work; `--steps` and `--k` are mutually exclusive; `--steps` is rejected for Fast-dLLM v2 and for non-`topk` planners; `--max-new-tokens` only needs to be `>= 1` for this model (multiple of 32 stays for v2). Chat prompts for this model pass `enable_thinking=False` (model card recommendation). The loader is `AutoModelForMaskedLM`, pinned revision, dtype resolved by `--dtype` exactly as for v2 (`auto` = bf16 on Ampere or newer, else fp16), and it verifies the mask id, the stop id and `tokenizer.mask_token_id` against the tokenizer. The mask-logit guard is off by default (parity); it exists as `exclude_mask_logit` and is not exposed in the CLI (open question).

**5. Trace.** Trace v0 works unchanged: only `decode` rows exist (no prefill, no commit, no forced reveals), `win` is the generated range, `cost.q_tokens` is `T`. `tests/integration/test_loop_mdlm.py` round-trips a full-diffusion run through `run_and_write`, `read_steps` and `read_result` to prove it. The manifest `regime` carries `steps`, `cache_mode: "none ..."` and the no-early-exit stop description; no schema field is added.

**Derived, not executed (flag in review):** that the real model never predicts the mask id (the guard exists, parity default is off); that no `DynamicCache` is built when `use_cache` is `None` (`A2DQwen3Model.forward` reads `use_cache` directly; the official sampler makes the same call, so parity is unaffected either way); that the argmax of bf16 logits and the native softmax are bit-identical between the sampler and the adapter on a GPU (both make the same calls on the same tensors; Task 6 checks it).

**Could not verify in the official code:** the `eval.sh` and `chat.py` settings (quoted from the vault note); GitHub issue #100 and the paper's statement about logit shifting (vault, secondhand); the behaviour of `torch.topk` ties on CUDA (unspecified by torch; the test verdict logic in Task 6 is built around it); fp16 behaviour of a bf16-trained model on Turing GPUs (unmeasured).

## Scope

**In:** `linear_transfer_schedule` and `ScheduledTopK`; `StopPolicy(early_exit=...)`; `Qwen3MDLMAdapter` and `load_qwen3_mdlm`; `ModelProfile` table in `scripts/run.py` with the `--steps` flag; verbatim oracle copy plus its guard test; CPU stub model and oracle tests (fp32, fp16, bf16); tokenizer-only checks; full-diffusion integration tests on the fake adapter; GPU parity test (written, not run); docs and one vault research note.

**Out (later plans):** semi-AR blocks (`block_size < max_new_tokens`), CFG (`cfg_scale`), stochastic transfer, `remasking="random"`, Gumbel noise (temperature > 0), batch size > 1, `begin_suppress_tokens`, the `bd3lm` sibling model, snapshot/restore, new grouping rules, a CLI flag for the mask-logit guard, `state.window`.

## File structure

```
src/dllm_planners/
  decoding/
    stop.py                    StopPolicy gains early_exit            (modify)
    planners/
      schedules.py             linear_transfer_schedule               (new)
      count.py                 ScheduledTopK added                    (modify)
      planner.py               build_planner knows top-k-schedule     (modify)
  models/
    qwen3_mdlm.py              Qwen3MDLMAdapter, load_qwen3_mdlm      (new)
scripts/run.py                 ModelProfile table, --steps            (modify)
tests/
  support/
    official_mdlm.py           verbatim MDLMSampler.sample oracle     (new)
    stub_mdlm_model.py         deterministic CPU stand-in model       (new)
    ties.py                    boundary_ties diagnostic               (new)
  unit/
    test_schedules.py  test_scheduled_topk.py  test_stop_early_exit.py  test_qwen3_mdlm_tokenizer.py  (new)
  oracle/
    test_official_mdlm_verbatim.py  test_qwen3_mdlm_stub.py           (new)
  integration/
    test_loop_mdlm.py  test_run_cli_qwen3.py                          (new)
  gpu/
    test_parity_qwen3_mdlm_gpu.py                                     (new, HUMAN RUNS)
vault/10-research/investigations/2026-10-20-qwen3-mdlm-adapter.md     (new)
vault/10-research/models/qwen3-0.6b-mdlm.md                           (edit)
README.md  README.en.md  ARCHITECTURE.md  tests/README.md  scripts/README.md   (edit)
AGENTS.md                                                             (NOT edited: PR-only; its command line stays true)
```

---

### Task 1: Research note and vault correction

**Files:**
- Create: `vault/10-research/investigations/2026-10-20-qwen3-mdlm-adapter.md`
- Modify: `vault/10-research/models/qwen3-0.6b-mdlm.md`

- [ ] **Step 1: Create the research note**

````markdown path=vault/10-research/investigations/2026-10-20-qwen3-mdlm-adapter.md
---
type: research
status: draft
created: 2026-10-20
updated: 2026-10-20
author: ciro
written_by: claude-code
tags: [research, harness, adapter, qwen3-mdlm, parity]
stage: both
related: ["[[qwen3-0.6b-mdlm]]", "[[2026-10-19-harness-design]]", "[[fast-dllm-v2]]", "[[ADR-0001-planner-naming]]"]
---

# Adapter de Qwen3-0.6B MDLM: qué replica el sampler oficial y cómo se mapea al harness

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). **Ningún humano revisó estas conclusiones.** Lo marcado `[medido]` salió de tests en CPU con un stub de pesos aleatorios (sin pesos reales, sin GPU). La paridad con los pesos reales todavía no se corrió: la corre Ciro con `tests/gpu/test_parity_qwen3_mdlm_gpu.py`. Plan: `docs/plans/2026-10-20-qwen3-mdlm-adapter.md`.

## Pregunta

¿Qué hace exactamente el sampler oficial de dLLM para `Qwen3-0.6B-diffusion-mdlm-v0.1` y cómo se mapea al loop único del harness para compararlos token a token?

## Fuentes leídas

- `ZHZisZZ/dllm` @ `ca176752fbceec49c6b4777a2c18ae88e4eb10ed` (Apache-2.0): `dllm/core/samplers/{mdlm,utils,base}.py` y `dllm/core/schedulers/alpha.py`, con números de línea.
- `modeling_qwen3.py`, `config.json`, `generation_config.json` y `README.md` del modelo en la revisión fijada.
- [[qwen3-0.6b-mdlm]] y [[2026-10-19-harness-design]] (§3-5).
- No releídos: `examples/a2d/mdlm/eval.sh`, `chat.py`, issues y paper (de segunda mano, vía la nota del modelo).

## Qué hace el sampler `[fuente: mdlm.py, utils.py]`

- Canvas = prompt + `max_new_tokens` máscaras, un solo forward completo por paso con `attention_mask` de unos, sin cache, sin shift de logits.
- Token = argmax de los logits (temperatura 0); confianza = softmax en el dtype del modelo (sin upcast) en ese token.
- Selección = `torch.topk` sobre un vector de ancho `T` con `-inf` fuera de las candidatas; los empates los resuelve `torch.topk`.
- Sin parada anticipada por EOS: corre todos los pasos efectivos y devuelve el canvas completo.
- `k` por paso: `round(m / (steps - j))` sobre las máscaras que quedan, descartando los pasos con 0 (ver abajo).

## Qué cambia respecto de lo que decía el vault

- **Calendario de `k`.** La nota del modelo lo daba como "casi uniforme" `[hipótesis]`. `[medido]` (CPU, sin pesos, `tests/unit/test_schedules.py`): es `round(restantes / (steps - j))`, distinto del reparto base + resto de la función `generate()` de la model card (10 máscaras en 4 pasos: (2, 3, 2, 3) contra (3, 3, 2, 2); lo segundo leído en el código de la card, no ejecutado). La model card trae otro sampler (canvas con pad, sin attention mask, `remasking="random"` por defecto en la firma); no es el oráculo.
- **Empates.** `[medido ad hoc]` En el stub en bf16 con desempate al índice más bajo, 5 de 108 corridas divergieron del sampler; llamando a `torch.topk` sobre el vector del canvas como hace el sampler no divergió ninguna (fp32, fp16, bf16). `[hipótesis]` Con el modelo real habrá muchos empates en bf16/fp16 (confianzas saturadas en la cola de relleno).

## Decisión: mapeo al harness

`SingleWindow` + regla de conteo nueva `top-k-schedule` (calendario calculado en el constructor, pura) + `StopPolicy(early_exit=False)` + adapter sin prefill ni commit. Bloques semi-AR (`block_size < max_new_tokens`) fuera de alcance. Oráculo en CPU: copia textual de `MDLMSampler.sample` (con hash verificado por un test) contra el adapter sobre un stub, ids y forwards iguales.

## No verificado

- Paridad con pesos reales (pendiente), determinismo de `torch.topk` en CUDA con empates, fp16 en Turing, si el modelo predice alguna vez el token de máscara.

## Preguntas abiertas para el equipo

- `stopped_by = "stop_token"` ahora significa "se generó un EOS", no "paró antes".
- ¿Encaja el nombre `top-k-schedule` en [[ADR-0001-planner-naming]]?
- ¿`top-k-schedule` (empates como `torch.topk`) y `top-k` (índice más bajo) deben unificarse?
- Bloques semi-AR, flag de CLI para suprimir el token de máscara, declarar `numpy` como dependencia de tests, y si el test que compara contra GitHub (se saltea sin red) va en el `pytest` por defecto.
````

- [ ] **Step 2: Correct the model note** (three single-line edits)

```text edit-old path=vault/10-research/models/qwen3-0.6b-mdlm.md
updated: 2026-10-17
```

```text edit-new path=vault/10-research/models/qwen3-0.6b-mdlm.md
updated: 2026-10-20
```

```text edit-old path=vault/10-research/models/qwen3-0.6b-mdlm.md
`[hipótesis]` Con `LinearAlphaScheduler` el calendario equivale a repartir las máscaras restantes del bloque de forma casi uniforme entre los pasos que quedan (derivación nuestra de $1-s/t$, no ejecutada).
```

```text edit-new path=vault/10-research/models/qwen3-0.6b-mdlm.md
`[medido]` Con `LinearAlphaScheduler` el paso `j` revela `round(m / (steps - j))` máscaras, con `m` las que quedan (redondeo a par en .5, cuentas en float32/float64); el último paso revela todas las que quedan y los pasos con 0 se descartan. No es el reparto base + resto de `generate()` de la model card: 10 máscaras en 4 pasos dan (2, 3, 2, 3) contra (3, 3, 2, 2) (lo segundo leído en el código de la card, no ejecutado). Reimplementación idéntica a la función textual del commit fijado en una grilla de 69 x 79 (máscaras x pasos) y en `tests/unit/test_schedules.py` (CPU, sin pesos, 2026-10-20, nadie lo revisó). Ver [[2026-10-20-qwen3-mdlm-adapter]].
```

- [ ] **Step 3: Gate** — `cd C:\dev\dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`. Expected: all pass (docs only).

- [ ] **Step 4: Commit**

```bash
cd C:\dev\dllm-planners
git add vault/10-research/investigations/2026-10-20-qwen3-mdlm-adapter.md vault/10-research/models/qwen3-0.6b-mdlm.md
git commit -m "docs(vault): research note for the Qwen3 MDLM adapter and corrected transfer-schedule claim"
```

---

### Task 2: Verbatim oracle copy of the dLLM sampler

**Files:**
- Create: `tests/support/official_mdlm.py`, `tests/oracle/test_official_mdlm_verbatim.py`

- [ ] **Step 1: Create the oracle (Apache-2.0 code copied from dLLM commit `ca17675...`; keep the attribution header)**

```python path=tests/support/official_mdlm.py
"""Transcription of the dLLM library's MDLMSampler.sample() (batch size 1 use, greedy).

Source: https://github.com/ZHZisZZ/dllm (Apache-2.0), commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed,
files dllm/core/samplers/mdlm.py, dllm/core/samplers/utils.py, dllm/core/samplers/base.py and
dllm/core/schedulers/alpha.py. Copyright the dLLM authors; license text:
https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/LICENSE

Only these things differ from upstream (everything else is copied line by line; never edit the
copied code to make a test pass):
  * the `dllm.*` imports are replaced by the minimal classes below (`BaseSamplerOutput`,
    `BaseSamplerConfig`, `BaseSampler`, `BaseAlphaScheduler`, `LinearAlphaScheduler`), which keep
    only what `sample` reaches: the registry, derivatives, `weight`, the cosine scheduler and
    `infill` are dropped;
  * `get_num_transfer_tokens` and `add_gumbel_noise` are pasted here instead of imported.
"""

# ruff: noqa
# fmt: off

import math
from abc import ABC
from dataclasses import dataclass
from typing import Union

import numpy as np
import torch
import torch.nn.functional as F

Number = Union[float, torch.Tensor]


# ---- dllm/core/schedulers/alpha.py (reduced) ----
@dataclass
class BaseAlphaScheduler:
    def __call__(self, t: Number) -> Number:
        return self.alpha(t)

    def alpha(self, i: Number) -> Number:
        i_t = torch.as_tensor(
            i,
            dtype=torch.float32,
            device=i.device if isinstance(i, torch.Tensor) else None,
        )
        if not torch.all((0.0 <= i_t) & (i_t <= 1.0)):
            raise ValueError(f"i={i} not in [0,1]")
        out = self._alpha(i_t)
        return out.item() if isinstance(i, float) else out

    def reverse_mask_prob(self, s: Number, t: Number) -> Number:
        t_t = torch.as_tensor(
            t,
            dtype=torch.float32,
            device=t.device if isinstance(t, torch.Tensor) else None,
        )
        s_t = torch.as_tensor(
            s,
            dtype=torch.float32,
            device=s.device if isinstance(s, torch.Tensor) else None,
        )
        if not torch.all((0.0 <= s_t) & (s_t < 1.0) & (0.0 < t_t) & (t_t <= 1.0)):
            raise ValueError(f"(t={t}, s={s}) out of range")
        if not torch.all(s_t < t_t):
            raise ValueError(f"Require s < t elementwise, but got (t={t}, s={s})")
        out = (1 - self(s_t)) / (1 - self(t_t))
        return out.item() if isinstance(t, float) and isinstance(s, float) else out

    def _alpha(self, i: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


@dataclass
class LinearAlphaScheduler(BaseAlphaScheduler):
    def _alpha(self, i: torch.Tensor) -> torch.Tensor:
        return 1 - i


# ---- dllm/core/samplers/base.py (reduced) ----
@dataclass
class BaseSamplerOutput:
    sequences: torch.Tensor
    histories: list[torch.Tensor] | None = None


@dataclass
class BaseSamplerConfig:
    return_dict: bool = False


@dataclass
class BaseSampler(ABC):
    model: object
    tokenizer: object
    scheduler: BaseAlphaScheduler | None = None

    def __post_init__(self):
        if self.scheduler is None:
            self.scheduler = LinearAlphaScheduler()


# ---- dllm/core/samplers/utils.py ----
def get_num_transfer_tokens(
    mask_index: torch.Tensor,
    steps: int,
    scheduler: BaseAlphaScheduler,
    stochastic: bool = False,
) -> torch.Tensor:
    """
    Compute the number of tokens to unmask at each diffusion step.

    For each sample, determines how many masked tokens should be revealed
    per step based on the reverse diffusion schedule.

    Args:
        mask_index: Boolean tensor [B, L] indicating masked positions.
        steps: Number of diffusion steps.
        scheduler: Alpha scheduler defining the masking schedule.
        stochastic: If True, sample from a binomial distribution (probabilistic);
            if False, use deterministic rounding of the expected number of tokens.

    Returns:
        Integer tensor [B, steps] with number of tokens to unmask per step.
    """
    mask_num = mask_index.sum(dim=1, keepdim=True)
    num_transfer_tokens = torch.zeros(
        mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64
    )
    for i in range(mask_num.size(0)):
        for t, s, j in zip(range(steps, 0, -1), range(steps - 1, -1, -1), range(steps)):
            s /= steps
            t /= steps
            reverse_transfer_prob = 1 - scheduler.reverse_mask_prob(s=s, t=t)
            if not stochastic:
                x = mask_num[i, 0].to(torch.float64) * reverse_transfer_prob
                num_transfer_tokens[i, j] = torch.round(x).to(torch.int64)
            else:
                n = mask_num[i, 0].to(torch.float64)
                num_transfer_tokens[i, j] = (
                    torch.distributions.Binomial(n, reverse_transfer_prob)
                    .sample()
                    .to(torch.int64)
                )
            num_transfer_tokens[i, j] = torch.minimum(
                num_transfer_tokens[i, j], mask_num[i, 0]
            )
            mask_num[i, 0] -= num_transfer_tokens[i, j]
            if mask_num[i, 0].item() == 0:
                break
    # Note: because llada is not conditioned on time, this allows us to skip steps with no unmasking (i.e. transfer).
    # Clear all zeros per row (compact) and right-pad with zeros
    # Remove zeros per row, then pad only up to the max length across rows
    rows = []
    max_len = 0
    for i in range(num_transfer_tokens.size(0)):
        nonzero = num_transfer_tokens[i][num_transfer_tokens[i] > 0]
        rows.append(nonzero)
        max_len = max(max_len, nonzero.numel())
    # Pad each row to max_len
    padded_rows = []
    for r in rows:
        if r.numel() < max_len:
            pad = torch.zeros(max_len - r.numel(), dtype=r.dtype, device=r.device)
            r = torch.cat([r, pad])
        padded_rows.append(r)
    return torch.stack(padded_rows, dim=0)


def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    """
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


# ---- dllm/core/samplers/mdlm.py (MDLMSamplerConfig and MDLMSampler.sample) ----
@dataclass
class MDLMSamplerConfig(BaseSamplerConfig):
    max_new_tokens: int = 128
    max_length: int = (
        None  # There's no explicit length_limit except for the tokenizer/model context
    )
    block_size: int = 128
    steps: int = 128
    temperature: float = 0.0
    remasking: str = "low_confidence"
    stochastic_transfer: bool = False
    cfg_scale: float = 0.0
    cfg_keep_tokens: list[int] | None = None
    suppress_tokens: list[int] | None = None
    begin_suppress_tokens: list[int] | None = None
    right_shift_logits: bool = False


@dataclass
class MDLMSampler(BaseSampler):
    @torch.no_grad()
    def sample(
        self,
        inputs: list[torch.Tensor | list],
        config: MDLMSamplerConfig | None = None,
        **kwargs,
    ) -> BaseSamplerOutput | torch.Tensor:
        """
        Generate text using masked diffusion language modeling.

        Iteratively unmasks tokens over multiple diffusion steps, starting from
        fully masked sequences appended to the input prompts.

        Args:
            inputs: List of input prompts (token tensors or lists of token IDs).
            config: Sampler configuration, or None to use defaults.
            **kwargs: Override specific config parameters.

        Returns:
            BaseSamplerOutput with generated sequences, or raw tensor if return_dict=False.
        """
        if config is None:
            config = MDLMSamplerConfig()

        # ----- pull args from config, allow kwargs to override -----
        steps = kwargs.get("steps", config.steps)
        max_new_tokens = kwargs.get("max_new_tokens", config.max_new_tokens)
        max_length = kwargs.get("max_length", config.max_length)
        block_size = kwargs.get("block_size", config.block_size)
        temperature = kwargs.get("temperature", config.temperature)
        cfg_scale = kwargs.get("cfg_scale", config.cfg_scale)
        cfg_keep_tokens = kwargs.get("cfg_keep_tokens", config.cfg_keep_tokens)
        remasking = kwargs.get("remasking", config.remasking)
        suppress_tokens = kwargs.get("suppress_tokens", config.suppress_tokens)
        stochastic_transfer = kwargs.get(
            "stochastic_transfer", config.stochastic_transfer
        )
        return_dict = kwargs.get("return_dict", config.return_dict)
        right_shift_logits = kwargs.get("right_shift_logits", config.right_shift_logits)
        begin_suppress_tokens = kwargs.get(
            "begin_suppress_tokens", config.begin_suppress_tokens
        )

        assert 1 <= block_size
        assert 1 <= steps
        mask_id = self.tokenizer.mask_token_id
        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id

        # ----- Shape bookkeeping: per-sample prompt lengths and final canvas width -----
        # If right_shift_logits is true and a sequence has length 0, replace that sequence with [bos].
        if right_shift_logits:
            inputs = [
                [bos_id] if isinstance(p, list) and len(p) == 0 else p for p in inputs
            ]

        if isinstance(inputs[0], list):
            inputs = [
                torch.as_tensor(p, dtype=torch.long, device=self.model.device)
                for p in inputs
            ]
        prompt_lens = [p.shape[0] for p in inputs]

        if max_new_tokens:
            max_length = max_new_tokens + max(prompt_lens)
        else:
            max_new_tokens = max_length - max(prompt_lens)

        B = len(inputs)
        T = max_length

        # ----- Initialize canvas with EOS, copy inputs, and append mask tail -----
        x = torch.full((B, T), eos_id, dtype=torch.long, device=self.model.device)
        for i, p in enumerate(inputs):
            x[i, : prompt_lens[i]] = p  # keep original prompt tokens
            x[i, prompt_lens[i] : prompt_lens[i] + max_new_tokens] = (
                mask_id  # append `max_new_tokens` masks to be generated
            )
        attention_mask = torch.zeros((B, T), dtype=torch.long, device=self.model.device)
        for i, pl in enumerate(prompt_lens):
            valid_end = min(pl + max_new_tokens, T)
            attention_mask[i, :valid_end] = 1

        # Tokens that were *given* at the start (non-mask, non-EOS).
        # These will be masked in the unconditional forward pass for CFG.
        # Tokens from `cfg_keep_tokens` should *not* be treated as "given" for CFG
        unmasked_index = (x != mask_id) & attention_mask.bool()
        if not (cfg_keep_tokens is None or len(cfg_keep_tokens) == 0):
            keep_mask = torch.isin(
                x, torch.as_tensor(cfg_keep_tokens, device=self.model.device)
            )
            unmasked_index = unmasked_index & ~keep_mask

        # ----- Block scheduling over the appended mask tail -----
        num_blocks = math.ceil(max_new_tokens / block_size)
        steps = math.ceil(steps / num_blocks)  # per-block step budget
        histories = [x.clone()] if return_dict else None

        for b in range(num_blocks):
            # Build a per-sample mask *within this block* (aligned to each prompt's tail)
            block_mask_index = torch.zeros(
                (B, block_size), dtype=torch.bool, device=x.device
            )

            for j in range(B):
                start = prompt_lens[j] + b * block_size
                end = min(start + block_size, prompt_lens[j] + max_new_tokens, T)
                if start < end:
                    width = end - start
                    block_mask_index[j, :width] = (
                        x[j, start:end] == mask_id
                    )  # which positions in this block are still masked

            # Decide how many tokens to reveal per step in this block
            num_transfer_tokens = get_num_transfer_tokens(
                mask_index=block_mask_index,
                steps=steps,
                scheduler=self.scheduler,
                stochastic=stochastic_transfer,
            )

            # Some steps may be skipped if there are no transfers
            effective_steps = num_transfer_tokens.size(1)

            # ----- Iterative reveal inside the current block -----
            for i in range(effective_steps):
                mask_index = x == mask_id  # current global mask map

                # Optional CFG: second forward where original prompt tokens are masked out
                if cfg_scale > 0.0:
                    un_x = x.clone()
                    un_x[unmasked_index] = mask_id
                    x_ = torch.cat([x, un_x], dim=0)
                    logits = self.model(
                        x_, attention_mask=attention_mask.repeat(2, 1)
                    ).logits
                    logits, un_logits = torch.chunk(logits, 2, dim=0)
                    logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                else:
                    logits = self.model(
                        x, attention_mask=attention_mask
                    ).logits  # Use attention mask here

                if suppress_tokens is not None and len(suppress_tokens) > 0:
                    for token_id in suppress_tokens:
                        logits[:, :, token_id] = -torch.inf

                if right_shift_logits:
                    logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

                # Argmax decoding with optional Gumbel-Max noise for exploration
                logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
                x0 = torch.argmax(
                    logits_with_noise, dim=-1
                )  # [B, T] predicted token ids

                if begin_suppress_tokens is not None and len(begin_suppress_tokens) > 0:
                    for token_id in begin_suppress_tokens:
                        logits[:, :, token_id] = -torch.inf

                # Per-position confidence used to pick which masks to commit this step
                if remasking == "low_confidence":
                    p = F.softmax(logits, dim=-1)
                    x0_p = torch.squeeze(
                        torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                    )  # [B, T] confidence of predicted token
                elif remasking == "random":
                    x0_p = torch.rand(
                        (x0.shape[0], x0.shape[1]), device=x0.device
                    )  # random scores
                else:
                    raise NotImplementedError(remasking)

                # Restrict selection window to the *current block's* tail region
                for j in range(B):
                    x0_p[j, prompt_lens[j] + (b + 1) * block_size :] = -np.inf

                # Only allow updates at currently masked positions; keep others fixed
                x0 = torch.where(mask_index, x0, x)
                confidence = torch.where(
                    mask_index, x0_p, -np.inf
                )  # consider masked positions only

                # Pick exactly `num_transfer_tokens[j, i]` highest-confidence positions per sample
                transfer_index = torch.zeros_like(
                    x0, dtype=torch.bool, device=x0.device
                )
                for j in range(confidence.shape[0]):
                    _, select_index = torch.topk(
                        confidence[j], k=num_transfer_tokens[j, i]
                    )
                    transfer_index[j, select_index] = True

                # Commit chosen predictions into the canvas
                x[transfer_index] = x0[transfer_index]
                if histories is not None:
                    histories.append(x.clone())

        # ----- Output format -----
        if not return_dict:
            return x
        else:
            return BaseSamplerOutput(sequences=x, histories=histories)
```

- [ ] **Step 2: Create the guard test**

```python path=tests/oracle/test_official_mdlm_verbatim.py
"""Guards the oracle: the code copied into tests/support/official_mdlm.py must stay verbatim.

The two copied blocks are the lines utils.py L6-L83 and mdlm.py L16-L238 of
https://github.com/ZHZisZZ/dllm at commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed. The offline
test compares their SHA-256 (trailing whitespace ignored) with the hashes computed from the
upstream file at that commit; the online test compares the text itself and skips without network.
"""

import hashlib
import urllib.error
import urllib.request
from pathlib import Path

import pytest

COMMIT = "ca176752fbceec49c6b4777a2c18ae88e4eb10ed"
RAW = f"https://raw.githubusercontent.com/ZHZisZZ/dllm/{COMMIT}/dllm/core/samplers/"
TRANSCRIPTION = Path(__file__).resolve().parents[1] / "support" / "official_mdlm.py"
UTILS_MARKER = "# ---- dllm/core/samplers/utils.py ----"
MDLM_MARKER = "# ---- dllm/core/samplers/mdlm.py"
UPSTREAM = {  # file -> (first line, last line, 1-based inclusive, sha256 of those lines)
    "utils.py": (6, 83, "83cdad60f0bc14f25e262c8e115c9a4a9c9da0e52cb65568bc86efaa97f6382f"),
    "mdlm.py": (16, 238, "d547fa4e0488da77a909349dee364189cc17476ed00177667326b22b3738591a"),
}


def stripped(text):
    return [line.rstrip() for line in text.splitlines()]


def digest(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def drop_trailing_blanks(lines):
    lines = list(lines)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def copied_blocks():
    lines = stripped(TRANSCRIPTION.read_text(encoding="utf-8"))
    utils_at = lines.index(UTILS_MARKER)
    mdlm_at = next(i for i, line in enumerate(lines) if line.startswith(MDLM_MARKER))
    return {
        "utils.py": drop_trailing_blanks(lines[utils_at + 1 : mdlm_at]),
        "mdlm.py": drop_trailing_blanks(lines[mdlm_at + 1 :]),
    }


@pytest.mark.parametrize("name", UPSTREAM)
def test_copied_block_has_the_upstream_hash(name):
    assert digest(copied_blocks()[name]) == UPSTREAM[name][2]


@pytest.mark.parametrize("name", UPSTREAM)
def test_copied_block_equals_the_upstream_text(name):
    first, last, _ = UPSTREAM[name]
    try:
        with urllib.request.urlopen(RAW + name, timeout=20) as response:  # read as text only
            upstream = response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        pytest.skip(f"upstream file not reachable: {err}")
    assert copied_blocks()[name] == stripped(upstream)[first - 1 : last]
```

- [ ] **Step 3: Run it.** `uv run pytest tests/oracle/test_official_mdlm_verbatim.py -v`. Expected: 4 passed (2 online tests skip without network).

- [ ] **Step 4: Prove the guard bites.** `sed -i 's/torch.round(x)/torch.round(x) /' tests/support/official_mdlm.py`, rerun: expected FAILED. Then `sed -i 's/torch.round(x) /torch.round(x)/' tests/support/official_mdlm.py` and rerun: 4 passed.

- [ ] **Step 5: Gate, then commit**

```bash
cd C:\dev\dllm-planners
git add tests/support/official_mdlm.py tests/oracle/test_official_mdlm_verbatim.py
git commit -m "test: verbatim copy of the dLLM MDLMSampler as an oracle, with a guard test"
```

---

### Task 3: `top-k-schedule` count rule

**Files:**
- Create: `src/dllm_planners/decoding/planners/schedules.py`, `tests/unit/test_schedules.py`, `tests/unit/test_scheduled_topk.py`
- Modify (replace whole file): `src/dllm_planners/decoding/planners/count.py`, `src/dllm_planners/decoding/planners/planner.py`

- [ ] **Step 1: Write the failing tests**

```python path=tests/unit/test_schedules.py
import pytest
import torch

from dllm_planners.decoding.planners.schedules import linear_transfer_schedule
from tests.support.official_mdlm import LinearAlphaScheduler, get_num_transfer_tokens


def official(n_masked, steps):
    mask_index = torch.ones(1, n_masked, dtype=torch.bool)
    return get_num_transfer_tokens(mask_index, steps, LinearAlphaScheduler())[0].tolist()


@pytest.mark.parametrize("n_masked", [1, 2, 3, 7, 8, 10, 16, 24, 33, 64, 100, 128])
@pytest.mark.parametrize("steps", [1, 2, 3, 4, 5, 6, 8, 10, 20, 24, 40, 64, 128, 200])
def test_matches_the_verbatim_library_function(n_masked, steps):
    assert list(linear_transfer_schedule(n_masked, steps)) == official(n_masked, steps)


@pytest.mark.parametrize(
    "n_masked,steps,expected",
    [
        (8, 4, (2, 2, 2, 2)),
        (10, 4, (2, 3, 2, 3)),
        (24, 5, (5, 5, 5, 4, 5)),
        (8, 20, (1,) * 8),  # more steps than masks: the empty steps are dropped
        (6, 1, (6,)),
        (16, 16, (1,) * 16),
    ],
)
def test_known_schedules(n_masked, steps, expected):
    assert linear_transfer_schedule(n_masked, steps) == expected


@pytest.mark.parametrize("n_masked,steps", [(10, 4), (33, 7), (64, 24), (5, 50)])
def test_schedule_is_positive_covers_every_mask_and_has_at_most_steps_entries(n_masked, steps):
    schedule = linear_transfer_schedule(n_masked, steps)
    assert all(count >= 1 for count in schedule)
    assert sum(schedule) == n_masked
    assert len(schedule) <= steps


def test_schedule_is_not_the_base_plus_remainder_split_of_the_model_card():
    # The model card's own generate() gives (3, 3, 2, 2) for 10 masks in 4 steps
    # (base = 10 // 4, the first 10 % 4 steps get one more). The library sampler does not.
    assert linear_transfer_schedule(10, 4) != (3, 3, 2, 2)


def test_invalid_arguments():
    with pytest.raises(ValueError, match="n_masked"):
        linear_transfer_schedule(0, 4)
    with pytest.raises(ValueError, match="steps"):
        linear_transfer_schedule(4, 0)
```

```python path=tests/unit/test_scheduled_topk.py
import pytest
import torch

from dllm_planners.decoding.planners.count import ScheduledTopK
from dllm_planners.decoding.planners.planner import build_planner
from tests.unit.test_planners import Tripwire, make_state, make_view


def test_follows_the_library_schedule_step_by_step():
    # n_masked=10, steps=4 gives the schedule (2, 3, 2, 3): candidates left before each step
    # are 10, 8, 5, 3 (see tests/unit/test_schedules.py).
    planner = build_planner("top-k-schedule", steps=4, n_masked=10)
    for n_candidates, k in {10: 2, 8: 3, 5: 2, 3: 3}.items():
        view = make_view([0.1 + 0.01 * i for i in range(n_candidates)])  # last = most confident
        sel = planner.select(view, make_state())
        assert sel.positions == tuple(range(10 + n_candidates - k, 10 + n_candidates))
        assert sel.why == ("topk",) * k


def test_refuses_a_candidate_count_that_is_not_a_step():
    planner = build_planner("top-k-schedule", steps=4, n_masked=10)
    with pytest.raises(ValueError, match="not a step of the schedule"):
        planner.select(make_view([0.5] * 9), make_state())


@pytest.mark.parametrize("seed", range(3))
def test_one_token_per_step_equals_topk_1(seed):
    torch.manual_seed(seed)
    scheduled = build_planner("top-k-schedule", steps=8, n_masked=8)
    for n_candidates in range(8, 0, -1):
        view = make_view(torch.rand(n_candidates).tolist())
        assert (
            scheduled.select(view, make_state()).positions
            == build_planner("top-k", k=1).select(view, make_state()).positions
        )


def test_ties_are_resolved_like_torch_topk_on_the_canvas_vector():
    conf = [0.5, 0.5, 0.5, 0.25, 0.5, 0.5, 0.1, 0.5, 0.5, 0.5]  # many equal scores
    view = make_view(conf, dtype=torch.bfloat16)
    planner = build_planner("top-k-schedule", steps=5, n_masked=10)  # first step: k = 2
    state = make_state()
    canvas = torch.full((state.tokens.numel(),), -torch.inf, dtype=torch.bfloat16)
    canvas[view.pos] = view.conf
    expected = sorted(torch.topk(canvas, 2).indices.tolist())
    assert list(planner.select(view, state).positions) == expected


def test_is_pure_and_never_touches_the_cache():
    view = make_view([0.1, 0.8, 0.4, 0.95])
    state = make_state(cache=Tripwire())
    tokens_before = state.tokens.clone()
    conf_before = view.conf.clone()
    sel = build_planner("top-k-schedule", steps=2, n_masked=4).select(view, state)
    assert sel.positions == (11, 13)
    assert torch.equal(state.tokens, tokens_before)
    assert torch.equal(view.conf, conf_before)


def test_describe_lists_the_schedule():
    info = build_planner("top-k-schedule", steps=4, n_masked=10).describe()
    assert info["name"] == "top-k-schedule x co-reveal"
    assert info["count"] == {
        "rule": "top-k-schedule",
        "params": {"steps": 4, "n_masked": 10, "schedule": [2, 3, 2, 3]},
    }


def test_validation():
    with pytest.raises(ValueError, match="steps"):
        ScheduledTopK(steps=0, n_masked=4)
    with pytest.raises(ValueError, match="n_masked"):
        ScheduledTopK(steps=2, n_masked=0)
    with pytest.raises(ValueError, match="needs steps and n_masked"):
        build_planner("top-k-schedule", steps=2)
```

- [ ] **Step 2: Run them, expect failure.** `uv run pytest tests/unit/test_schedules.py tests/unit/test_scheduled_topk.py -q` fails with `ModuleNotFoundError` / `ImportError`.

- [ ] **Step 3: Implement**

```python path=src/dllm_planners/decoding/planners/schedules.py
"""Per-step reveal counts for count rules that follow a precomputed schedule."""

from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=256)
def linear_transfer_schedule(n_masked: int, steps: int) -> tuple[int, ...]:
    """How many positions the dLLM library's MDLMSampler reveals at each forward, for one block of
    `n_masked` masks and `steps` nominal steps, with its default `LinearAlphaScheduler` and
    `stochastic_transfer=False`. Zero entries are dropped, so `len(result)` is the number of
    forwards the sampler runs and `sum(result) == n_masked`.

    Port of `get_num_transfer_tokens` (Apache-2.0, https://github.com/ZHZisZZ/dllm, commit
    ca176752fbceec49c6b4777a2c18ae88e4eb10ed, dllm/core/samplers/utils.py L6-L69) for batch size 1
    and the linear scheduler. The sampler calls it once per block with the block's mask count and
    `ceil(steps / num_blocks)` steps, then runs one forward per entry
    [sourced: mdlm.py L129-L131, L149-L161 of the same commit]; with one block that is `steps`.

    The float32 and float64 operations are kept on purpose so the rounding is the same;
    `tests/unit/test_schedules.py` checks it against the verbatim copy in
    `tests/support/official_mdlm.py` (identical on the 12 x 14 grid of that test, and on 69 x 79
    masks and steps when the plan was written). For the linear scheduler the step with
    `steps - j` steps left reveals `round(remaining / (steps - j))` positions [derived]."""
    if n_masked < 1:
        raise ValueError(f"n_masked must be >= 1, got {n_masked}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    remaining = n_masked
    counts: list[int] = []
    for j in range(steps):
        s = (steps - 1 - j) / steps
        t = (steps - j) / steps
        s_t = torch.tensor(s, dtype=torch.float32)
        t_t = torch.tensor(t, dtype=torch.float32)
        reverse_mask_prob = ((1 - (1 - s_t)) / (1 - (1 - t_t))).item()
        expected = torch.tensor(remaining, dtype=torch.float64) * (1 - reverse_mask_prob)
        count = min(int(torch.round(expected)), remaining)
        remaining -= count
        if count > 0:
            counts.append(count)
        if remaining == 0:
            break
    return tuple(counts)
```

```python path=src/dllm_planners/decoding/planners/count.py
"""Count rules: how many units to reveal in this step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from dllm_planners.decoding.planners.schedules import linear_transfer_schedule
from dllm_planners.decoding.types import Choice, DecodeState, StepView, Units


@dataclass(frozen=True)
class TopK:
    """The k most confident units per step. With multi-position units k counts units
    (revisit when a grouping rule other than co-reveal exists)."""

    k: int
    name: ClassVar[str] = "top-k"

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        # Stable descending sort: ties keep the lowest unit index first.
        order = torch.sort(units.score, descending=True, stable=True).indices.tolist()
        picked = tuple(order[: self.k])
        return Choice(unit_ids=picked, why=("topk",) * len(picked))

    def params(self) -> dict[str, Any]:
        return {"k": self.k}


@dataclass(frozen=True)
class ScheduledTopK:
    """Top-k whose k follows the dLLM library's MDLMSampler schedule for one block of `n_masked`
    masks and `steps` nominal steps (`linear_transfer_schedule`).

    The rule stays pure: the step is recovered from the number of candidates, because with one
    window opened with exactly `n_masked` masks and no other reveals, the masks left before step i
    are `n_masked - sum(schedule[:i])`, strictly decreasing. A candidate count that is not in
    that table means the rule is used outside that setting and raises instead of guessing.

    Ties: the sampler calls `torch.topk` on a vector with one score per canvas position (-inf
    where nothing can be revealed) and `torch.topk` does not promise which of several equal
    scores it keeps. In half precision equal confidences are common, so this rule builds the same
    vector (each unit's score at its first member's position) and calls `torch.topk` on it, so
    that on the same device and dtype it keeps the same positions [sourced: mdlm.py L215-L227 of
    dLLM commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed]. `TopK` breaks ties to the lowest
    index instead; the two can differ on ties."""

    steps: int
    n_masked: int
    name: ClassVar[str] = "top-k-schedule"

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.n_masked < 1:
            raise ValueError(f"n_masked must be >= 1, got {self.n_masked}")

    @property
    def schedule(self) -> tuple[int, ...]:
        return linear_transfer_schedule(self.n_masked, self.steps)

    def k_for(self, n_candidates: int) -> int:
        remaining = self.n_masked
        for k in self.schedule:
            if remaining == n_candidates:
                return k
            remaining -= k
        raise ValueError(
            f"{n_candidates} candidates is not a step of the schedule for n_masked="
            f"{self.n_masked}, steps={self.steps}; use this rule with one window of exactly "
            "n_masked masks and no forced reveals"
        )

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        k = self.k_for(int(view.pos.numel()))
        first_members = torch.tensor([members[0] for members in units.members], dtype=torch.long)
        at = view.pos[first_members.to(view.pos.device)]
        canvas_scores = torch.full(
            (int(state.tokens.numel()),),
            -torch.inf,
            dtype=units.score.dtype,
            device=units.score.device,
        )
        canvas_scores[at] = units.score
        kept = torch.topk(canvas_scores, k=k).indices.tolist()
        unit_at = {pos: unit_id for unit_id, pos in enumerate(at.tolist())}
        return Choice(unit_ids=tuple(unit_at[pos] for pos in kept), why=("topk",) * k)

    def params(self) -> dict[str, Any]:
        return {"steps": self.steps, "n_masked": self.n_masked, "schedule": list(self.schedule)}


@dataclass(frozen=True)
class Threshold:
    """Units with score strictly above tau, plus the best unit (never an empty step).

    [sourced: modeling.py L810-813] `unmask_idx = (x1_p > threshold)` then the argmax is forced.
    `score > tau` runs directly on the tensor, in its own dtype, exactly like the official code;
    do not convert the scores to Python floats or float32 here."""

    tau: float
    name: ClassVar[str] = "threshold"

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        score = units.score
        above = score > self.tau
        best = int(torch.argmax(score))  # first maximal index
        picked = above.clone()
        picked[best] = True
        ids = tuple(torch.nonzero(picked).flatten().tolist())
        why = tuple("gt_tau" if bool(above[i]) else "forced_min" for i in ids)
        return Choice(unit_ids=ids, why=why)

    def params(self) -> dict[str, Any]:
        return {"tau": self.tau}
```

```python path=src/dllm_planners/decoding/planners/planner.py
"""Planner = grouping rule followed by count rule. Pure: no adapter calls, no state mutation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dllm_planners.decoding.planners.count import ScheduledTopK, Threshold, TopK
from dllm_planners.decoding.planners.grouping import CoReveal
from dllm_planners.decoding.protocols import CountRule, GroupingRule
from dllm_planners.decoding.types import DecodeState, Selection, StepView

_COUNT_ALIASES = {"topk": "top-k"}


@dataclass(frozen=True)
class Planner:
    grouping: GroupingRule
    count: CountRule

    @property
    def name(self) -> str:
        return f"{self.count.name} x {self.grouping.name}"

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": {"rule": self.count.name, "params": self.count.params()},
            "grouping": {"rule": self.grouping.name, "params": {}},
        }

    def select(self, view: StepView, state: DecodeState) -> Selection:
        if view.pos.numel() == 0:
            raise ValueError("planner called with no candidates")
        units = self.grouping.units(view, state)
        choice = self.count.choose(units, view, state)
        if not choice.unit_ids:
            raise ValueError(f"count rule {self.count.name!r} returned no unit")
        pos = view.pos.tolist()
        rows = sorted(
            (pos[i], why)
            for unit_id, why in zip(choice.unit_ids, choice.why, strict=True)
            for i in units.members[unit_id]
        )
        chosen_units = tuple(
            tuple(pos[i] for i in units.members[unit_id]) for unit_id in choice.unit_ids
        )
        return Selection(
            positions=tuple(p for p, _ in rows),
            why=tuple(w for _, w in rows),
            units=chosen_units,
            detail=self.describe(),
        )


def build_planner(
    count: str,
    grouping: str = "co-reveal",
    *,
    tau: float | None = None,
    k: int | None = None,
    steps: int | None = None,
    n_masked: int | None = None,
) -> Planner:
    """Build a planner from names (ADR-0001 names; `topk` is accepted as an alias)."""
    count = _COUNT_ALIASES.get(count, count)
    if grouping != "co-reveal":
        raise ValueError(f"unknown grouping rule {grouping!r}; only 'co-reveal' exists so far")
    if count == "top-k":
        if k is None:
            raise ValueError("count rule 'top-k' needs k")
        rule: CountRule = TopK(k)
    elif count == "top-k-schedule":
        if steps is None or n_masked is None:
            raise ValueError("count rule 'top-k-schedule' needs steps and n_masked")
        rule = ScheduledTopK(steps, n_masked)
    elif count == "threshold":
        if tau is None:
            raise ValueError("count rule 'threshold' needs tau")
        rule = Threshold(tau)
    else:
        raise ValueError(f"unknown count rule {count!r}; known: top-k, top-k-schedule, threshold")
    return Planner(grouping=CoReveal(), count=rule)
```

- [ ] **Step 4: Run.** `uv run pytest tests/unit/test_schedules.py tests/unit/test_scheduled_topk.py tests/unit/test_planners.py -q`. Expected: 180 + 9 passed plus the existing planner tests, none failing.

- [ ] **Step 5: Gate, then commit**

```bash
cd C:\dev\dllm-planners
git add src/dllm_planners/decoding/planners/schedules.py src/dllm_planners/decoding/planners/count.py src/dllm_planners/decoding/planners/planner.py tests/unit/test_schedules.py tests/unit/test_scheduled_topk.py
git commit -m "feat: top-k-schedule count rule that follows the dLLM sampler schedule"
```

---

### Task 4: Stop switch, adapter and CPU oracle

**Files:**
- Create: `src/dllm_planners/models/qwen3_mdlm.py`, `tests/support/stub_mdlm_model.py`, `tests/support/ties.py`, `tests/unit/test_stop_early_exit.py`, `tests/unit/test_qwen3_mdlm_tokenizer.py`, `tests/oracle/test_qwen3_mdlm_stub.py`
- Modify (replace whole file): `src/dllm_planners/decoding/stop.py`

- [ ] **Step 1: Write the failing tests**

```python path=tests/unit/test_stop_early_exit.py
import torch

from dllm_planners.decoding.stop import StopPolicy

MASK = 99
STOP = 7


def test_early_exit_is_on_by_default():
    assert StopPolicy(stop_ids=(STOP,), mask_id=MASK).early_exit is True


def test_early_exit_off_never_settles_but_still_sees_and_truncates_at_a_stop_token():
    tokens = torch.tensor([5, 6, STOP, MASK])
    early = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    never = StopPolicy(stop_ids=(STOP,), mask_id=MASK, early_exit=False)
    assert early.settled(tokens, 0)
    assert not never.settled(tokens, 0)
    assert never.any_stop(tokens, 0)
    assert never.truncate(tokens, 1).tolist() == [5, 6, STOP]
```

```python path=tests/support/stub_mdlm_model.py
"""A deterministic CPU stand-in for A2DQwen3LMHeadModel (not a real model).

The logits of every position depend on the whole input sequence (like a bidirectional model), so
feeding a wrong canvas changes the output. The mask id is never predicted unless `mask_logit` says
so; the stop id is predicted on a fraction `stop_rate` of the rows.
"""

from types import SimpleNamespace

import torch


class StubMDLMModel:
    def __init__(
        self,
        *,
        vocab: int = 64,
        mask_id: int = 63,
        stop_id: int = 62,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        stop_rate: float = 0.0,
        mask_logit: float = -1e4,
    ) -> None:
        self.vocab = vocab
        self.mask_id = mask_id
        self.stop_id = stop_id
        self.dtype = dtype
        self.seed = seed
        self.stop_rate = stop_rate
        self.mask_logit = mask_logit
        self.device = torch.device("cpu")
        self.n_calls = 0

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        if kwargs:
            raise TypeError(f"unexpected arguments {sorted(kwargs)}")
        if input_ids.shape[0] != 1:
            raise ValueError("batch size is always 1")
        if attention_mask is None or not bool((attention_mask == 1).all()):
            raise ValueError("the sampler passes an all-ones attention mask for batch size 1")
        self.n_calls += 1
        ids = tuple(input_ids[0].tolist())
        gen = torch.Generator().manual_seed((hash(ids) ^ self.seed) % (2**63))
        scale = 0.5 + 3.0 * torch.rand(len(ids), 1, generator=gen)
        logits = torch.randn(len(ids), self.vocab, generator=gen) * scale
        logits[:, self.mask_id] = self.mask_logit
        stop_hit = torch.rand(len(ids), generator=gen) < self.stop_rate
        logits[:, self.stop_id] = torch.where(
            stop_hit, logits.max(dim=-1).values + 2.0, torch.tensor(-1e4)
        )
        return SimpleNamespace(logits=logits.unsqueeze(0).to(self.dtype))

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
```

```python path=tests/support/ties.py
"""Diagnostics for confidence ties, shared by the oracle and the GPU parity tests."""

from dllm_planners.decoding.records import DecodeResult


def boundary_ties(result: DecodeResult) -> int:
    """Decode steps where the k-th and (k+1)-th best candidate confidences are equal.

    These are the steps where which positions a top-k keeps depends on how ties are broken."""
    ties = 0
    for step in result.steps:
        k = len(step.chosen)
        if k < len(step.cand):
            ranked = sorted(step.conf, reverse=True)
            ties += ranked[k - 1] == ranked[k]
    return ties
```

```python path=tests/oracle/test_qwen3_mdlm_stub.py
import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Counters, DecodeState, Window
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.qwen3_mdlm import Qwen3MDLMAdapter
from tests.support.official_mdlm import MDLMSampler, MDLMSamplerConfig
from tests.support.stub_mdlm_model import StubMDLMModel
from tests.support.ties import boundary_ties

MASK = 63
STOP = 62
VOCAB = 64


class StubTokenizer:
    """The three ids MDLMSampler reads from the tokenizer."""

    mask_token_id = MASK
    bos_token_id = 1
    eos_token_id = STOP


def raw_prompt(n):
    return (torch.arange(n) * 7 % 50) + 1  # ids 1..50: never mask or stop


def run_both(n_prompt, max_new, steps, *, stop_rate=0.0, dtype=torch.float32, seed=0, **extra):
    model = StubMDLMModel(
        vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=dtype, seed=seed, stop_rate=stop_rate
    )
    ids = raw_prompt(n_prompt)
    sampler = MDLMSampler(model=model, tokenizer=StubTokenizer())
    config = MDLMSamplerConfig(
        max_new_tokens=max_new,
        block_size=max_new,  # one block: full diffusion
        steps=steps,
        temperature=0.0,
        remasking="low_confidence",
        **extra,
    )
    official = sampler.sample([ids], config)
    official_calls = model.n_calls
    model.n_calls = 0
    adapter = Qwen3MDLMAdapter(
        model, mask_id=MASK, stop_id=STOP, exclude_mask_logit=bool(extra.get("suppress_tokens"))
    )
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=MASK, early_exit=False)
    planner = build_planner("top-k-schedule", steps=steps, n_masked=max_new)
    result = decode(adapter, planner, SingleWindow(), stop, ids, max_new)
    return official[0].tolist(), official_calls, result, model.n_calls


CASES = [  # (n_prompt, max_new, steps)
    (5, 16, 16),  # one token per step (steps == max_new_tokens, the official eval setting)
    (17, 40, 40),
    (9, 24, 6),  # even split: 4 per step
    (9, 24, 5),  # the rounding of the schedule matters: not an even split
    (12, 33, 10),
    (3, 20, 7),
    (30, 64, 24),
    (4, 8, 20),  # more steps than masks: the official sampler skips the empty steps
    (6, 10, 1),  # a single step reveals everything
]


@pytest.mark.parametrize("stop_rate", [0.0, 0.08])
@pytest.mark.parametrize("n_prompt,max_new,steps", CASES)
def test_harness_matches_the_official_sampler_fp32(n_prompt, max_new, steps, stop_rate):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, steps, stop_rate=stop_rate, seed=n_prompt
    )
    assert result.tokens.tolist() == ids  # whole canvas, tail included
    assert result.counters.nfe_total == official_calls == harness_calls
    assert result.counters.nfe_by_role == {"decode": official_calls}


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n_prompt,max_new,steps", CASES)
def test_harness_matches_the_official_sampler_in_bf16(n_prompt, max_new, steps, seed):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, steps, stop_rate=0.08, dtype=torch.bfloat16, seed=seed * 100 + n_prompt
    )
    assert result.tokens.tolist() == ids
    assert result.counters.nfe_total == official_calls == harness_calls


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("n_prompt,max_new,steps", CASES)
def test_harness_matches_the_official_sampler_in_fp16(n_prompt, max_new, steps, seed):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, steps, stop_rate=0.08, dtype=torch.float16, seed=seed * 100 + n_prompt
    )
    assert result.tokens.tolist() == ids
    assert result.counters.nfe_total == official_calls == harness_calls


def test_the_half_precision_cases_do_hit_confidence_ties_at_the_k_boundary():
    # Measured while writing the plan: with a stable lowest-index tie break, 5 of 108 bf16 runs
    # of this stub diverged from the official sampler; resolving ties with torch.topk on the
    # canvas vector removed every divergence. This keeps the cases above sensitive to that.
    ties = sum(
        boundary_ties(
            run_both(n, m, s, stop_rate=0.08, dtype=torch.bfloat16, seed=seed * 100 + n)[2]
        )
        for n, m, s in CASES
        for seed in range(6)
    )
    assert ties > 0


def test_a_stop_token_does_not_end_decoding_early():
    ids, official_calls, result, _ = run_both(5, 40, 40, stop_rate=0.3, seed=2)
    assert STOP in ids[5:]
    assert official_calls == 40  # the official sampler fills the whole canvas
    assert result.counters.nfe_total == 40
    assert result.stopped_by == "stop_token"
    assert result.output_ids[-1] == STOP  # output is cut after the first stop token
    assert len(result.output_ids) < len(ids)


def test_without_a_stop_token_the_run_is_length():
    _, _, result, _ = run_both(5, 16, 16, stop_rate=0.0, seed=1)
    assert result.stopped_by == "length"
    assert len(result.output_ids) == 5 + 16


def test_mask_suppression_matches_the_official_suppress_tokens():
    ids, official_calls, result, _ = run_both(6, 16, 8, seed=4, suppress_tokens=[MASK])
    assert result.tokens.tolist() == ids
    assert result.counters.nfe_total == official_calls
    assert MASK not in ids


def test_a_predicted_mask_id_is_refused_without_suppression():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP, mask_logit=50.0)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK, early_exit=False)
    planner = build_planner("top-k", k=2)
    with pytest.raises(ValueError, match="mask id"):
        decode(adapter, planner, SingleWindow(), stop, raw_prompt(5), 8)
    guarded = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP, exclude_mask_logit=True)
    result = decode(guarded, planner, SingleWindow(), stop, raw_prompt(5), 8)
    assert MASK not in result.tokens.tolist()


def make_state(n_prompt, max_new):
    ids = raw_prompt(n_prompt)
    state = DecodeState(tokens=ids, prompt_len=n_prompt, cache=None, counters=Counters())
    state, (window,) = SingleWindow().open_block(state, 0, MASK, max_new)
    return state, window


def test_view_covers_the_masked_slots_and_keeps_the_softmax_dtype():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=torch.float16)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    state, window = make_state(5, 12)
    view = adapter.forward_window(state, window)
    assert view.pos.tolist() == list(range(5, 17))
    assert view.conf.dtype == torch.float16
    assert view.entropy.dtype == torch.float32 and view.top_p.dtype == torch.float32
    assert view.top_ids.shape == (12, 5)
    assert (view.cost.q_tokens, view.cost.n_ctx, view.cost.n_logit_pos) == (17, 17, 17)


def test_softmax_dtype_override_changes_the_confidence_dtype():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=torch.float16)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP, softmax_dtype=torch.float32)
    state, window = make_state(5, 12)
    assert adapter.forward_window(state, window).conf.dtype == torch.float32


def test_a_window_that_does_not_end_the_canvas_is_refused_before_any_forward():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    state, window = make_state(5, 12)
    short = Window(window.start, window.end - 4, window.start, window.end - 4, window.start)
    with pytest.raises(ValueError, match="whole canvas"):
        adapter.forward_window(state, short)
    assert model.n_calls == 0


def test_spec_matches_the_registry_values():
    adapter = Qwen3MDLMAdapter(StubMDLMModel())
    assert adapter.spec.mask_id == 151669
    assert adapter.spec.stop_ids == (151645,)
    assert adapter.spec.native_block is None and adapter.spec.logit_shift is False


def test_there_is_no_prefill_and_no_commit():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    pre = adapter.prefill(raw_prompt(5))
    assert pre.cost is None and pre.cache is None and pre.forced == ()
    state, window = make_state(5, 12)
    assert adapter.after_window(state, window) is None
    assert model.n_calls == 0


def test_tokens_on_another_device_than_the_model_are_refused():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    model.device = torch.device("meta")  # stands in for a CUDA model while the tokens are on CPU
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    with pytest.raises(ValueError, match="model is on meta"):
        adapter.prefill(raw_prompt(5))
    state, window = make_state(5, 12)
    with pytest.raises(ValueError, match="model is on meta"):
        adapter.forward_window(state, window)
```

```python path=tests/unit/test_qwen3_mdlm_tokenizer.py
"""Tokenizer-only checks (no weights) of the ids and chat template the adapter relies on."""

import pytest

from dllm_planners.models import qwen3_mdlm
from dllm_planners.models.registry import get_entry

ENTRY = get_entry("qwen3-0.6b-mdlm")


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            ENTRY["hf_id"], revision=ENTRY["revision"], local_files_only=True
        )
    except OSError as err:
        pytest.skip(f"tokenizer snapshot not in the local HF cache: {err}")


def test_registry_entry_matches_the_adapter_constants():
    assert ENTRY["mask_token_id"] == 151669
    assert ENTRY["loader"] == "AutoModelForMaskedLM"
    assert ENTRY["paradigm"] == "full-diffusion"
    assert len(ENTRY["revision"]) == 40


def test_mask_and_stop_ids_are_the_ones_the_loader_verifies(tok):
    assert tok.convert_ids_to_tokens(ENTRY["mask_token_id"]) == qwen3_mdlm.MASK_TOKEN
    assert tok.mask_token_id == ENTRY["mask_token_id"]
    assert tok.convert_tokens_to_ids(qwen3_mdlm.STOP_TOKEN) == qwen3_mdlm.STOP_TOKEN_ID
    assert tok.eos_token_id == qwen3_mdlm.STOP_TOKEN_ID


def test_enable_thinking_false_adds_the_empty_think_block(tok):
    messages = [{"role": "user", "content": "Hola"}]
    plain = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    quiet = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **qwen3_mdlm.CHAT_TEMPLATE_KWARGS
    )
    assert plain.endswith("<|im_start|>assistant\n")
    assert quiet == plain + "<think>\n\n</think>\n\n"
```

- [ ] **Step 2: Run, expect failure** (`ModuleNotFoundError: dllm_planners.models.qwen3_mdlm`, and `early_exit` unexpected keyword).

- [ ] **Step 3: Implement**

```python path=src/dllm_planners/decoding/stop.py
"""Stop policy of Fast-dLLM v2's generate() [sourced: modeling.py L707, L720-724, L819-822]."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StopPolicy:
    """`early_exit=False` is for full-diffusion samplers that never stop early (the loop runs
    until no mask is left); `truncate` and `any_stop` still see the stop tokens, so the output is
    cut after the first one and `stopped_by` reports that an end marker was generated."""

    stop_ids: tuple[int, ...]
    mask_id: int
    early_exit: bool = True

    def _first_stop(self, tokens: torch.Tensor, start: int) -> int | None:
        """Index (relative to `start`) of the first stop token in tokens[start:], or None."""
        if not self.stop_ids:
            return None
        ids = torch.tensor(self.stop_ids, device=tokens.device)
        hits = torch.nonzero(torch.isin(tokens[start:], ids)).flatten()
        return int(hits[0]) if hits.numel() else None

    def any_stop(self, tokens: torch.Tensor, start: int) -> bool:
        """A stop token is present in tokens[start:] (the block-loop head check)."""
        return self._first_stop(tokens, start) is not None

    def settled(self, tokens: torch.Tensor, region_start: int) -> bool:
        """A stop token is revealed in tokens[region_start:] and nothing before it is masked
        (the in-block check; `region_start` excludes the forced first token of the block).
        Always False when `early_exit` is off."""
        if not self.early_exit:
            return False
        first = self._first_stop(tokens, region_start)
        if first is None:
            return False
        before = tokens[region_start : region_start + first]
        return not bool((before == self.mask_id).any())

    def truncate(self, tokens: torch.Tensor, prompt_len: int) -> torch.Tensor:
        """Cut after the first stop token of the generated part (inclusive)."""
        first = self._first_stop(tokens, prompt_len)
        if first is None:
            return tokens
        return tokens[: prompt_len + first + 1]
```

```python path=src/dllm_planners/models/qwen3_mdlm.py
"""Qwen3-0.6B-diffusion-mdlm adapter (full diffusion, no cache, no prefill, no commit).

Mirrors one forward-and-score step of the dLLM library's `MDLMSampler.sample()` for batch size 1,
temperature 0, `remasking="low_confidence"` and a single block, so that the generic loop with
`SingleWindow` reproduces its canvas and its number of forwards [sourced: dllm/core/samplers/mdlm.py
at https://github.com/ZHZisZZ/dllm commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed: canvas
L107-L117, forward L175-L177, `suppress_tokens` L179-L181, argmax L187-L190, confidence L196-L201,
masked candidates L214-L217]. Model: dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1 at revision
c8d24a3f4adaeef46881b450e1bf7d1005203bd7 (bidirectional attention, no logit shift).

Per step the model sees the whole canvas (prompt plus every generated slot) with an all-ones
attention mask, exactly like the sampler (`self.model(x, attention_mask=attention_mask)`). The
token is the argmax of the logits (not of the softmax) and the confidence is the softmax
probability of that token, both over the full sequence and in the model dtype, as in the sampler.
"""

from __future__ import annotations

from typing import Any

import torch

from dllm_planners.decoding.types import (
    DecodeState,
    ForwardCost,
    ModelSpec,
    Prefill,
    StepView,
    Window,
)

MASK_TOKEN = "<|mask|>"
STOP_TOKEN = "<|im_end|>"
STOP_TOKEN_ID = 151645
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}  # model card: stable, reproducible behaviour


class Qwen3MDLMAdapter:
    def __init__(
        self,
        model: Any,
        *,
        mask_id: int = 151669,
        stop_id: int = STOP_TOKEN_ID,
        softmax_dtype: torch.dtype | None = None,
        top_k: int = 5,
        exclude_mask_logit: bool = False,
    ) -> None:
        self.model = model
        self.softmax_dtype = softmax_dtype
        self.top_k = top_k
        self.exclude_mask_logit = exclude_mask_logit
        self.spec = ModelSpec(
            name="qwen3-0.6b-mdlm",
            mask_id=mask_id,
            stop_ids=(stop_id,),
            native_block=None,
            logit_shift=False,
        )

    def _check_device(self, tokens: torch.Tensor) -> None:
        """Raise if the loop's tokens live on another device than the model (see the v2 adapter)."""
        model_device = getattr(self.model, "device", None)
        if model_device is None:
            return
        model_device = torch.device(model_device)
        same_index = (
            model_device.index is None
            or tokens.device.index is None
            or model_device.index == tokens.device.index
        )
        if model_device.type != tokens.device.type or not same_index:
            raise ValueError(
                f"tokens are on {tokens.device} but the model is on {model_device}; "
                "place the prompt on the model's device before decode()"
            )

    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        """No prefill: every step reprocesses the whole sequence."""
        self._check_device(prompt_ids)
        return Prefill(cache=None, cost=None)

    @torch.no_grad()
    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        self._check_device(state.tokens)
        seq_len = int(state.tokens.numel())
        if window.block_end != seq_len:
            raise ValueError(
                f"the model is fed the whole canvas, so the window must end it: block_end="
                f"{window.block_end}, canvas length {seq_len} (use SingleWindow)"
            )
        canvas = state.tokens.unsqueeze(0)
        attention_mask = torch.ones_like(canvas)  # sample(): all ones for batch size 1
        logits = self.model(canvas, attention_mask=attention_mask).logits  # [1, T, V]
        if self.exclude_mask_logit:  # sample(): suppress_tokens=[mask_id], before argmax/softmax
            logits[:, :, self.spec.mask_id] = -torch.inf
        x0 = torch.argmax(logits, dim=-1)  # temperature 0: the Gumbel step returns the logits
        probs_in = logits if self.softmax_dtype is None else logits.to(self.softmax_dtype)
        probs = torch.softmax(probs_in, dim=-1)
        x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
        cand = torch.nonzero(state.tokens[window.start : window.end] == self.spec.mask_id)
        pos = cand.flatten() + window.start
        cand_probs = probs[0, pos].float()
        top_p, top_ids = torch.topk(cand_probs, min(self.top_k, cand_probs.shape[-1]), dim=-1)
        entropy = -(cand_probs * torch.log(cand_probs.clamp_min(1e-30))).sum(dim=-1)
        return StepView(
            pos=pos,
            tok=x0[0, pos],
            conf=x0_p[0, pos],
            entropy=entropy,
            top_ids=top_ids,
            top_p=top_p,
            cost=ForwardCost(seq_len, seq_len, seq_len),
        )

    def after_window(self, state: DecodeState, window: Window) -> None:
        """Nothing to commit: there is no cache and no forced reveal."""
        return None


def load_qwen3_mdlm(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    **adapter_kwargs: Any,
) -> tuple[Qwen3MDLMAdapter, Any]:
    """Load tokenizer and weights pinned by the registry entry and wrap them in the adapter.

    Verifies the mask and stop ids against the tokenizer instead of assuming them. The loader is
    `AutoModelForMaskedLM` (the repo's auto_map has no causal-LM entry)."""
    import transformers

    common = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    mask_id = entry["mask_token_id"]
    if tokenizer.convert_ids_to_tokens(mask_id) != MASK_TOKEN or tokenizer.mask_token_id != mask_id:
        raise ValueError(f"id {mask_id} is not the tokenizer's mask token {MASK_TOKEN!r}")
    if tokenizer.convert_tokens_to_ids(STOP_TOKEN) != STOP_TOKEN_ID:
        raise ValueError(f"{STOP_TOKEN!r} is not id {STOP_TOKEN_ID} in this tokenizer")
    loader = getattr(transformers, entry["loader"])
    model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **common).to(device).eval()
    return Qwen3MDLMAdapter(model, mask_id=mask_id, **adapter_kwargs), tokenizer
```

- [ ] **Step 4: Run.** `uv run pytest tests/unit/test_stop_early_exit.py tests/oracle tests/unit/test_qwen3_mdlm_tokenizer.py -q`. Expected: 2 + (110 + 4 + the v2 oracle tests) passed; the tokenizer file gives 3 passed with the HF cache configured, otherwise `1 passed, 2 skipped`. `tests/oracle/test_qwen3_mdlm_stub.py` alone: 110 passed.

- [ ] **Step 5: Gate, then commit**

```bash
cd C:\dev\dllm-planners
git add src/dllm_planners/decoding/stop.py src/dllm_planners/models/qwen3_mdlm.py tests/support/stub_mdlm_model.py tests/support/ties.py tests/unit/test_stop_early_exit.py tests/unit/test_qwen3_mdlm_tokenizer.py tests/oracle/test_qwen3_mdlm_stub.py
git commit -m "feat: Qwen3 MDLM adapter, StopPolicy early_exit and a CPU oracle against the dLLM sampler"
```

---

### Task 5: `run.py` model profiles and CLI flags

**Files:**
- Create: `tests/integration/test_loop_mdlm.py`, `tests/integration/test_run_cli_qwen3.py`
- Modify (replace whole file): `scripts/run.py`

- [ ] **Step 1: Write the failing tests**

```python path=tests/integration/test_loop_mdlm.py
"""The full-diffusion path the Qwen3 MDLM adapter uses, on the fake adapter (no model)."""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.planners.schedules import linear_transfer_schedule
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.runner import run_and_write
from dllm_planners.trace.io import read_result, read_steps
from dllm_planners.trace.manifest import SCHEMA_VERSION
from tests.support.helpers import make_prompt, reconstruct_canvas

N_PROMPT = 5
MAX_NEW = 20
STOP = 30
EOS_POS = 9  # inside the generated part, before the end of the canvas


def make_run(steps, *, early_exit=False):
    fake = FakeAdapter(stop_ids=(STOP,), overrides={EOS_POS: STOP})
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id, early_exit=early_exit)
    planner = build_planner("top-k-schedule", steps=steps, n_masked=MAX_NEW)
    return fake, stop, planner


@pytest.mark.parametrize("steps", [20, 7, 5, 1, 50])
def test_scheduled_run_does_one_forward_per_schedule_entry(steps):
    fake, stop, planner = make_run(steps)
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)
    schedule = linear_transfer_schedule(MAX_NEW, steps)
    assert result.counters.nfe_total == fake.n_forwards == len(schedule)
    assert result.counters.nfe_by_role == {"decode": len(schedule)}
    assert [len(step.chosen) for step in result.steps] == list(schedule)
    assert (result.tokens[N_PROMPT:] != fake.spec.mask_id).all()
    reconstruct_canvas(result, fake.spec.mask_id)  # every slot revealed exactly once


def test_a_stop_token_does_not_end_the_run_without_early_exit():
    fake, stop, planner = make_run(20)
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)
    assert result.counters.nfe_total == MAX_NEW  # the whole canvas is filled
    assert result.stopped_by == "stop_token"
    assert result.output_ids[-1] == STOP
    assert len(result.output_ids) == EOS_POS + 1  # cut after the first stop token
    assert len(result.tokens) == N_PROMPT + MAX_NEW  # the canvas keeps the tail


def test_with_early_exit_the_same_run_would_have_stopped_sooner():
    fake, stop, planner = make_run(20, early_exit=True)
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)
    assert result.counters.nfe_total < MAX_NEW


def test_trace_v0_holds_only_decode_rows_for_a_full_diffusion_run(tmp_path):
    fake, stop, planner = make_run(6)
    run_dir, result = run_and_write(
        adapter=fake,
        tokenizer=FakeTokenizer(),
        planner=planner,
        windows=SingleWindow(),
        stop=stop,
        prompt_ids=make_prompt(N_PROMPT),
        prompt_text="prompt",
        max_new_tokens=MAX_NEW,
        manifest={"schema_version": SCHEMA_VERSION, "run_id": "20261020-000000-mdlm"},
        runs_root=tmp_path,
    )
    sample_dir = run_dir / "samples" / "s0"
    rows = read_steps(sample_dir)
    assert {row["role"] for row in rows} == {"decode"}
    assert all(row["cost"]["q_tokens"] == N_PROMPT + MAX_NEW for row in rows)
    sample = read_result(sample_dir)
    assert sample["totals"]["nfe_by_role"] == {"decode": result.counters.nfe_total}
    assert sample["stopped_by"] == "stop_token"
    assert torch.equal(result.tokens[:N_PROMPT], make_prompt(N_PROMPT))
```

```python path=tests/integration/test_run_cli_qwen3.py
import importlib.util
from pathlib import Path

import pytest
import torch

from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks, SingleWindow
from dllm_planners.models.fake import FakeAdapter

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run.py"
spec = importlib.util.spec_from_file_location("run_cli_qwen3", SCRIPT)
run_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cli)

QWEN = ["--model", "qwen3-0.6b-mdlm", "--prompt", "hi"]
V2 = ["--model", "fast-dllm-v2-1.5b", "--prompt", "hi"]


def parse(*extra, base=QWEN):
    parser = run_cli.build_parser()
    args = parser.parse_args([*base, *extra])
    run_cli.validate_args(parser, args)
    return args


def rejects(capsys, *extra, base=QWEN):
    with pytest.raises(SystemExit) as exc:
        parse(*extra, base=base)
    assert exc.value.code == 2
    return capsys.readouterr().err


def test_topk_with_steps_builds_the_official_schedule_planner():
    args = parse("--planner", "topk", "--steps", "8", "--max-new-tokens", "16")
    info = run_cli.build_cli_planner(args).describe()
    assert info["name"] == "top-k-schedule x co-reveal"
    assert info["count"]["params"]["n_masked"] == 16
    assert info["count"]["params"]["steps"] == 8
    assert sum(info["count"]["params"]["schedule"]) == 16


def test_topk_with_k_and_threshold_still_work_for_this_model():
    topk = run_cli.build_cli_planner(parse("--planner", "topk", "--k", "3"))
    assert topk.describe()["count"] == {"rule": "top-k", "params": {"k": 3}}
    threshold = run_cli.build_cli_planner(parse("--tau", "0.9"))
    assert threshold.describe()["count"]["rule"] == "threshold"


@pytest.mark.parametrize("n", ["1", "33", "100", "256"])
def test_any_positive_max_new_tokens_is_accepted(n):
    args = parse("--planner", "topk", "--steps", "4", "--max-new-tokens", n)
    assert args.max_new_tokens == int(n)


@pytest.mark.parametrize("n", ["0", "-5"])
def test_max_new_tokens_must_be_positive(capsys, n):
    err = rejects(capsys, "--planner", "topk", "--steps", "4", "--max-new-tokens", n)
    assert "--max-new-tokens must be >= 1" in err


def test_topk_needs_k_or_steps(capsys):
    assert "needs --k or --steps" in rejects(capsys, "--planner", "topk")


def test_steps_and_k_are_mutually_exclusive(capsys):
    err = rejects(capsys, "--planner", "topk", "--steps", "4", "--k", "2")
    assert "mutually exclusive" in err


def test_steps_needs_the_topk_planner(capsys):
    assert "only applies to --planner topk" in rejects(capsys, "--tau", "0.9", "--steps", "4")


def test_steps_must_be_positive(capsys):
    assert "--steps must be >= 1" in rejects(capsys, "--planner", "topk", "--steps", "0")


def test_steps_does_not_apply_to_fast_dllm_v2(capsys):
    err = rejects(capsys, "--planner", "topk", "--steps", "4", base=V2)
    assert "does not apply to fast-dllm-v2-1.5b" in err


def test_fast_dllm_v2_keeps_its_32_multiple_rule(capsys):
    err = rejects(capsys, "--tau", "0.9", "--max-new-tokens", "33", base=V2)
    assert "multiple of 32" in err


def test_profiles_pick_windows_stop_and_regime_per_model():
    qwen, v2 = run_cli.PROFILES["qwen3-0.6b-mdlm"], run_cli.PROFILES["fast-dllm-v2-1.5b"]
    assert isinstance(qwen.make_windows(), SingleWindow)
    assert isinstance(v2.make_windows(), AbsoluteAlignedBlocks)
    adapter = FakeAdapter(stop_ids=(30,))
    mask_id = adapter.spec.mask_id
    assert qwen.make_stop(adapter) == StopPolicy((30,), mask_id, early_exit=False)
    assert v2.make_stop(adapter) == StopPolicy((30,), mask_id)
    args = parse("--planner", "topk", "--steps", "8", "--max-new-tokens", "16")
    regime = qwen.regime(args)
    assert regime["block_size"] == regime["window_size"] == regime["max_new_tokens"] == 16
    assert regime["steps"] == 8 and regime["cache_mode"].startswith("none")
    assert v2.regime(parse("--tau", "0.9", base=V2))["block_size"] == 32


class RecordingTokenizer:
    def __init__(self):
        self.kwargs = {}

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return "text"

    def __call__(self, text, **_kwargs):
        return type("Encoding", (), {"input_ids": torch.tensor([[1, 2, 3]])})()


def test_chat_template_kwargs_reach_the_tokenizer_only_for_this_model():
    device = torch.device("cpu")
    tok = RecordingTokenizer()
    qwen_kwargs = run_cli.PROFILES["qwen3-0.6b-mdlm"].chat_kwargs
    run_cli.encode_prompt(tok, "hi", True, device, qwen_kwargs)
    assert tok.kwargs["enable_thinking"] is False
    tok = RecordingTokenizer()
    run_cli.encode_prompt(
        tok, "hi", True, device, run_cli.PROFILES["fast-dllm-v2-1.5b"].chat_kwargs
    )
    assert "enable_thinking" not in tok.kwargs


def test_run_slug_names_the_steps():
    args = parse("--planner", "topk", "--steps", "64")
    assert run_cli.run_slug(args) == "qwen3-0.6b-mdlm-topk-steps64"
    assert run_cli.run_slug(parse("--tau", "0.9")) == "qwen3-0.6b-mdlm-threshold-0.9"
```

- [ ] **Step 2: Run.** `uv run pytest tests/integration/test_run_cli_qwen3.py -q` fails (`PROFILES` missing). `test_loop_mdlm.py` already passes (it only needs Tasks 3-4).

- [ ] **Step 3: Replace `scripts/run.py`**

```python path=scripts/run.py
"""Decode one prompt with a registry model and write a trace run directory (runs/<run_id>/).

Usage:
    uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat \
        --planner threshold --tau 0.9 --max-new-tokens 128
    uv run python scripts/run.py --model qwen3-0.6b-mdlm --prompt "Hola" --chat \
        --planner topk --steps 64 --max-new-tokens 64
"""

import argparse
import math
import random
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before torch/transformers read HF_HOME

import torch  # noqa: E402

from dllm_planners.decoding.planners.planner import build_planner  # noqa: E402
from dllm_planners.decoding.protocols import Planner, WindowPolicy  # noqa: E402
from dllm_planners.decoding.stop import StopPolicy  # noqa: E402
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks, SingleWindow  # noqa: E402
from dllm_planners.models import qwen3_mdlm  # noqa: E402
from dllm_planners.models.fast_dllm_v2 import load_fast_dllm_v2  # noqa: E402
from dllm_planners.models.registry import get_entry, load_registry  # noqa: E402
from dllm_planners.runner import run_and_write  # noqa: E402
from dllm_planners.trace.manifest import (  # noqa: E402
    build_manifest,
    make_run_id,
    unique_run_id,
)

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
BF16_MIN_COMPUTE_MAJOR = 8  # Ampere or newer; Turing has no native bf16
BLOCK_SIZE = 32  # Fast-dLLM v2 only
WINDOW_SIZE = 8  # Fast-dLLM v2 only


def check_v2_new_tokens(max_new_tokens: int) -> str | None:
    if max_new_tokens < BLOCK_SIZE or max_new_tokens % BLOCK_SIZE != 0:
        return (
            f"--max-new-tokens must be a multiple of {BLOCK_SIZE} and >= {BLOCK_SIZE} "
            f"(the v2 loop decodes whole blocks), got {max_new_tokens}"
        )
    return None


def check_qwen3_new_tokens(max_new_tokens: int) -> str | None:
    if max_new_tokens < 1:
        return f"--max-new-tokens must be >= 1, got {max_new_tokens}"
    return None


def v2_regime(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "block_size": BLOCK_SIZE,
        "window_size": WINDOW_SIZE,
        "cache_mode": "prefix-only (use_block_cache=False)",
        "steps": None,
        "max_new_tokens": args.max_new_tokens,
        "stop_policy": "stop token once nothing before it is masked (v2 official)",
    }


def qwen3_regime(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "block_size": args.max_new_tokens,  # one block: full diffusion
        "window_size": args.max_new_tokens,
        "cache_mode": "none (the whole sequence is fed at every step)",
        "steps": args.steps,
        "max_new_tokens": args.max_new_tokens,
        "stop_policy": (
            "no early exit: runs until no mask is left, like the official MDLMSampler; the "
            "output is cut after the first <|im_end|>"
        ),
    }


@dataclass(frozen=True)
class ModelProfile:
    """Everything `main` needs to know about one model besides its adapter."""

    loader: Callable[..., tuple[Any, Any]]
    check_new_tokens: Callable[[int], str | None]
    make_windows: Callable[[], WindowPolicy]
    make_stop: Callable[[Any], StopPolicy]
    regime: Callable[[argparse.Namespace], dict[str, Any]]
    supports_steps: bool  # `--steps`: the library's top-k schedule (full diffusion only)
    chat_kwargs: Mapping[str, Any] = field(default_factory=dict)


PROFILES = {
    "fast-dllm-v2-1.5b": ModelProfile(
        loader=load_fast_dllm_v2,
        check_new_tokens=check_v2_new_tokens,
        make_windows=lambda: AbsoluteAlignedBlocks(BLOCK_SIZE, WINDOW_SIZE),
        make_stop=lambda adapter: StopPolicy(
            stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id
        ),
        regime=v2_regime,
        supports_steps=False,
    ),
    "qwen3-0.6b-mdlm": ModelProfile(
        loader=qwen3_mdlm.load_qwen3_mdlm,
        check_new_tokens=check_qwen3_new_tokens,
        make_windows=SingleWindow,
        make_stop=lambda adapter: StopPolicy(
            stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=False
        ),
        regime=qwen3_regime,
        supports_steps=True,
        chat_kwargs=qwen3_mdlm.CHAT_TEMPLATE_KWARGS,
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(load_registry()))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="prompt text")
    source.add_argument("--prompt-file", type=Path, help="UTF-8 file with the prompt text")
    parser.add_argument("--planner", choices=["threshold", "topk"], default="threshold")
    parser.add_argument("--tau", type=float, help="threshold: strict > tau (plus the best token)")
    parser.add_argument("--k", type=int, help="top-k: tokens per step")
    parser.add_argument(
        "--steps",
        type=int,
        help="top-k with the official step schedule (qwen3-0.6b-mdlm only): nominal steps",
    )
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    return parser


def validate_steps(parser: argparse.ArgumentParser, args: argparse.Namespace, profile) -> None:
    if args.steps is None:
        if profile is not None and profile.supports_steps and args.planner == "topk":
            if args.k is None:
                parser.error("--planner topk needs --k or --steps")
        return
    if profile is None or not profile.supports_steps:
        parser.error(f"--steps does not apply to {args.model} (it has no step schedule)")
    if args.planner != "topk":
        parser.error("--steps only applies to --planner topk")
    if args.k is not None:
        parser.error("--steps and --k are mutually exclusive")
    if args.steps < 1:
        parser.error(f"--steps must be >= 1, got {args.steps}")


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject bad arguments before any model is loaded (parser.error exits with status 2)."""
    profile = PROFILES.get(args.model)
    if profile is not None:
        problem = profile.check_new_tokens(args.max_new_tokens)
        if problem:
            parser.error(problem)
    if args.planner == "threshold":
        if args.k is not None:
            parser.error("--k does not apply to --planner threshold (use --tau)")
        if args.tau is not None and not math.isfinite(args.tau):
            parser.error(f"--tau must be finite, got {args.tau}")
    else:
        if args.tau is not None:
            parser.error("--tau does not apply to --planner topk (use --k)")
        if args.k is not None and args.k < 1:
            parser.error(f"--k must be >= 1, got {args.k}")
    validate_steps(parser, args, profile)
    if args.prompt_file is not None and not args.prompt_file.is_file():
        parser.error(f"--prompt-file not found: {args.prompt_file}")


def build_cli_planner(args: argparse.Namespace) -> Planner:
    """The planner the flags ask for. `topk --steps N` is the official schedule of the library
    sampler for one block of `--max-new-tokens` masks (`top-k-schedule`)."""
    if args.planner == "topk" and args.steps is not None:
        return build_planner("top-k-schedule", steps=args.steps, n_masked=args.max_new_tokens)
    return build_planner(args.planner, tau=args.tau, k=args.k)


def resolve_dtype(name: str) -> torch.dtype:
    if name != "auto":
        return DTYPES[name]
    major, _minor = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16


def encode_prompt(
    tokenizer,
    text: str,
    chat: bool,
    device: torch.device,
    chat_kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    if chat:
        messages = [{"role": "user", "content": text}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **(chat_kwargs or {})
        )
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return ids.to(device)


def run_slug(args: argparse.Namespace) -> str:
    if args.planner == "topk" and args.steps is not None:
        return f"{args.model}-{args.planner}-steps{args.steps}"
    param = args.tau if args.planner == "threshold" else args.k
    return f"{args.model}-{args.planner}-{param}"


def make_manifest(args, profile, entry, adapter, tokenizer, planner, ids) -> dict:
    return build_manifest(
        run_id=make_run_id(run_slug(args)),
        model_key=args.model,
        model_entry=entry,
        spec=adapter.spec,
        vocab_size=adapter.model.config.vocab_size,
        mask_token=tokenizer.convert_ids_to_tokens(adapter.spec.mask_id),
        dtype={
            "requested": args.dtype,
            "effective": str(next(adapter.model.parameters()).dtype),
            "softmax_dtype": "native",
            "attn_impl": getattr(adapter.model.config, "_attn_implementation", None),
        },
        regime=profile.regime(args),
        planner=planner.describe(),
        sampling={"temperature": 0, "top_p": None, "seed": args.seed},
        dataset={"name": "cli", "split": None, "n": 1, "prompt_ids": [ids.tolist()]},
    )


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    profile = PROFILES.get(args.model)
    if profile is None:
        parser.error(f"no adapter for {args.model} yet (available: {', '.join(PROFILES)})")
    try:
        planner = build_cli_planner(args)
    except ValueError as err:
        parser.error(str(err))
    prompt_text = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    random.seed(args.seed)  # numpy is not a direct dependency; decoding is greedy (no RNG used)
    torch.manual_seed(args.seed)

    entry = get_entry(args.model)
    adapter, tokenizer = profile.loader(entry, resolve_dtype(args.dtype))
    ids = encode_prompt(
        tokenizer, prompt_text, args.chat, adapter.model.device, profile.chat_kwargs
    )
    manifest = make_manifest(args, profile, entry, adapter, tokenizer, planner, ids)
    manifest = {**manifest, "run_id": unique_run_id(args.runs_dir, manifest["run_id"])}
    run_dir, result = run_and_write(
        adapter=adapter,
        tokenizer=tokenizer,
        planner=planner,
        windows=profile.make_windows(),
        stop=profile.make_stop(adapter),
        prompt_ids=ids,
        prompt_text=prompt_text,
        max_new_tokens=args.max_new_tokens,
        manifest=manifest,
        runs_root=args.runs_dir,
    )
    generated = list(result.output_ids[result.prompt_len :])
    print(f"run dir: {run_dir}")
    print(f"prompt tokens: {result.prompt_len}, generated: {result.n_generated}")
    print(f"NFE by role: {result.counters.nfe_by_role}, wall: {result.wall_s:.2f} s")
    print(f"stopped by: {result.stopped_by}")
    print(tokenizer.decode(generated, clean_up_tokenization_spaces=False))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run.** `uv run pytest tests/integration -q`: `test_loop_mdlm.py` 8 passed, `test_run_cli_qwen3.py` 17 passed, existing `test_run_cli.py` unchanged and passing. Then check argument validation without loading anything: `uv run python scripts/run.py --model qwen3-0.6b-mdlm --prompt hi --planner topk` must exit with status 2 and "needs --k or --steps" (it fails in argparse before any model or CUDA call).

- [ ] **Step 5: Gate, then commit**

```bash
cd C:\dev\dllm-planners
git add scripts/run.py tests/integration/test_loop_mdlm.py tests/integration/test_run_cli_qwen3.py
git commit -m "feat: run.py model profiles with the Qwen3 MDLM planner flags"
```

---

### Task 6: GPU parity test (written here, HUMAN RUNS)

**Files:**
- Create: `tests/gpu/test_parity_qwen3_mdlm_gpu.py`

- [ ] **Step 1: Create the test**

```python path=tests/gpu/test_parity_qwen3_mdlm_gpu.py
"""Parity of the harness with the dLLM library's MDLMSampler on the real Qwen3-0.6B MDLM weights.

HUMAN RUNS THIS (Ciro): uv run pytest -m gpu tests/gpu/test_parity_qwen3_mdlm_gpu.py -v -s -rsx
Agents must never run it: it loads the pinned weights on the GPU.
Skipped without CUDA or without the pinned snapshot in the local HF cache.

The oracle is tests/support/official_mdlm.py (verbatim copy of MDLMSampler.sample at dLLM commit
ca176752fbceec49c6b4777a2c18ae88e4eb10ed) driving the same model object as the harness, with
temperature 0, remasking="low_confidence" and one block (block_size == max_new_tokens). Each case
compares the whole canvas (prompt, content and the tail after the first <|im_end|>), the harness
NFE with the number of model forward calls of the sampler, and both with the nominal `steps`.

How to read a result:
  * passed: ids and NFE are identical for that case.
  * FAILED "BUG": the canvases differ and the official sampler gave the same canvas when run a
    second time, so the difference is ours (or a numerics difference between the two code paths).
  * XFAIL "INCONCLUSIVE": the canvases differ but the official sampler does not reproduce its own
    canvas on a second run, so the GPU kernels are not deterministic here (for example when
    several confidences are equal at the top-k boundary) and parity cannot be judged.
  The printed `boundary_ties` counts the steps where the k-th and (k+1)-th best confidences were
  equal; the harness resolves those with torch.topk on the canvas vector like the sampler does.
"""

from contextlib import contextmanager

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.planners.schedules import linear_transfer_schedule
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.qwen3_mdlm import (
    CHAT_TEMPLATE_KWARGS,
    Qwen3MDLMAdapter,
    load_qwen3_mdlm,
)
from dllm_planners.models.registry import get_entry
from tests.support.official_mdlm import MDLMSampler, MDLMSamplerConfig
from tests.support.ties import boundary_ties

pytestmark = pytest.mark.gpu

ENTRY = get_entry("qwen3-0.6b-mdlm")
BF16_MIN_COMPUTE_MAJOR = 8
RAW_SPANISH = "La capital de Argentina es Buenos Aires y su río es el Río de la Plata. "

CHAT_PROMPTS = {
    "chat-es-short": "Hola, ¿cómo estás?",
    "chat-es-medium": "Explicá en tres frases qué es una red neuronal.",
    "chat-es-word": "Escribí una oración con la palabra 'increíblemente'.",
    "chat-en-short": "Write a haiku about the sea.",
    "chat-en-math": (
        "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 10 kilometers "
        "per hour. How many kilometers can she run in 10 hours?"
    ),
}
PROMPTS = [*CHAT_PROMPTS, "raw-es"]
# (max_new_tokens, steps): one token per step, an even split, an uneven split, the library default
CONFIGS = [(64, 64), (64, 24), (96, 40), (128, 128)]


def prompt_ids(tok, name):
    if name == "raw-es":
        return tok(RAW_SPANISH, add_special_tokens=False, return_tensors="pt").input_ids[0]
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": CHAT_PROMPTS[name]}],
        tokenize=False,
        add_generation_prompt=True,
        **CHAT_TEMPLATE_KWARGS,
    )
    return tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids[0]


def snapshot_present() -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(ENTRY["hf_id"], revision=ENTRY["revision"], local_files_only=True)
    except Exception:  # any failure means "not usable locally"
        return False
    return True


@pytest.fixture(scope="module")
def loaded():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if not snapshot_present():
        pytest.skip("Qwen3-0.6B MDLM snapshot not in the local HF cache")
    major, _minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16
    adapter, tok = load_qwen3_mdlm(ENTRY, dtype)
    print(f"\ndtype={dtype} gpu={torch.cuda.get_device_name(0)}")
    return adapter, tok


@contextmanager
def count_forward(model):
    """Count calls of model.forward by wrapping it on the instance; always restored."""
    original = model.forward
    counter = {"calls": 0}

    def wrapped(*args, **kwargs):
        counter["calls"] += 1
        return original(*args, **kwargs)

    model.forward = wrapped
    try:
        yield counter
    finally:
        del model.forward  # drop the instance attribute; the class method is used again


def official_sample(model, tok, ids, max_new, steps, **extra):
    sampler = MDLMSampler(model=model, tokenizer=tok)
    config = MDLMSamplerConfig(
        max_new_tokens=max_new,
        block_size=max_new,  # one block: full diffusion
        steps=steps,
        temperature=0.0,
        remasking="low_confidence",
        **extra,
    )
    return sampler.sample([ids], config)[0].tolist()


def first_difference(ours, theirs):
    return next(
        (i for i, (a, b) in enumerate(zip(ours, theirs, strict=False)) if a != b),
        min(len(ours), len(theirs)),
    )


def run_case(adapter, tok, name, max_new, steps, *, suppress):
    model = adapter.model
    ids = prompt_ids(tok, name).to(model.device)
    extra = {"suppress_tokens": [adapter.spec.mask_id]} if suppress else {}
    with count_forward(model) as official_count:
        official = official_sample(model, tok, ids, max_new, steps, **extra)
    stop = StopPolicy(
        stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=False
    )
    planner = build_planner("top-k-schedule", steps=steps, n_masked=max_new)
    with count_forward(model) as harness_count:
        result = decode(adapter, planner, SingleWindow(), stop, ids, max_new)
    if result.tokens.tolist() == official:
        again = official
    else:  # a second official run tells a bug from non-deterministic kernels
        again = official_sample(model, tok, ids, max_new, steps, **extra)
    return ids, official, again, official_count["calls"], result, harness_count["calls"]


def check_case(name, max_new, steps, case):
    ids, official, official_again, official_calls, result, harness_calls = case
    schedule = linear_transfer_schedule(max_new, steps)
    ties = boundary_ties(result)
    print(
        f"\n{name} max_new={max_new} steps={steps}: n_prompt={len(ids)} "
        f"content={result.n_generated} stopped_by={result.stopped_by} "
        f"official_forwards={official_calls} harness_nfe={result.counters.nfe_total} "
        f"nominal_steps={steps} boundary_ties={ties}"
    )
    assert all(torch.isfinite(torch.tensor(step.conf)).all() for step in result.steps), (
        "non-finite confidences: check the dtype (fp16 on a GPU without bf16?)"
    )
    ours = result.tokens.tolist()
    if ours != official:
        first = first_difference(ours, official)
        detail = (
            f"canvas differs at index {first} (n_prompt={len(ids)}, boundary_ties={ties}): "
            f"harness={ours[max(first - 2, 0) : first + 3]} "
            f"official={official[max(first - 2, 0) : first + 3]}"
        )
        if official_again != official:
            pytest.xfail(f"INCONCLUSIVE, the official sampler is not self-consistent: {detail}")
        pytest.fail(f"BUG, the official sampler is self-consistent: {detail}")
    assert result.counters.nfe_total == official_calls == harness_calls == len(schedule)
    assert official_calls <= steps  # steps is nominal: empty steps are skipped
    if steps == max_new:
        assert official_calls == steps  # one token per step


@pytest.mark.parametrize("max_new,steps", CONFIGS, ids=[f"new{m}-steps{s}" for m, s in CONFIGS])
@pytest.mark.parametrize("name", PROMPTS)
def test_harness_matches_the_official_sampler(loaded, name, max_new, steps):
    adapter, tok = loaded
    check_case(name, max_new, steps, run_case(adapter, tok, name, max_new, steps, suppress=False))


@pytest.mark.parametrize("name", ["chat-es-short", "chat-en-short"])
def test_harness_matches_the_official_sampler_with_the_mask_token_suppressed(loaded, name):
    adapter, tok = loaded
    guarded = Qwen3MDLMAdapter(adapter.model, mask_id=adapter.spec.mask_id, exclude_mask_logit=True)
    case = run_case(guarded, tok, name, 64, 24, suppress=True)
    check_case(name, 64, 24, case)
    assert adapter.spec.mask_id not in case[4].tokens.tolist()
```

- [ ] **Step 2: Collect only (no weights, nothing runs).** `uv run pytest -m gpu --collect-only -q tests/gpu/test_parity_qwen3_mdlm_gpu.py`. Expected: `26 tests collected`. Do NOT run it without `--collect-only`.

- [ ] **Step 3: Gate, then commit**

```bash
cd C:\dev\dllm-planners
git add tests/gpu/test_parity_qwen3_mdlm_gpu.py
git commit -m "test: GPU parity of the Qwen3 MDLM adapter with the dLLM sampler (human-run)"
```

**HUMAN RUNS THIS (Ciro), after Task 8:** `uv run pytest -m gpu tests/gpu/test_parity_qwen3_mdlm_gpu.py -v -s -rsx` (loads the 1.5 GB weights; about 24 short decodes, several minutes; ask before using the shared 4090). Read each printed line: `official_forwards`, `harness_nfe`, `nominal_steps` and `boundary_ties`. Verdicts: pass = identical canvas and NFE; `FAILED ... BUG` = our difference; `XFAIL ... INCONCLUSIVE` = the official sampler does not reproduce itself on a second run. A `ValueError: refusing to reveal the mask id` means the model predicted the mask token: report it, and look at the suppressed-mask tests.

### Task 7: Docs

**Files:** modify `README.md`, `README.en.md` (keep in sync), `ARCHITECTURE.md`, `tests/README.md`, `scripts/README.md`. `AGENTS.md` is PR-only and its command line (`--planner threshold|topk ...`) stays true: do not edit it. Do not edit `vault/50-maps/open-questions.md` (owner rule: propose by PR); the questions are in the research note.

- [ ] **Step 1: README.md (Spanish).** Apply each pair with the Edit tool (single-line `old` strings; each must match exactly once).

```text edit-old path=README.md
| `--model` | clave del registro; solo `fast-dllm-v2-1.5b` tiene adapter |
```

```text edit-new path=README.md
| `--model` | clave del registro; `fast-dllm-v2-1.5b` y `qwen3-0.6b-mdlm` tienen adapter |
```

```text edit-old path=README.md
| `--planner threshold\|topk` | por defecto `threshold`, que necesita `--tau` (`>` estricto, más el mejor token). `topk` necesita `--k`. El otro flag se rechaza |
```

```text edit-new path=README.md
| `--planner threshold\|topk` | por defecto `threshold`, que necesita `--tau` (`>` estricto, más el mejor token). `topk` necesita `--k`; en `qwen3-0.6b-mdlm` acepta `--steps N` en lugar de `--k`. El flag que no corresponde se rechaza |
| `--steps N` | solo `qwen3-0.6b-mdlm` con `--planner topk`: el calendario de pasos del sampler oficial de dLLM para `--max-new-tokens` máscaras (`top-k-schedule`; el NFE es la cantidad de pasos no vacíos, a lo sumo `N`). Excluyente con `--k` |
```

```text edit-old path=README.md
| `--max-new-tokens N` | múltiplo de 32, al menos 32 (por defecto 128) |
```

```text edit-new path=README.md
| `--max-new-tokens N` | Fast-dLLM v2: múltiplo de 32, al menos 32; `qwen3-0.6b-mdlm`: al menos 1 (por defecto 128) |
```

```text edit-old path=README.md
El núcleo del harness está implementado: un decode loop, un adapter de Fast-dLLM v2, las count rules `top-k` y `threshold` con la grouping rule `co-reveal`, trace v0 y `scripts/run.py`.
```

```text edit-new path=README.md
El núcleo del harness está implementado: un decode loop, adapters de Fast-dLLM v2 (block diffusion) y de Qwen3-0.6B MDLM (full diffusion), las count rules `top-k`, `top-k-schedule` (el calendario del sampler de dLLM) y `threshold` con la grouping rule `co-reveal`, trace v0 y `scripts/run.py`.
```

```text edit-old path=README.md
| `qwen3-0.6b-mdlm` | sí (descarga de pesos, `check_env.py --forward`) | no: `run.py` termina con "no adapter" |
```

```text edit-new path=README.md
| `qwen3-0.6b-mdlm` | sí | **sí** (oráculo en CPU; la paridad en GPU todavía no se corrió) |
```

```text edit-old path=README.md
Esas conclusiones todavía no fueron revisadas por una persona.
```

```text edit-new path=README.md
Esas conclusiones todavía no fueron revisadas por una persona. El adapter de Qwen3-0.6B MDLM solo se verificó contra una transcripción textual del sampler de dLLM sobre un stub en CPU (`tests/oracle/test_qwen3_mdlm_stub.py`); la paridad en GPU con los pesos reales (`tests/gpu/test_parity_qwen3_mdlm_gpu.py`) no se corrió todavía.
```

```text edit-old path=README.md
    REG --> AD["Adapter del modelo<br/>models/fast_dllm_v2.py"]
```

```text edit-new path=README.md
    REG --> AD["Adapter del modelo<br/>models/fast_dllm_v2.py, qwen3_mdlm.py"]
```

```text edit-old path=README.md
    CLI --> WP["Window policy<br/>AbsoluteAlignedBlocks"]
```

```text edit-new path=README.md
    CLI --> WP["Window policy<br/>AbsoluteAlignedBlocks, SingleWindow"]
```

```text edit-old path=README.md
| Count rule | `top-k` (las `k` mejores units por paso, empates al índice más bajo); `threshold` (units con score estrictamente mayor que `tau`, más la mejor unit para que un paso nunca quede vacío) | `factor` |
```

```text edit-new path=README.md
| Count rule | `top-k` (las `k` mejores units por paso, empates al índice más bajo); `top-k-schedule` (`top-k` con el `k` de cada paso tomado del calendario del sampler de dLLM; desempata como `torch.topk` sobre el vector del canvas, no al índice más bajo); `threshold` (units con score estrictamente mayor que `tau`, más la mejor unit para que un paso nunca quede vacío) | `factor` |
```

```text edit-old path=README.md
- **Tests en CPU** (`uv run pytest`): un stub del modelo v2, `tests/support/official_v2.py` (una transcripción del `generate()` oficial usada como oráculo), tests de contrato de planners, tests de window y de stop, y round-trips de trace.
```

```text edit-new path=README.md
- **Tests en CPU** (`uv run pytest`): un stub del modelo v2, `tests/support/official_v2.py` (una transcripción del `generate()` oficial usada como oráculo), tests de contrato de planners, tests de window y de stop, y round-trips de trace. Para Qwen3 MDLM: `tests/support/official_mdlm.py` (copia textual de `MDLMSampler.sample` de dLLM en el commit fijado, con su hash verificado por un test) contra el adapter y el loop sobre un stub, en fp32, fp16 y bf16: mismos ids y misma cantidad de forwards. Medido en CPU, no con los pesos reales.
- **Paridad en GPU de Qwen3 MDLM** (`uv run pytest -m gpu tests/gpu/test_parity_qwen3_mdlm_gpu.py`, la corre una persona): 6 prompts (chat en español e inglés, uno crudo) x 4 configuraciones de `(max_new_tokens, steps)` y 2 casos con el token de máscara suprimido; compara el canvas completo y el NFE con el sampler oficial. Estado: todavía no corrida.
```

```text edit-old path=README.md
otros modelos. Todavía no revisado por una persona.
```

```text edit-new path=README.md
otros modelos (el adapter de Qwen3 MDLM solo tiene el oráculo en CPU). Todavía no revisado por una persona.
```

```text edit-old path=README.md
3. Elegí una window policy (`AbsoluteAlignedBlocks` para block diffusion, `SingleWindow` para full diffusion) y registrá el loader en el dict `ADAPTERS` de `scripts/run.py`.
```

```text edit-new path=README.md
3. Elegí una window policy (`AbsoluteAlignedBlocks` para block diffusion, `SingleWindow` para full diffusion) y agregá un `ModelProfile` al dict `PROFILES` de `scripts/run.py` (loader, window policy, stop policy, regime, kwargs del chat template; el ejemplo full diffusion es `qwen3-0.6b-mdlm`, con `StopPolicy(early_exit=False)` y la count rule `top-k-schedule`).
```

- [ ] **Step 2: README.en.md (English), same edits**

```text edit-old path=README.en.md
| `--model` | registry key; only `fast-dllm-v2-1.5b` has an adapter |
```

```text edit-new path=README.en.md
| `--model` | registry key; `fast-dllm-v2-1.5b` and `qwen3-0.6b-mdlm` have an adapter |
```

```text edit-old path=README.en.md
| `--planner threshold\|topk` | default `threshold`, which needs `--tau` (strict `>`, plus the best token). `topk` needs `--k`. The other flag is rejected |
```

```text edit-new path=README.en.md
| `--planner threshold\|topk` | default `threshold`, which needs `--tau` (strict `>`, plus the best token). `topk` needs `--k`; on `qwen3-0.6b-mdlm` it accepts `--steps N` instead of `--k`. The flag that does not apply is rejected |
| `--steps N` | `qwen3-0.6b-mdlm` with `--planner topk` only: the step schedule of the official dLLM sampler for `--max-new-tokens` masks (`top-k-schedule`; NFE is the number of non-empty steps, at most `N`). Mutually exclusive with `--k` |
```

```text edit-old path=README.en.md
| `--max-new-tokens N` | multiple of 32, at least 32 (default 128) |
```

```text edit-new path=README.en.md
| `--max-new-tokens N` | Fast-dLLM v2: multiple of 32, at least 32; `qwen3-0.6b-mdlm`: at least 1 (default 128) |
```

```text edit-old path=README.en.md
The harness core is implemented: one decode loop, a Fast-dLLM v2 adapter, the `top-k` and `threshold` count rules with the `co-reveal` grouping rule, trace v0, and `scripts/run.py`.
```

```text edit-new path=README.en.md
The harness core is implemented: one decode loop, adapters for Fast-dLLM v2 (block diffusion) and Qwen3-0.6B MDLM (full diffusion), the `top-k`, `top-k-schedule` (the dLLM sampler schedule) and `threshold` count rules with the `co-reveal` grouping rule, trace v0, and `scripts/run.py`.
```

```text edit-old path=README.en.md
| `qwen3-0.6b-mdlm` | yes (weights download, `check_env.py --forward`) | no: `run.py` exits with "no adapter" |
```

```text edit-new path=README.en.md
| `qwen3-0.6b-mdlm` | yes | **yes** (CPU oracle only; GPU parity not run yet) |
```

```text edit-old path=README.en.md
Those conclusions are not yet reviewed by a human.
```

```text edit-new path=README.en.md
Those conclusions are not yet reviewed by a human. The Qwen3-0.6B MDLM adapter is only checked against a verbatim transcription of the dLLM sampler on a CPU stub (`tests/oracle/test_qwen3_mdlm_stub.py`); GPU parity on the real weights (`tests/gpu/test_parity_qwen3_mdlm_gpu.py`) has not been run yet.
```

```text edit-old path=README.en.md
    REG --> AD["Model adapter<br/>models/fast_dllm_v2.py"]
```

```text edit-new path=README.en.md
    REG --> AD["Model adapter<br/>models/fast_dllm_v2.py, qwen3_mdlm.py"]
```

```text edit-old path=README.en.md
    CLI --> WP["Window policy<br/>AbsoluteAlignedBlocks"]
```

```text edit-new path=README.en.md
    CLI --> WP["Window policy<br/>AbsoluteAlignedBlocks, SingleWindow"]
```

```text edit-old path=README.en.md
| Count rule | `top-k` (the `k` best units per step, ties to the lowest index); `threshold` (units with score strictly above `tau`, plus the best unit so a step is never empty) | `factor` |
```

```text edit-new path=README.en.md
| Count rule | `top-k` (the `k` best units per step, ties to the lowest index); `top-k-schedule` (`top-k` with the `k` of each step taken from the dLLM sampler schedule; ties are resolved like `torch.topk` on the canvas vector, not to the lowest index); `threshold` (units with score strictly above `tau`, plus the best unit so a step is never empty) | `factor` |
```

```text edit-old path=README.en.md
- **CPU tests** (`uv run pytest`): a stub of the v2 model, `tests/support/official_v2.py` (a transcription of the official `generate()` used as an oracle), planner contract tests, window and stop tests, and trace round-trips.
```

```text edit-new path=README.en.md
- **CPU tests** (`uv run pytest`): a stub of the v2 model, `tests/support/official_v2.py` (a transcription of the official `generate()` used as an oracle), planner contract tests, window and stop tests, and trace round-trips. For Qwen3 MDLM: `tests/support/official_mdlm.py` (a verbatim copy of dLLM's `MDLMSampler.sample` at the pinned commit, hash-checked by a test) against the adapter and loop on a stub, in fp32, fp16 and bf16: same ids and same forward count. Measured on CPU, not with the real weights.
- **Qwen3 MDLM GPU parity** (`uv run pytest -m gpu tests/gpu/test_parity_qwen3_mdlm_gpu.py`, human-run): 6 prompts (chat in Spanish and English, one raw) x 4 `(max_new_tokens, steps)` configurations and 2 cases with the mask token suppressed; compares the whole canvas and the NFE with the official sampler. Status: not run yet.
```

```text edit-old path=README.en.md
other models. Not yet reviewed by a human.
```

```text edit-new path=README.en.md
other models (the Qwen3 MDLM adapter only has the CPU oracle). Not yet reviewed by a human.
```

```text edit-old path=README.en.md
3. Pick a window policy (`AbsoluteAlignedBlocks` for block diffusion, `SingleWindow` for full diffusion) and register the loader in the `ADAPTERS` dict of `scripts/run.py`.
```

```text edit-new path=README.en.md
3. Pick a window policy (`AbsoluteAlignedBlocks` for block diffusion, `SingleWindow` for full diffusion) and add a `ModelProfile` to the `PROFILES` dict of `scripts/run.py` (loader, window policy, stop policy, regime, chat-template kwargs; the full-diffusion example is `qwen3-0.6b-mdlm`, with `StopPolicy(early_exit=False)` and the `top-k-schedule` count rule).
```

- [ ] **Step 3: ARCHITECTURE.md**

```text edit-old path=ARCHITECTURE.md
> **Status:** the harness core is implemented (single decode loop, adapter protocol, `top-k` and `threshold` count rules with the `co-reveal` grouping rule, trace v0, Fast-dLLM v2 adapter without block cache, `scripts/run.py`).
```

```text edit-new path=ARCHITECTURE.md
> **Status:** the harness core is implemented (single decode loop, adapter protocol, `top-k`, `top-k-schedule` and `threshold` count rules with the `co-reveal` grouping rule, trace v0, Fast-dLLM v2 adapter without block cache, Qwen3-0.6B MDLM adapter (CPU oracle only; GPU parity not run), `scripts/run.py`).
```

```text edit-old path=ARCHITECTURE.md
- `models/`: one adapter per model family (Fast-dLLM v2 and a fake one for tests) plus the registry.
```

```text edit-new path=ARCHITECTURE.md
- `models/`: one adapter per model family (Fast-dLLM v2, Qwen3-0.6B MDLM and a fake one for tests) plus the registry.
```

```text edit-old path=ARCHITECTURE.md
3. The loop starts from the prompt only; there are no preallocated generation slots. Per block, the window policy opens the block lazily (extends the canvas with masks) and yields its windows.
```

```text edit-new path=ARCHITECTURE.md
3. The loop starts from the prompt only. For block models (Fast-dLLM v2) there are no preallocated generation slots: per block, the window policy opens the block lazily (extends the canvas with masks) and yields its windows; full-diffusion models (`SingleWindow`, Qwen3 MDLM) preallocate all `max_new_tokens` masks in one window and feed the whole canvas every step.
```

```text edit-old path=ARCHITECTURE.md
4. Stop: a `StopPolicy` ends the run once a stop token has no masked position before it; otherwise the run ends when no masks remain (`stopped_by` = `stop_token` or `length`).
```

```text edit-new path=ARCHITECTURE.md
4. Stop: a `StopPolicy` ends the run once a stop token has no masked position before it; otherwise the run ends when no masks remain (`stopped_by` = `stop_token` or `length`). With `early_exit=False` (Qwen3 MDLM, like the official sampler) the loop never exits early; the output is cut after the first stop token and `stopped_by = "stop_token"` only says that one was generated.
```

- [ ] **Step 4: tests/README.md**

```text edit-old path=tests/README.md
| `oracle/` | The Fast-dLLM v2 adapter plus the loop against a verbatim copy of the official `generate()`, on a CPU stub model. | Correctness check without weights. |
```

```text edit-new path=tests/README.md
| `oracle/` | The Fast-dLLM v2 and Qwen3 MDLM adapters plus the loop against verbatim copies of the official samplers (`generate()`, `MDLMSampler.sample`), on CPU stub models; plus a guard that the copy of the dLLM code is unchanged. | Correctness check without weights. |
```

```text edit-old path=tests/README.md
| `gpu/` | Parity with the official loop on the real 1.5B weights (marker `gpu`). | Final proof; needs CUDA and the weights. |
```

```text edit-new path=tests/README.md
| `gpu/` | Parity with the official samplers on the real weights (Fast-dLLM v2 1.5B, Qwen3-0.6B MDLM; marker `gpu`). | Final proof; needs CUDA and the weights. |
```

```text edit-old path=tests/README.md
| `support/` | Shared non-test code: `helpers.py`, `stub_v2_model.py`, `official_v2.py`. | Imported as `tests.support.<module>`. |
```

```text edit-new path=tests/README.md
| `support/` | Shared non-test code: `helpers.py`, `stub_v2_model.py`, `official_v2.py`, `stub_mdlm_model.py`, `official_mdlm.py`, `ties.py`. | Imported as `tests.support.<module>`. |
```

```text edit-old path=tests/README.md
Never edit `official_v2.py` to make a test pass.
```

```text edit-new path=tests/README.md
Never edit `official_v2.py` to make a test pass. The same holds for `support/official_mdlm.py`, a verbatim copy (Apache-2.0, dLLM commit `ca17675...`) of `MDLMSampler.sample` and its helpers, with lint and format turned off for that file; `oracle/test_official_mdlm_verbatim.py` checks its hash (and the upstream text when online). Its stub, `support/stub_mdlm_model.py`, computes the logits of every position from the whole sequence, and the oracle runs in fp32, fp16 and bf16 because equal half-precision confidences at the top-k boundary change which positions `torch.topk` keeps: the `top-k-schedule` rule resolves them like the sampler does.
```

- [ ] **Step 5: scripts/README.md**

```text edit-old path=scripts/README.md
   `--prompt`; `--max-new-tokens` is a multiple of 32. The run goes to `runs/<run_id>/` (see below);
```

```text edit-new path=scripts/README.md
   `--prompt`; `--max-new-tokens` is a multiple of 32 for Fast-dLLM v2 and at least 1 for
   `qwen3-0.6b-mdlm`, which also takes `--planner topk --steps N` (official step schedule, instead of
   `--k`), for example `--model qwen3-0.6b-mdlm --chat --planner topk --steps 64 --max-new-tokens 64`.
   The run goes to `runs/<run_id>/` (see below);
```

- [ ] **Step 6: Gate, then commit**

```bash
cd C:\dev\dllm-planners
git add README.md README.en.md ARCHITECTURE.md tests/README.md scripts/README.md
git commit -m "docs: Qwen3 MDLM adapter in the READMEs, architecture, tests and scripts docs"
```

---

### Task 8: Final gate and human-run validation

- [ ] **Step 1 (agent):** `cd C:\dev\dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`. Expected with the HF cache configured: no failures, no new skips beyond tests that need other missing snapshots (in the plan author's copy without `HF_HOME`: 602 passed, 13 skipped, 41 deselected). `git status --short` shows only the unrelated `2026-10-19-harness-design.md` change. `git log --oneline main..HEAD` shows 7 commits.

- [ ] **Step 2 (HUMAN RUNS THIS, Ciro): GPU parity.** The command and how to read it are at the end of Task 6. Ask before using the shared 4090.

- [ ] **Step 3 (HUMAN RUNS THIS, Ciro): `run.py` smoke** (loads weights):

```powershell
uv run python scripts/run.py --model qwen3-0.6b-mdlm --prompt "Hola, ¿cómo estás?" --chat --planner topk --steps 64 --max-new-tokens 64
uv run python scripts/run.py --model qwen3-0.6b-mdlm --prompt "Hola, ¿cómo estás?" --chat --planner topk --steps 24 --max-new-tokens 64
```

Expected (derived, not run): `NFE by role: {'decode': 64}` for the first and `{'decode': 24}` for the second (schedule `(3, 3, ..., 3, 2, 2, 3)`, 24 entries); `runs/<run_id>/manifest.json` has `regime.steps`, `cache_mode` "none ..." and `planner.count.rule == "top-k-schedule"`; `steps.jsonl` has only `decode` rows; the printed text ends at the first `<|im_end|>`. Also try `--planner topk --k 4 --max-new-tokens 64` (NFE 16) and `--planner threshold --tau 0.9` (NFE not predictable).

- [ ] **Step 4 (agent, only after Ciro reports):** with his numbers, update the "GPU parity" wording in `README.md`/`README.en.md` Status and write the vault log; until then every document says "not run yet".

## Self-review (done by the plan author)

- Brief coverage: oracle transcription and stub (Tasks 2, 4); adapter (4); count-rule change with unit tests (3); oracle test (4); runner/CLI wiring and integration tests (5); GPU parity test, NFE vs official step count (6); docs, Status table and "add a model" topic (7); human smoke command (8); research note (1). Design questions 1-5 are resolved in "Design decisions".
- Placeholder scan: every code step has the full file, extracted from this plan and run in a fresh repo copy.
- Type consistency: `ScheduledTopK(steps, n_masked)`, `build_planner("top-k-schedule", steps=, n_masked=)`, `StopPolicy(stop_ids, mask_id, early_exit)`, `Qwen3MDLMAdapter(model, mask_id, stop_id, softmax_dtype, top_k, exclude_mask_logit)`, `ModelProfile` fields and `boundary_ties(result)` are used with the same names everywhere.

## Open questions for the lead

1. `stopped_by == "stop_token"` now also means "an end marker was generated, decoding did not stop early" for full diffusion.
2. Is the count-rule name `top-k-schedule` acceptable under ADR-0001 (`AGENTS.md` lists `top-k`, `threshold`, `factor`)? `AGENTS.md` was not edited.
3. `top-k-schedule` resolves ties like `torch.topk` on the canvas vector; `top-k` keeps the lowest index. Unify?
4. Semi-AR blocks (`block_size < max_new_tokens`) are not implemented.
5. Should the mask-logit guard (`exclude_mask_logit`) get a CLI flag or a different default?
6. The oracle imports `numpy` (installed through torch/transformers, not declared).
7. Should the two online verbatim tests (they skip without network) stay in the default `pytest` run?

## Lead decisions (2026-10-20, Ciro)

Answers to the open questions above. Executors follow these:

1. `stopped_by="stop_token"` for Qwen3-mdlm means an end marker was generated (output truncated at the first `<|im_end|>`), not that decoding stopped early. Document the difference with Fast-dLLM v2 in both READMEs (Status / trace topic).
2. The count rule is named `top-k-schedule` (class `ScheduledTopK`).
3. Tie-breaks stay different: each count rule mirrors its own official oracle (`top-k`: lowest index, as Fast-dLLM v2; `top-k-schedule`: `torch.topk`, as dLLM's `MDLMSampler`). Document it in the docstrings.
4. `numpy` is declared as a dev dependency (`uv add --dev numpy`) in Task 2, since only the test oracle imports it.
