---
type: experiment
status: draft
created: 2026-11-10
updated: 2026-11-12
author: ciro
written_by: claude-code
tags: [experiment, comparison-experiment, checkpoint-0, checkpoint-1, broken-words, word-breaks, batching, l4]
stage: both
hypothesis: "[[H-001-co-reveal-broken-words]]"
model: "fast-dllm-v2-7b @0661abf5; llada-8b-instruct @08b83a6f (control); qwen2.5-7b-instruct-ar @a09a3545 (smoke)"
planner: "top-k x co-reveal (k = 1, 2, 4, 8) y threshold τ = 0,9; batch 16"
dataset: "MGSM, FLORES+ devtest, IFEval / IFEval_es (piloto 50 pares; principal 200 / 962 / 491 pares)"
commit: "cp0: 8b3b75a; cp1: 6276f06 (MGSM k = 1) y b5d9364 (resto)"
result: "Tabla 37: +7,75 palabras rotas cada 100 (k1→k4, es − en, pooleado), IC 95 % [+6,50, +9,04], etiqueta Yes, sin validar"
related: ["[[2026-11-09-vm-prelaunch-checks]]", "[[2026-11-06-ciro-final-worker-spec]]", "[[2026-11-10-word-break-primary-metric]]", "[[2026-11-10-broken-words-v2-detector-fixes]]"]
---

# Experimento de comparación: checkpoints 0 y 1 (2026-11-09 a 2026-11-10)

> **2026-11-12:** Ciro revisó y aprobó el checkpoint 1 para seguir (`HUMAN_APPROVED`, [[2026-11-12-ciro-checkpoint2-prep]]). La métrica sigue sin validación humana y las lecturas marcadas como hipótesis siguen sin revisar.
>
> **Sin revisión humana.** Todo es `[medido]` por el worker autónomo en la L4 (`dllm-research-l4`), salvo lo marcado. Fuentes: `results/comparison-final/checkpoint-0/RESULT.md` y `checkpoint-1/RESULT.md` (en `main`), y los plots en `checkpoint-*/plots/`. La métrica de palabras rotas no tiene validación humana todavía (tabla 36 ausente).

## Objetivo

Checkpoint 0: dejar la máquina validada (paridad, decoder en batch, memoria), medir velocidad dLLM vs AR en español e inglés (smoke) y estimar con el piloto la varianza del contraste de H-001. Checkpoint 1: la decisión del paper (tabla 37): ¿las palabras rotas suben más de k = 1 a k = 4 en español que en inglés? Plan: `specs/comparison_experiment/worker/prompt-final.md`.

## Setup

- Fast-dLLM v2 7B, bloque 32, sub-bloque 8, sub-block cache, greedy, batch global 16 (`finished_rows keep`). LLaDA a batch 1 (25 % de los pares, semilla 0). Qwen2.5-7B con HF `generate` solo en el smoke.
- Métrica de decisión (desde 2026-11-10): palabras rotas = non_word + splice de `broken_words@2` con detector `det2`, Zipf τ 1,5, ítems de IFEval que piden otro idioma excluidos (28 pares). Duplicados aparte como "repetición". Ver [[2026-11-10-word-break-primary-metric]] y [[2026-11-10-broken-words-v2-detector-fixes]].
- Bootstrap pareado por ítem, 10.000 remuestreos, semilla 0, estratificado por benchmark. Margen 1.

## Resultados

**Checkpoint 0** (4,12 h de VM; USD 24,5 de API) [medido]:
- Paridad v2-7B 15/15, LLaDA 14/14, decoder en batch 2/2; chequeos (a)–(c) pasan. Batch 16 entra (v2: 21,75 GiB reservados de ~22).
- Smoke MGSM, velocidad relativa t_AR / t_dLLM: es 1,51 / 1,01 / 0,69 y en 2,23 / 1,22 / 1,00 a batch 1 / 8 / 16 (literatura, A100, batch 1: 2,54–2,60). El español revela menos tokens por paso (1,7 vs 2,4).
- Batch 16 vs batch 1: tokens idénticos en 8–29 % de los ítems (también sin caché); el contraste de palabras rotas en MGSM casi no cambia (+7,9 vs +7,0).

**Checkpoint 1** (21,3 h de VM, 20,85 L4-h; USD 17,8 de API) [medido]:

| Alcance | Diferencia es − en (k1→k4) | IC 95 % |
|---|---|---|
| Pooleado | **+7,75** (etiqueta **Yes**, unvalidated) | [+6,50, +9,04] |
| MGSM | +6,26 | [+4,95, +7,73] |
| FLORES+ | +7,61 | [+7,01, +8,21] |
| IFEval | +7,82 | [+6,26, +9,49] |

- Palabras rotas cada 100 (pooleado): español 2,36 → 10,57, inglés 0,14 → 0,61 de k = 1 a k = 4. Sensibilidades: τ_Z 2,0 → +8,12; métrica vieja con duplicados → +13,92.
- Calidad, k = 1 → k = 4 (es / en): MGSM 61,5 → 12,0 % / 76,5 → 41,5 %; FLORES+ chrF++ 45,6 → 30,8 / 52,8 → 44,5; IFEval 49,7 → 30,6 % / 64,0 → 42,4 %. τ = 0,9 queda cerca de k = 1 (MGSM es 52,0 %, en 73,0 %).
- k = 8: 77–80 % de las muestras son bucles de repetición; la tasa de palabras rotas cae por eso, no porque rompa menos.
- Mecanismo (plot 34, observacional): en español con k = 4, una palabra multi-token con ≥ 3 piezas reveladas en el mismo paso se rompe ~81 de cada 100, contra ~31 sin co-revelado.
- LLaDA (25 %): mismo signo, menor magnitud (MGSM +2,0, FLORES+ +4,3).

## Interpretación

- `[medido]` El efecto que predice H-001 aparece con el mismo tamaño en los tres benchmarks y el inglés casi no se rompe.
- `[hipótesis]` Que sea por co-revelar piezas de palabra y no por otra causa: el plot 34 lo sugiere, pero es observacional (largo, posición y confianza confunden). E3b (checkpoint 2) es el test causal.
- Amenazas abiertas: detector sin validación humana (planillas `det2` listas en `checkpoint-0/annotation-det2/`); efecto del batch no descartado del todo; un solo modelo principal; FLORES invierte el idioma de entrada.
- Qué lo refutaría: que la validación humana dé precision < 0,80 o kappa < 0,60 en español; que E3b muestre que agrupar por palabra no reduce las roturas.
