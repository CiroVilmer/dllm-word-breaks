---
type: research
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [research, benchmarks, spanish, multilingual, evaluation]
stage: both
related: ["[[2026-10-25-eval-bench-design]]", "[[H-001-co-reveal-broken-words]]", "[[2026-10-31-harness-cost-metrics-audit]]", "[[open-questions]]"]
---

# Benchmarks estándar con versión en inglés y en español

> La hizo un subagente de solo lectura el 2026-10-31 (HF dataset cards, papers, configs de lm-eval). **Sin revisión humana.** Restricción del profesor: solo benchmarks estándar; la tasa de palabras rotas / fuera de vocabulario es diagnóstico secundario.

## Qué usa la literatura

- Papers de planners (Fast-dLLM, DUS, Sakurai et al., etc.): GSM8K, MATH, HumanEval, MBPP, IFEval, solo en inglés. `[fuente: resúmenes en literature/paper-summaries]`
- DiffusionGemma (2608.00146): GSM8K, MGSM, AIME, HumanEval, MMMLU, MMLU-Pro, IFEval; sin tabla por idioma para español. `[fuente: PDF local, vía subagente]`
- Fayyaz et al. 2610.25835: FLORES-200 (200 oraciones) traducidas a 25 idiomas, chrF++; español: fertilidad 1.71, chrF++ 54.5. `[fuente: resumen de 2610.25835, Table D.1]`
- No se encontró ningún paper con números en español para LLaDA o Dream (una búsqueda web extendida). `[sin verificar más allá de eso]`

## Lista aceptada por el humano (2026-10-31: "Si, vamos con eso")

| # | Benchmark | HF id | ¿Mismos ítems EN/ES? | Tamaño | Métrica | Licencia | lm-eval |
|---|---|---|---|---|---|---|---|
| 1 | MGSM | [`juletxara/mgsm`](https://huggingface.co/datasets/juletxara/mgsm) | Sí, traducción humana profesional ([paper](https://arxiv.org/html/2210.03057)); EN = primeros 250 de GSM8K test | 250 | Exact match | card inconsistente (cc-by-sa-4.0 vs MIT) | `mgsm_native_cot_es`, etc. |
| 2 | IFEval / IFEval_es | [`google/IFEval`](https://huggingface.co/datasets/google/IFEval), [`BSC-LT/IFEval_es`](https://huggingface.co/datasets/BSC-LT/IFEval_es) | Casi: traductor nativo, algunas instrucciones adaptadas (no documentadas) | 541 | strict/loose, prompt/instruction | Apache-2.0 / CC-BY-4.0 | `ifeval`, `ifeval_es` |
| 3 | MMLU-ProX lite (en, es), CoT | [`li-lab/MMLU-ProX`](https://huggingface.co/datasets/li-lab/MMLU-ProX) | Sí; traducción por LLM con revisión experta (ES 4.59/5) ([paper](https://arxiv.org/html/2503.10497)) | 658 (lite) | Exact match de la letra | MIT | `mmlu_prox_lite_es_*` |
| 4 | FLORES+ en↔es | [`openlanguagedata/flores_plus`](https://huggingface.co/datasets/openlanguagedata/flores_plus) (`eng_Latn`, `spa_Latn`) | Sí | dev 997, devtest 1012 | chrF++ | CC BY-SA 4.0, **gated** | no; scorer propio |

Opcionales: HumanEval-XL (es) (80 problemas, traducción por máquina, id de HF y licencia sin verificar); MMMLU es vs MMLU en como control (respuesta de 1 token: no ejercita el planner).

## Descartados

XL-Sum (artículos EN y ES distintos; CC BY-NC-SA), M-IFEval (prompts en español escritos de cero, no paralelos), Belebele / XNLI / PAWS-X / Global-MMLU (opción múltiple o clasificación, mal para dLLMs), Okapi (traducción automática), PolyMath (salidas muy largas para modelos chicos `[hipótesis]`), ParallelBench traducido (sintético, rompe "solo estándar"), MLQA / XQuAD (sin verificar; respuestas muy cortas).

## Idioma de las instrucciones (propuesta de esta sesión, no confirmada por el humano)

Todo en el idioma nativo de cada condición (instrucción + ítem + respuesta). Motivos: H-001 es sobre la salida en español ([[H-001-co-reveal-broken-words]]); con `mgsm_en_cot_es` el modelo razonaría en inglés y escondería el efecto, así que usar `mgsm_native_cot_es`; mezclar idiomas dentro de la condición ES confunde comprensión con generación. Agregar un detector de idioma sobre cada respuesta y reportar aparte las que salen en el idioma equivocado. `[hipótesis]`

## Tamaños de submuestra sugeridos `[hipótesis: solo por error de muestreo; sin throughput medido]`

MGSM los 250; IFEval 541 al final (100-150 en pilotos); MMLU-ProX lite completo por idioma; FLORES+ devtest, primeras 200-500; HumanEval-XL los 80. A p≈0.5, n=250 da un error estándar de ~3 puntos; la comparación pareada EN-ES sobre los mismos ítems es más ajustada. Correr todo a batch 1 y a batch máximo (issue #12) y fijar largo de generación y bloque por tarea.

## Preguntas abiertas

- Contaminación de GSM8K en inglés (¿agregar `gsm8k_platinum`?).
- Plantilla de chat y system prompt por modelo.
- Modelos chicos (Qwen3-0.6B, dLLMs chicos) cerca de cero en MMLU-ProX y HumanEval-XL: hace falta un piloto. `[hipótesis]`
- IFEval_es: inconsistencia del split en la card (`test` vs `train`); lm-eval usa `test`.
