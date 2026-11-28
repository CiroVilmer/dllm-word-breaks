---
type: paper
status: draft
created: 2026-11-22
updated: 2026-11-25
author: ciro
written_by: claude-code
tags: [paper, fast-dllm-v2, block-diffusion, qwen2.5, multilingual-gap]
stage: both
source: "https://arxiv.org/abs/2509.26328"
arxiv_id: "2509.26328v1"
related: ["[[fast-dllm-v1]]", "[[2026-11-21-checkpoint4-analysis]]", "[[models-comparison]]"]
---

# Fast-dLLM v2: Efficient Block-Diffusion LLM

> Borrador del subagente `paper-researcher` (2026-11-22), recortado. Lo marcado [verificado] lo cotejó Claude Code con el texto extraído del PDF (pymupdf, 17 páginas). Lo demás sale del HTML de arXiv resumido por una herramienta y no se cotejó. Sin revisión humana.

## Referencia

Wu et al. (NVIDIA, HKU, MIT), arXiv 2509.26328 v1, 30 de septiembre de 2025. Código: github.com/NVlabs/Fast-dLLM. Modelo: `Efficient-Large-Model/Fast_dLLM_v2_7B`.

## Lo que importa para el proyecto

- **Modelo de partida:** Qwen2.5-Instruct de 1.5B y 7B. Cita: «We build our block-wise diffusion training pipeline on top of pretrained Qwen2.5-Instruct models» (§3.2) y «adaptation experiments on the Qwen-2.5 1.5B and 7B Instruct models» (§4.1) [verificado].
- **Datos:** «the LLaMA-Nemotron post-training dataset» (§4.1) [verificado]; el apéndice A.1 dice «a subset», sin decir cuál [no verificado]. El paper no habla de idiomas.
  - La card del dataset no declara idiomas; tiene unos 22 M de muestras de math, 10 M de code, 0,7 M de science, 56 mil de instruction following, 40 mil de chat y 31 mil de safety [fuente: card de HF, leída por el subagente].
  - En una muestra propia de 1.600 registros de los 8 archivos, ninguno en español; todo inglés salvo un 5–10 % del chat [medido: `checkpoint-4/analysis/nemotron/language.csv`].
- **Entrenamiento:** 2.500 pasos para el 7B, contexto 2048, batch 256 y lr 1e-5: «2,500 × 524,288 ≈1.31 billion tokens» (A.1); el abstract dice «∼1B». 64 A100, 12 h para el 7B (§4.1) [verificado 2026-11-25].
- **Objetivo:** block diffusion con token shift: «prediction of a token at masked position 𝑖 uses the logit from its preceding position», «to preserve the pretrained AR model's representation quality». Usa complementary masking (dos vistas, 𝑚 y 1 − 𝑚). La pérdida es solo cross-entropy sobre los tokens enmascarados, sin un término AR aparte (§3) [verificado 2026-11-25]. La atención causal entre bloques y bidireccional dentro del bloque no se re-cotejó.
- **Tabla 1, filas 7B, en inglés y zero-shot** [verificado]:

  | Modelo | HumanEval | MBPP | GSM8K | Math | IFEval | MMLU | GPQA | Promedio |
  |---|---|---|---|---|---|---|---|---|
  | Qwen2.5-7B | 51,2 | 57,7 | 71,4 | 73,3 | 70,8 | 68,7 | 33,5 | 58,2 |
  | Qwen2.5-7B-Nemo-FT (next-token prediction, mismos datos) | 52,4 | 57,1 | 84,1 | 72,0 | 69,5 | 68,6 | 34,2 | 59,6 |
  | Fast-dLLM v2 7B | 63,4 | 63,0 | 83,7 | 61,6 | 61,4 | 66,6 | 31,9 | 60,3 |

  Valores «Base» de HumanEval y MBPP.
- **Cómo leerla** [hipótesis nuestra, no del paper]: con los mismos datos, next-token prediction sube GSM8K y mantiene IFEval y Math; la difusión sube GSM8K pero baja IFEval (unos −9) y Math (unos −12). En inglés, la caída en IFEval parece venir del objetivo o la arquitectura y no de los datos. Nemo-FT no está publicado, así que el control no se puede correr en español.
- **Velocidad:** throughput en tokens/s; con threshold 0,9, «up to» 2,5× según el abstract [no verificado de dónde sale].

## Relevancia

Es el modelo de los checkpoints 1 a 4. El control Nemo-FT es la referencia para separar datos de objetivo. Ver [[2026-11-21-checkpoint4-analysis]].
