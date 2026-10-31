---
type: experiment
status: draft
created: 2026-10-28
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [experiment, ar, baseline, smoke, gpu, speed]
stage: 2
hypothesis: "ninguna (smoke de infraestructura AR)"
model: "qwen3-0.6b-ar (c1899de2…), qwen2.5-1.5b-instruct-ar (989aa798…); pares qwen3-0.6b-mdlm y fast-dllm-v2-1.5b; llama-3-8b-instruct-ar solo stop ids y template, sin pesos"
planner: "top-k con k = 1 (paradigm autoregressive; control, co-reveal cero por construcción)"
dataset: "smoke: un prompt propio, no del dataset; velocidad: 10 prompts de es-handwritten-v1 (celda qwen3-0.6b-mdlm de h001-smoke, limit 10)"
commit: "be67a67 (dirty: true)"
result: "Smoke y paridad GPU pasan en la laptop para los dos AR chicos; la velocidad AR de Qwen3-0.6B sube ×6,9 de batch 1 a 8 con latencia casi plana. Sin revisión humana."
related: ["[[2026-10-27-ar-baselines-harness]]", "[[runbook-ar-baselines]]", "[[2026-10-26-h001-smoke]]", "[[qwen3-0.6b-mdlm]]", "[[fast-dllm-v2]]", "[[open-questions]]", "[[H-001-co-reveal-broken-words]]"]
---

# AR en la laptop: smoke, paridad GPU y velocidad (2026-10-28)

> **Sin revisión humana.** Ninguna de las conclusiones de esta nota la revisó otra persona del equipo.

## Objetivo

Primera corrida con pesos reales de los baselines autoregresivos ([[2026-10-27-ar-baselines-harness]]), en la laptop de Ciro, siguiendo los pasos 1 a 3 de [[runbook-ar-baselines]]. Preguntas: ¿el adapter AR corre de punta a punta con pesos reales?, ¿el test de paridad contra `generate_greedy` pasa en GPU?, ¿el script de velocidad produce números con forma razonable?

No es un test de [[H-001-co-reveal-broken-words]]: no hay celda dLLM comparada, no hay métrica de calidad y no hay dataset de evaluación. Es validación de infraestructura.

## Setup

- Máquina: laptop de Ciro, NVIDIA GeForce RTX 4050 Laptop GPU, 6 GiB, driver 592.82, compute capability 8,9, Windows `[medido: manifests y runs/speed]`.
- Software: torch 2.9.1+cu128, transformers 4.57.6, Python 3.11.17, CUDA 12.8 `[medido: manifests y runs/speed]`.
- Modelos (revisión de los manifests): `qwen3-0.6b-ar` = `Qwen/Qwen3-0.6B` @ `c1899de2…`; `qwen2.5-1.5b-instruct-ar` = `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa798…`. Pares: `qwen3-0.6b-mdlm` y `fast-dllm-v2-1.5b`. Stop ids del par en ambos manifests: `[151645]` `[medido: manifests]`.
- dtype: bf16. Atención: sdpa `[medido: runs/speed]`.
- Commit: `be67a67` con árbol sucio (`dirty: true`) en las corridas `[medido: manifests]`.
- Comandos (ver el runbook para el detalle):

```
uv run python scripts/check_env.py
uv run python scripts/run.py --model qwen3-0.6b-ar --planner topk --k 2
uv run python scripts/run.py --model qwen3-0.6b-ar --pairs-with qwen3-0.6b-mdlm --prompt "¿Por qué el cielo es azul?" --chat --max-new-tokens 64
uv run python scripts/run.py --model qwen2.5-1.5b-instruct-ar --pairs-with fast-dllm-v2-1.5b --prompt "¿Por qué el cielo es azul?" --chat --max-new-tokens 64
uv run pytest -m gpu tests/gpu/test_parity_ar_gpu.py
uv run python scripts/speed_ar.py --model qwen3-0.6b-ar --pairs-with qwen3-0.6b-mdlm --max-batch 8 --warmup 2 --repeats 3
```

- Datos: el smoke usa un prompt. La velocidad usa 10 prompts de la celda `qwen3-0.6b-mdlm` de `configs/experiments/h001-smoke.yaml` (`max_new_tokens` 256; el alineamiento con el bench no tuvo overrides ni warnings) `[medido: runs/speed]`. El test de paridad usa 3 prompts por modelo según `tests/README.md`.

## Resultados

### Entorno y flags [medido]

- `check_env.py`: pesos presentes para `qwen3-0.6b-ar` (1,41 GiB) y `qwen2.5-1.5b-instruct-ar` (2,89 GiB).
- `--k` con un AR se rechaza antes de cargar el modelo: `--k does not apply to qwen3-0.6b-ar (autoregressive: one token per forward)`.

### Smoke: un prompt por modelo, `--chat`, `max_new_tokens` 64 [medido, n = 1 prompt por modelo]

| Modelo (par) | Prompt (tokens) | Generados | NFE (prefill + decode) | Wall del loop trazado | Parada | Run |
|---|---|---|---|---|---|---|
| `qwen3-0.6b-ar` (`qwen3-0.6b-mdlm`) | 22 | 64 | 1 + 63 | 3,47 s | longitud | `runs/20261028-223115-qwen3-0.6b-ar-topk-1` |
| `qwen2.5-1.5b-instruct-ar` (`fast-dllm-v2-1.5b`) | 29 | 64 | 1 + 63 | 2,72 s | longitud | `runs/20261028-223153-qwen2.5-1.5b-instruct-ar-topk-1` |

El wall es del loop trazado, que escribe la traza en cada paso: **no es una medición de velocidad**.

Salidas (lectura a ojo, n = 1 por modelo; no es métrica):

- Qwen3-0.6B: "El cielo es azul porque la luz que entra en el cielo se refracta y se dispersa en la atmósfera terrestre. La refracción de la luz azul es más intensa que la de la luz roja, lo que hace que la luz azul se dispersa"
  - Error de contenido: describe refracción, y el mecanismo que explica el color azul es la dispersión de Rayleigh (dato de física general, no verificado en una fuente). Error de gramática: "se dispersa" donde el subjuntivo sería "se disperse".
- Qwen2.5-1.5B: "El cielo es azul debido a una combinación de factores físicos y químicos. Aquí te explico los principales aspectos: 1. Color de la luz solar: La luz solar es un conjunto de rayos de diferentes longitudes de onda, incluyendo la luz azul."

### Paridad GPU: `tests/gpu/test_parity_ar_gpu.py` [medido: 2026-10-28, 190,61 s]

Resultado: **3 passed**. Son tres funciones de test, no casos:

- `test_parity_ar_gpu[qwen3-0.6b-ar-qwen3-0.6b-mdlm]`
- `test_parity_ar_gpu[qwen2.5-1.5b-instruct-ar-fast-dllm-v2-1.5b]`
- `test_qwen3_ar_no_think_block` (comprueba que la salida de Qwen3 no trae bloque `<think>`)

El test compara el loop AR con `generate_greedy` sobre los pesos reales (`runbook-ar-baselines`, §2).

### Velocidad, solo Qwen3-0.6B AR [medido: `runs/speed/20261028-223855-qwen3-0.6b-ar-b{1,2,4,8}.json`; 10 prompts, `max_new_tokens` 256, bf16, 2 warmup, 3 repeticiones; `scope: ar-only`]

| Batch | tok/s (agregado) | Latencia p50 (s) | Latencia p90 (s) | VRAM pico (GiB) |
|---|---|---|---|---|
| 1 | 20,9 | 9,514 | 11,626 | 1,162 |
| 2 | 42,9 | 9,098 | 10,699 | 1,205 |
| 4 | 77,0 | 9,636 | 10,321 | 1,253 |
| 8 | 143,2 | 10,448 | 11,319 | 1,417 |

- Throughput de batch 8 sobre batch 1: ×6,9 `[medido]`.
- La latencia es por batch (`latency_unit`: cada request vuelve cuando vuelve el batch), y el p50 se mantiene entre 9,1 y 10,4 s `[medido]`.
- `tok/s` es suma de tokens nuevos reales sobre suma de walls cronometrados, en todos los batches y repeticiones (`tokens_per_s_definition`).

### Llama-3-8B-Instruct: stop ids y template, sin pesos (2026-10-31) [medido]

Revisión fijada `8afb486c…`, leída por el controlador:

- `config.json`: `vocab_size` 128256, `eos_token_id` 128009, `max_position_embeddings` 8192.
- `generation_config.json`: `eos_token_id` [128001, 128009]; trae `do_sample` true, `temperature` 0,6 y `top_p` 0,9, que el harness sobrescribe con su config explícita greedy.
- `tokenizer_config.json`: `eos_token` `<|eot_id|>`; ids 128001 `<|end_of_text|>` y 128009 `<|eot_id|>`.
- El chat template no agrega system prompt por defecto.
- El stop set del registro, `[128009, 128001]`, es el mismo conjunto que el de `generation_config`, en otro orden.
- `tests/unit/test_ar_prompt_parity.py`: 10 de 10, incluido `test_llama_prompt_own_template` (con el tokenizer en la caché).
- No verificado en esta corrida: pesos (no descargados), hashes de template del espejo, y el vocab de LLaDA.

## Interpretación

Lo medido:

- El adapter AR corre de punta a punta con pesos reales en Qwen3-0.6B y Qwen2.5-1.5B-Instruct. Cada smoke cortó por longitud, con 1 prefill y 63 forwards de decode `[medido, n = 1 por modelo]`.
- El test de paridad y el de no-think pasan en la laptop `[medido, 3 de 3 funciones]`.
- En Qwen3-0.6B el throughput agregado sube ×6,9 de batch 1 a 8, con p50 casi plano `[medido, 1 corrida de speed por batch, 10 prompts]`.

Lo que se interpreta (no medido):

- La subida de throughput encaja con un régimen memory-bound a batch chico `[hipótesis: no aislado; no hay profiler ni comparación con la L4]`.
- Que 20,9 tok/s a batch 1 esté dominado por el overhead por token de Python/CPU de `transformers` en modo eager `[hipótesis: no medido]`.
- La calidad del texto no está medida. El error del Qwen3 es una observación de n = 1.

## Caveats

- Velocidad: una corrida por batch, 10 prompts, 3 repeticiones. El batch 8 con 10 prompts deja un batch parcial (el JSON registra `duplicated_prompts_in_batch`; su efecto sobre el número no está medido).
- Laptop: potencia y temperatura sin control. `gpu_exclusive` quedó en `null` en los manifests, así que no se sabe si había otro proceso en la GPU. `vram_gib` tampoco se usa en la comparación.
- HF eager con sdpa, no un motor optimizado (vLLM, continuous batching, speculative decoding).
- No hay números de dLLM por la misma ruta de velocidad. Por eso no hay comparación AR contra dLLM de reloj.
- Smoke: 1 prompt por modelo. Paridad: 3 funciones de test.

## Qué refutaría lo anterior

- **Paridad:** un mismatch al repetir el test en la misma versión, o en otra máquina o dtype, tira la afirmación de paridad. El test reporta el primer índice distinto.
- **Escalado de batch:** si la L4 con GPU exclusiva no reproduce una subida de throughput parecida, la lectura de la laptop no se generaliza. Si un profiler a batch 1 muestra que el tiempo lo ocupan kernels de GPU y no el overhead de Python, la hipótesis de overhead cae.
- **Calidad:** esta nota no mide calidad. Para decir algo de calidad hace falta una métrica y n mayor.

## Siguientes pasos

- Camino de velocidad sin trazas para dLLM (open-questions, punto 6 de [[2026-10-27-ar-baselines-harness]]). Sin él no hay comparación de reloj AR contra dLLM.
- L4 para los 7B y 8B (pedir permiso antes: GPU de la L4 y descarga de pesos mayor a 2 GB).
- Descargar y correr Llama-3-8B-Instruct (pedir permiso antes: pesos mayores a 2 GB, y el acceso ya está aprobado).
- Diseñar el contraste pareado AR contra dLLM (misma semilla, mismos prompts, otro grupo) antes de escribir una celda AR en un experimento.
- Perfil de batch 1 para decidir la hipótesis de overhead.
