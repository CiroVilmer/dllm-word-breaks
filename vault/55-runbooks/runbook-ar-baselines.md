---
type: map
status: active
created: 2026-10-27
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [map, runbook, gpu, ar, baseline]
stage: both
related: ["[[2026-10-27-ar-baselines-harness]]", "[[runbook-gpu-4090]]", "[[runbook-gcp-l4]]", "[[open-questions]]", "[[ADR-0007-claims-and-evidence]]", "[[2026-10-28-ar-laptop-smoke]]"]
---

# Runbook: baselines autoregresivos (AR)

> Cómo correr los AR del harness: smoke en la laptop, paridad en GPU y el script de velocidad. **Corrido en la laptop de Ciro el 2026-10-28** (smoke de `qwen3-0.6b-ar` y `qwen2.5-1.5b-instruct-ar`, paridad GPU y velocidad de `qwen3-0.6b-ar`): ver [[2026-10-28-ar-laptop-smoke]]. **Todavía no corrido**: la L4, los 7B y los 8B. Los comandos se verificaron con `--help`, con `bench plan` (sin cargar modelos) y con `check_env.py`. Sin revisión humana. Cada paso que corra por primera vez: anotar el resultado acá.

## Qué cubre

El smoke de un AR con `scripts/run.py`, el test de paridad GPU (`tests/gpu/test_parity_ar_gpu.py`, lo corre una persona) y `scripts/speed_ar.py` (solo AR, en la L4 cuando se decida). Al final, qué mirar en las salidas. El porqué del diseño está en [[2026-10-27-ar-baselines-harness]].

## Estado al 2026-10-31

| Paso | Estado |
|---|---|
| Pesos de Qwen3-0.6B y Qwen2.5-1.5B-Instruct en la caché de la laptop | presentes (`model.safetensors` en el snapshot) `[medido: listado de archivos de la caché, 2026-10-27]`; `check_env.py` solo comprueba que exista el directorio del snapshot |
| Pesos de Qwen2.5-7B-Instruct | no descargados (solo config y tokenizer en cache) |
| Llama-3-8B-Instruct | acceso aprobado el 2026-10-27 (según Ciro); pesos no descargados; stop ids y template verificados el 2026-10-31 contra la revisión fijada (`config.json`, `generation_config.json`, `tokenizer_config.json`) `[medido]` |
| Smoke AR con `scripts/run.py` (laptop) | corrido el 2026-10-28 para `qwen3-0.6b-ar` y `qwen2.5-1.5b-instruct-ar`; ver [[2026-10-28-ar-laptop-smoke]] |
| Paridad GPU `test_parity_ar_gpu.py` (laptop) | corrido y **pasó** el 2026-10-28: 3 de 3 funciones, incluido `test_qwen3_ar_no_think_block` |
| `scripts/speed_ar.py` en GPU | corrido en la laptop el 2026-10-28 (`qwen3-0.6b-ar`, batch 1 a 8); L4 no corrido |
| Experimento con una celda AR (`h001-ar-smoke`) | no escrito |

## 0. Antes de correr

- Una corrida corta de un prompt en la laptop no necesita permiso. Las corridas largas, cualquier job en la 4090 compartida y cualquier corrida en la L4 sí: preguntar antes (AGENTS.md, "Ask first").
- Clon nuevo u otra máquina: correr `uv sync` antes de `check_env.py`. La ruta `dllm-ids` carga también el tokenizer del dLLM pareado (`runs/config.py`): en esta laptop está en la caché, pero en otra máquina baja de la red la primera vez.
- `HF_HOME` no está definido en `.env` de esta máquina (`check_env.py` lo informa como `<unset, default cache>`), así que los pesos están en la caché por defecto.

## 1. Smoke en la laptop (`qwen3-0.6b-ar`, `qwen2.5-1.5b-instruct-ar`)

Revisar el entorno primero (no carga modelos):

```powershell
uv run python scripts/check_env.py
```

Comprobación sin GPU: un flag de planner que el AR no admite se rechaza antes de cargar el modelo. Esto se verificó el 2026-10-27:

```powershell
uv run python scripts/run.py --model qwen3-0.6b-ar --prompt "hola" --planner topk --k 2 --pairs-with qwen3-0.6b-mdlm
# esperado: run.py: error: --k does not apply to qwen3-0.6b-ar (autoregressive: one token per forward)
```

El smoke, un prompt por modelo (requiere CUDA; corrido el 2026-10-28 en la laptop, ver [[2026-10-28-ar-laptop-smoke]]):

```powershell
uv run python scripts/run.py --model qwen3-0.6b-ar --pairs-with qwen3-0.6b-mdlm --prompt "¿Por qué el cielo es azul?" --chat --max-new-tokens 64
uv run python scripts/run.py --model qwen2.5-1.5b-instruct-ar --pairs-with fast-dllm-v2-1.5b --prompt "¿Por qué el cielo es azul?" --chat --max-new-tokens 64
```

`--pairs-with` es opcional cuando el modelo tiene un solo par; lo pongo para que quede escrito cuál dLLM controla. La salida va a `runs/<run_id>/` (gitignored), con un id que lleva `qwen3-0.6b-ar-topk-1` o el equivalente del otro modelo `[medido: revisión de la Task 3, con el probe de run_slug]`.

## 2. Paridad GPU (la corre una persona)

Lo que sí corre sin GPU, primero:

```powershell
uv run pytest tests/oracle/test_ar_tiny_parity.py
```

Después, en GPU (corrido el 2026-10-28 en la laptop: 3 de 3 funciones de test pasaron, ver [[2026-10-28-ar-laptop-smoke]]):

```powershell
uv run pytest -m gpu tests/gpu/test_parity_ar_gpu.py -v -s -rsx
```

- Compara el loop (`ARAdapter` + `top-k` con k = 1 + `OneSlotWindow`) contra `model.generate` con `generate_greedy`, con 3 prompts por modelo, 64 tokens y la stop set del dLLM pareado.
- Se saltea sin CUDA o sin los snapshots en la caché; `-rsx` muestra el motivo.
- En bf16 o fp16 dos caminos de caché pueden romper empates cercanos de otra manera. Un mismatch se reporta con el primer índice distinto; no lo tapes, anotalo.

## 3. Script de velocidad (corrido en la laptop el 2026-10-28; L4 pendiente, preguntar antes)

```powershell
uv run python scripts/speed_ar.py --model qwen3-0.6b-ar --pairs-with qwen3-0.6b-mdlm --max-batch 8 --warmup 2 --repeats 3
```

- Los prompts, `max_new_tokens` y el dtype vienen del bench: la celda AR del modelo si existe; si no, la celda del dLLM pareado. Hoy no hay celda AR en ningún spec, así que toma `configs/experiments/h001-smoke.yaml` (celda `qwen3-0.6b-mdlm`, `limit: 10`). No pases `--limit`: si lo pasás, se registra como override.
- `--fixed-length` fuerza exactamente N tokens nuevos (protocolo distinto; correrlo aparte).
- Sale un archivo por tamaño de batch: `runs/speed/<UTC>-qwen3-0.6b-ar-b<batch>.json`. Nada va a `results/`.

## 4. Qué mirar en las salidas

Manifest (`manifest.json`):

- `model.paradigm` es `autoregressive`; `model.mask_token` es `""`; `model.mask_id` es `vocab_size` del config (sentinela, nunca alimentado).
- `regime.pairs_with` es el dLLM pareado; `regime.prompt_source` es `{source: dllm-ids, dllm: ...}` (o `own-template` en Llama); `regime.decoding` trae el `attn_implementation` efectivo.
- `prompt.system` queda en `null` en la ruta `dllm-ids` aunque el template del dLLM inyecte un system. Es esperado (ver ARCHITECTURE, "AR in trace/0").

Trace (`steps.jsonl`, `result.json`):

- Una fila de prefill y después una fila de decode por token; cada decode tiene un solo candidato, una sola posición elegida y `why` del `top-k` con k = 1.
- `nfe_total` igual a la cantidad de tokens generados; `nfe_per_token` igual a 1.0.
- `stopped_by` es `stop_token` o `length`. Si es `stop_token`, la salida termina en el primer stop id de la stop set del par.
- Un token por forward: cada fila de `tokens` en `result.json` tiene un `reveal_fwd` distinto y `totals.nfe_per_token` es 1.0. `co_revealed` **no** es un campo de la traza: es una columna de las filas de métricas de palabras (`results/<exp>/metrics/*.jsonl`, solo para palabras multi-token), que escribe `bench.py score`; `run.py` no puntúa. Si se corre un experimento AR, ahí `co_revealed` debería salir falso en todas las filas `[hipótesis: no corrido]`.
- Qwen3 AR: la salida no debería traer bloque `<think>` (ids 151667/151668 ausentes de `output_ids`). Mirarlo a ojo en el smoke de `qwen3-0.6b-ar`; el test de GPU `test_qwen3_ar_no_think_block` (`tests/gpu/test_parity_ar_gpu.py`) lo cubre; pasó el 2026-10-28 en la laptop `[medido: ver [[2026-10-28-ar-laptop-smoke]]]`.
- El texto en español es `[hipótesis]` hasta leerlo: la calidad no está medida.

Speed (`runs/speed/*.json`):

- `scope` es `"ar-only"`. Si aparece otra cosa, el archivo no es de este script.
- `bench_alignment.matches_bench`: `true` si no hubo overrides; si es `false`, `overrides` dice cuál.
- `latency_unit` dice que la latencia es por batch (cada request vuelve cuando vuelve el batch); `tokens_per_s_definition` dice cómo se agregó.
- `oom_at_batch` es `null`, o el batch donde se cortó la escalera (los batches anteriores quedan escritos).
- `env` trae GPU, driver, versiones y `compute_capability`. `peak_vram_gib` incluye los pesos. **No se registran `vram_gib` ni `gpu_exclusive`** (la 4090 es compartida): anotar a mano si había otro proceso en la GPU.
- Antes de citar un número: n (repeticiones y prompts), GPU, máquina y fecha. La velocidad de la laptop no es comparable con la de la L4.

## 5. Si algo falla

- `--k does not apply to ...`: es el comportamiento esperado de un AR, no un error de instalación.
- `--pairs-with is required` o `None is not a paired dLLM`: el modelo tiene más de un par (`qwen2.5-7b-instruct-ar` tiene `fast-dllm-v2-7b` y `dream-7b-instruct`). Pasá `--pairs-with`.
- El test de Llama se saltea si su tokenizer no está en la caché; con la caché (2026-10-31) pasa, 10 de 10 en `test_ar_prompt_parity.py`. No es un fallo; los routing tests con tokenizers falsos corren siempre.
- `speed_ar.py` no encuentra celda AR en el spec: toma la del dLLM pareado en silencio (se ve en `bench_alignment.bench_cell.source`, que dice `paired-dllm-cell`); solo si el spec no tiene ninguna de las dos (`source` en `none`) avisa y mide el dataset completo.

## 6. Qué falta (checklist)

- [x] Smoke AR con pesos reales en la laptop (`run.py`), para los dos modelos (2026-10-28, ver [[2026-10-28-ar-laptop-smoke]]).
- [x] `tests/gpu/test_parity_ar_gpu.py` (2026-10-28 en la laptop: 3 de 3 funciones).
- [x] Stop ids y template de Llama-3-8B-Instruct, contra la revisión fijada (2026-10-31; sin pesos).
- [x] `scripts/speed_ar.py` en la laptop (2026-10-28, `qwen3-0.6b-ar`, batch 1 a 8).
- [ ] `scripts/speed_ar.py` en L4 (los números de la laptop no son comparables con la L4).
- [ ] Un experimento con una celda AR (`h001-ar-smoke` no está escrito).
- [ ] `vram_gib` y `gpu_exclusive` en el entorno de la velocidad (no registrados).
