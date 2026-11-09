---
type: experiment
status: draft
created: 2026-11-09
updated: 2026-11-09
author: ciro
written_by: claude-code
tags: [experiment, gpu, l4, vm, prelaunch, parity, batching, check-d]
stage: 2
hypothesis: "ninguna (chequeos de infraestructura antes del checkpoint 0)"
model: "fast-dllm-v2-7b, llada-8b-instruct, qwen2.5-7b-instruct-ar (revisiones pineadas en configs/models.yaml)"
planner: "paridad: los de cada test; prueba de batch: threshold τ = 0,9 × co-reveal (v2), greedy (Qwen)"
dataset: "prueba de batch: 16 ítems de MGSM piloto en español (configs/experiments/cp0-pilot-mgsm.yaml, --lang es --limit 16), tope 256"
commit: "tanda 1: 74e0f23; prueba de batch: 38ebf38"
result: "Pasos 1-4 del prompt de lanzamiento pasan en la L4 (paridad v2-7B 15/15, LLaDA 14/14, decoder en batch vs batch_sample oficial 2/2). El batcheo corre a B = 8 y 16; v2 coincide con B = 1 en 2/16 ítems, Qwen en 8/16. Sin revisión humana."
related: ["[[2026-11-08-launch-readiness]]", "[[2026-11-08-ciro-launch-readiness]]", "[[runbook-gcp-l4]]", "[[2026-11-07-batched-dllm-decoding]]", "[[2026-10-28-ar-laptop-smoke]]"]
---

# Chequeos cortos en la L4 antes del checkpoint 0 (2026-11-09)

> **Sin revisión humana.** Todo lo de abajo es `[medido]` en la VM `dllm-research-l4` (us-central1-a, g2-standard-8, 1 L4, SPOT), bf16, por Claude Code con aprobación de Ciro del bloque VM. No son experimentos: n chico, una repetición. Los logs crudos quedaron en la VM (`~/prelaunch/`, `~/batchtest/`); los resúmenes de abajo se copiaron a mano desde esos logs.

## Preparación

- El repo es privado y la VM no tiene credenciales de git: `git pull` se cuelga esperando usuario `[medido]`. El código se llevó con `git bundle create` + `gcloud compute scp` y `git fetch` del bundle.
- En Windows, el stdin de `gcloud compute ssh` no llega al comando remoto (plink lo consume, escribe `y`); los valores se pasan dentro de `--command` `[medido]`.
- `HF_TOKEN` en `~/dllm-planners/.env` (puesto por Ciro); `whoami` = `CiroVil`, acceso a `openlanguagedata/flores_plus` OK `[medido]`.
- `uv` vive en `~/.local/bin`, fuera del PATH no interactivo `[medido]`.
- `--max-run-duration` 3 h (tanda 1) y 1 h (prueba de batch), STOP. La VM estuvo prendida ~55 min y ~25 min.

## Tanda 1: pasos 1-4 (02:30-02:54 UTC, commit 74e0f23)

Pico de GPU = máximo de `nvidia-smi memory.used` muestreado cada 1 s (no el allocator).

| Paso | Comando | Exit | Tiempo | Pico GPU |
|---|---|---|---|---|
| uv sync | `uv sync` | 0 | 11 s | — |
| diccionarios | `scripts/fetch_dictionaries.py` | 0 | 10 s | — |
| FLORES+ | `scripts/build_benchmarks.py build flores-plus-devtest` | 0 | 16 s | — |
| descarga | `scripts/download_models.py` (3 modelos) | 0 | 260 s | — |
| check_env v2-7B | `check_env.py --forward fast-dllm-v2-7b` | 0 | 103 s | 14 940 MiB (allocator: 14,25 GiB) |
| check_env LLaDA | `check_env.py --forward llada-8b-instruct` | 0 | 83 s | 15 572 MiB |
| check_env Qwen | `check_env.py --forward qwen2.5-7b-instruct-ar` | 0 | 93 s | 14 942 MiB |
| decoder en batch | `pytest -m gpu tests/gpu/test_batch_v2_gpu.py` | 0, **2/2 passed** | 132 s | 15 204 MiB |
| paridad v2-7B | `DLLM_PARITY_MODEL=fast-dllm-v2-7b pytest -m gpu tests/gpu/test_parity_gpu.py` | 0, **15/15 passed** | 98 s | 14 992 MiB |
| paridad LLaDA | `pytest -m gpu tests/gpu/test_parity_llada_gpu.py` | 0, **14/14 passed** | 615 s | 16 328 MiB |

- FLORES+ construido: 2024 ítems (1012 por idioma), piloto 100, main 1924 (sha256 en el log de la VM).
- `test_batch_v2_gpu.py` corrió por primera vez sobre pesos reales: el decoder en batch reproduce `batch_sample` oficial token por token y el camino por planner coincide con el vectorizado (chequeo a).
- Las paridades de v2-7B y LLaDA volvieron a pasar después de los cambios del 2026-11-08 en `loop.py`, `fast_dllm_v2.py` y `count.py`.

## Prueba de batch (03:00-03:25 UTC, commit 38ebf38)

Pedida por Ciro para ver si el batcheo funciona a N más grande; **no es el smoke del checkpoint 0**. 16 ítems de MGSM piloto en español, tope 256, `--warmup 1 --repeats 1 --require-full-batches`; v2 con τ = 0,9, caché de sub-bloque, `finished_rows keep`; Qwen greedy con HF `generate`.

| Batch | v2-7B tok/s | Qwen2.5-7B tok/s | v2 ítems idénticos a B = 1 | Qwen ítems idénticos a B = 1 | Pico GPU (reserved) |
|---|---|---|---|---|---|
| 1 | 24,2 | 16,7 | — | — | 14,4 GiB |
| 8 | 75,9 | 92,6 | 2/16 (1.er token distinto, mediana 43,5) | 8/16 (mediana 41,5) | 14,9 GiB |
| 16 | 83,8 | 162,5 | 2/16 (mediana 32,0) | 8/16 (mediana 99,0) | 15,4 GiB |

- El batcheo corre sin errores en los dos modelos a B = 8 y 16 `[medido]`.
- v2 gana poco de B = 8 a 16; Qwen casi duplica `[medido, n = 16, una repetición]`.
- El acuerdo con B = 1 es bajo, sobre todo en v2. Causas `[hipótesis, sin verificar]`: numérica de bf16 dependiente del batch (Qwen también cambia) y, en v2, el refresco de caché compartido a lo ancho del batch (gf:102; en el stub de CPU cambiaban 68 de 180 filas, ver [[2026-11-07-batched-dllm-decoding]]).
- Decisión de Ciro (2026-11-09): el chequeo (d) se reporta con diagnóstico y no corta el checkpoint 0; el worker agrega la corrida sin caché (`speed_dllm.py --no-block-cache`) para separar las dos causas.

## Qué refutaría esto

- Que la paridad o el chequeo (a) fallen en el worker con el mismo commit: los pasos 1-4 dependerían de algo de esta VM.
- Que con `--no-block-cache` el acuerdo de v2 siga en ~2/16: la causa principal no sería el refresco compartido.

## Tanda 2: pasos 5-7 y preparación del lanzamiento (18:20-19:10 UTC, commits 73b3553 y 8b3b75a)

`[medido]`, n chico, una repetición, sin revisión humana. Las corridas de prueba usaron nombres `pre-*` y se borraron después; el repo de la VM quedó limpio.

- **Disco:** había dos caches de HF (`~/hf-home`, la del `HF_HOME` del `.bashrc`, con Dream y copias de v2 y LLaDA, sin Qwen; y `~/.cache/huggingface`, con los tres modelos del plan). Se borró `~/hf-home` (45 GB) y `HF_HOME` apunta a `~/.cache/huggingface`. Libre: 76 GB.
- **Memoria a batch 16, 16 prompts más largos de IFEval, salida forzada a 1280:** entra. Fast-dLLM v2: 16,51 GiB asignados, **21,75 GiB reservados** (justo); Qwen: 16,23 / 17,04 GiB. Batch global: 16.
- **Chequeo (d), 16 ítems de MGSM piloto en español, τ = 0,9:** batch 16 vs 1 idénticos en 2/16 con caché de sub-bloque y **también 2/16 sin caché**. `[hipótesis]` la causa principal sería la numérica de bf16 que depende del batch, no el refresco compartido de la caché.
- **`bench.py run` → `score --metric broken_words@2` → `rows`** con salidas reales en MGSM, IFEval y FLORES+ (k = 4, batch 16, 100 ítems piloto cada uno): todo exit 0. Tiempo por batch de 16 a k = 4: MGSM ~26 s, IFEval ~80 s, FLORES+ ~6 s. `table37.py power` no se pudo ensayar: necesita las celdas k = 1 y k = 4 y la prueba solo tenía k = 4.
- **`bench.py plan` de `cp0-pilot-flores.yaml`:** valida ("no problems").
- **Lanzador:** `claude` CLI 2.1.319 instalado; identidad de git configurada; `test_worker_scripts.py` + `test_cp0_specs.py`: 42 passed en Linux. La API key quedó en `~/.config/dllm-worker/anthropic.env` (600), fuera del repo.
- **Canario de permisos** (`claude -p` con los permisos del worker, señuelos en vez de secretos, USD 0,33 en total): denegados el push, la escritura de `HUMAN_APPROVED`, leer `.env*` y el archivo de la key, `printenv` y `--basetemp`; permitidos leer el repo, escribir en `tables/`, `nvidia-smi`, `bench.py plan` y `job.sh` (también con prefijo `env`). Hallazgo: `CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1` exige bubblewrap + socat, fuerza el modo de permisos a default y mete cada comando en un sandbox; se dejó en 0 (commit 8b3b75a).
- **VM:** detenida, con `--max-run-duration` de 18 h y STOP.
