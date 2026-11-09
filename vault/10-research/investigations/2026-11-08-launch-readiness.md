---
type: research
status: draft
created: 2026-11-08
updated: 2026-11-08
author: ciro
written_by: claude-code
tags: [research, harness, launch-readiness, experiment-spec, issue-22, launcher, statistics, fertility, annotation]
stage: both
related: ["[[2026-11-07-harness-gaps-final-spec]]", "[[2026-11-07-batched-dllm-decoding]]", "[[2026-11-08-e3b-arms-pard-word-rule]]", "[[ADR-0014-e3b-arms-and-pard]]", "[[2026-11-08-ciro-harness-launch-readiness]]", "[[2026-11-08-ciro-launch-readiness]]"]
---

# Qué falta para lanzar el checkpoint 0 del worker (tier A)

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]) para el prompt [[2026-11-08-ciro-harness-launch-readiness]]. No se escribió código.
>
> **Método.** Seis subagentes de solo lectura (`general-purpose`) el 2026-11-08, uno por área del tier A, sobre `main` en `4c84bbd` (`origin/main` = `742526d`, solo difiere en el vault). El área 8 (ediciones a `prompt-final.md`) la armó el controlador. Línea de base: `uv run pytest -q` 2772 passed, 16 skipped, 88 deselected, 3 xfailed; `ruff` limpio [medido, esta sesión].
>
> **Sin revisión humana.** Las citas `archivo:línea` son `[fuente: leído por un subagente]` salvo que digan otra cosa. Los números de papers son de segunda mano (un subagente leyó el PDF el 2026-11-07; los de la Fig. 5 son lecturas del gráfico): el worker tiene que volver a leer el paper. Los números de sondeos con scripts fuera del repo son `[medido por subagente, script fuera del repo, sin revisión]`.

## Pregunta

Qué hay que construir o decidir para que el checkpoint 0 de `specs/comparison_experiment/worker/prompt-final.md` se pueda lanzar en la L4: launcher, specs, smoke y chequeo (d), estadística, tabla 35, planilla de anotación, ediciones al prompt y VM.

## (a) Launcher, wrapper y runbook

**Existe:** solo `prompt-final.md` en `specs/comparison_experiment/worker/`. El launcher del spec-writer (`specs/comparison_experiment/run.sh`) sirve de patrón: `claude -p`, `--allowedTools`, `--agents`, `--model claude-opus-5-5 --effort xhigh`, `--setting-sources project --strict-mcp-config` [fuente: run.sh:29-45, leído por mí].

**Confirmado:** `.claude/settings.json` no permite `uv run python *`, `git commit` ni `nvidia-smi`; en `-p` todo lo no permitido se niega, así que el worker no podría correr nada [fuente: settings.json:8-26, leído por mí]. El runbook `vault/55-runbooks/runbook-gcp-l4.md` está desactualizado (registro viejo, sin FLORES+/`HF_TOKEN`, sin diccionarios, sin `--max-run-duration`, sin auth del CLI).

**Diseño propuesto** `[hipótesis: sin probar]`:
- Archivos en `specs/comparison_experiment/worker/`: `run.sh` (launcher en la VM), `agent.json`, `settings.json` (permisos propios del worker, pasados con `--settings`, sin tocar `.claude/settings.json`), `job.sh`, `_job_inner.sh`, `ticker.sh`.
- Flags (verificados contra `claude --help` 2.1.319 [medido por subagente]): `-p --settings ... --setting-sources project --strict-mcp-config --agents ... --agent experiment-worker --model <pin> --effort <pin> --permission-mode dontAsk --session-id <uuid> --output-format stream-json --verbose`. `acceptEdits` dejaría al worker escribir `HUMAN_APPROVED`.
- `job.sh start <name> [--gpu] -- <cmd>` | `wait <name>|--any [--max S]` | `status` | `note` | `list`. Valida el comando contra una lista fija (`uv run python scripts/(bench|speed_ar|speed_dllm|check_env|batch_agreement|word_rule_agreement).py`, `uv run pytest -m gpu`) y rechaza `; && || | $( > <`. Lanza con `setsid nohup` (sobrevive a la muerte de `claude`). Escribe `RUNLOG.md` (START/END con código de salida) y archivos `exit` atómicos. `wait` vuelve antes de 14 min. `ticker.sh` (hijo del launcher) escribe `PROGRESS.md` cada 900 s, independiente del modelo.
- Gate: el launcher elige el primer checkpoint sin `DONE` y exige `HUMAN_APPROVED` del anterior; el agente lo vuelve a chequear. Las reglas `deny` sobre `Edit/Write` de `HUMAN_APPROVED` no son una barrera real (un script de Python podría crearlo): la barrera es el launcher.
- La allowlist de prefijos **no es una frontera de seguridad** [fuente: docs de permisos de Claude Code]: la barrera real contra `git push` son las credenciales (clon sin token de escritura). Transporte de resultados: `gcloud compute scp` o `git bundle`.
- GCP: `--max-run-duration` se puede poner en la VM existente (stop, `set-scheduling`, start); el reloj se reinicia en cada start, así que no limita el gasto acumulado [fuente: docs GCP limit-vm-runtime, leído por subagente]. Spot: STOP por defecto, sin reinicio automático tras preempción.
- Auth: `ANTHROPIC_API_KEY` gana sobre `CLAUDE_CODE_OAUTH_TOKEN` (`claude setup-token`). El intento 1 chocó con el límite de 5 h de la suscripción [fuente: specs/comparison_experiment/README.md:40].
- Tamaño: unas 650-800 líneas con tests (pytest que maneja bash con comandos stub).

## (b) Specs del checkpoint 0

- Pilotos, uno por benchmark (`configs/experiments/cp0-pilot-{mgsm,flores,ifeval}.yaml`): `fast-dllm-v2-7b`, `topk k: [1, 4]` y `threshold tau: [0.9]`, `engine: batched, batch: [16]`, sobre los archivos `-pilot` (50 es + 50 en, mismos 50 pares), topes 512 / 128 / 1280. `bench.py plan` pasa en MGSM e IFEval [medido por subagente]; FLORES falla solo porque `datasets/gated/` no está construido acá. Sin `limit` (en batch > 1 entra en el hash). Si la memoria falla: `batch: [8]` y nada más.
- **Idioma:** cada archivo tiene los dos idiomas y los batches canónicos los mezclan [medido por subagente, largo en caracteres]. Los specs de calidad quedan mezclados (el par es/en del bootstrap vive dentro del dataset); la selección por idioma hace falta solo en los scripts de velocidad (área c).
- **Chequeo de memoria:** es una invocación de `speed_dllm.py` / `speed_ar.py --memory-check`, no una corrida del bench. Necesita un spec sobre `datasets/ifeval-v1.jsonl` completo (1082 ítems), que `bench plan` cotiza en 67,6 h si alguien lo corriera por error.
- Specs posteriores: el formato ya soporta todas las celdas (borrador de 15 celdas planeado sin problemas [medido por subagente]). Falta la submuestra LLaDA 25 % (semilla 0).
- `reference_kind` no reconoce top-k con k = 1 (`metrics/broken_words.py:83`, leído por mí): el piloto no tiene referencia en `paired.csv` (estado `no_reference`, `analysis/paired.py:220`), pero `finalize` no falla. Tier B: la tabla 37 lee `items.csv`.

## (c) Smoke de latencia y chequeo (d)

1. **Idioma:** `select_items` reparte `--limit` por idioma en ronda (`bench/spec.py:449-469`), y `speed_dllm.py:156` / `speed_ar.py:175` no filtran. Propuesta: `select_speed_items(items, *, lang, limit, require_full_batch)` compartido, `--lang {es,en}` y `--require-full-batches` en los dos scripts, `lang` e `item_ids` en el encabezado del JSON. Los ids de los dos idiomas comparten número de par, así que los primeros 48 son los mismos pares `[hipótesis: hay que testearlo]`.
2. **Batch exacto:** `speed_ar` siempre sube la escalera 1, 2, 4… (`speed/ar.py:91-99`, `scripts/speed_ar.py:219-252`). Propuesta: `--batch N` excluyente con `--max-batch`. `speed_dllm --batch` ya es exacto.
3. **Ratio y rango de literatura:** no existe nada. Propuesta: `scripts/smoke_ratio.py literature|table|memory`. `literature` escribe el rango antes de medir y se niega a sobrescribir. `table` arma la tabla 40 y rechaza diferencias de idioma, ítems, tope, batch y lado. `memory` lee los dos JSON y elige el batch global para la tabla 43.
   - **Trampa de dirección:** el spec dice "dLLM/AR time ratio", la literatura da speedups (AR/dLLM, 2,54×), en tokens/s, en A100, con la regla de decodificación de la Fig. 1 sin decir [fuente: [[2026-11-07-harness-gaps-final-spec]] fila (d), de segunda mano]. El smoke mide tiempo para terminar los mismos ítems con parada natural en L4.
4. **Forwards por palabra:** el código guarda las dos definiciones. `row_active_fwd` es solo decode (la definición del spec, más "dentro del tope" y "no asentada"); `nfe_gen` es decode + commit (decisión de Ciro del 2026-11-07); el prefill va aparte (`decoding/batch_records.py:11-46`, `speed/dllm.py:318-339`). Inconsistencia: `tokens_per_forward` divide todos los tokens por `row_active_fwd`, mientras que `gen_forwards_per_word` usa decode + commit (`speed/dllm.py:74-77, 326`).
5. **Chequeo (d):** `agreement()` rechaza conjuntos de ítems distintos (`analysis/batch_agreement.py:113-127`), sin opción de intersección. Los JSON de velocidad no guardan el forward que reveló cada token (el camino cronometrado no graba pasos), así que hoy solo dan el índice del primer token distinto. Opción A: token + bloque + sub-bloque (agrega `prompt_lens`, gratis). Opción B: grabar `reveal_fwd` dentro del bucle cronometrado (toca el camino medido).
6. **Memoria:** falta `reached_cap` (hoy no se verifica que las salidas lleguen a 1280), falta afirmar `block_cache` en `memory_check` (`speed/dllm.py:344-414`), y nada registra que los dos modelos entren al mismo batch.

## (d) Estadística (tabla 37 y potencia)

1. `BOOT_SEED = 12345` (`analysis/contrasts.py:63`); el spec pide 0. Ojo: `test_chrf_bootstrap_replicates_equal_sacrebleu_paired_bootstrap` (`tests/unit/test_contrasts.py:284-308`) depende de ese default: hay que pasarle `seed=12345` explícito.
2. **Sin estratos:** hay un único sorteo combinado (`contrasts.py:497, 515`). Propuesta: `strata: Mapping[id, benchmark]` y `draw_sizes` en `bootstrap_contrast`, un generador por estrato y es/en con el mismo sorteo; con `strata=None` el resultado no cambia byte a byte.
3. **Sin driver combinado:** `contrast_rows` se niega a combinar benchmarks (`analysis/items.py:929-952`). Propuesta: `contrast_rows_pooled` + `analysis/table37.py` (CSV + fila markdown; solo la fila combinada lleva etiqueta). La tasa combinada ya es un cociente sobre la unión de ítems (100 × Σ rotas / Σ palabras, `contrasts.py:131-150`), así que IFEval y MGSM pesan más que FLORES por cantidad de palabras `[hipótesis sobre los pesos: medir en el piloto]`. τ 2,0: `items.csv` guarda solo el τ primario, hace falta un lector por τ.
4. **SDE:** `smallest_detectable_effect` (`contrasts.py:932-972`) no tiene quien la llame y escala con una sola √(n_piloto/n_total), lo que es incorrecto con estratos (cocientes 4,0 / 19,2 / 9,8). Propuesta: correr el bootstrap estratificado del piloto con `draw_sizes = {mgsm: 200, flores: 962, ifeval: 491}` y pasar el SE a la fórmula de §2.8 con `sde_from_se(se_full, n_tests, alpha, power)`. Salida `sde.csv` con m = 1, m = 5 y "No reach" (2,93 × SE).
5. **Corte de FLORES:** `broken_words@2` no corta en el salto de línea (`items.py:41-42` lo dice; `metrics/broken_words_v2.py` solo usa `cut_at_stop`), y spec §2.6 sí lo pide. `scoring/flores.py:47-52` corta antes de quitar el blanco inicial (OD-74), así que "\nHola" queda vacía. Propuesta: un helper de corte compartido por chrF++ y `broken_words@2`, y subir `WORDS_STAMP`. Tiene que entrar antes de puntuar el piloto de FLORES.
6. `decide()` pone Yes/Reverse antes que No (`contrasts.py:822-823`), contra el prompt y el prereg §2.2. Arreglarlo es chico y conviene meterlo en el tier A.

## (e) Tabla 35 (fertilidad)

- **Construir, no mergear** `origin/fs/exp-fertility` (Franco, 2026-10-21): usa el tarball de FLORES-200 (no FLORES+), el tokenizer del 1.5B, y edita `words.py` de forma incompatible con el `scheme` de `main`. Sí reproduce LLaDA 1,771 / 1,073 tokens por palabra y 49,1 % / 5,4 % de palabras multi-token [medido por Franco, sin revisión].
- Ya existe todo lo necesario: `WordMap.from_offsets(..., "letters")`, FLORES+ en el caché de HF (rev. `1147e2dc`, 1012 líneas por idioma) y los dos tokenizers.
- Sondeo [medido por subagente, script fuera del repo, sin revisión]: palabras multi-token es/en con Qwen2.5 33,4 % / 5,9 %, con LLaDA 49,1 % / 5,4 %.
- Ambigüedad: con "tokens por palabra" contando todos los tokens da LLaDA es/en 1,938 / 1,251; contando solo los tokens asignados a una palabra da 1,771 / 1,073.
- Propuesta: `tokenization/fertility.py` + `scripts/fertility.py` + tests, unas 260 líneas.

## (f) Planilla de anotación (tabla 36)

- `export_annotation_v2` (`analysis/broken_words_v2.py:239`) saca una planilla por spec y por idioma, repartida por (modelo, setting, semilla). Con eso los tres benchmarks colapsan, un pool corto se trunca en silencio, no hay columna del segundo etiquetador y nada lee `human_labels/`.
- Propuesta: `scripts/annotation_sheet.py --specs a b c --lang es|en`, con celda de muestreo (experimento, modelo, setting, semilla), semilla 0 y τ 1,5. Saca 100 marcadas + 50 sin marcar multi-token; 50 marcadas + las 50 sin marcar van a un archivo ciego aparte para el segundo etiquetador. Lleva líneas `SHORTFALL` aunque falte 0, un complemento append-only desde k = 8 en el checkpoint 1, y un lector de la tabla 36 con recall "not estimated".

## (g) Ediciones a `prompt-final.md`

Borrador del controlador, sin aplicar: L23 (`is_predicted_word_start` → R3 en `tokenization/predicted_words.py`), L24 (`decoding/batch_loop.py` + `models/fast_dllm_v2_batch.py`), L28 (`predicted_words.py` + ADR-0014), L29 (agregar `tests/support/official_v2_batch.py`), L38 (renderers: tier B), L87 (forwards por palabra), keep/drop, chequeo (a) + test GPU planner vs vectorizado, chequeo (d) sobre 48, chequeo R3 con ruido (`word_rule_agreement.py`) en el paso 5, nombres de los specs, launcher y `job.sh`.

## Reusar o construir, y orden `[hipótesis: propuesta, sin revisión humana]`

Para paralelizar sin chocar, cada archivo tiene un solo dueño:

| Stream | Contenido | Archivos | Choca con |
|---|---|---|---|
| A | launcher, `job.sh`, ticker, runbook | `specs/comparison_experiment/worker/*`, runbook | nada |
| B | specs cp0 | `configs/experiments/cp0-*.yaml`, test | depende del nombre de los datasets |
| C | smoke + (d) + memoria | `speed/*`, `scripts/speed_*.py`, `analysis/batch_agreement.py`, `scripts/smoke_ratio.py` | dueño único de `--lang` |
| D1 | semilla, estratos, SDE, `decide()` | `analysis/contrasts.py`, `analysis/table37.py`, `items.py` (`contrast_rows_pooled`) | D2 por `items.py` |
| D2 | corte de FLORES (OD-74) | `scoring/flores.py`, `metrics/words.py`, `metrics/broken_words_v2.py` | F por `broken_words_v2` (analysis) |
| E | tabla 35 | `tokenization/fertility.py`, `scripts/fertility.py` | nada |
| F | planilla + lector de la tabla 36 | `scripts/annotation_sheet.py`, `analysis/broken_words_v2.py`, `analysis/validation.py` | D2 (solo lectura) |

## Preguntas abiertas

- Todas las decisiones de la sesión [[2026-11-08-ciro-launch-readiness]] (se le preguntan a Ciro en un solo mensaje).
- Acuerdo real entre batch 16 y batch 1 a τ = 0,9 en GPU: se mide con el chequeo (d).
- Si `setsid` saca el job del árbol que mata Claude Code al recibir SIGTERM `[hipótesis: testear]`.
- Si las reglas de `--settings` y del proyecto se combinan como dicen los docs `[hipótesis: probar con un dry run]`.

## Fuentes externas

| Fuente | URL | Qué aporta |
|---|---|---|
| Claude Code headless y permisos | https://docs.anthropic.com/en/docs/claude-code/ (headless, settings, iam/permissions) | sintaxis de reglas, `dontAsk`, auth en `-p` |
| GCP limit VM runtime | https://cloud.google.com/compute/docs/instances/limit-vm-runtime | `--max-run-duration`, reloj por start |
| GCP Spot VMs | https://cloud.google.com/compute/docs/instances/spot | preempción, STOP, sin reinicio automático |
| Fast-dLLM v2 | arXiv 2509.26328 (Fig. 1, Fig. 5) | rango de literatura, de segunda mano |
