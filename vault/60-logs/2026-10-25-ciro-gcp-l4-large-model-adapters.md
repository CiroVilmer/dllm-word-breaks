---
type: log
status: active
created: 2026-10-25
updated: 2026-10-25
author: ciro
written_by: claude-code
tags: [log, gpu, cloud, gcp, adapter, dream, llada, fast-dllm-v2, viewer]
stage: both
branch: "main (cv/feat-large-model-adapters, cv/feat-dream-adapter, cv/feat-viewer-score, cv/docs-vault-runbooks)"
prompt: ""
related: ["[[2026-10-22-gcp-education-credits-gpu]]", "[[runbook-gcp-l4]]", "[[2026-10-24-large-model-adapters]]", "[[H-001-co-reveal-broken-words]]", "[[fast-dllm-v2]]", "[[llada-8b]]", "[[dream-7b]]", "[[open-questions]]"]
---

# 2026-10-22 a 2026-10-25 GPU L4 en Google Cloud y adapters de los tres modelos grandes

> Una sesión larga de Claude Code (22 al 25 de octubre). No consumió ningún prompt de relevo; el de [[2026-10-21-ciro-trace-viewer-review]] sigue `open`.

## Objetivo de la sesión

1. Evaluar si los créditos educativos de Google Cloud (50 USD por persona) sirven para correr modelos grandes con el harness, y dejarlo funcionando.
2. Sumar al harness los tres modelos grandes del set (Fast-dLLM v2 7B, LLaDA-8B-Instruct, Dream-7B-Instruct), con la misma vara que los adapters existentes: oráculo en CPU y paridad en GPU contra el sampler oficial.
3. Ver las corridas en el viewer y documentar todo.

## Qué se hizo

- **GCP.** Investigación de créditos, cuotas y precios: [[2026-10-22-gcp-education-credits-gpu]]. Ciro canjeó el cupón, creó el proyecto `dllm-planners`, pidió `GPUS_ALL_REGIONS = 1` (aprobado el mismo día) y creó la VM `dllm-research-l4` (us-central1-a, 1 L4, Spot, disco de 150 GB, imagen Deep Learning VM con CUDA 12.9). Runbook paso a paso: [[runbook-gcp-l4]].
- **Investigación de adapters** con tres subagentes de solo lectura (uno por modelo; un cuarto sobre datos en español se cortó a pedido de Ciro): [[2026-10-24-large-model-adapters]]. Plan: `docs/plans/2026-10-24-large-model-adapters.md` (Tasks 1 a 5).
- **Task 1, Fast-dLLM v2 7B:** entrada en el registro y un perfil compartido con el 1.5B (el código remoto, el tokenizer y la plantilla son byte-idénticos); el test de paridad toma el modelo de `DLLM_PARITY_MODEL`.
- **Task 2, LLaDA-8B-Instruct:** el adapter de Qwen3 MDLM se generalizó a `models/mdlm.py` (varios stop ids, ids suprimidos antes y después del argmax); `models/llada.py` con la supresión de EOS/EOT de Instruct activada por defecto; oráculo en CPU con la copia de dLLM (el código de LLaDA no tiene licencia y no se copia).
- **Tasks 3 y 4, Dream-7B-Instruct (PR #10, mergeado por Ciro):** cambios de contrato (pasos de decode sin reveal que igual se cuentan, `DecodeState.rng`, `StepView.score` y su campo opcional en la traza) y el adapter de Dream con muestreo, la regla `top-k-schedule-dream` y dos oráculos en CPU (copia textual del `generation_utils.py`, Apache-2.0, y el código remoto real con una config diminuta). Una revisión independiente (subagente) no encontró diferencias de paridad; sus cinco hallazgos de contrato se corrigieron antes del merge.
- **Viewer:** un subagente adaptó el panel de decisión para corridas con `score` (orden por puntaje, marca "muestreado", pasos sin revelados) y el encabezado con el muestreo. Mergeado a `main` (`b1dceae`, `fd5cce2`); Ciro abrió las corridas y "se ven y se entienden bien".
- **Corridas en la L4** (Ciro): paridad de los tres modelos y smokes de `run.py` en español, traídas a la laptop con `gcloud compute scp`.
- **Vault:** carpeta nueva `55-runbooks/` con los tres runbooks (antes en `50-maps/`).

## Decisiones

- Usar los créditos de GCP con una L4 de 24 GB como segunda GPU de cada integrante (Ciro, 2026-10-22). Motivo: misma VRAM y arquitectura que la 4090, bf16, unas 65-70 h por persona.
- Orden de los adapters: 7B → LLaDA → Dream (Ciro).
- Pasos sin reveal soportados en el loop, para que el NFE iguale al oficial (Ciro). Contrato compartido: fue por PR.
- RNG en el harness desde ya, para correr Dream con la receta de los autores (Ciro).
- LLaDA: supresión de EOS/EOT de Instruct activada por defecto (Ciro).
- Dream: `top_k=50` por defecto, porque es lo que aplica el sampler oficial llamado como en el README (hallazgo, abajo). Decisión del agente, registrada en la nota de research.
- LLaDA en `run.py` solo con repartos parejos de `steps` (lo que exige su `generate()` y donde coincide con el oráculo de dLLM). Decisión del agente.
- Runbooks en `55-runbooks/` (pedido de Ciro). Agrega una carpeta a la estructura de [[ADR-0006-vault-structure]]; no se escribió un ADR (queda propuesto, ver abajo).

## Hallazgos

- **Cuota de GPU:** en una cuenta educativa la cuota regional de L4 en us-central1 ya venía en 1 y solo hubo que pedir la global; se aprobó el mismo día [medido: n = 1 cuenta]. Faltan las otras tres.
- **Paridad en bf16 en la L4** [medido: corridas de Ciro, NVIDIA L4, bf16, tokens y NFE idénticos al sampler oficial]:
  - Fast-dLLM v2 7B: 15 de 15 (2026-10-24). Es la primera paridad en bf16 del proyecto; antes solo había en fp16 en la 2060.
  - LLaDA-8B-Instruct: 14 de 14 (2026-10-24).
  - Dream-7B-Instruct: 14 de 14, 585 s (2026-10-25), con muestreo (T 0,1, top-p 0,9) y dos semillas.
- **Dream y `top_k=50`:** llamado como en el README, `diffusion_generate` hereda `top_k=50` de la config del modelo (transformers 4.57.6), así que trunca a 50 tokens incluso con temperatura 0 [medido: test con el código real en una config diminuta]. Si es intencional o depende de la versión de transformers, `[hipótesis]`.
- **Tokens de fin:** LLaDA termina en `<|eot_id|>` y Dream en `<|endoftext|>` [medido: n = 2 smokes cada uno].
- **Tokenizer de Dream** lento, sin `offset_mapping` [medido: tokenizer real]; confirma la pregunta abierta sobre la frontera de palabra.
- **Español en las generaciones** (n = 2 prompts por modelo, bf16, sin métrica; la lectura es de Ciro y del agente, sin revisión de otra persona):
  - Fast-dLLM v2 7B (τ 0,9, varios tokens por paso): fluido, con palabras deformadas ("posesación", "Posación", "golaro", "goleroo", "separamiza") y duplicaciones ("equipo equipo", "estar estar").
  - LLaDA-8B-Instruct (un token por paso): palabras no españolas ("composto", "bandes", "nitreo") y contenido incorrecto.
  - Dream-7B-Instruct (casi un token por paso): fluido, con mezcla de idiomas ("carbono dioxide"), palabras inventadas ("refiriado"), oraciones repetidas.
  - Lo que se ve va en la dirección de [[H-001-co-reveal-broken-words]] (las palabras deformadas aparecen en el único modelo que revela varios tokens por paso), pero son modelos distintos y n muy chico: observación, no evidencia.
- **Corridas** (locales a la laptop de Ciro y a la VM, gitignored): `runs/20261024-202359-fast-dllm-v2-7b-threshold-0.9`, `runs/20261024-202533-fast-dllm-v2-7b-threshold-0.9`, `runs/20261024-204923-llada-8b-instruct-topk-steps128`, `runs/20261024-205340-llada-8b-instruct-topk-steps128`, `runs/20261025-203212-dream-7b-instruct-topk-steps128`, `runs/20261025-203340-dream-7b-instruct-topk-steps256`.
- **Sin revisión humana:** el diseño de los cambios de contrato (revisado por Ciro al mergear el PR, no por el resto del equipo), las notas de research, la lectura de las generaciones y la vista nueva del viewer.

## Archivos y ramas tocados

- Ramas: `cv/feat-large-model-adapters` (Tasks 1 y 2, mergeada a `main`), `cv/feat-dream-adapter` (PR #10, mergeado), `cv/feat-viewer-score` (mergeada), `cv/docs-vault-runbooks` (esta documentación).
- Commits en `main`: `10f47d4` … `fd5cce2` (19 commits; `git log 027c151..fd5cce2`).
- PR: #10 (Dream y contratos).
- Código nuevo: `src/dllm_planners/models/{mdlm,llada,dream}.py`, `decoding/planners/{count,schedules}.py` (`top-k-schedule-dream`), cambios en `decoding/{types,loop}.py`, `planners/{planner,grouping}.py`, `trace/schema.py`, `scripts/run.py`, `configs/models.yaml`, tests en `tests/{unit,integration,oracle,gpu,support}`, `web/src/{lib/trace,components/viewer}`.

## Problemas / bloqueos

- `gcloud compute scp` desde Windows entra con el usuario de Windows (`cirov`), no con el del SSH del navegador (`cvilmer`), y `pscp` no expande `~`: hay que usar `cvilmer@dllm-research-l4:/home/cvilmer/...`. Anotado en [[runbook-gcp-l4]].
- Pegar varios comandos con el instalador de uv adelante: su `exec $SHELL` descarta el resto.
- No se sabe si la VM es `g2-standard-4` o `g2-standard-8` (el runbook asume la 8). Ciro: confirmar.
- Faltan los números por caso de los tests de paridad (memoria pico, empates, pasos vacíos): no se copiaron.
- `.claude/worktrees/agent-a709a89581a1bdb1c/` quedó en disco tras el subagente del viewer; borrar a mano (el agente no tuvo permiso).
- Nadie vio el viewer nuevo más que Ciro; no hay capturas.

## Próximos pasos

- Control de H-001 con el 7B: mismo prompt del offside con `--tau 1.0` y comparar en el viewer si las piezas de las palabras rotas se revelaron juntas.
- Que los otros tres integrantes pidan su cuota de L4.
- Charlar con Ciro cómo seguir (Etapa 1: métricas de palabra rota, set de prompts, grouping rules distintas de `co-reveal`).
