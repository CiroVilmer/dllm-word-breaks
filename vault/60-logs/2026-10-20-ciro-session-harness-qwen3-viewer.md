---
type: log
status: draft
created: 2026-10-20
updated: 2026-10-20
author: ciro
written_by: claude-code
tags: [log, harness, qwen3-mdlm, parity, block-size, web, viewer, adr]
stage: both
branch: "cv/docs-viewer-plan"
prompt: "[[2026-10-20-ciro-trace-viewer-kickoff]]"
related: ["[[2026-10-20-trace-viewer-design]]", "[[ADR-0012-trace-viewer-architecture]]", "[[ADR-0009-web-stack]]", "[[2026-10-20-qwen3-mdlm-adapter]]", "[[2026-10-20-ciro-qwen3-mdlm-gpu-parity]]", "[[2026-10-20-ciro-qwen3-mdlm-blocks]]", "[[qwen3-0.6b-mdlm]]"]
---

# 2026-10-20 Sesión: adapter de Qwen3 MDLM, bloques, paridad en GPU y plan del trace viewer

> Log de la sesión completa. Los detalles y números de las partes de Qwen3 están en sus logs propios (enlazados); acá va solo el arco. El plan del viewer lo redactó un agente y ningún humano lo revisó todavía, salvo las decisiones de arquitectura que tomó Ciro.

## Objetivo de la sesión

Agregar Qwen3-0.6B MDLM al harness con paridad contra el sampler oficial, entender sus respuestas cortas y dejar planificado el trace viewer.

## Qué se hizo

- Plan del adapter de Qwen3 (`4e5f576`) y nota de research [[2026-10-20-qwen3-mdlm-adapter]] con las decisiones de Ciro (`861b23a`).
- Implementación: regla `top-k-schedule`, adapter, `StopPolicy` con `early_exit`, oráculo de CPU con copia textual del `MDLMSampler` de dLLM, perfiles de modelo en `run.py`, test de paridad en GPU (commits `0833a35` a `377d61f`).
- Paridad en GPU con bloque único y fix del `check_imports` (`c82ff41`): [[2026-10-20-ciro-qwen3-mdlm-gpu-parity]].
- Bloques semi-AR, `--block-size`, exploración de recetas y paridad en GPU con bloques (`2115b4c` a `2a84e26`): [[2026-10-20-ciro-qwen3-mdlm-blocks]].
- Fast-forward de la rama a `main` (HEAD `7453c21`). Suite de CPU: 768 tests pasan [medido: corrida reportada por Ciro; este agente no la volvió a correr].
- Planificación del trace viewer (rama `cv/docs-viewer-plan`, solo documentación): nota de diseño [[2026-10-20-trace-viewer-design]], propuesta [[ADR-0012-trace-viewer-architecture]] y prompt de arranque [[2026-10-20-ciro-trace-viewer-kickoff]]. Se inspeccionó una traza real (`runs/20261021-002425-qwen3-0.6b-mdlm-topk-steps128/`) para encontrar huecos de la traza v0.

## Decisiones

- Qwen3, decisiones de Ciro 1-4 (detalle en [[2026-10-20-qwen3-mdlm-adapter]]): (1) `stopped_by = "stop_token"` en Qwen3 significa "se generó un marcador de fin", no "paró antes"; (2) la regla se llama `top-k-schedule` (`ScheduledTopK`); (3) cada regla desempata como su oráculo oficial (`top-k`: índice más bajo; `top-k-schedule`: `torch.topk`); (4) `numpy` como dependencia de desarrollo.
- Default `--block-size 32` para `qwen3-0.6b-mdlm` en `run.py`: es la receta de chat de los autores; default local de la CLI, no ADR.
- Arquitectura del viewer: opción B (Next.js + API local FastAPI en este repo; el modelo queda cargado y el harness se llama directo; se deja el static export para la app). Motivo: hace viable la etapa 2, mantiene paridad con la CLI y la lógica de dominio en Python.
- Dos etapas: (1) viewer/comparador de solo lectura; (2) chat multi-planner que lleva al comparador.
- [[ADR-0012-trace-viewer-architecture]] queda `proposed`, reemplazando a [[ADR-0009-web-stack]] cuando se acepte. Ciro aprobó escribirlo.

## Hallazgos

- Huecos de la traza v0 para el viewer (prompt sin plantilla ni piezas, `chat` no registrado, ids sin texto en `steps.jsonl`, sin agrupación de corridas, `char_span`/`words_out` sin implementar): tabla en [[2026-10-20-trace-viewer-design]]. [medido: una traza, n = 1]
- Tamaño de `steps.jsonl`: 403 151 B para 128 forwards (87 527 B con gzip). [medido: ídem]

## Archivos y ramas tocados

- Rama: `cv/docs-viewer-plan` (desde `main` `7453c21`).
- Commits: el de esta planificación (`docs(vault): trace viewer design, ADR-0012 proposal and kickoff prompt`). El cambio local de Ciro en `2026-10-19-harness-design.md` no se commitea acá.
- PR: ninguno todavía.

## Problemas / bloqueos

- Dependencias nuevas (FastAPI, uvicorn, `openapi-typescript`) pendientes de aprobación.

## Próximos pasos

- Próxima sesión: empezar por la **referencia visual de Ciro** y acordar la dirección de diseño antes de cualquier código de UI ([[2026-10-20-ciro-trace-viewer-kickoff]]).
- Confirmar decisiones abiertas, aceptar o no ADR-0012 y actualizar las reglas que asumen static export.
- Plan de implementación y ejecución de la etapa 1.
