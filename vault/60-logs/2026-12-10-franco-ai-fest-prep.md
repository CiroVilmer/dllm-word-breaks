---
type: log
status: active
created: 2026-12-10
updated: 2026-12-10
author: franco
written_by: claude-code
tags: [log, engineering-project, web, demo, s004]
stage: both
branch: "main (merges de fs/feat-chat-like-ui, fs/feat-how-it-works, fs/fix-how-it-works-review, fs/feat-benchmarks-overview, fs/chore-walkthrough-cli-session, fs/fix-agent-reply-trim, fs/chore-walkthrough-rerecord); este log en fs/docs-vault-ai-fest-prep y fs/docs-vault-rerecord"
prompt: ""
related: ["[[engineering-project]]", "[[2026-12-09-how-it-works-page]]", "[[2026-12-09-benchmarks-overview]]", "[[2026-12-04-s004-demo-run]]"]
---

# 2026-12-10 Preparación del AI Fest: "Cómo funciona", Benchmarks y sesión con aprobación

> Sesión larga del 2026-12-09 al 2026-12-10 (Claude Code, con subagentes por tarea). Nada de esto fue revisado por una persona salvo donde se indica. Franco miró `/how-it-works` y `/benchmarks` en el navegador al cierre y los aprobó como presentación ("quedó muy bien"); eso no es revisión del código ni de las notas.

## Objetivo de la sesión

Preparar el proyecto de ingeniería para mostrarlo en el AI Fest desde la laptop de Franco: una página que explique el flujo agéntico con sesiones grabadas, la sección Benchmarks en formato paper y una sesión del agente con aprobación humana real.

## Qué se hizo

- Merge de `fs/feat-chat-like-ui` a main.
- Página `/how-it-works` ("Cómo funciona"): diseño ([[2026-12-09-how-it-works-page]]), plan de 10 tareas en `docs/plans/2026-12-09-how-it-works-page.md`, un subagente por tarea con revisión por tarea; merge a main (`c2d6111`).
- Revisión final de toda la rama: 8 hallazgos importantes y 4 menores (stand que arrancaba con la sesión excluida, textos que afirmaban una aprobación inexistente, modelos mal nombrados, revelación duplicada en personas, 500 con config rota, reintentos y reanudación del stand). Corregidos en `fs/fix-how-it-works-review`, re-revisión limpia, merge (`744a7ac`).
- Benchmarks en formato paper con fallback a los `report.json` commiteados ([[2026-12-09-benchmarks-overview]]); merge (`4dab004`). Next.js subido a 16.4.6 por el aviso de seguridad.
- Tarea 10: sesión del agente grabada en s004 (labo-18) el 2026-12-10 a las 01:00 UTC, `20261210T010003055036Z-eval/new-run-tau`, Qwen2.5-7B + Fast-dLLM v2 1.5B, `--free-generations 1 --approve-via cli`. Franco aprobó la segunda generación en su terminal. `configs/walkthrough.yaml` apunta a ella (`bc58b67`). Pesos y entorno copiados desde la laptop (s004 no tiene internet) y borrados al final.
- Errores de herramientas en la sesión del agente: causa en la traza (ver Hallazgos), plan `docs/plans/2026-12-10-agent-reply-trim.md`. El loop recorta cada respuesta antes de correrla (`trim_calls`: llamadas después de un `generate` en la misma respuesta, repeticiones exactas, lo que pasa del tope de 4) y lo registra en un solo evento `guard` con `trimmed`; el prompt pide llamar a `generate` sola y no repetir. `/how-it-works` muestra ese evento como un paso "Recorta la respuesta". Merge `5030ff4`.
- Regrabación en s004 (labo-20) a las 02:49 UTC con el loop nuevo, scripts en `~/s004-rerecord/` (fuera del repo): `20261210T024932718581Z-eval/new-run-tau`, Franco aprobó la segunda generación en su terminal. `configs/walkthrough.yaml` apunta a ella (`b5cfb30`). `/scratch/fsandri/dllm` de labo-20 borrado.
- Respaldo de `runs/s004/` y `runs/mcp-test/` en `~/backups/dllm-demo-runs-20261210-v2.tar.gz` (17 MB, con la sesión regrabada); Franco lo subió. El respaldo anterior se borró.

## Decisiones

- Aprobación por terminal en vez de web: la red del laboratorio bloquea todo camino entre el navegador de la laptop y s004 (ver Hallazgos). Franco eligió esta vía.
- El escenario del agente entra al loop del stand (`stand: true`) aunque la sesión no tiene evento `plan`: la aprobación humana es real y la nota del escenario dice que no hubo plan. Decisión de Claude; se revierte con una línea.
- La aprobación de los resultados de Benchmarks por Franco se registra del lado de ingeniería (`src/dllm_planners/api/approvals.yaml`), sin crear ni tocar `HUMAN_APPROVED` ni nada en `results/`.
- No se intentó esquivar el bloqueo de túneles del laboratorio (por ejemplo con un sshd propio): sería ir contra su política de red.

## Hallazgos

- Red de s004 `[medido: pruebas del 2026-12-09/10 desde la laptop]`: el gateway `labs004` rechaza `-L`, `-R` y `-J` ("administratively prohibited"); con portproxy y regla de firewall abierta en Windows, s004 no llega a la IP de VPN del cliente (timeout); s004 no tiene salida a internet. La máquina asignada (`labo-s004-13`) no respondía; el gateway alterna entre labo-18 y labo-20, cada una con su `/scratch`.
- Sesión del agente `[medido: runs/s004/agent-sessions/20261210T010003055036Z-eval, n = 1, sin revisión humana]`: evaluación pasó (`stop_reason: answered`, 3 turnos); aprobación registrada (`approve: cli`, `guard` con `approved: true`); dos generaciones (tau 0.9 y 1.0) con 1,0 kept tokens por reveal forward cada una; `get_trace_summary` funcionó (el error del 2026-12-04 ya no aparece); el agente inventó un id en el primer `compare` (404) y pidió unas 30 llamadas en un turno, frenadas por el límite de 4 por respuesta.
- Causa de los errores de la primera sesión `[medido: transcript.jsonl de 20261210T010003055036Z-eval]`: en el turno 1 el modelo pidió `compare` en la misma respuesta que los `generate`, antes de tener los ids, y los inventó; en el turno 2 entró en un bucle de repetición greedy hasta 1024 tokens (unas 30 llamadas, casi todas `budget_status`) y cada llamada de más quedó como error (34 de 39). La sesión del 2026-12-04 muestra el mismo patrón (15 errores).
- Sesión regrabada `[medido: runs/s004/agent-sessions/20261210T024932718581Z-eval, n = 1, sin revisión humana]`: 3 turnos, 3 llamadas (2 `generate`, 1 `compare` con los run ids reales), 0 errores, 0 recortes, evaluación pasó; sin evento `plan`. `[hipótesis]` El cambio de comportamiento puede venir del prompt nuevo o del azar del contexto; con n = 1 no se distingue.
- "No difference" entre tau 0.9 y 1.0 en esa sesión es una sola muestra por lado: exploratorio, nunca dato del paper. `[hipótesis]` En este prompt corto la confianza rara vez supera 0.9.

## Archivos y ramas tocados

- Rama: main (merges listados arriba); este log y el mapa en `fs/docs-vault-ai-fest-prep`.
- Commits: `7ed93df`, `c2d6111`, `df4b23a`, `744a7ac`, `4dab004`, `bc58b67`, `d2321a9`, `146e2e4`, `5030ff4`, `1ef4071`, `b5cfb30`.
- PR: ninguno.
- Notas: [[engineering-project]] (actualizado), este log.

## Problemas / bloqueos

- Aprobación por la web desde s004 imposible con la red actual; habría que pedir port forwarding a los administradores del laboratorio.
- labo-s004-18 conserva los pesos del 10-dic en `/scratch/fsandri/dllm`: el gateway asignó siempre labo-20 y Franco decidió no insistir.
- Falla preexistente en main, ajena a esto: `tests/unit/test_ft_diagnostics_script.py::test_clearing_folds_the_stem_case_where_the_filesystem_does` (depende del sistema de archivos de WSL).
- Nadie revisó el cambio del loop (`trim_calls`) ni la sesión regrabada.
- Se perdió tiempo probando vías de red antes de explicar que el bloqueo era el click de aprobación.

## Próximos pasos

- Comparar la lista de conceptos con el programa de la materia.
- 2026-12-11: elegir con Ciro las conversaciones de la demo del 2026-12-12 ([[2026-12-04-franco-demo-selection-and-review]]).
- 2026-12-11: revisión humana de todo el proyecto de ingeniería (código y notas), incluido el recorte de respuestas del loop.
- El stand tiene internet (dicho por Franco): no hace falta la prueba sin conexión.
