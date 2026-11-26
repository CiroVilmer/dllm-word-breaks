---
type: research
status: draft
created: 2026-11-26
updated: 2026-11-26
author: franco
written_by: claude-code
tags: [research, engineering-project, web, agents]
stage: both
related: ["[[2026-11-25-dllm-agent-server]]", "[[2026-11-26-simulated-users]]", "[[2026-10-20-trace-viewer-design]]"]
---

# Páginas de chat y de sesiones de agentes (proyecto de ingeniería, fase 2)

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]), escrita antes del código. Ninguna persona la revisó todavía. Diseño: `specs/engineering_project/2026-11-26-phase2-chat-and-agent-sessions-design.md`, aprobado por Franco el 2026-11-26.

## Pregunta

¿Cómo le mostramos al lector del entregable de la materia qué hicieron los agentes de las fases 3 a 5, con cada evento etiquetado por el concepto de agentic AI que muestra? ¿Y cómo se chatea con el servidor dLLM viendo el revelado, sin tocar el núcleo de decodificación?

## Qué existe (leído en el repo el 2026-11-26)

- **Visor de traces** (`web/src/components/viewer/RunViewer.tsx`). Recibe un `SampleBundle`, lo reproduce paso a paso con `TokenCanvas`, `Timeline` y `usePlayback`, y muestra las palabras rotas.
  - `/api/chat/requests/{rid}/bundle` devuelve el mismo `SampleBundle`, armado con `api.service.load_sample`.
  - Las corridas de chat viven en el chat store (`runs/chat/runs`), así que la ruta `/runs/...` no las abre.
- **API** (`api/app.py`, `create_app`). Las rutas de chat se montan solo si se pasa un `ChatService`, y ese servicio carga el modelo.
  - Esas rutas devuelven `dict` sin `response_model` (`serving/routes.py`) y no están en `web/openapi.json`.
  - `ServerStore` (`serving/store.py`) se puede leer sin escribir nada: `record`, `conversation`, `runs_dir`.
- **Sesiones en disco:**
  - agente (fase 4): `runs/agent-sessions/<stamp>-adhoc/` y `<stamp>-eval/<task>/`, con `transcript.jsonl`, `calls.jsonl` y `answer.md`, más `grades.json` en la carpeta del eval. Los eventos son `start`, `model_input`, `model_output`, `plan`, `tool_call`, `tool_result`, `guard` y `end`.
  - personas (fase 5): `runs/persona-sessions/<stamp>/`, con `personas.jsonl` (eventos `start`, `message`, `posted`, `reply`, `persona_end`, `warning`, `interrupt` y `end`), `run.json` y `load.json`.
  - `list_runs` salta las carpetas sin `manifest.json`, así que las sesiones no aparecen como corridas.
- **Web:** Next 16.4.2 y React 19.3. La documentación de esta versión está en `web/node_modules/next/dist/docs/`, que `web/AGENTS.md` pide leer, porque esta versión rompe APIs conocidas.
  - El cliente es `lib/api/client.ts`, con tipos generados.
  - Los tests son `node --test` sobre módulos puros.
  - La barra lateral tiene un lugar "Nuevo pedido · pronto" en "Laboratorio".
- **Entorno:** Node no estaba instalado en la máquina de Franco (WSL). Lo instalamos el 2026-11-26 con nvm (Node 22.23.5, pnpm 10.33.0 por corepack), con su aprobación. `pnpm test`, `lint` y `check:types` pasan en la base [medido].

## Reusar vs construir

- **Reusar:**
  - `RunViewer` y `SampleBundle`;
  - `load_sample` y `ServerStore` (solo lectura);
  - `check_run_id`;
  - los patrones de página del visor (`load`, `LoadFailure`, `Notice`).
- **Construir:**
  - la tabla de conceptos y su etiquetador (Python);
  - los lectores de sesiones y del chat store con sus rutas;
  - el tipado de las rutas de chat;
  - las páginas web: Agentes, Personas, Conceptos, Chat y una respuesta de chat.

## Fuentes externas

No hizo falta ninguna más allá de la documentación de Next que viene en el repo, que se lee al implementar. La lista de conceptos sale de la sección 3 del spec padre, que escribimos nosotros. [hipótesis] Coincide con el programa de la materia, pero no está verificado.

## Preguntas abiertas

- ¿Coincide la lista de conceptos con el programa de la materia? Franco la puede ajustar en una sola tabla.

## Resultado (2026-11-26)

Implementado en la rama `fs/feat-agent-pages`, según el plan `docs/plans/2026-11-26-engineering-phase2-chat-and-agent-pages.md`:
- en la API (`api/`): `concepts.py`, `sessions.py`, `session_routes.py` y `chat_store.py`, más los modelos de respuesta de las rutas de chat;
- en la web: las páginas `/chat`, `/chat/[cid]`, `/chat/requests/[rid]`, `/agents`, `/agents/[...id]`, `/personas`, `/personas/[id]` y `/concepts`.

[medido, en CPU] Las sesiones de las pruebas de humo son reales: las escribió el código de las fases 4 y 5 con modelos con guion. Con `serve.py` sin modelo y `pnpm start`, las 8 páginas de solo lectura responden 200 con el contenido esperado:
- la aprobación denegada, etiquetada como humano en el loop;
- el eval que aprobó;
- la carga del servidor;
- el canvas de una respuesta;
- el aviso de "no está en el chat store local".

[medido, en CPU] Contra la app real con el backend falso, un turno posteado a través del rewrite de Next queda en 202 mientras corre, después termina en ok y su bundle se abre en el visor.

Lo que no se probó:
- el JavaScript del formulario de chat en un navegador;
- un modelo real.

Ninguna persona lo revisó.
