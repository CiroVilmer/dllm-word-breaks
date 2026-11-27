---
type: research
status: draft
created: 2026-11-27
updated: 2026-11-27
author: franco
written_by: claude-code
tags: [research, engineering-project, serving, web, agents]
stage: both
related: ["[[2026-11-25-dllm-agent-server]]", "[[2026-11-25-agent-loop-local-model]]", "[[2026-11-26-chat-and-agent-pages]]", "[[ADR-0015-interactive-server-and-agent-tools]]"]
---

# Proyecto de ingeniería: lo que faltaba del spec inicial (streaming en vivo, aprobación desde la página, CIs en `compare`, menores de la web)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribe ANTES de tocar código y se enlaza desde el PR.

## Pregunta

Qué falta del spec `specs/engineering_project/2026-11-25-dllm-agent-server-design.md` que se pueda hacer sin GPU, y cómo hacerlo sin romper las invariantes del repo. Pedido de Franco, 2026-11-27: "seguí el spec inicial e intentá hacer lo que no estaba hecho, menos levantar los modelos grandes".

## Notas del vault y código existente consultados

- Notas: [[2026-11-25-dllm-agent-server]], [[2026-11-26-chat-and-agent-pages]], [[ADR-0015-interactive-server-and-agent-tools]] (`proposed`), invariantes de `ARCHITECTURE.md`.
- Spec: fase 1 "Streaming" (replay primero; el observador de pasos en vivo, pasivo y de solo lectura, "en su propio PR con revisión humana porque cambia un contrato compartido del núcleo"); fase 2 (G3, la página muestra el revelado en vivo); fase 3 (`compare` "paired summary with CIs from `analysis/`"); fase 4 (aprobación "CLI prompt or a page button").
- Código leído el 2026-11-27:
  - `decoding/loop.py` y `decoding/batch_loop.py`: los `StepRecord` solo se agregan con `steps.append(...)` (loop: L93, L230; batch: L287, L406, L658); ningún paso se modifica ni se borra después. Un observador que ve cada `append` ve la traza final, en orden.
  - `serving/backend.py`: `_run_batched` llama `decode_batch`, `_run_loop` llama `decode_one`; los pasos vuelven recién al final.
  - `serving/service.py` `events()`: manda keepalives mientras el pedido está pendiente y después el replay (`serving/events.py`). Los eventos `step` llevan ids de token, no piezas.
  - `web/src/components/chat/ChatView.tsx`: hace polling a `GET /requests/{rid}` cada 1 s sin abort ni tope, no retoma después de recargar y muestra el 409 crudo (menores diferidos del PR #35).
  - `agents/guards.py`: `cli_approval` es la única compuerta; `agents/client.py` ya habla HTTP con el servidor.
  - `agents/tools.py` `compare`: devuelve tasas agrupadas sin CIs; `analysis/aggregate.py` ya tiene `bootstrap_replicates` y `percentile_ci` (bootstrap por clúster).
  - `serve.py` no tiene modelo falso: `/chat` no se puede probar en un navegador sin GPU. Los tests usan `StubV2BatchModel` (`tests/support/stub_v2_batch.py`) y el loader de `tests/integration/serving/test_backend_stub.py`.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| transformers 4.57.6, `generation/streamers.py` (`BaseStreamer`, leído en el paquete instalado) | https://huggingface.co/docs/transformers/main/en/internal/generation_utils#transformers.TextStreamer | Precedente del patrón: `generate()` acepta un objeto pasivo con `put()`/`end()` que recibe tokens mientras se generan, sin cambiar la salida. |
| Next.js 16.4.2, guía "Streaming" (`node_modules/next/dist/docs/01-app/02-guides/streaming.md`, sección "What can affect streaming") | https://nextjs.org/docs/app/guides/streaming | Los proxies y la compresión pueden juntar los chunks; recomienda `X-Accel-Buffering: no` detrás de proxies. No dice si el rewrite de Next a otro origen bufferea un SSE: hay que probarlo. |
| MDN, Server-sent events / `EventSource` | https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events | Formato `event:`/`data:` ya usado en `format_sse`; `EventSource` reconecta solo, así que el cliente debe cerrarlo al recibir `done`/`error`. |

## Qué existe

- Reutilizar: el replay (`reveal_events`), el worker y el scheduler, `ApprovalGate` (`guards.py`), el cliente HTTP de los agentes, el bootstrap de `analysis/aggregate.py`, `RunViewer` para el replay final.
- Construir: el gancho del observador, el buffer de eventos en vivo por pedido, la cola de aprobaciones del servidor de chat, la vista en vivo de la web, un loader stub para `serve.py`.

## Enfoque elegido

1. **Observador de pasos (núcleo, revisión humana obligatoria).** Argumento opcional `on_step` en `decode()`, `decode_one()` y `decode_batch()`; se llama después de cada `steps.append` con el `StepRecord` (en batch, con el índice de fila de entrada). Es pasivo: no recibe el estado mutable, su valor de retorno se ignora y una excepción del observador se registra una vez y lo apaga, sin cortar la decodificación. Tests: misma salida y mismos pasos con y sin observador; el observador ve exactamente `result.steps` en orden; un observador que falla no cambia el resultado. Alternativa descartada: correr el decode en un proceso aparte y leer la traza parcial del disco (la traza se escribe al final).
2. **Streaming en vivo en el servidor.** El worker le pasa al backend un observador que convierte cada paso con reveals en un evento `step` (posiciones, tokens, piezas decodificadas por el tokenizer en Python, confianza, rol) y lo deja en un buffer por pedido. `events()` manda lo que haya en el buffer mientras el pedido corre y al terminar manda `done` (o `error`); si el pedido ya terminó, manda el replay de siempre. El evento `start` en vivo da `prompt_len` y `max_new_tokens`, porque `n_tokens` no se conoce antes de terminar. Las piezas también se agregan al replay (campo nuevo, el viejo no cambia de significado).
3. **Web, vista en vivo.** `/chat` abre un `EventSource` sobre `/api/chat/requests/{rid}/events` y dibuja un lienzo con las máscaras que se van llenando, coloreado por paso. Al `done` carga el bundle en `RunViewer` (palabras rotas marcadas, como hoy). Arregla los menores: se cierra al desmontar, tiene tope de tiempo, retoma un pedido pendiente después de recargar y traduce el 409. Si el rewrite de Next bufferea el SSE, el plan B es un route handler de Next que reenvía el stream.
4. **Aprobación desde la página (elegido por Franco, 2026-11-27: "botón vía chat server").** Las rutas de escritura van en el servidor de chat (`serving/`, que ya escribe; [[ADR-0015-interactive-server-and-agent-tools]] `proposed`), no en la API de solo lectura. El agente CLI con `--approve-via web` crea una solicitud (`POST /api/chat/approvals`), consulta su estado y la página `/agents` lista las pendientes con botones Aprobar/Rechazar. Falla cerrada: sin respuesta en el plazo, servidor caído o error, cuenta como rechazo. Las solicitudes se guardan en `<chat-dir>/approvals.jsonl` (dentro de la carpeta del servidor, como pide ADR-0015). Solo `127.0.0.1` y sin auth: cualquiera con acceso a la máquina puede aprobar `[hipótesis: aceptable para una herramienta local, igual que el resto de la API]`.
5. **`compare` con CIs.** Bootstrap por clúster (cada pedido es una unidad) por lado, con `bootstrap_replicates`/`percentile_ci`, y CI de la diferencia b − a con remuestreo independiente por lado (los lados no están pareados). Se dice explícitamente que no es pareado y que es exploratorio.
6. **`serve.py --chat-stub`.** Un loader de CPU sin pesos (el stub del loop batched) para probar `/chat` en el navegador; el texto es basura y la página lo dice. Mueve el stub de `tests/support/` a `src/` para que lo use el script.
7. **Otros menores de la web (PR #35).** Sesión con symlink listada pero con detalle 404; una fila de nota mal formada da 500 en toda la lista.

## Preguntas abiertas

- ¿El rewrite de Next 16.4.2 deja pasar el SSE sin juntar chunks? Se prueba con `--chat-stub`.
- El observador cambia un contrato compartido del núcleo: necesita revisión humana antes de mergear (spec, fase 1).
- ¿Hace falta mostrar en la página la aprobación también para las personas? Hoy las personas no tienen compuerta.

## Corrección (Franco, 2026-11-27)

"No había que modificar nada del research project." La primera versión agregaba un observador de pasos (`on_step`) a `decoding/loop.py`, `decoding/batch_loop.py` y `runner.py`, movía el stub de `tests/support/` a `src/`, y `ruff format` había reformateado de paso `data/benchmarks.py` y `tests/unit/test_table37.py`. Todo eso se revirtió a `main` (nunca llegó a `main`: estaba solo en la rama del PR #36). Decisión de Franco: sin el observador no hay revelado en vivo; la página anima la respuesta terminada paso a paso a partir de su traza guardada (replay). Los puntos 1 y 2 del enfoque quedan descartados, y el 3 cambia: polling y animación del replay en vez de SSE en vivo. Regla para lo que sigue: el proyecto de ingeniería solo toca `serving/`, `agents/`, `api/` de sesiones y chat, sus scripts, sus tests y las páginas nuevas de `web/`; ni los loops, ni el visor, ni `tests/support/` de investigación.

## Resultado

Construido en la rama `fs/feat-engineering-spec-followups` (2026-11-27), solo en CPU. Nada corrió en GPU ni con un modelo real; ningún humano lo revisó.

- Web: el chat hace polling con los arreglos de los menores del PR #35 (abort al desmontar, tope de 15 min, retoma después de recargar, mensaje para el 409). Al terminar, anima la respuesta paso a paso desde el bundle (`web/src/lib/chat/live.ts`, `replayEvents`, con tests de node, sobre `TokenCanvas` sin modificarlo) y debajo muestra `RunViewer`. El JavaScript no corrió en un navegador real (en esta máquina no hay ninguno headless).
- Aprobación desde la página: `serving/approvals.py` + `/api/chat/approvals*` + `agents/guards.py` `web_approval` + `scripts/agent.py --approve-via web` + `ApprovalsPanel` en `/agents`. Falla cerrada (rechazo, vencimiento, servidor caído o error = no). Test de punta a punta con una "persona" que aprueba por HTTP `[medido: tests/unit/test_agent_script.py::test_approve_via_web_waits_for_the_page]`.
- `compare`: CIs del 95% por bootstrap percentil, con cada generación como unidad y los lados remuestreados de forma independiente.
- `serve.py --chat-stub`: una copia del stub batched en `serving/stub_model.py` (el original de `tests/support/` queda igual).
- Menores de sesiones del PR #35: los symlinks que salen de la raíz ya no aparecen en la lista; un valor mal tipado se lee como desconocido en vez de dar 500.
