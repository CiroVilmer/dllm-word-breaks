---
type: research
status: draft
created: 2026-10-20
updated: 2026-10-21
author: ciro
written_by: claude-code
tags: [research, web, trace, api, viewer]
stage: both
related: ["[[ADR-0012-trace-viewer-architecture]]", "[[ADR-0009-web-stack]]", "[[2026-10-19-harness-design]]", "[[2026-10-17-web-scaffold]]", "[[H-001-co-reveal-broken-words]]", "[[2026-10-20-ciro-session-harness-qwen3-viewer]]", "[[2026-10-20-ciro-trace-viewer-kickoff]]"]
---

# Diseño del trace viewer: Next.js + API local en Python

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Sin código todavía. La arquitectura la decidió Ciro el 2026-10-20 y queda propuesta como [[ADR-0012-trace-viewer-architecture]] (`proposed`). El resto de las recomendaciones de esta nota las escribió un agente y **ningún humano las revisó todavía**.

## Pregunta

Cómo construir un visualizador y comparador de trazas (etapa 1) y después un chat que corra un mismo pedido con varios planners (etapa 2), sobre el harness actual y la traza v0.

## Notas del vault y código existente consultados

- [[ADR-0009-web-stack]] (static export, sin backend; el modo en vivo quedaba diferido), [[2026-10-17-web-scaffold]], [[2026-10-19-harness-design]] §4 (esquema de traza v0), `web/AGENTS.md`, `web/next.config.ts` (`output: "export"`), `web/package.json` (Next 16.4.2, React 19.3.0, Tailwind 4).
- Código: `src/dllm_planners/trace/{manifest,sample,io}.py`, `runner.py`, `scripts/run.py` (`PROFILES`, validación de flags, `encode_prompt`), `decoding/planners/planner.py` (`build_planner`), `decoding/records.py` (`StepRecord`).
- Traza real inspeccionada (local, gitignored): `runs/20261021-002425-qwen3-0.6b-mdlm-topk-steps128/` (Qwen3-0.6B MDLM, fp16, RTX 2060, `top-k-schedule`, 128 pasos, bloques de 32). También `runs/20261020-010222-fast-dllm-v2-1.5b-threshold-0.9/` para ver roles `prefill`/`commit`.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| FastAPI, Lifespan Events | https://fastapi.tiangolo.com/advanced/events/ | Cargar un modelo de ML una vez antes de atender requests y liberarlo (incluida la GPU) después del `yield`; `startup`/`shutdown` están deprecados. |
| FastAPI, Concurrency and async | https://fastapi.tiangolo.com/async/ | Un endpoint con `def` corre en un threadpool externo; con `async def` corre en el event loop. |
| FastAPI, CORS | https://fastapi.tiangolo.com/tutorial/cors/ | `CORSMiddleware` con `allow_origins=["http://localhost:3000"]`; un origen es protocolo + dominio + puerto; con credenciales no se puede usar `*`. |
| FastAPI, Server-Sent Events | https://fastapi.tiangolo.com/tutorial/server-sent-events/ | `fastapi.sse.EventSourceResponse` con `yield`; "Added in FastAPI 0.135.0". |
| Python, asyncio sync primitives | https://docs.python.org/3/library/asyncio-sync.html | `asyncio.Lock`: mutex para tareas asyncio, "Not thread-safe". |
| Uvicorn settings | https://github.com/encode/uvicorn/blob/master/docs/settings.md | `--workers` por defecto 1 (o `$WEB_CONCURRENCY`); `--host` por defecto `127.0.0.1`, `--port` 8000. |
| uv, Running commands | https://docs.astral.sh/uv/concepts/projects/run/ | `uv run` sincroniza el entorno del proyecto antes de ejecutar. |
| Pydantic, JSON Schema | https://pydantic.dev/docs/validation/latest/concepts/json_schema/ | `model_json_schema()`, modos `validation`/`serialization`, Draft 2020-12 y OpenAPI 3.1; advierte que las tuplas de largo fijo no son válidas en OpenAPI. |
| openapi-typescript | https://openapi-ts.dev/introduction | OpenAPI 3.0/3.1 → tipos TS "runtime-free", CLI `npx openapi-typescript <schema> -o <file>.d.ts`. |
| json-schema-to-typescript | https://github.com/bcherny/json-schema-to-typescript | JSON Schema → TS; modelo interno draft 4; en 2020-12 ignora `prefixItems` (no genera tuplas). |
| Next.js, Static Exports | https://nextjs.org/docs/app/guides/static-exports | Con `output: 'export'` no hay rewrites, route handlers que lean el request, server actions, proxy, etc. |
| Next.js, Fetching Data | https://nextjs.org/docs/app/getting-started/fetching-data | Server Components con `fetch` async; Client Components con `use()` o SWR / React Query. |
| Next.js, rewrites | https://nextjs.org/docs/app/api-reference/config/next-config-js/rewrites | Los rewrites "act as a URL proxy" y admiten destino externo. |

## Objetivo

Etapa 1: ver una corrida de punta a punta y comparar corridas del mismo prompt con distintos planners, solo leyendo `runs/`. Etapa 2: un chat que lance un pedido con varios planners sobre un modelo ya cargado y lleve directo al comparador de esas trazas.

## Requisitos

Vistas (palabras de Ciro, 2026-10-20), para una corrida dada:

1. El prompt completo que entró al LLM, con tokens especiales y formato de chat.
2. Una timeline manejable de cada iteración, que muestre el estado actual de la oración con los últimos tokens revelados.
3. Debajo, la respuesta del LLM, que cambia según la iteración marcada en la timeline.
4. Comparable entre corridas del mismo prompt con distintos planners.
5. Tabla comparativa de toda la telemetría total entre esas corridas.

Además (sesiones anteriores): un **panel de decisión** por forward (candidatas, confianza contra el umbral, cuáles se eligieron y por qué (`why`), top-5 de cada candidata) y **resaltado de piezas co-reveladas de una misma palabra** (dato para [[H-001-co-reveal-broken-words]]).

Etapa 2 (chat): elegir modelo, planners y parámetros básicos (`steps`, `block_size`, `tau`/`k`, `max_new_tokens`, `dtype`, chat on/off); un envío corre con varios planners y al terminar abre el comparador de esas trazas.

## Huecos de la traza v0 y correcciones

Verificado contra la traza real `runs/20261021-002425-...` [medido: lectura de esa traza con stdlib `json`, n = 1 corrida]. Todas las correcciones son **campos nuevos opcionales** (append-only, como pide `ARCHITECTURE.md`); nada se reinterpreta.

| # | Hueco | Evidencia | Corrección propuesta |
|---|-------|-----------|----------------------|
| 1 | No hay prompt con formato de chat legible. `prompt_text` es el texto crudo del usuario, sin plantilla; `prompt_ids` tiene el prompt completo (22 ids, con `<|im_start|>`, `<think>`, `</think>`, etc.) pero sin piezas. | `prompt_text = "¿Por qué el cielo es azul?"`; `prompt_ids` incluye 151644, 151667, 151668. | En `result.json`: `prompt_rendered` (`decode(prompt_ids, skip_special_tokens=False)`), `prompt_pieces` (`convert_ids_to_tokens`) y `prompt_is_special` (bool por pieza). |
| 2 | El manifest no registra si se usó chat ni los kwargs de la plantilla (`enable_thinking=False` en Qwen3). Solo se infiere de los ids. | `manifest.dataset` tiene `prompt_ids` y nada más; `run.py` no guarda `--chat`. | `manifest.prompt = {chat, chat_template_kwargs, system}`. |
| 3 | Los ids de `steps.jsonl` (`tok`, `top_ids`) no tienen texto. `result.tokens` cubre solo la salida hasta el primer stop: 97 de las 128 posiciones reveladas; las 31 de la cola no tienen pieza. | 128 posiciones en `chosen`, 97 en `tokens`; 267 ids distintos entre `tok` y `top_ids`. | `id_pieces: {id: piece}` en `result.json` con todo id que aparezca en la muestra (267 entradas acá). Para trazas viejas, la API lo rellena cargando **solo el tokenizer** (sin pesos) en la revisión fijada. |
| 4 | No hay forma de agrupar corridas comparables. | Cada `run_id` es independiente. | Etapa 1: clave de grupo `(model.key, model.revision, sha256(prompt_ids))`, calculada por la API al leer (sirve para trazas viejas) y escrita como `prompt_sha256` en las nuevas. Etapa 2: `manifest.request = {id, index, n}` escrito por la API; `runs/` sigue plano. |
| 5 | `char_span`, `words_out` y `tokens_processed_per_fwd` están en el diseño (§4.2) pero no se implementaron. | Claves de `tokens[i]` y `totals` de la traza real. | Agregar `char_span` por token (sobre `output_text`) y `words_out` en `totals`. `char_span` evita mostrar piezas byte-level (`Ġci`) o UTF-8 partido como texto. |
| 6 | `block` en `steps.jsonl` es la posición absoluta de inicio del bloque (22), no un índice; el diseño §4.3 lo describía como int sin decir cuál. | `block = 22`, `win = [22, 54]` en el fwd 0. | Sin cambio de datos: documentarlo en el modelo de schema (campo `description`). |
| 7 | No hay `canvas_ids` final completo (con la cola cortada). | `result.output_ids` se corta en el primer stop. | Derivable de `steps` (se reconstruye igual); opcional `canvas_ids` si el cliente lo pide. |
| 8 | Métricas para la tabla comparativa que no están en `totals`: reveals forzados, confianza media, tokens de contenido sin `<|endoftext|>`, palabras rotas. | — | La API las **deriva** al leer (`summary`), sin escribirlas en la traza hasta que sus definiciones se asienten (la de palabra rota sigue abierta en [[H-001-co-reveal-broken-words]]). |

`schema_version` puede quedar en `trace/0` porque todo campo nuevo es opcional y el lector ya acepta el prefijo `trace/` (`io._check_schema`). Ver decisiones abiertas.

## Arquitectura

**Ubicación.** `src/dllm_planners/api/` (app FastAPI: `app.py` con `create_app(runs_dir, ...)`, rutas de lectura, enriquecimiento con tokenizer, gestor de modelo y cola de trabajos) y `scripts/serve.py` (entrada fina: `uvicorn.run(app, host="127.0.0.1", port=8000)`, un solo proceso). El modelo de schema vive en `src/dllm_planners/trace/schema.py`. La app Next.js sigue en `web/` y le habla a la API.

**Reutilización del harness.** La etapa 2 llama a `runner.run_and_write` en el mismo proceso. Hoy la lógica de perfiles (`PROFILES`, `validate_args`, `build_cli_planner`, `build_windows`, `encode_prompt`, `make_manifest`) vive en `scripts/run.py` y el paquete no puede importarla. Paso previo: moverla a un módulo del paquete (por ejemplo `dllm_planners/runs/profiles.py`) y dejar `run.py` como CLI fina. Test de paridad: mismos argumentos por CLI y por API producen el mismo manifest salvo `run_id`, `created_at` y `request`. [hipótesis: que la refactorización no cambie trazas; lo verifica ese test]

**Endpoints, etapa 1 (solo lectura, sin GPU):**

- `GET /api/health` → `{api_version, schema_version, gpu_available, loaded_model: str | null}`.
- `GET /api/runs?model=&group=` → `RunSummary[]`: `{run_id, created_at, model_key, planner_name, planner_params, regime, prompt_preview, group_key, request_id | null, totals, git_dirty}`.
- `GET /api/groups` → `{group_key, model_key, prompt_preview, run_ids[]}[]`.
- `GET /api/runs/{run_id}` → manifest.
- `GET /api/runs/{run_id}/samples/{sample_id}` → `SampleBundle = {manifest, result, steps[], id_pieces, prompt: {pieces, is_special, rendered}, summary}`.
- `GET /api/compare?run_ids=a,b,c` → filas de `totals` + `summary` por corrida, con la config que difiere entre ellas.
- `run_id` y `sample_id` se validan con regex y la ruta resuelta debe quedar dentro de `runs_dir` (sin path traversal).

**Endpoints, etapa 2 (GPU):**

- `GET /api/models` → modelos del registro con capacidades del perfil (`supports_steps`, `supports_blocks`, defaults) y si está cargado.
- `POST /api/requests` con `{model_key, prompt, chat, planners: [{count, tau?, k?, steps?}], block_size?, max_new_tokens, dtype, seed}` → `202 {request_id}`. Validación con las mismas reglas que la CLI.
- `GET /api/requests/{id}` → `{status: queued | loading | running | done | error, runs: [{planner, run_id, status}], error}`. Polling primero; SSE (`EventSourceResponse`) después, si hace falta.

**Next.js en `web/`.** Se quita `output: 'export'` de la app. Eso habilita rewrites [fuente: Next.js, Static Exports]: `/api/:path*` → `http://127.0.0.1:8000/api/:path*`, que actúan como proxy [fuente: Next.js, rewrites] y evitan CORS en desarrollo. Igual se configura `CORSMiddleware` con el origen explícito `http://localhost:3000` como respaldo [fuente: FastAPI, CORS]. El viewer es interactivo (timeline, selección), así que las vistas de corrida son Client Components que piden datos con `fetch` tipado; las listas pueden ser Server Components [fuente: Next.js, Fetching Data]. Sin librería de datos hasta que haga falta.

**Un comando en Windows.** Recomendado: `uv run python scripts/dev.py`, que lanza `scripts/serve.py` y `pnpm --dir web dev` como subprocesos (stdlib) y los cierra juntos. Alternativa: `concurrently` como devDependency de `web/` (dependencia nueva). [hipótesis: el cierre limpio de procesos hijos con Ctrl+C en Windows no está probado; es un riesgo] Mínimo garantizado: dos terminales documentadas en `web/AGENTS.md`.

**Serialización de trabajos en GPU.** Un solo proceso (`--workers` es 1 por defecto [fuente: Uvicorn settings]); si hubiera más, cada worker cargaría su propio modelo [hipótesis]. La decodificación es bloqueante (torch síncrono), así que no debe correr en el event loop [fuente: FastAPI, Concurrency]. Recomendación: un `ThreadPoolExecutor(max_workers=1)` dedicado a GPU, al que el event loop envía cada pedido: serializa por construcción y hace de cola FIFO. Un `asyncio.Lock` no alcanza solo, porque no es thread-safe [fuente: Python asyncio-sync] y el trabajo corre en otro hilo. Los planners de un pedido corren en secuencia dentro de ese único trabajo. Estado de pedidos en memoria (se pierde al reiniciar; las trazas no, porque están en disco).

**Modelo cargado y cambio de modelo (RTX 2060, 6 GB).** Un solo modelo residente. Por aritmética de parámetros en fp16, Qwen3-0.6B pesa ~1.2 GB y Fast-dLLM v2 1.5B ~3 GB de pesos [hipótesis: sin medir VRAM pico con activaciones]. Cambiar de modelo = descargar (soltar referencias, `gc.collect()`, `torch.cuda.empty_cache()`) y cargar el otro, dentro del mismo hilo de GPU. El `lifespan` deja preparado el gestor y libera la GPU al apagar [fuente: FastAPI, Lifespan]; **no carga pesos al arrancar**: la etapa 1 no usa GPU, y en la etapa 2 se carga a pedido. Así la API no retiene la GPU compartida sin necesidad.

## Contrato de tipos

**Recomendado: modelos pydantic v2 como fuente única → OpenAPI de FastAPI → `openapi-typescript` → tipos TS en `web/`.**

- `trace/schema.py` define `Manifest`, `StepRow`, `SampleResult`, `TokenRow`, `Totals` y los modelos de la API (`RunSummary`, `SampleBundle`, `RequestCreate`, ...). Los campos nuevos son opcionales.
- FastAPI usa esos modelos como `response_model`, así que el OpenAPI 3.1 sale de ellos [fuente: Pydantic, JSON Schema].
- `scripts/export_openapi.py` escribe `web/openapi.json` desde `create_app().openapi()` (sin servidor ni GPU). En `web/`: `pnpm gen:types` = `openapi-typescript openapi.json -o src/lib/api/schema.d.ts`. Ambos archivos se commitean.
- **Test que falla ante deriva:** (1) pytest regenera el OpenAPI en memoria y lo compara con `web/openapi.json` commiteado; (2) pytest corre una decodificación con el adapter falso, escribe una traza en `tmp_path` y la valida contra los modelos (escritor vs modelo); (3) en `web/`, un script `check:types` regenera `schema.d.ts` y falla si difiere.
- `win` (y cualquier tupla de largo fijo) se modela como `list[int]` con largo 2, porque las tuplas de largo fijo no son válidas en OpenAPI [fuente: Pydantic, JSON Schema].

Por qué no las otras: un JSON Schema escrito a mano + `json-schema-to-typescript` (lo que proponía [[2026-10-19-harness-design]] §4.6) deja un tercer artefacto a sincronizar a mano con el escritor de Python, usa un modelo interno draft 4 e ignora `prefixItems` [fuente: json-schema-to-typescript]. Con pydantic, el JSON Schema sale gratis (`model_json_schema()`) si alguna vez se necesita para el build estático. El escritor (`io.py`, `sample.py`) sigue escribiendo dicts en la etapa 1; pasar a construir los modelos queda para después.

## Estado y reconstrucción del canvas

**Recomendado: el cliente reconstruye el canvas en cada iteración; la API solo agrega lo que necesita el tokenizer.**

- Tamaños medidos: `steps.jsonl` de la traza Qwen3 pesa 403 151 B para 128 forwards (16.5 candidatas promedio por forward, línea más larga 5.7 KB) y 87 527 B con gzip; `result.json`, 20 482 B. La de Fast-dLLM v2: 107 480 B para 93 forwards, 24 937 B con gzip. [medido: esas dos trazas, n = 1 cada una]
- Un paquete de ~0.4 MB (o ~0.1 MB comprimido) por corrida se manda una vez; reconstruir el canvas es aplicar `chosen`/`tok` hasta el forward f (O(forwards × reveals)). Así mover la timeline no hace un request por paso. [hipótesis: que la UI responda bien con 3-4 corridas abiertas; se mide en la etapa 1]
- La API hace lo que el navegador no puede: piezas de ids (necesita el tokenizer), agrupación, métricas derivadas. Compresión gzip en la respuesta: pendiente de elegir middleware [no verificado].
- Riesgo de escala: el diseño estimaba ~3.6 MB de L2 para full diffusion con 256 pasos [hipótesis: estimación aritmética de [[2026-10-19-harness-design]] §4.4]. Si pasa, se agrega `?fwd_from=&fwd_to=` o un modo sin `top_ids`.

## Etapas y entregables

**Etapa 1 (viewer y comparador, solo lectura):**

0. Dirección visual con la referencia de Ciro; aprobación de [[ADR-0012-trace-viewer-architecture]] y de dependencias; actualizar reglas que asumen static export (`web/AGENTS.md`, README "Mapa del repo" y la línea del trace viewer en ambos README, `ARCHITECTURE.md`: el no-objetivo "No serving or API layer" y el invariante "no serving code").
1. `trace/schema.py` + exportación de OpenAPI + tipos TS + los tres tests de deriva.
2. Campos nuevos de la traza (tabla de huecos 1-5) en el escritor y `run.py`, con tests.
3. API de lectura (lista, grupos, bundle con relleno de piezas para trazas viejas, compare), tests con `runs_dir` temporal del adapter falso.
4. `web/`: quitar `output: 'export'`, rewrites, cliente tipado, lista de corridas y grupos.
5. Viewer de una corrida: prompt completo, timeline, canvas en la iteración con los últimos reveals, respuesta debajo, panel de decisión, resaltado de co-reveal por palabra.
6. Comparador: corridas del mismo grupo lado a lado y tabla de telemetría.

**Etapa 2 (chat):**

1. Mover perfiles de `run.py` al paquete, con test de paridad CLI.
2. Gestor de modelo + hilo de GPU + `POST/GET /api/requests`, probados con el adapter falso (sin GPU).
3. `manifest.request` y pedidos multi-planner.
4. UI de chat con progreso, que al terminar abre el comparador.
5. Smoke en GPU corrido por Ciro.

## Riesgos

- La GPU compartida (4090) queda retenida mientras la API tenga un modelo cargado: hace falta un `POST /api/models/unload` y descarga por inactividad.
- 6 GB: cambiar de modelo puede fragmentar memoria; si `empty_cache` no alcanza, reiniciar el proceso. [hipótesis]
- Deriva entre la CLI y la API si la lógica de perfiles no se mueve antes de la etapa 2.
- Windows: procesos hijos, rutas, encoding (las trazas son UTF-8; la consola por defecto no: imprimir la traza con el Python del sistema falló con `cp1252` hasta forzar `PYTHONIOENCODING=utf-8`). [medido: ese error, en esta sesión, n = 1]
- Piezas byte-level (`Ġ`, `Ċ`, UTF-8 partido entre tokens) mal mostradas si no se usa `char_span`/`id_pieces`.
- Seguridad: la API escucha solo en `127.0.0.1`, sin auth; no se expone en red.
- Para la conferencia, el build estático pasa a ser un artefacto aparte (más trabajo después).

## Decisiones abiertas (con default recomendado)

1. Dependencias: `fastapi` y `uvicorn` en un dependency group `api` de uv (pydantic viene con FastAPI); `openapi-typescript` como devDependency de `web/`. **Pendiente de aprobación** (AGENTS.md: "Ask first: adding a dependency").
2. Mecanismo de tipos: pydantic → OpenAPI → `openapi-typescript` (default).
3. `schema_version`: queda `trace/0` con campos opcionales (default) vs `trace/0.1`.
4. Reconstrucción del canvas en el cliente (default) vs en la API.
5. Clave de grupo: modelo + revisión + hash de `prompt_ids` (default); las diferencias de régimen se muestran en la tabla.
6. Alineación de timelines al comparar: por índice de forward (NFE es el eje de costo de la etapa 2) (default) vs por fracción revelada.
7. Carga de modelos: solo a pedido, nunca al arrancar (default).
8. Progreso: polling (default) vs SSE.
9. Lanzador único: `scripts/dev.py` con stdlib (default) vs `concurrently`.
10. Build estático para la conferencia: después, como subconjunto curado de trazas exportadas a JSON (fuera de alcance).

## Dirección visual (2026-10-21)

Referencia elegida por Ciro: captura de una UI de chat de IA oscura ("Zyricon", estilo Dribbble) con acentos violetas. Ciro pidió "visuales bien sofisticadas, con acentos violetas" y extrapolarla a los componentes del viewer. La referencia **fija el mundo visual**; lo que sigue es la extrapolación que propuso un agente, **sin revisión humana todavía**.

**Cómo está construida la referencia** (lectura de la imagen, no medición):

- Fondo casi negro berenjena con una nebulosa violeta difusa arriba a la izquierda y en el centro; los bordes se oscurecen.
- La barra lateral se apoya directo sobre el fondo. El área principal es un lienzo flotante con radio grande, relleno violeta translúcido y un borde de un pixel con luz baja.
- Jerarquía extrema: un solo objeto focal (el orbe brillante) y un titular grande; todo lo demás es texto chico y apagado.
- Controles: botones píldora "ghost" (borde fino, relleno translúcido, texto e ícono a la derecha). El único elemento saturado es la acción primaria (botón circular con gradiente violeta).
- Compositor grande con borde de acento violeta y un ícono de destello; barra de herramientas abajo con separadores.
- Tarjetas oscuras de muy bajo contraste: chip de ícono arriba a la izquierda, píldora de etiqueta arriba a la derecha, título y descripción en dos líneas.
- Tipografía grotesca geométrica limpia. Geist, que ya está en el scaffold, encaja; Geist Mono para ids, piezas y números.

**Modo:** Operate (el equipo de 4 lo usa a diario para investigar), con una vista apta para demo en la conferencia. La expresión nunca tapa el dato.

**Estrategia de color:** contenida. Neutros teñidos de violeta (mismo tono, distinta luminosidad en OKLCH) más un violeta de acento. Colores semánticos solo en datos: rampa de confianza en luminosidad del violeta, ámbar para reveals forzados, y hasta cuatro colores de corrida con igual L/C (violeta, cian, rosa, lima) para el comparador.

**Extrapolación por vista:**

| Referencia | Viewer |
|---|---|
| Barra lateral (Features / Workspaces) | Marca con orbe; "Nuevo pedido" (etapa 2); grupos de corridas (prompt + modelo) y sus corridas |
| Píldora de modelo arriba a la izquierda; Configuration / Export arriba a la derecha | Chips de la corrida: modelo, planner, régimen; a la derecha "Comparar" y "Manifest" |
| Orbe y titular (objeto focal) | **El canvas de tokens es el héroe**: la respuesta en la iteración elegida, en tipografía grande |
| Chips sobre el compositor | Prompt completo en mono, con tokens especiales como píldoras |
| Compositor (barra grande con borde de acento) | **Timeline**: pista de vidrio con un tick por forward (altura = cantidad revelada), botón play circular violeta como acción primaria, teclado ←/→ |
| Tres tarjetas abajo | Panel de decisión del forward: candidatas con barra de confianza y la línea del umbral, top-5 con piezas, `why` como etiqueta |
| — | Comparador: 2-4 canvases compactos sincronizados por índice de forward y una tabla de telemetría de vidrio con `tabular-nums`, mejor valor por fila en violeta |
| Pantalla de inicio del chat | Etapa 2, literal: orbe, titular, chips de planners (multi-selección) sobre el compositor; modelo y parámetros en popovers; tarjetas de corridas recientes abajo |

**Interacción firma: "desempañar".** Las posiciones enmascaradas son celdas de vidrio esmerilado vacías. Al avanzar el timeline, los tokens revelados en ese forward pasan de desenfocados a nítidos con un brillo violeta breve: la difusión como desempañado. Las piezas co-reveladas de una misma palabra se unen con un subrayado común (dato para [[H-001-co-reveal-broken-words]]). Al arrastrar el timeline no hay animación (el estado manda); se anima solo al dar un paso o en play. Con `prefers-reduced-motion`, solo opacidad.

**Cambio (2026-12-10, Lorenzo, sin revisión humana):** desde 1200 px de ancho, las tres tarjetas del panel de decisión van al costado del canvas en lugar de abajo, y el timeline se pega al borde inferior. Motivo y detalle: [[2026-12-10-stand-comparator-and-viewer]].

**Material y rendimiento** [fuente: research de esta sesión, ver abajo]:
- Nebulosa con `radial-gradient` apilados en un pseudo-elemento fijo, no con blobs desenfocados.
- Grano con un SVG `feTurbulence` chico.
- `backdrop-filter` solo en pocas superficies grandes (lienzo, timeline, popovers); las celdas y tarjetas usan relleno OKLCH translúcido y borde de un pixel.
- Fuentes: Josh Comeau, "backdrop-filter" (https://joshwcomeau.com/css/backdrop-filter); web.dev, "backdrop-filter" (https://web.dev/articles/backdrop-filter); Perfetto UI (https://perfetto.dev/docs/visualization/perfetto-ui), como modelo de timeline con teclado y panel de selección fijo.

**Dependencias aprobadas por Ciro (2026-10-21):** `fastapi`, `uvicorn`, `openapi-typescript`, `motion`, `@base-ui/react` ("todo lo que haga falta para un buen UX/UI").

**Riesgo:** un proyector lava los oscuros de bajo contraste. El texto debe pasar WCAG AA aunque el cromo sea tenue. [hipótesis: no probado en proyector]

## Preguntas abiertas

- Definición operativa de "palabra rota" para el resaltado y la tabla ([[H-001-co-reveal-broken-words]]).
- Middleware de compresión de respuestas y si el proxy de rewrites de Next deja pasar SSE sin buffer [no verificado].
- VRAM pico real de cada modelo en la 2060 con los regímenes de chat [no verificado].
