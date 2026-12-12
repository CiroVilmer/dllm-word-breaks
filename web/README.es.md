# Visor de dLLMs y laboratorio de agentes

[English](README.md) · **Español**

Una app local para **ver cómo escribe un modelo de difusión**: en cada pasada por la red, qué posiciones revela y por qué. Encima, un **laboratorio agéntico**: un servidor de chat sobre ese modelo, un agente y usuarios simulados que lo usan, y herramientas expuestas por MCP. Todo queda grabado para repetirlo paso a paso.

Es parte de [`dllm-planners`](../README.md), el proyecto de investigación de UDESA sobre planners de dLLMs en español. El laboratorio agéntico es el entregable de la materia de IA agéntica.

![El visor de una corrida en la pasada 41 de 117: el texto revelado hasta ahí, con piezas de palabra subrayadas; las posiciones que faltan como celdas vacías; y, a la derecha, las candidatas con su confianza contra τ = 0,90, el top-5 y el motivo del revelado.](docs/screenshots/run-viewer.jpg)

<sub>El visor en la pasada 41 de 117: qué se reveló y, a la derecha, por qué el planner lo reveló.</sub>

**Contenido:** [La idea](#la-idea) · [Funcionalidades](#funcionalidades) · [Cómo está armado](#cómo-está-armado) · [Puesta en marcha](#puesta-en-marcha) · [Dónde se guarda cada cosa](#dónde-se-guarda-cada-cosa) · [Qué se probó y qué falta](#qué-se-probó-y-qué-falta) · [Desarrollo](#desarrollo) · [Problemas comunes](#problemas-comunes)

## La idea

Un modelo autorregresivo escribe un token detrás de otro. Un **modelo de difusión enmascarado** (dLLM, como Fast-dLLM v2 o LLaDA) arranca con las posiciones de la respuesta tapadas y, en cada pasada por la red (*forward pass*), revela algunas. Fast-dLLM v2 lo hace por bloques de 32 posiciones. Cuáles y cuántas revela lo decide el **planner**: de a una, de a *k*, o todas las que superan un umbral de confianza τ.

Revelar más posiciones por pasada ahorra pasadas, pero puede costar calidad. En español muchas palabras ocupan varios tokens: un 33 % con el tokenizer de Fast-dLLM v2, contra un 6 % en inglés [medido en FLORES+: [tabla 35](../results/comparison-final/checkpoint-0/tables/35.csv)]. Una pregunta del proyecto es si revelar juntas varias piezas de la misma palabra la rompe ([H-001](../vault/20-hypotheses/H-001-co-reveal-broken-words.md), hipótesis en borrador).

Para estudiar eso hay que ver la decisión, no solo el texto final. La app muestra, en cada pasada, qué se reveló, con qué confianza, contra qué umbral y por qué, y pone planners lado a lado.

Sobre esa base, el proyecto de ingeniería pone al dLLM detrás de un servidor y le da usuarios: usuarios simulados (personas) que chatean, un agente que investiga con herramientas y cualquier cliente MCP, como Claude Code. Todo queda grabado y la web lo repite paso a paso.

| Parte | Páginas | Para qué sirve |
|---|---|---|
| Visor de investigación | Corridas, Comparar, Benchmarks | Inspeccionar las corridas del harness y los resultados de los experimentos |
| Laboratorio agéntico | Cómo funciona, Chat, Agentes, Personas, Conceptos | Chatear con el dLLM y repetir sesiones de agentes y de usuarios simulados |

## Funcionalidades

### Cómo funciona (`/how-it-works`)

Repite tres sesiones grabadas sobre el diagrama del sistema:
- un **agente con aprobación humana**;
- un **chat con personas**;
- **Claude por MCP**.

Cada paso marca quién habla con quién, qué herramienta se usa y qué concepto de IA agéntica aparece. Las respuestas del dLLM se revelan pasada por pasada. Las escenas se configuran en `configs/walkthrough.yaml`. Con `?auto=1` la página corre en loop, como modo exposición para un stand.

![«Cómo funciona», paso 3 de 9 de la escena del agente: el diagrama resalta el camino de las herramientas al dLLM y, a la derecha, la tarea del agente, su llamada a generate y la respuesta del dLLM revelándose en la pasada 68.](docs/screenshots/how-it-works.jpg)

### Corridas y visor de una corrida (`/`, `/runs/<run>/<muestra>`)

La tabla de corridas tiene buscador y filtros por modelo y planner, más NFE (pasadas), tokens, NFE por token y tiempo. El visor es la captura de arriba de todo:
- el lienzo de tokens en la pasada elegida, donde las posiciones tapadas son celdas vacías y las piezas de una palabra reveladas juntas quedan subrayadas;
- al costado, el panel de decisión: las candidatas con su confianza contra τ, el top-5 y el motivo de cada revelado.

Se maneja con ← → Inicio Fin Espacio.

### Comparar (`/compare`)

Lista las preguntas que tienen dos o más corridas y abre una columna por planner, sobre un timeline compartido. Abajo hay una tabla de telemetría: NFE, pasadas por token, tiempo y tokens. Una etiqueta avisa qué difiere entre las corridas, por ejemplo la regla de conteo o el régimen.

También se pueden comparar corridas de un mismo modelo base: el base, sus adapters LoRA y su modo AR. Cuando los modelos difieren, la etiqueta de cada columna empieza con la clave del modelo. `?sample=<id>` abre cualquier muestra que las corridas compartan. En Benchmarks, la página de un ítem enlaza acá con "Comparar en el tiempo" (hasta las primeras cuatro celdas con salida).

![Comparación de PARD τ = 0,7 contra τ = 0,9 en la misma pregunta, en la pasada 71. En la columna de τ = 0,7 aparece «¡Poraro!» subrayada: una palabra rota cuyas piezas se revelaron juntas.](docs/screenshots/compare.jpg)

### Benchmarks (`/benchmarks`)

Muestra los resultados de los tres experimentos del proyecto con formato de paper: figuras y tablas numeradas, intervalos de 95 % y la fuente de cada número al pie.
- Cada experimento tiene su página («estudios») con una vista por checkpoint.
- Además hay una página por spec del bench (`/benchmarks/<exp>`) y una vista de cada ítem del dataset en todas las celdas.
- Las métricas se marcan como provisorias.
- Las aprobaciones humanas que se muestran vienen de `src/dllm_planners/api/approvals.yaml` y de los archivos `HUMAN_APPROVED`.

![Benchmarks: la tarjeta del experimento 1 con su pregunta, su configuración, los checkpoints aprobados y la figura 1, calidad según cuántos tokens se revelan por pasada.](docs/screenshots/benchmarks.jpg)

### Chat (`/chat`)

Sirve para chatear con el dLLM y elegir el planner de cada pedido: planner, τ o k, agrupamiento, tope de tokens y semilla. Cada respuesta tiene «Ver cómo se generó», que la repite pasada por pasada, y un enlace al visor completo. Las conversaciones guardadas se agrupan por planner, con estadísticas por planner. Sin modelo cargado la página queda en solo lectura.

### Agentes (`/agents`)

Lista las sesiones del agente propio con cómo terminaron y su evaluación. Cada sesión muestra:
- la tarea;
- cada llamada a herramienta y su resultado;
- los tokens y la respuesta final;
- los conceptos de IA agéntica de cada evento.

El panel de aprobaciones es el «humano en el loop»: las generaciones fuera de la cuota gratis esperan acá si el agente corre con `--approve-via web` y hay servidor de chat.

![Una sesión del agente: la evaluación (conclusión, trazabilidad y presupuesto), la respuesta final y la lista de eventos con sus conceptos. Hay dos llamadas a generate, y la segunda tiene su aprobación humana.](docs/screenshots/agent-session.jpg)

### Personas (`/personas`)

Muestra las corridas de usuarios simulados con sus números: personas, rondas, respuestas y cuántas tienen marcas de los detectores. Cada conversación se repite como chat, a velocidades de 0,5× a 8×, con cada respuesta revelándose paso a paso. El texto marcado por los detectores queda resaltado.

![La conversación de la persona es-cocina: una receta del dLLM con la palabra repetida «al» resaltada y, abajo, la marca del detector de palabras rotas.](docs/screenshots/personas.jpg)

### Conceptos (`/concepts`)

Muestra los conceptos de IA agéntica que cubre el sistema: tool, loop de agente, harness, MCP, memoria, guardrails, humano en el loop, planificación, evaluación, multiagente y observabilidad. Cada uno lleva su definición, dónde vive en el código y las sesiones grabadas donde aparece. La lista sale de `src/dllm_planners/api/concepts.py`. No está en la barra lateral: se llega desde las etiquetas de concepto.

## Cómo está armado

```mermaid
flowchart LR
  subgraph clientes["Quién usa el dLLM"]
    W["Navegador<br/>web/ (Next.js)"]
    P["Personas simuladas<br/>scripts/personas.py"]
    A["Agente propio<br/>scripts/agent.py"]
    C["Claude Code u otro<br/>cliente MCP"]
  end
  subgraph serve["scripts/serve.py (un proceso, 127.0.0.1:8000)"]
    API["API de solo lectura"]
    CHAT["Servidor de chat<br/>cola y batches"]
  end
  MCP["Servidor MCP<br/>scripts/mcp_server.py"]
  TOOLS["7 herramientas<br/>con presupuesto"]
  D[("dLLM<br/>Fast-dLLM v2")]
  RUNS[("runs/<br/>trazas, chats, sesiones")]

  W -->|lee| API
  W -->|chatea| CHAT
  P -->|mensajes por rondas| CHAT
  A -->|llama| TOOLS
  C --> MCP --> TOOLS
  TOOLS -->|HTTP| CHAT
  CHAT --> D
  CHAT -->|graba| RUNS
  A -.->|sesión| RUNS
  P -.->|sesión| RUNS
  RUNS --> API
```

**`scripts/serve.py`** es siempre el backend de la web. Sin flags es una API local de solo lectura sobre los archivos del repo (`runs/`, `results/`, `configs/` y `datasets/`, entre otros) que nunca carga un modelo ([ADR-0012](../vault/40-decisions/ADR-0012-trace-viewer-architecture.md); [ADR-0013](../vault/40-decisions/ADR-0013-api-read-scope-results.md), propuesto). La app Next.js le habla con un rewrite de `/api/*`.

**Servidor de chat** (`serve.py --chat-model <clave>`; [ADR-0015](../vault/40-decisions/ADR-0015-interactive-server-and-agent-tools.md), propuesto):
- Suma las rutas `/api/chat` y carga el dLLM en la GPU con el primer pedido.
- Cada pedido elige su planner: `threshold`, `topk` o `threshold-prefix` (PARD), con τ o k y agrupamiento.
- Un solo worker atiende una cola. Con Fast-dLLM v2, los pedidos con los mismos ajustes de planner y el mismo tope de tokens se decodifican juntos, en batches de hasta 8 (`--chat-max-batch`).
- Cada respuesta queda guardada como una corrida con su traza completa.
- `--chat-stub` corre lo mismo en CPU, con un modelo de ruido.

**Herramientas** (`src/dllm_planners/agents/tools.py`):
- Son siete: `list_planners`, `generate`, `get_trace_summary`, `score_broken_words`, `compare`, `read_results` y `budget_status`. Las usan el agente propio y el servidor MCP.
- Solo `generate` usa la GPU. Lo limita un presupuesto en código: 20 generaciones y 600 s de GPU por defecto.
- Si una herramienta falla, el error vuelve al agente como dato (en MCP, `is_error`) para que pueda corregirse.

**Agente propio** (`scripts/agent.py`):
- Es un loop de agente con un modelo abierto local, Qwen2.5-7B-Instruct, sin API paga.
- Tiene límites de turnos, de tokens y de herramientas permitidas, más el presupuesto.
- Las primeras 3 generaciones son gratis. Cada una de las siguientes espera que una persona la apruebe, en la terminal o en la página Agentes.
- `agent.py eval` califica 3 tareas por conclusión, trazabilidad y presupuesto. La trazabilidad mira que las herramientas citadas hayan respondido sin error.

**Personas** (`scripts/personas.py`):
- Otro modelo hace de usuarios, cada uno con su idioma, tema y estilo. Por ejemplo, `es-cocina`: cocina casera, informal y rioplatense.
- Chatean por rondas: todos los mensajes de una ronda salen juntos, así los batches se llenan.
- Por defecto todas usan el mismo planner (`--planner`). Con `--planners`, cada persona pide uno distinto, en rotación.
- `--swap-models` alterna la GPU entre el modelo de las personas y el dLLM.
- `personas.py failures` marca cada respuesta con detectores automáticos: palabras rotas, bucles, otro idioma, respuesta vacía, corte por tope de tokens y persona que copia al modelo.

### Qué es decodificación real y qué es repetición

| Qué | ¿Corre el modelo? |
|---|---|
| Páginas Corridas, Comparar, Benchmarks, Agentes, Personas y Cómo funciona | **No.** Leen trazas y sesiones grabadas. |
| Chat con `--chat-model` | **Sí, en GPU.** La respuesta se decodifica completa y **después** se anima desde la traza guardada. No es streaming. |
| Chat con `--chat-stub` | **Sí, pero en CPU y con un modelo de ruido.** El loop de decodificación y los planners son los reales. Sirve para probar la página; nada de lo que sale es un dato. |
| Procesos `agent.py`, `personas.py` y `mcp_server.py` | Corren desde la terminal, nunca desde la web. Usan GPU y necesitan el servidor de chat. La web los muestra y, con servidor de chat, permite aprobar generaciones del agente. |

## Puesta en marcha

Las páginas del laboratorio muestran sesiones grabadas. Sin el archivo de la demo (sección 1) o sin correr vos el agente y las personas (sección 3), quedan vacías.

Requisitos:
- Python con [uv](https://docs.astral.sh/uv/). `uv sync` instala las dependencias del repo, la API incluida.
- Node 22.18 o más nuevo (`engines` en `package.json`).
- pnpm 10.33 (`packageManager` en `package.json`).

```bash
# una vez, desde la raíz del repo
uv sync
pnpm --dir web install
```

Siempre son dos terminales en la raíz del repo: la API (`serve.py`, en :8000) y la app (`pnpm --dir web dev`, en :3000). Abrí **http://localhost:3000**, no `127.0.0.1:3000` (ver [Problemas comunes](#problemas-comunes)).

### 1. Ver la demo grabada (sin GPU)

`runs/` no está en git. Las corridas de la demo vienen en un archivo aparte, `dllm-demo-runs-20261210-v2.tar.gz` (17 MB). Todavía no está en un lugar compartido: pedíselo al equipo. Trae dos carpetas:
- `runs/s004/`: chats, corridas de personas y sesiones del agente con Fast-dLLM v2 en la GPU s004 del laboratorio;
- `runs/mcp-test/`: la sesión de Claude Code por MCP.

```bash
# en la raíz del repo: extrae solo runs/
# (el archivo trae también configs/walkthrough.yaml, igual al del repo)
tar -xzf dllm-demo-runs-20261210-v2.tar.gz runs/
# en Git Bash, si la ruta al archivo empieza con C:, agregá --force-local

# terminal 1
uv run python scripts/serve.py \
  --runs-dir runs/s004/chat/runs --chat-dir runs/s004/chat \
  --agent-sessions-dir runs/s004/agent-sessions \
  --persona-sessions-dir runs/s004/persona-sessions

# terminal 2
pnpm --dir web dev
```

Qué tener en cuenta con este lanzamiento:
- **«Cómo funciona»** busca sus sesiones en `runs/s004/` y `runs/mcp-test/` respecto de la raíz del repo, sin importar los flags.
- **Enlaces que dan 404.** Las generaciones de las dos sesiones del agente del 10-dic están en `runs/s004/chat-20261210T024828Z/` y `runs/s004/chat-20261210/`. Con este `--chat-dir`, sus enlaces en Agentes dan 404. «Cómo funciona» sí las encuentra, porque `configs/walkthrough.yaml` fija su propio `chat_dir`.
- **Corridas y Comparar** muestran las respuestas del chat de s004. Para ver las corridas de los experimentos, lanzá `serve.py` sin flags.

### 2. Probar el chat sin GPU

```bash
uv run python scripts/serve.py --chat-stub
```

Necesita el tokenizer de Fast-dLLM v2 1.5B en la caché local de Hugging Face, y no lo descarga. Viene con `scripts/download_models.py fast-dllm-v2-1.5b`, que baja también los pesos. Los chats van a `runs/chat-stub/` y no son datos.

### 3. Con un modelo real (GPU compartida: avisá al grupo antes)

```bash
# una vez: los pesos (más de 2 GB: pedí permiso antes)
uv run python scripts/download_models.py fast-dllm-v2-1.5b

# el servidor de chat: carga el modelo con el primer pedido (probado con fast-dllm-v2-1.5b y -7b)
uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b

# en otra terminal: el agente propio (Qwen2.5-7B, unos 15 GB, desde la caché local)
uv run python scripts/agent.py run --task "..." --approve-via web   # o: agent.py eval

# usuarios simulados y, después, las marcas de los detectores (este paso no usa GPU)
uv run python scripts/personas.py run --personas configs/personas/starter.yaml
uv run python scripts/fetch_dictionaries.py && uv run python scripts/fetch_lid.py   # una vez
uv run python scripts/personas.py failures runs/persona-sessions/<sesión>

# Claude Code como agente, por MCP
claude mcp add dllm-tools -- uv run python scripts/mcp_server.py
```

- Las claves de Nemotron se rechazan como `--chat-model`.
- `agent.py` y `personas.py` cargan pesos solo desde la caché local. `--allow-download` baja los que falten; si pesan más de 2 GB, pedí permiso antes.
- Si el modelo de las personas y el dLLM no entran juntos en la GPU, usá `personas.py run --swap-models`.
- Todas las opciones están en la sección «Commands» del [`AGENTS.md`](../AGENTS.md) de la raíz.

### 4. Modo exposición (stand)

```bash
pnpm --dir web build && pnpm --dir web start
```

La versión de producción no muestra el indicador de desarrollo de Next. Después abrí `/how-it-works?auto=1`, que corre en loop. No corras `build` mientras corre `dev`: los dos usan `.next/`.

## Dónde se guarda cada cosa

| Qué | Dónde, por defecto | Contenido |
|---|---|---|
| Corridas del harness | `runs/<run_id>/` | `manifest.json` y, por muestra, `samples/<muestra>/steps.jsonl` (un registro por pasada) y `result.json` |
| Chat | `runs/chat/` (`--chat-dir`) | `records.jsonl`, `conversations/` y `runs/` (una corrida por respuesta) |
| Sesiones del agente | `runs/agent-sessions/<UTC>-adhoc/` (`run`) o `<UTC>-eval/<tarea>/` (`eval`) | `transcript.jsonl`, `calls.jsonl` y `answer.md`; `eval` deja `grades.json` en `<UTC>-eval/` |
| Corridas de personas | `runs/persona-sessions/<UTC>/` | `run` escribe `personas.jsonl`, `run.json` y `load.json`; `personas.py failures` agrega `failures.json` |
| Llamadas por MCP | `runs/agent-tools/calls.jsonl` | Log de herramientas y presupuesto |
| Escenas de «Cómo funciona» | `configs/walkthrough.yaml` | Qué sesiones repetir |
| Personas y tareas del agente | `configs/personas/*.yaml`, `configs/agent_eval/tasks.yaml` | Configuración |

## Qué se probó y qué falta

Ninguna de estas conclusiones fue revisada por una persona. Los números de agentes y personas son exploratorios y nunca datos del paper.

- **Personas con modelos reales.** En la RTX 4090 de s004, un servidor Fast-dLLM v2 7B atendió a personas Qwen2.5-7B. Fueron 4 corridas, con 8, 93, 90 y 91 respuestas, sin errores ni respuestas faltantes [medido: [2026-12-04-s004-demo-run](../vault/30-experiments/2026-12-04-s004-demo-run.md)].
- **MCP con modelo real.** Un cliente scriptado ejercitó las 7 herramientas. Claude Code, como agente, resolvió una tarea de evaluación y el evaluador la aprueba [medido: [2026-12-05-mcp-real-model](../vault/30-experiments/2026-12-05-mcp-real-model.md)].
- **Agente propio.** La evaluación del 2026-12-04 pasa 2 de 3 tareas con el evaluador original y 1 de 3 con el corregido [medido: [2026-12-04-s004-demo-run](../vault/30-experiments/2026-12-04-s004-demo-run.md)]. El 1 de 3 es un recálculo que no reescribió `grades.json`, así que la página Agentes muestra el 2 de 3.
- **La web.** Las 17 vistas se recorrieron en Chrome headless con la demo de s004. El chat se probó de punta a punta con `--chat-stub`: crear la conversación, enviar, recibir la respuesta y repetirla. No hubo errores de JavaScript (2026-12-11, n = 1; el recorrido no dejó log en el repo).

Limitaciones conocidas:
- **No hay streaming en vivo:** la respuesta se decodifica completa y después se repite.
- **Memoria:** solo existe dentro de una sesión.
- **Planificación mínima:** el prompt pide un plan y Qwen 7B no lo escribe en las sesiones grabadas.
- **Humano en el loop:** las grabaciones tienen dos aprobaciones reales, una en cada sesión del agente del 10-dic, las dos hechas por terminal. La aprobación desde la web se probó solo en CPU.
- **«Aprobó» no es una sesión limpia:** la trazabilidad solo revisa las herramientas que cita la respuesta, así que una sesión puede aprobar con muchas llamadas fallidas.
- **Los detectores son automáticos:** marcan problemas de forma (palabras rotas, bucles, idioma), no de contenido. No son una tasa de error.
- **`<|im_end|>` visible:** aparece como texto al final de algunas respuestas en las burbujas del chat. En el lienzo de tokens se ve bien.

## Desarrollo

Comandos, dentro de `web/`:

| Comando | Qué hace |
|---|---|
| `pnpm dev` | Servidor de desarrollo en :3000 |
| `pnpm build` / `pnpm start` | Build y servidor de producción |
| `pnpm test` | Tests de los módulos puros (`node --test` con type stripping; Node 22.18 o más nuevo) |
| `pnpm lint` | ESLint (eslint-config-next) |
| `pnpm gen:types` | Regenera `src/lib/api/schema.d.ts` desde `openapi.json` |
| `pnpm check:types` | Falla si `schema.d.ts` quedó desactualizado respecto de `openapi.json` |

Cuando cambian los modelos de la API:
1. Corré `uv run python scripts/export_openapi.py` desde la raíz. Reescribe `web/openapi.json`.
2. Corré `pnpm gen:types`.
3. Commiteá los dos archivos. Pytest también falla si `openapi.json` se desfasa de la app.

Variable de entorno:

| Variable | Por defecto | Uso |
|---|---|---|
| `DLLM_API_URL` | `http://127.0.0.1:8000` | El rewrite de `/api/*` en `next.config.ts` y los fetch del servidor en `src/lib/api/client.ts`. Definila antes de `pnpm dev` o `pnpm build` si la API corre en otro puerto. |

**Flujo de datos.**
- Los Server Components traen los datos de la API con `apiForServer()` (`cache: "no-store"`) y se los pasan como props a los Client Components.
- Algunos componentes leen desde el navegador con `apiForBrowser()`, a través del rewrite: el chat, «Cómo funciona», el panel de aprobaciones y los archivos de los estudios.
- El visor rearma el lienzo de cada pasada a partir de los `steps`, así que mover el timeline no hace pedidos.
- La lógica de dominio vive en Python, detrás de la API, y no se reimplementa en TypeScript: piezas de tokens, agrupamiento, métricas, intervalos, detectores y etiquetas de concepto.

Mapa del código:

| Ruta | Qué hay |
|---|---|
| `src/app/` | Páginas (App Router) |
| `src/components/shell/` | Marco de la app: barra lateral, `TopBar`, estados de aviso y de error |
| `src/components/viewer/`, `compare/`, `runs/` | Visor de una corrida (lienzo, timeline, panel de decisión), comparador y tabla de corridas |
| `src/components/bench/` | Benchmarks: experimentos, estudios, gráficos SVG hechos a mano, forest plot y vista por ítem |
| `src/components/chat/` | Chat: conversación, repetición de la respuesta y estadísticas por planner |
| `src/components/agents/`, `personas/` | Sesiones del agente (eventos, etiquetas de concepto, panel de aprobaciones) y corridas de personas |
| `src/components/walkthrough/` | «Cómo funciona»: diagrama del sistema, reproductor y grilla de conceptos |
| `src/lib/` | Lógica pura con tests (`*.test.ts`): `api/` (cliente tipado), `trace/`, `compare/`, `bench/`, `chat/`, `agents/`, `walkthrough/` y más |
| `src/app/globals.css`, `DESIGN.md` | Tokens de color (OKLCH) y sistema visual |
| `../src/dllm_planners/api/` | La API: rutas de lectura, chat store, sesiones, «Cómo funciona» y conceptos |
| `../src/dllm_planners/serving/` | Servidor de chat: worker, scheduler, store, stub y cola de aprobaciones |
| `../src/dllm_planners/agents/` | Herramientas, loop del agente, límites, evaluación, personas, detectores y servidor MCP |

Notas:
- **Next 16 cambia APIs.** Leé `node_modules/next/dist/docs/` antes de tocar código de Next (ver [`AGENTS.md`](AGENTS.md)).
- **Parámetros de ruta.** Llegan codificados con porcentajes; `src/lib/routes.ts` los decodifica.
- **CSS modules.** `next.config.ts` los deja fuera del loader de Tailwind; sin eso, los `*.module.css` llegan vacíos.
- **Baselines autorregresivos** (`paradigm: autoregressive`). Llevan una marca `AR`. Su co-reveal se muestra como «0 por construcción», un control y nunca un valor medido.
- **Trazas viejas.** Algunas se escribieron antes de que existieran los campos de presentación. Para esas, la API reconstruye los campos cargando **solo el tokenizer** del modelo, nunca los pesos. Si el tokenizer no está en caché, lo descarga (pocos MB). Sin conexión, la página muestra un 503; un fallo de carga se reintenta a los 60 s.

## Problemas comunes

| Síntoma | Causa y solución |
|---|---|
| «No hay conexión con la API local» | La API no está corriendo o está en otro puerto. Arrancá `scripts/serve.py` o definí `DLLM_API_URL`. |
| «Cómo funciona» dice «No se encontró la sesión» | `configs/walkthrough.yaml` usa rutas desde la raíz del repo. Las corridas de la demo tienen que estar en `runs/s004/` y `runs/mcp-test/` ([Ver la demo grabada](#1-ver-la-demo-grabada-sin-gpu)). |
| Agentes o Personas sin sesiones | Por defecto se leen de `<runs-dir>/agent-sessions` y `<runs-dir>/persona-sessions`. Pasá `--agent-sessions-dir` y `--persona-sessions-dir`. |
| Una generación del agente abre un 404 | La respuesta está en otro chat store. Lanzá `serve.py` con el `--chat-dir` donde se grabó la sesión. |
| El chat dice «No hay un modelo de chat cargado» | Es lo esperado sin `--chat-model` ni `--chat-stub`. Las conversaciones guardadas se leen igual. |
| `--chat-stub` sale con un error del tokenizer | El tokenizer de Fast-dLLM v2 1.5B no está en la caché local de Hugging Face (ver [Probar el chat sin GPU](#2-probar-el-chat-sin-gpu)). |
| La tabla de corridas está vacía | `runs/` está vacío o `--runs-dir` apunta a otro lado. |
| Una página de corrida muestra 503 | Una traza vieja necesita su tokenizer y no se pudo cargar. Conectate una vez o regenerá la corrida. |
| La vista de un ítem dice «sin puntuar» en todas las celdas | Faltan las filas de métricas en `results/<exp>/metrics/`, que está en `.gitignore`. Corré `uv run python scripts/bench.py score <spec>` (sin GPU). |
| En `pnpm dev` la página se ve pero no reacciona | Abrí `http://localhost:3000` y no `127.0.0.1:3000`. Se vio en Edge headless el 2026-10-26. Que la causa sea el chequeo de orígenes de Next en desarrollo es una suposición. |
| Faltan estilos después de `build` con `dev` corriendo | Los dos comparten `.next/`. Pará uno, borrá `.next/` y arrancá de nuevo. |
| `pnpm test` falla con un error de sintaxis | Node es anterior a 22.18. |

## Más documentación

- Proyecto de ingeniería:
  - [mapa del proyecto](../vault/50-maps/engineering-project.md): fases, pruebas y conceptos;
  - diseño de cada fase en [`specs/engineering_project/`](../specs/engineering_project/);
  - [diseño de «Cómo funciona»](../vault/10-research/investigations/2026-12-09-how-it-works-page.md).
- Arquitectura: [ADR-0012](../vault/40-decisions/ADR-0012-trace-viewer-architecture.md), [ADR-0013](../vault/40-decisions/ADR-0013-api-read-scope-results.md) y [ADR-0015](../vault/40-decisions/ADR-0015-interactive-server-and-agent-tools.md), estos dos últimos propuestos.
- La app:
  - [`AGENTS.md`](AGENTS.md): reglas para agentes y estado;
  - [`DESIGN.md`](DESIGN.md): sistema visual;
  - [`PRODUCT.md`](PRODUCT.md): registro de producto;
  - [runbook del visor](../vault/55-runbooks/runbook-trace-viewer.md).
