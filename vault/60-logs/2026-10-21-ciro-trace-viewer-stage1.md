---
type: log
status: active
created: 2026-10-21
updated: 2026-10-21
author: ciro
written_by: claude-code
tags: [log, web, api, trace, viewer]
stage: both
branch: "cv/feat-trace-viewer"
prompt: "[[2026-10-21-ciro-trace-viewer-review]]"
related: ["[[2026-10-20-ciro-trace-viewer-kickoff]]", "[[2026-10-20-trace-viewer-design]]", "[[ADR-0012-trace-viewer-architecture]]", "[[ADR-0009-web-stack]]", "[[H-001-co-reveal-broken-words]]"]
---

# 2026-10-21 Trace viewer, etapa 1 (API de lectura + viewer + comparador)

> Sesión que consumió [[2026-10-20-ciro-trace-viewer-kickoff]].

## Objetivo de la sesión

Arrancar el trace viewer siguiendo el prompt de relevo:
- acordar la dirección visual con la referencia de Ciro;
- cerrar las decisiones abiertas;
- planificar e implementar la etapa 1 (viewer y comparador de solo lectura) con subagentes en paralelo.

## Qué se hizo

- **Referencia visual.** Ciro trajo la captura de una UI de chat de IA oscura con acentos violetas. La extrapolación al viewer quedó en la sección "Dirección visual" de [[2026-10-20-trace-viewer-design]]. También se escribieron `web/PRODUCT.md` y, al final, `web/DESIGN.md` con su sidecar `web/.impeccable/design.json`, documentados desde el código construido.
- **Arquitectura.** [[ADR-0012-trace-viewer-architecture]] pasó a `accepted` y [[ADR-0009-web-stack]] a `superseded`. Se actualizaron las reglas: `web/AGENTS.md`, `AGENTS.md`, ambos README y `ARCHITECTURE.md`.
- **Plan.** `docs/plans/2026-10-21-trace-viewer-stage1.md`, con 19 tareas, ejecutado en pistas paralelas:
  - Python en el checkout principal;
  - web base en un worktree;
  - después, cliente y lógica pura, vistas y docs.
- **Python.**
  - Modelos pydantic de la traza (`trace/schema.py`), con campos nuevos opcionales y append-only.
  - Campos de presentación (`trace/pieces.py`): `prompt_rendered/pieces/is_special`, `id_pieces`, `id_display`, `char_span`, `words_out` y `manifest.prompt`.
  - API FastAPI de solo lectura en `src/dllm_planners/api/`: health, runs, groups, manifest, sample bundle y compare.
  - Relleno de piezas de trazas viejas cargando solo el tokenizer.
  - `scripts/serve.py`, que escucha solo en 127.0.0.1.
  - `scripts/export_openapi.py`, con tests de deriva.
- **Web.**
  - Sin static export; rewrite de `/api` hacia la API.
  - Tipos generados con `openapi-typescript` y chequeo de deriva `check:types`.
  - Cliente tipado y lógica pura testeada con `node --test`.
  - Shell con nebulosa, grano y vidrio.
  - Lista de grupos, viewer de una corrida (prompt, canvas con "desempañado", timeline accesible por teclado, panel de decisión) y comparador con tabla de telemetría.
- **Revisiones.** Cada pista tuvo revisión de spec y calidad por subagentes, más una revisión visual con capturas sobre trazas sintéticas del adapter falso y una revisión final de toda la rama. Todos los hallazgos críticos e importantes se corrigieron.

### Segunda parte: rediseño tras la revisión de Ciro

Ciro probó el viewer en su PC. Lo funcional le pareció bien; el diseño no: el shell estaba mal entendido, todo era muy grande y la home agrupada por prompt le resultaba rara. En pistas paralelas se hizo:

- **Shell.** La barra lateral (240 px) va sobre el fondo más oscuro. El área principal es un panel flotante más claro y opaco, con la nebulosa adentro.
  - La barra lateral solo navega: "Explorar" (Corridas, Comparar) y "Laboratorio" (Nuevo pedido, marcado "pronto").
  - Se pliega a una barra de íconos de 56 px y en móvil es un cajón.
  - `TopBar` con "← Corridas" y una ruta de navegación.
  - Escala tipográfica más chica.
- **Home (`/`).** Tabla densa con una fila por corrida, sin agrupar por prompt.
  - Arriba, una franja de resumen: corridas, modelos, prompts y NFE/token por corrida.
  - Búsqueda, filtros, orden y selección de 2 a 4 corridas del mismo prompt para comparar.
  - Columna de contenido centrada y más grande tras una segunda observación de Ciro ("descentrada, muy chica").
- **`/compare` sin parámetros** lista los grupos comparables.
- **Mascota.** Personaje original de celdas en violeta, inspirado en "Clawd" de Claude Code sin copiarlo, en `web/src/components/brand/Mascot.tsx`.
  - Hecha con SVG y keyframes CSS, sin dependencias.
  - Animaciones: revelado tipo difusión al montar, parpadeo, respiración, onda al pasar el mouse, estado `busy` y dos celdas "enmascaradas" que se revelan.
  - Va en la barra lateral (40 px) y, a pedido de Ciro, grande (128 px) apoyada sobre la card de NFE/token de la home.
- **`next.config.ts`.** Se excluyeron los CSS modules de la regla de Tailwind de Turbopack, que los dejaba vacíos.
- **Merge.** Ciro pidió mergear la primera iteración: `cv/feat-trace-viewer` → `main` con merge commit `1400aeb`, pusheado a `origin`. No hubo PR: la revisión humana fue la de Ciro en la sesión.
- **Docs.** `web/README.md` (qué se construyó, cómo levantarlo, mapa de código, troubleshooting) y [[runbook-trace-viewer]].

## Decisiones

- **Dependencias aprobadas por Ciro:** `fastapi`, `uvicorn` (grupo `api`), `httpx` (dev, para TestClient), `openapi-typescript`, `motion` y `@base-ui/react`. También aprobó `default-groups = ["dev", "api"]`.
- **Tests de web con `node --test` nativo**, sin vitest. Requiere Node ≥ 22.18 (aprobado por Ciro; fijado en `engines`).
- **`schema_version` sigue en `trace/0`:** todo campo nuevo es opcional. `reveal_unit` se relajó a opcional porque la corrida vieja de Fast-dLLM v2 no lo tiene.
- **Tipos:** pydantic → OpenAPI de FastAPI → `openapi-typescript`. Los modelos de la traza viven en `trace/schema.py` y los de la API en `api/models.py`.
- **Errores de la API:** los errores propios usan 400 y 422 queda para la validación de FastAPI. Los cuerpos `{detail}` están documentados en el OpenAPI. Un modelo desconocido devuelve 409. Lo decidió el agente; falta revisión de Ciro.
- **Seguridad de la API:** `TrustedHostMiddleware`, ids que no pueden terminar en punto, contención dentro de `runs/` y no ejecutar `trust_remote_code` si el `hf_id` del manifest difiere del registro.
- **Fallos del tokenizer:** cualquier fallo devuelve 503 y se recuerda 60 s; cada modelo tiene su propio lock.
- **Comparador:** la confianza media ya no marca "mejor". "Menos reveals forzados = mejor" sigue marcado como `[hipótesis]` (ADR-0007).
- **`.gitignore`:** `runs/` pasó a `/runs/`, porque ignoraba `web/src/app/runs`.
- **Sin ADR nuevo.** Las decisiones de arriba son locales o de implementación.

## Hallazgos

- `<think>` y `</think>` son tokens agregados pero no especiales en el tokenizer de Qwen3-0.6B diffusion [medido: 1 tokenizer, en la sesión de planificación]. Por eso `prompt_is_special` se calcula como "token agregado".
- Next 16.4.2 entrega los `params` de rutas dinámicas todavía con percent-encoding [medido: `next start`, n = 1]; se agregó `decodeSegment`.
- Las 5 corridas de `runs/` validan contra el esquema después de relajar `reveal_unit` [medido: test `tests/integration/test_api_real_runs.py`, n = 5]. Ninguna trae los campos de presentación nuevos, así que abrirlas exige el tokenizer en la caché de HF o red.
- Hubo una revisión visual con trazas sintéticas, no reales. La última tanda de cambios visuales no tiene capturas, porque Chrome DevTools se desconectó.
- **Sin revisión humana:** toda la dirección visual extrapolada, `web/DESIGN.md`, la política de códigos de error, la definición de `content_tokens` (no excluye `<|endoftext|>`) y la marca "mejor" de reveals forzados.

## Archivos y ramas tocados

- Rama: `cv/feat-trace-viewer` (desde `main` en `241cc7d`), mergeada a `main` en `1400aeb` y pusheada.
- Commits: `823e478` … `de34b21` (57 commits, ver `git log 241cc7d..1400aeb`). Docs posteriores (README de web, runbook, este log) en una rama corta `cv/docs-trace-viewer-runbook`, mergeada a `main`.
- PR: ninguno. Ciro pidió el merge directo y fue el revisor humano.

## Problemas / bloqueos

- Las corridas viejas se abren solo si la API puede cargar el tokenizer. Si un archivo no está en la caché de HF, `AutoTokenizer.from_pretrained` lo descarga; son pocos MB y no son pesos. Ciro todavía no decidió si permitir la descarga o forzar `local_files_only`.
- `web/DESIGN.md` documenta que `.canvas` también usa `backdrop-filter`, aparte de `.page` y `.timeline`. Eso contradice la regla de "dos superficies de vidrio" del contrato. Queda para revisar.
- `.claude/worktrees/` quedó con restos de los worktrees de agentes, sin trackear; borrar a mano.
- TestClient emite un aviso de deprecación que sugiere `httpx2`.
- Las tres corridas `qwen3-0.6b-mdlm` `top-k-schedule 64 pasos` tienen solo 5 tokens de salida, contra 97 de la de 128 pasos [medido: tabla de la home, n = 5 corridas]. Viene de las trazas, no de la UI; no se investigó. Ver [[open-questions]].
- Antes del merge no se corrió de nuevo la batería completa: Ciro canceló esa corrida. Corrieron lint y tipos de web; los 848 tests de Python pasaron en `29c13da` y después no cambió Python; los 98 tests de web y el build pasaron antes de los dos últimos ajustes de posición y tamaño de la mascota.
- `runs/` no se versiona: en otra máquina (la laptop de Ciro) la tabla arranca vacía hasta copiar o generar corridas (ver [[runbook-trace-viewer]]).

## Próximos pasos

- Seguir refinando el diseño (Ciro tiene más puntos) y después la etapa 2 (chat), según [[2026-10-20-trace-viewer-design]]. Prompt de relevo: [[2026-10-21-ciro-trace-viewer-review]].
- Correr la batería completa en `main` al retomar (ver [[runbook-trace-viewer]], "Chequeos").
