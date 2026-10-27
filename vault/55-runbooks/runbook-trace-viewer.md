---
type: map
status: active
created: 2026-10-21
updated: 2026-10-26
author: ciro
written_by: claude-code
tags: [map, runbook, web, api, trace, viewer]
stage: both
related: ["[[ADR-0012-trace-viewer-architecture]]", "[[ADR-0013-api-read-scope-results]]", "[[2026-10-26-benchmark-viewer]]", "[[2026-10-20-trace-viewer-design]]", "[[2026-10-21-ciro-trace-viewer-stage1]]", "[[project-overview]]", "[[open-questions]]"]
---

# Runbook: levantar el trace viewer

Guía práctica para ver y comparar corridas del harness en el navegador. Arquitectura en [[ADR-0012-trace-viewer-architecture]]: una app Next.js en `web/` habla con una API FastAPI local (`src/dllm_planners/api/`) que lee `runs/`. Detalle técnico en `web/README.md`; sistema visual en `web/DESIGN.md`.

> Estado: etapa 1 (solo lectura) mergeada a `main` el 2026-10-21. Ciro la usó en su PC con las 5 corridas locales (sesión [[2026-10-21-ciro-trace-viewer-stage1]]). No hay una prueba sistemática en otras máquinas ni navegadores [no verificado]. La etapa 2 (chat que lanza corridas) está planeada, no construida.

## En otra máquina (laptop, clon nuevo)

`runs/` está en el `.gitignore` (nunca se commitean trazas), así que un clon nuevo arranca **sin corridas** y la tabla aparece vacía. Opciones:

1. **Copiar las corridas**: copiar las carpetas de `runs/` de la PC donde se generaron, por ejemplo `runs/20261021-002425-qwen3-0.6b-mdlm-topk-steps128/` completa con `manifest.json` y `samples/`, al `runs/` del clon. Así se usan las mismas trazas, sin GPU.
2. **Generar corridas nuevas** con `scripts/run.py`. Necesita GPU y descarga pesos (más de 2 GB: preguntar antes, según `AGENTS.md`).
3. **Solo probar la UI**: los tests de la API usan el adapter falso (`tests/support/traces.py`, `make_fake_run`). No hay todavía un script que escriba corridas falsas en `runs/` para la UI [no verificado: pendiente].

Además, en una máquina nueva:
- La caché de HF está vacía, así que abrir trazas viejas descarga el tokenizer (ver abajo).
- Correr `uv sync` y `pnpm --dir web install`.
- Revisar Node con `node --version` (≥ 22.18).

## Requisitos (una vez por clon)

- Python sincronizado con `uv sync` desde la raíz. Instala por defecto los grupos `dev` y `api` (`fastapi`, `uvicorn`, `httpx`).
- Node ≥ 22.18 (lo exige `web/package.json` → `engines`) y pnpm 10.33.
- `pnpm --dir web install`.
- Al menos una corrida en `runs/`. Si no hay, generala con `scripts/run.py`: carga pesos en la GPU, así que antes avisá al equipo (la 4090 es compartida; ver [[runbook-gpu-4090]]).

## Levantar (dos terminales, desde la raíz del repo)

```bash
# terminal 1: API en http://127.0.0.1:8000 (solo loopback, sin auth)
uv run python scripts/serve.py
#   opcional: --runs-dir RUTA  --port 8000

# terminal 2: app en http://localhost:3000
pnpm --dir web dev
```

Abrí http://localhost:3000.
- Si la API usa otro puerto, exportá `DLLM_API_URL=http://127.0.0.1:<puerto>` antes de `pnpm dev`.
- Para verificar la API sola: http://127.0.0.1:8000/api/health y la documentación interactiva en http://127.0.0.1:8000/docs.

## Qué hay en la app

- **Corridas (`/`)**:
  - tabla con una fila por corrida y una franja de resumen (corridas, modelos, prompts, NFE/token por corrida);
  - búsqueda, filtros y orden;
  - si marcás 2 a 4 corridas del mismo prompt se habilita "Comparar".
- **Viewer de una corrida**:
  - el prompt completo, con los tokens especiales como píldoras;
  - el canvas de tokens en el forward elegido: las posiciones enmascaradas son celdas esmeriladas y lo revelado en ese forward se "desempaña" y queda marcado; las piezas de una misma palabra reveladas juntas se subrayan, dato para [[H-001-co-reveal-broken-words]];
  - el selector de muestras (anterior / siguiente, un desplegable y teclas P / N) cuando la corrida tiene más de una muestra, como las del banco; en una corrida de una sola muestra (todas las del CLI) no aparece y el visor queda como antes;
  - el timeline, con play y teclas ←/→/Home/End/Espacio;
  - el panel de decisión: candidatas contra τ, top-5 y motivo.
- **Comparar (`/compare`)**:
  - 2 a 4 corridas del mismo grupo (modelo + revisión + prompt) con un timeline común, alineado por índice de forward;
  - dónde terminó cada corrida y una tabla de telemetría.
  - Sin parámetros, lista los grupos comparables.

## Benchmarks

Estado: construido en la rama `cv/feat-benchmark-viewer` el 2026-10-26, **sin revisión humana**. La API lee además `results/`, `configs/experiments/` y `datasets/` según [[ADR-0013-api-read-scope-results]] (propuesto, no aceptado). Plan: `docs/plans/2026-10-26-benchmark-viewer.md`.

- **Datos**: cada experimento sale de `configs/experiments/<exp>.yaml` y de `results/<exp>/` (`report.json`, o `summary.csv`/`paired.csv` si no hay reporte). `uv run python scripts/bench.py report <spec>` rearma el reporte sin GPU (score + aggregate). Las flags de `serve.py` para otras carpetas: `--results-dir`, `--configs-dir`, `--datasets-dir`.
- **`/benchmarks`**: una tarjeta por experimento con estado, progreso y modelos.
- **`/benchmarks/<exp>`**: tasas por modelo y configuración (ocurrencias y tipos), gráfico contra paralelismo realizado, diferencias pareadas, progreso por celda y prompts con salidas. Un reporte viejo respecto del spec muestra un aviso en lugar de números silenciosamente viejos.
- **`/benchmarks/<exp>/prompts/<id>`**: un prompt en todas las celdas, agrupadas por modelo, con las palabras OOV y duplicadas resaltadas, si se co-revelaron, y un enlace al visor de cada corrida.
- **Sin `metrics/`**: `results/<exp>/metrics/` está en el `.gitignore`. Si `runs/` existe pero `metrics/` no, las salidas aparecen "sin puntuar" hasta correr `bench.py score <spec>` [medido: 2026-10-26, h001-smoke con una copia de `results/` sin `metrics/` y con `runs/` presente, las 6 celdas de es-hw-008 en "sin puntuar" sin errores]. En un clon nuevo (sin `runs/` ni `metrics/`) la vista de prompt no tiene texto que mostrar: cada celda queda `done: false` y `score` no tiene qué puntuar; hace falta copiar las corridas [medido: 2026-10-26, clon simulado con solo los archivos versionados de h001-smoke, todas las celdas de la vista de prompt `done: false` y sin texto]. Los números del experimento sí se ven, desde `report.json`.
- **`bench.py report` y `run` no achican lo versionado**: `results/` se versiona y `runs/` no, así que en un clon nuevo o con solo algunas corridas, `report` (y el cierre de `run`) rechazan sobrescribir si las corridas locales cubren menos celdas puntuadas o menos muestras que el `report.json` existente: imprimen el motivo y `report` sale con código 1. `--allow-shrink` lo fuerza a propósito (por ejemplo, tras bajar el `limit` del spec). Un cierre que falla o se rechaza nunca borra `report.json`: escribe `results/<exp>/finalize_failed.json` (`reason`, `at`, `spec_sha`) y la API muestra los números como desactualizados con ese motivo; un cierre exitoso lo borra. También es desactualización que el `report.json` use otra versión del scorer que la actual [probado con tests; no medido en una corrida real].
- **Todo es provisorio**: la métrica es `broken_words@1`, nadie la revisó, y los intervalos describen la variación entre prompts de ese conjunto y semilla; no son una prueba de [[H-001-co-reveal-broken-words]] [hipótesis: que los resaltados coincidan con lo que un humano llamaría palabra rota; la anotación humana es la que lo decide].
- **Muchas celdas**: la vista de prompt usa una grilla que envuelve, una fila por modelo, en lugar de una tira horizontal. Solo se probó con las 6 celdas de h001-smoke; con las 21 del piloto solo hay tests de orden y agrupamiento [hipótesis: que siga siendo usable].

## Trazas viejas y tokenizer

Las corridas escritas antes del 2026-10-21 no traen los campos de presentación (`prompt_pieces`, `id_display`, `char_span`, …). La API los reconstruye cargando **solo el tokenizer** del modelo en la revisión fijada; nunca carga pesos.
- Si el tokenizer no está en la caché de HF, `transformers` lo descarga (pocos MB).
- Sin red, la página de la corrida muestra un 503. Un fallo se recuerda 60 s y después se reintenta.
- Las corridas nuevas traen los campos y no necesitan tokenizer.

Política de descarga (permitir o forzar `local_files_only`): pendiente de decisión, ver [[open-questions]].

## Si algo falla

| Síntoma | Causa y arreglo |
|---|---|
| "No hay conexión con la API local" | La API no está corriendo o está en otro puerto: levantar `scripts/serve.py` o fijar `DLLM_API_URL`. |
| 503 en una corrida | Traza vieja sin tokenizer disponible (sin red). Conectarse una vez o regenerar la corrida. |
| Tabla vacía | `runs/` vacío o `--runs-dir` apunta a otro lado. |
| Estilos rotos tras `pnpm build` con `dev` corriendo | Comparten `.next/`: frenar uno, borrar `web/.next/` y reiniciar. |
| `pnpm test` falla con error de sintaxis | Node anterior a 22.18. |
| Texto raro al imprimir trazas en la consola de Windows | `PYTHONIOENCODING=utf-8`. |

## Chequeos antes de pushear cambios del viewer

```bash
uv run pytest && uv run ruff check . && uv run ruff format --check .
pnpm --dir web test && pnpm --dir web lint && pnpm --dir web check:types && pnpm --dir web build
```

Si cambian los modelos de la API: `uv run python scripts/export_openapi.py` y `pnpm --dir web gen:types`, y commitear `web/openapi.json` y `web/src/lib/api/schema.d.ts`.
