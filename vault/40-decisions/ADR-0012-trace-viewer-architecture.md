---
type: decision
status: proposed
created: 2026-10-20
updated: 2026-10-20
author: ciro
written_by: claude-code
tags: [adr, web, api, trace, tooling]
stage: both
supersedes: "[[ADR-0009-web-stack]]"
related: ["[[2026-10-20-trace-viewer-design]]", "[[ADR-0009-web-stack]]", "[[2026-10-19-harness-design]]", "[[ADR-0004-research-before-doing]]", "[[2026-10-20-ciro-session-harness-qwen3-viewer]]"]
---

# ADR-0012: Arquitectura del trace viewer (Next.js + API local en Python)

> Un ADR `accepted` no se edita. Si cambia la decisión, se crea un ADR nuevo con `supersedes` y el viejo pasa a `superseded`.

> Propuesto con el acuerdo de Ciro (2026-10-20), que decidió la arquitectura y pidió este ADR. Sigue `proposed` hasta que Ciro lo acepte. [[ADR-0009-web-stack]] **no se toca** mientras tanto: recién al aceptar este ADR pasa a `status: superseded`. El texto lo redactó un agente.

## Contexto

[[ADR-0009-web-stack]] eligió Next.js con `output: 'export'` y sin backend: el contrato entre Python y la web eran los archivos de traza, y un "modo en vivo" quedaba diferido. Desde entonces:

- El harness está implementado (decode loop, Fast-dLLM v2 y Qwen3-0.6B MDLM con paridad en GPU, traza v0, `scripts/run.py`).
- Ciro definió el viewer en dos etapas: (1) visualizar y comparar corridas existentes; (2) un chat donde se eligen modelo, planners y parámetros, un envío corre con varios planners y lleva al comparador. Requisitos completos en [[2026-10-20-trace-viewer-design]].
- La etapa 2 necesita correr decodificaciones a pedido. Cargar el modelo en cada envío cuesta segundos y lo hace un proceso nuevo. [hipótesis: no medimos el tiempo de carga]
- Varias vistas necesitan el tokenizer (piezas de los ids del top-5, prompt con tokens especiales), que vive en Python.

## Opciones consideradas

1. **(A) Solo Next.js; la etapa 2 lanza `scripts/run.py` como subproceso.** Pros: un solo servidor; el contrato sigue siendo archivos. Contras: el modelo se recarga en cada corrida; parseo de stdout para progreso y errores; la lógica de dominio (piezas, agrupación, métricas derivadas) se duplica en TypeScript; los route handlers que leen el request exigen dejar el static export igual.
2. **(B) Next.js + API local en Python (FastAPI) en este repo.** La API lee `runs/` y, en la etapa 2, corre decodificaciones con el modelo cargado en memoria, llamando al harness directo (sin subproceso). Pros: modelo residente (la etapa 2 es viable); mismo código que la CLI (paridad); la lógica de dominio en un solo lugar (Python); contrato explícito y tipado. Contras: abajo, en Consecuencias.
3. **Streamlit / Gradio.** Pros: una sola toolchain; el modelo puede quedar cargado. Contras: visuales a medida limitados (timeline, canvas por token, comparador sincronizado) y no sirve como sitio de la conferencia (ya era el motivo de descarte en ADR-0009).
4. **Mantener static export (ADR-0009) y diferir la etapa 2.** Pros: sin servidor. Contras: no hay etapa 2; el tokenizer no está disponible en el navegador, así que hay que escribir todo lo derivado en la traza.

## Decisión

Opción **B**, en dos etapas.

- Una app FastAPI en `src/dllm_planners/api/`, lanzada por `scripts/serve.py`, que escucha solo en `127.0.0.1`. Etapa 1: endpoints de solo lectura sobre `runs/`. Etapa 2: endpoints que crean pedidos multi-planner y los ejecutan en un único hilo de GPU (trabajos serializados) con un solo modelo residente, cargado a pedido y nunca al arrancar.
- La app Next.js en `web/` deja `output: 'export'` y consume la API (rewrites de desarrollo hacia la API; CORS restringido como respaldo).
- **Contrato:** modelos pydantic como fuente única de la traza y de la API; los tipos TypeScript se generan del OpenAPI de FastAPI, con tests que fallan ante deriva. La traza v0 sigue siendo versionada y append-only: los campos nuevos son opcionales. Mecanismo y detalles en [[2026-10-20-trace-viewer-design]].
- Un build estático curado para el sitio de la conferencia puede venir después, como artefacto aparte.

## Consecuencias

- Se vuelve viable la etapa 2 y el harness se usa igual desde la CLI y desde la API (la lógica de perfiles de `scripts/run.py` pasa al paquete).
- Dos procesos y dos puertos (API y Next), y CORS/proxy entre ellos. Hace falta un lanzador de un comando para Windows.
- Dependencias nuevas: `fastapi` y `uvicorn` (Python) y `openapi-typescript` (web). **Pendientes de aprobación** según `AGENTS.md` ("Ask first: adding a dependency"); no se agregan hasta entonces.
- La GPU queda retenida mientras la API tenga un modelo cargado; con una sola GPU los trabajos van en serie.
- Se pierde el sitio estático "gratis": la conferencia necesitará un build estático aparte.
- Al aceptar este ADR hay que actualizar las reglas que asumen static export o prohíben un servidor: `web/AGENTS.md`, `AGENTS.md` ("Where things live": `web/` como app static-export), ambos README ("Mapa del repo" y la línea del trace viewer) y `ARCHITECTURE.md` (no-objetivo "No serving or API layer" e invariante "no serving code"). La API es tooling local de investigación, no serving para usuarios.
- `[hipótesis]` Que el modelo residente haga la etapa 2 usable en la 2060 (6 GB) y en la 4090 compartida no está medido.

## Estado

`proposed`, 2026-10-20. Al aceptarse: este ADR pasa a `accepted` y [[ADR-0009-web-stack]] a `superseded`.
