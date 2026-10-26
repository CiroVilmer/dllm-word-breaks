---
type: research
status: draft
created: 2026-10-25
updated: 2026-10-25
author: ciro
written_by: claude-code
tags: [research, bench, evaluation, datasets, harness]
stage: both
related: ["[[2026-10-25-h001-test-design]]", "[[H-001-co-reveal-broken-words]]", "[[2026-10-20-trace-viewer-design]]", "[[ADR-0002-repo-and-environment]]", "[[ADR-0012-trace-viewer-architecture]]", "[[runbook-gcp-l4]]"]
---

# Banco de pruebas reutilizable: dataset de prompts × grilla de modelos y planners

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). La hizo un subagente de solo lectura el 2026-10-25 leyendo el repo y la documentación de lm-evaluation-harness, inspect_ai y HELM. Sin revisión humana ([[ADR-0007-claims-and-evidence]]).

## Pregunta

Cómo correr un dataset de prompts por una grilla de modelos × planners × hiperparámetros × semillas con el harness, de forma reanudable y reutilizable (primero el piloto de H-001, después datasets públicos y las comparaciones de la Etapa 2), y puntuar fuera de línea.

## Qué hay hoy en el repo

- Un directorio de corrida ya admite varias muestras: `manifest.json` + `samples/<sample_id>/{steps.jsonl,result.json}`; `sample_id` acepta `[A-Za-z0-9_-]{1,64}` [fuente: `trace/io.py`, `api/paths.py`].
- `run_and_write` escribe una sola muestra, rechaza un directorio existente y escribe el manifest al final [fuente: `runner.py`].
- Los perfiles de modelo, la validación y el armado del manifest viven en `scripts/run.py`, atados a `argparse` (moverlos al paquete ya estaba planeado en [[2026-10-20-trace-viewer-design]]).
- Los parámetros de muestreo de Dream y la supresión de EOS de LLaDA van al loader: cambiarlos implica recargar el modelo [fuente: `run.py`].
- Fast-dLLM v2 acepta `--planner topk --k`, así que puede correr exactamente 1, 2 o 4 tokens por paso [fuente: `validate_steps` en `run.py`].
- La API lista una corrida por directorio y usa la primera muestra para la tabla y para agrupar [fuente: `api/service.py`]. No se verificó cómo elige muestras el viewer.
- `steps.jsonl` pesa ~0,1-0,4 MB por muestra [medido: `runs/` locales]; un piloto de ~1.500 muestras a 256 tokens ocuparía del orden de 1 GB `[hipótesis: extrapolación lineal]`.

## Qué tomar de las herramientas conocidas (sin adoptarlas como dependencia)

Ninguna sabe de trazas por paso, NFE o planners propios, así que conviene una capa propia delgada `[hipótesis]`. Ideas que sí sirven:

1. Id explícito y estable por ítem, más el hash del dataset (inspect_ai recomienda ids explícitos para poder reanudar) [fuente: inspect.aisi.org.uk/eval-logs.html].
2. Reanudar salteando lo ya hecho (`eval-retry` de inspect_ai) [fuente: ídem].
3. Separar generación de puntuación: `--predict_only` en lm-evaluation-harness, `helm-run` y `helm-summarize` en HELM [fuente: docs de cada uno].
4. La semilla como un eje más de la grilla (las "epochs" de inspect_ai).
5. Un modo de humo con pocos ítems (`--limit`).

## Diseño propuesto `[hipótesis: propuesta, sin implementar]`

- **Datasets:** `datasets/<nombre>.jsonl`, una línea por ítem: `id`, `lang`, `text`, `chat`, `system`, `reference`, `answer`, `tags`, `source`, `license`, `source_id`. El hash sha256 de los bytes canónicos identifica la versión. Los datasets públicos entran con un adaptador (`scripts/prepare_dataset.py <adaptador>`); ojo con parquet, que pediría una dependencia nueva.
- **Experimentos:** `configs/experiments/<exp>.yaml` con el dataset, `max_new_tokens`, semillas y una lista de celdas (modelo, ritmo, muestreo). El ritmo se pide como `tokens_per_step: [1, 2, 4]` y cada perfil lo traduce: `top-k` con `k` para Fast-dLLM v2, `top-k-schedule` con `steps = max_new / k` para Qwen3 y LLaDA, `top-k-schedule-dream` para Dream. `threshold` con τ queda como celda adicional, con los tokens por paso medidos, no supuestos.
- **Código:** `src/dllm_planners/runs/` (perfiles y configuración, movidos desde `run.py`), `data/` (esquema y lectura de datasets), `bench/` (expandir la grilla, validar todo antes de cargar modelos, ejecutar), `metrics/` (puntuadores que leen trazas), `analysis/` (tablas, intervalos por bootstrap agrupado por prompt). Script `scripts/bench.py` con `plan | run | score | status`.
- **Salida:** una corrida por (modelo, configuración, semilla) con todas las muestras adentro (`sample_id` = id del ítem), con id determinístico `<exp>-<modelo>-<celda>-s<semilla>` y un `cell_id` = hash de todo lo que define la celda. Así, un cambio de dataset o de configuración nunca se mezcla con lo anterior. Resultados chicos en `results/<exp>/` (versionados); métricas por muestra fuera de git.
- **Reanudar:** una muestra está hecha si existe su `result.json` (se escribe último, de forma atómica); los restos a medio escribir se borran y se rehacen; si el `cell_id` del manifest no coincide, se rechaza. `--max-hours` corta después de la muestra actual.
- **Determinismo:** semilla por muestra = H(semilla de la celda, id del ítem), para que el resultado no dependa del orden ni de reanudar.
- **Costo:** `bench.py plan` estima las horas con los tiempos de reloj de corridas previas antes de usar la GPU. Estimación gruesa para el piloto (5 modelos × 1/2/4 tokens por paso, 256 tokens): ~190 s por prompt, ~2,6 h para 50 prompts y ~5,3 h para 100 `[hipótesis: extrapolación lineal de los tiempos medidos; solo Dream a 256 tokens está medido]`. Actualización (2026-10-25, implementación): con las constantes de respaldo del código (`bench/plan.py`) el piloto completo (21 celdas, 50 prompts, 2 semillas en Dream) estima ~5,7 h y el smoke (2 modelos chicos, 10 prompts) ~0,24 h `[hipótesis: constantes extrapoladas; `bench.py plan` las reemplaza por tiempos medidos cuando hay corridas previas]`.
- **Un modelo en memoria a la vez:** agrupar celdas por (modelo, parámetros del loader), cargar, correr, liberar.

## Cambios a código existente que implica

1. Mover los perfiles de `run.py` al paquete (`RunConfig` como dataclass), con `run.py` como envoltorio delgado y un test de paridad CLI ↔ bench.
2. Separar `run_and_write` en "decodificar una muestra" y un escritor de corrida idempotente.
3. Manifest: bloque opcional `experiment` (nombre, `cell_id`) y `dataset.sha256`. Es el contrato de la traza: va por PR con revisión humana y regenera el OpenAPI.
4. El puntuador de palabras rotas necesita un diccionario español (`pyspellchecker` MIT, `wordfreq` Apache-2.0 o hunspell): dependencia nueva, pide aprobación.

## Decisiones de Ciro (2026-10-25)

1. El diseño de arriba, tal cual. Plan: `docs/plans/2026-10-25-eval-bench.md`.
2. Diccionario: `pyspellchecker` + `wordfreq` (dependencias aprobadas).
3. Cada modelo con su decodificación propuesta, no top-k exacto: Fast-dLLM v2 con `threshold` (τ 1,0 como referencia de un token por paso; 0,9 y 0,7 co-revelan); Qwen3, LLaDA y Dream con su calendario oficial (`steps` = max_new, /2, /4). Se buscan configuraciones que co-revelen, con la referencia de un token por paso como piso.
4. Dream con la receta de los autores y 2 semillas, más un chequeo greedy chico; diseño A+B para el piloto; el agente redacta un borrador de 50 prompts para que el equipo lo revise.
5. Antes de correr todos los modelos, validar la métrica y el test con los modelos chicos (Qwen3-0.6B, Fast-dLLM v2 1.5B), en la laptop o en la L4.

## Preguntas abiertas

- Si el viewer permite elegir entre las muestras de una corrida (hoy la API muestra la primera).
- Si los adapters se pueden reconfigurar (muestreo de Dream) sin recargar el modelo.
- Qué diccionario usar (dependencia).
- La definición exacta de palabra rota y el umbral de refutación de H-001 ([[2026-10-25-h001-test-design]]).
