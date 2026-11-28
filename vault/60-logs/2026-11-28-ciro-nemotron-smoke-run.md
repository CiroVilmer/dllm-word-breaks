---
type: log
status: active
created: 2026-11-28
updated: 2026-11-28
author: ciro
written_by: claude-code
tags: [log, nemotron, implementation, review, codex, smoke, gpu, l4, stage-2]
stage: 2
branch: "cv/feat-nemotron-experiment"
prompt: "[[2026-11-28-ciro-nemotron-worker-launch]]"
related: ["[[2026-11-28-ciro-nemotron-launch-prep]]", "[[2026-11-28-ciro-nemotron-smoke]]", "[[2026-11-28-ciro-nemotron-experiment-build]]", "[[2026-11-28-nemotron-smoke]]", "[[2026-11-26-nemotron-language-curve-design]]", "[[nemotron-labs-diffusion-3b]]"]
---

# 2026-11-28 Nemotron: cierre de la implementación, revisiones y smoke en la L4

> Sesión autónoma de Claude Code (noche del 2026-11-27 al 2026-11-28) que consumió [[2026-11-28-ciro-nemotron-smoke]]. **Nada de lo que sigue tiene revisión humana**, salvo las decisiones marcadas como de Ciro. Ledger de la ejecución (local, ignorado por git): `.superpowers/sdd/2026-11-27-nemotron-experiment/progress.md`.

## Objetivo de la sesión

Terminar la implementación aprobada del experimento Nemotron hasta el smoke de GPU en la L4, inclusive, sin lanzar los experimentos A y B. Autorización de Ciro (2026-11-28): push de la rama, descarga de los pesos del 3B y el smoke en la VM. Más tarde, por mensaje, autorizó prender la VM unos minutos para copiar los resultados.

## Qué se hizo

**Implementación.** Siguió el plan `docs/plans/2026-11-27-nemotron-experiment.md`: un implementer por tarea, cada uno en su worktree, con revisión por tarea y rondas de arreglo.
- Tarea 4 (batch con padding a la izquierda): re-revisión de la ronda 1 y merge.
- Tarea 5 (bench, run-config y speed):
  - celdas batched para las dos claves de Nemotron;
  - clave `batching: padded | length-bucketed`;
  - flags explícitos en los perfiles;
  - política KV y parser de FLOPs para `nemotron_labs_diffusion`;
  - `speed_ar` y `speed_dllm` rechazan las claves de Nemotron;
  - una ronda de arreglo: reservar el marcador `lb` en los slugs.
- Tarea 10 (smoke y tests de GPU):
  - `scripts/nemotron_smoke.py`, `analysis/nemotron_smoke.py` y `tests/gpu/test_nemotron_gpu.py`;
  - dos rondas de arreglo, la segunda con evidencia de GPU real: el chequeo de padding pasó a fp32 y la cota de NFE quedó simétrica.
- Tarea 11b:
  - los cuatro specs `configs/experiments/nemo-*.yaml`;
  - clave opcional `langs:` en los specs, para que B corra solo los 9 idiomas nuevos;
  - gate de lanzamiento sobre los specs;
  - extractor como HUMAN-FILL en el prompt del worker.
- Docs: `ARCHITECTURE.md`, comandos en `AGENTS.md`, filas de modelos en los READMEs y la nota de modelo [[nemotron-labs-diffusion-3b]].

**Revisiones.**
- Revisión final de toda la rama, partida en dos mitades por el tamaño del diff (unos 750 KB). Dio 6 Important; los arreglé en una sola tanda junto con 8 minors baratos:
  - el servidor de chat rechaza Nemotron;
  - palabras rotas en specs con idiomas mezclados;
  - forwards por palabra solo donde la palabra está definida;
  - nueva familia de T6 (difusión contra L2R) como estadístico de la condición de L2R;
  - el worker puede correr `nemotron_report.py --no-figures`;
  - test de regresión de los cell ids del experimento 1;
  - claims de docs.
- Revisión cruzada con Codex (gpt-6.2-astra, effort high, configuración personal; skill `codex-review`):
  - 9 hallazgos: 8 arreglados y 1 rechazado (queda para Ciro);
  - en la re-verificación quedaron resueltos del 4 al 9 y aparecieron casos borde del smoke (arreglados) y del lock de GPU de `job.sh` (queda para Ciro).

**Chequeos del lead.**
- Re-puntuar cp4-dllm-mgsm con `broken_words@2` en esta rama da filas idénticas byte a byte a las del experimento 1 `[medido]`.
- Tabla de costo en tokens: `results/nemotron/token_cost/`.
- Suite completa en el head final 7f9d244: 3694 passed, 48 skipped, 3 xfailed, 0 fallas; `ruff check` limpio `[medido]`.

**VM y smoke** ([[2026-11-28-nemotron-smoke]]):
- La facturación de `dllm-planners` (cuenta de Ciro) está cerrada (`open: false`). Usé `fs-l4` del proyecto de Franco, la misma VM del cp4.
- Puse un tope de 5 h.
- El repo `~/dllm-planners` de la VM quedó intacto. Creé un worktree aparte, `~/dllm-nemotron`, desde un git bundle.
- Bajé los pesos del 3B y corrí `check_env`, los tests de GPU (4/4 en el head final) y las seis secciones del smoke, más una verificación ad hoc en fp32.
- Los resultados están en `results/nemotron/smoke/` y `results/nemotron/smoke-lead-checks/`.

## Decisiones

Todas de Claude Code salvo indicación; cada una con lo que cuesta si está mal.
- Las Tareas 5 y 10 corrieron en paralelo, con el smoke escrito contra la capa de modelos y no contra el bench (archivos disjuntos). Si está mal: el camino del smoke podría separarse del del bench; mitigado porque usa `encode_prompt`, `select_items` y `score_cell`.
- Clave `batching: padded | length-bucketed` (solo Nemotron batched), para que la regla de decisión del diseño tenga un plan B seleccionable desde los specs. Si está mal: una clave sin uso.
- Control del acuerdo al mismo B realizado: la fila objetivo más relleno del mismo largo, porque los grupos reales por largo en MGSM tienen unas 4 filas y confundirían batch con padding.
- FLORES+ con `max_new_tokens` 128 en los specs (el valor del experimento 1), para que las celdas de referencia sean comparables. Si está mal: re-correr FLORES+ a 512.
- B y modo provisionales en los specs (32, padded) con una línea HUMAN-FILL, y el gate de lanzamiento revisa los specs.
- Clave opcional `langs:` en los specs (filtra por idioma en un solo punto, `load_spec`) en lugar de un dataset de 9 idiomas. Si está mal: una clave opcional para quitar.
- Criterio de padding en fp32 sobre los pesos reales (tolerancia 1e-2): en bf16 el ruido de kernel solo ya es del mismo orden que el efecto del padding. Los deltas en bf16 y la identidad del decode a B = 1 quedan como informativos. Codex no está de acuerdo: **decide Ciro**.
- La revisión final se partió en dos mitades disjuntas. Si está mal: las interacciones entre mitades recibieron menos atención.
- El servidor de chat rechaza las dos claves de Nemotron (el adapter en caché conservaba el `max_new_tokens` del primer pedido).
- Forwards por palabra: en bn y te con la regla de palabras de `broken_words@2`; null en ja, th y zh.
- El worker puede correr `nemotron_report.py --no-figures`, porque el prompt pedía tablas que las herramientas permitidas no producían.
- Smoke parte 2 con `--quality-batch 32` y `--n-agreement 32`, para caber en el tiempo autorizado. B = 64 es más lento por muestra en PARD.
- Codex #1: detección de secciones viejas por ajustes que cambian el resultado, sin rechazar por SHA (las secciones del VM abarcan 954c54f y e51be6c).
- Codex, lock de GPU de `job.sh`: queda para Ciro. Es un cambio no trivial y solo importa con jobs lanzados desde dos checkouts.

## Hallazgos

- Paridad con pesos reales `[medido: [[2026-11-28-nemotron-smoke]]]`:
  - modo AR 32/32 idéntico al código oficial;
  - batched B = 1 32/32 en los dos modos;
  - difusión 30/32 en bf16, y las 2 divergencias desaparecen en fp32 (4/4).
- La máscara de padding funciona (fp32 ≤ 3e-4). En bf16 el batching cambia tokens en cerca de la mitad de las filas, con o sin padding, como en el chequeo d del experimento 1 `[medido]`.
- Memoria: B = 64 entra a 512 tokens. El batch no acelera PARD (2,35 / 2,43 / 3,13 s por muestra a B = 16 / 32 / 64); AR sí hasta 32 `[medido]`.
- **El scorer de MGSM del experimento 1 (`flexible-extract`) no sirve tal cual para Nemotron.** Toma `$$` del LaTeX final como respuesta: 0,05-0,37 contra 0,79-0,92 con los extractores de la tarea 9 `[medido; fuente: lm-eval 0.4.13 mgsm_native_cot_en.yaml]`.
- Saturación `[medido, n = 50]`:
  - techo en inglés (AR 0,96 con el extractor leniente);
  - en swahili el 66 % de las filas AR llega a 512 tokens;
  - en FLORES+ en→es el 48-68 % llega a 128 tokens.
- La configuración publicada del 3B usa `dlm_paradigm: bidirectional` (en entrenamiento, solo la pérdida de difusión) y el repo no declara si es base o instruct `[fuente: config.json; nota [[nemotron-labs-diffusion-3b]]]`.

## Archivos y ramas tocados

- **Rama:** `cv/feat-nemotron-experiment`, pusheada a origin. Arranca la sesión en a13f537 y el head del push es 7f9d244; sigue con los commits de resultados y docs (6271a77, 90c0392) y el commit del vault de este cierre.
- **Merges de esta sesión:**
  - 4ad23e2 (Tarea 4), dd96178 (Tarea 5), 954c54f (Tarea 10), 135253e (Tarea 11b);
  - c69eb43 (docs), 0532347 (arreglo 2 de la Tarea 10);
  - d068528 (arreglos de la revisión final), 7b0de4e (nota de modelo);
  - cdc283b y 7f9d244 (arreglos de Codex).
- **PR:** ninguno (no autorizado). Abrirlo le toca a Ciro; el cambio del registro necesita una revisión humana.
- **En la VM `fs-l4`:**
  - el worktree `~/dllm-nemotron` (rama de esta sesión) y `~/dllm-t10` (head intermedio de la Tarea 10, se puede borrar);
  - logs `~/nemo-*.log` y `~/nemo-logs/`;
  - pesos del 3B en `~/.cache/huggingface`;
  - VM apagada (TERMINATED), con `max-run-duration` en 30 min.

## Problemas / bloqueos

- **Tiempo de VM:** unas 5 L4-horas contra las 1-2 estimadas. El smoke tomó unas 3,5 h. Además, la VM quedó ociosa unas 1,25 h después del final (07:47Z) hasta el tope de 5 h (09:02Z), porque no copié los resultados a tiempo. Para copiar, la VM arrancó recién al intento 65 por stockout y estuvo prendida 2 min.
- La paridad de GPU del refactor de `ARAdapter` (baselines AR del experimento 1) sigue sin correr: necesita bajar Qwen 1.5B (~3 GB), y eso no estaba autorizado.
- **Sin revisión humana:** todo el código de la rama, la nota del smoke, la propuesta de batching, la nota de modelo y los cambios al preregistro.

## Segunda parte (2026-11-28, con Ciro presente): decisiones y preparación del lanzamiento

**Decisiones de Ciro.** Se tomaron con las preguntas del handoff [[2026-11-28-ciro-nemotron-launch-prep]], que esta misma sesión consumió:
- extractor de MGSM `final_answer` como puntaje principal, con flexible-extract como secundario;
- FLORES+ queda en 128 tokens; si los cortes importan, se vuelve a correr a 256;
- padded con B = 32;
- topes de 5,5 y 8,5 L4-horas;
- el worker corre en `fs-l4`, con el acuerdo de Franco, desde un solo checkout;
- Claude abre el PR;
- no se corre la paridad de GPU de `ARAdapter`;
- no se abre un issue para el lock de GPU: se arregla (preferencia guardada en la memoria de Claude Code).

**Hecho:**
- Comparación justa de MGSM con el mismo extractor [medido; extractor sin validar]: Nemotron 3B PARD da es 0,80 / en 0,92, contra Fast-dLLM v2 L2R 0,67 / 0,86 y Qwen2.5-7B AR 0,81 / 0,90. FLORES+ en→es de Nemotron queda bajo (35 contra 44 de Fast-dLLM v2) con muchos cortes a 128 tokens; la causa no está verificada [hipótesis: preámbulo o formato].
- Campos de lanzamiento completados y preregistro marcado frozen (ab8a6fe).
- `final_answer` como puntaje principal en `items.csv` (`mgsm_final_answer`, `mgsm_final_correct`) y en el reporte; arreglo del corte de oraciones del extractor; chequeo de 9 idiomas en CPU (cf4dec2). Hubo revisión y una ronda de arreglos.
- PR #37 abierto: https://github.com/CiroVilmer/dllm-planners/pull/37
- Lock de GPU de `job.sh` (c49ada4): la reserva vale para toda la VM, la tiene el job mientras corre y un TERM frena todo el grupo de procesos. Lo verificó un reviewer con `flock` real en WSL, en tres rondas.
- Revisión de Codex del prompt del worker: 15 hallazgos, todos arreglados (cbdd1a1):
  - `bench.py run --only-cell` y `bench.py rows --complete-only`;
  - `job.sh stop`;
  - gates por checkpoint en `run.sh`;
  - costo en tokens opcional en el reporte;
  - `scripts/check_l2r_trace.py`;
  - prompt reescrito.
- La re-verificación de Codex dio 13 hallazgos más finos. Por pedido de Ciro («no quiero entrar en un loop infinito de arreglos») se arreglaron solo los críticos:
  - el sufijo `-s0` de los run-ids;
  - `--no-report` en cada celda;
  - la reserva de horas contra la finalización;
  - un directorio nuevo por reporte, para que un T6 viejo no pase el gate;
  - un stop en el prefill ya no cuenta como falla de L2R;
  - la cota de tiempo de un test flaky.

## Pendientes (no bloquean el lanzamiento; vigilarlos durante el monitoreo)

- **Codex, re-verificación del prompt:**
  - al reanudar, no se vuelve a chequear la traza de L2R de una celda ya terminada;
  - el criterio para `--allow-provenance-change` es demasiado amplio;
  - la regla de reintentos no tiene casos terminales (por ejemplo, un OOM con `oom.json`);
  - `run.sh` no verifica que `L2R_DECISION.md` traiga las estimaciones de es y en;
  - el costo de reanudar un batch parcial es el de todo el batch;
  - la etiqueta de "forwards del batch ausentes de la traza de la fila" es imprecisa;
  - las horas pagas de VM se cuentan como cota conservadora, no medida;
  - el cross-check compara con igualdad exacta en vez de con tolerancia.
- **Revisión de código:**
  - un T5 viejo puede quedar si se reusa el directorio (mitigado por el directorio nuevo);
  - el chequeo de la directiva de `L2R_DECISION.md` distingue mayúsculas y minúsculas;
  - falta un test de punta a punta del chequeo de L2R sobre una corrida stub;
  - el patrón de grep de `batch_fwd` no se probó con un `result.json` real.
- **Otros:**
  - el extractor `final_answer` no está validado contra etiquetado humano;
  - falta revisar FLORES+ en→es;
  - la paridad de GPU de `ARAdapter` sigue sin correr.

## Próximos pasos

Las decisiones ya se tomaron (ver «Segunda parte»). Siguiente sesión: [[2026-11-28-ciro-nemotron-worker-launch]] (preparar la VM, lanzar el worker de A y seguirlo). Lo que quedaba antes de la segunda parte:
1. elegir el extractor de MGSM;
2. revisar FLORES+ a 128 tokens;
3. aprobar o cambiar el batching (propuesto: padded, B = 32) y escribir `HUMAN_APPROVED`;
4. completar los HUMAN-FILL y TO-CONFIRM;
5. decidir los dos puntos que levantó Codex;
6. abrir el PR.
