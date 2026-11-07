---
type: log
status: draft
created: 2026-11-06
updated: 2026-11-06
author: ciro
written_by: claude-code
tags: [log, experiment-spec, issue-20, issue-22, worker-prompt, batching]
stage: both
branch: "cv/docs-worker-spec-final"
prompt: "[[2026-11-06-ciro-harness-gaps-final-spec]]"
related: ["[[2026-11-02-ciro-comparison-spec-one-shot]]", "[[2026-11-02-ciro-harness-wave1]]", "[[2026-11-02-harness-readiness-audit]]"]
---

# 2026-11-06 Spec final del worker: punto intermedio entre el plan de Juan (#20) y spec-final (#18)

> **Sesión en curso** (`status: draft`). Ciro vuelve a esta misma sesión cuando Juan responda el issue #22. Este log se completa entonces.

## Objetivo de la sesión

Llegar a la versión final del spec del experimento de comparación: un punto intermedio entre el prompt recortado de Juan (issue #20, `specs/comparison_experiment/worker/prompt.md` en `jw/docs-worker-spec`) y nuestro `spec-final/` (issue #18). Primero se marcaron las diferencias, sin tomar ninguno de los dos como el mejor. Después se decidió checkpoint por checkpoint.

## Qué se hizo

- Se leyeron los issues #12, #13, #14, #18 y #20 con sus comentarios, el prompt de Juan y `spec-final/` completo.
  - Las diferencias se ordenaron en cuatro grupos: recortes, cambios de método, agregados de Juan y lo que no cambia.
  - Para cada recorte se cruzó el veredicto de efecto mínimo detectable que daba nuestro propio spec-final (§2.8).
- Cinco subagentes de solo lectura (sin revisión humana de sus resultados):
  - PRs abiertos;
  - planners publicados para Fast-dLLM v2;
  - límites de batching en la L4;
  - tamaño de la planilla de anotación;
  - estado del harness para el handoff.
- Se armó una carpeta de borradores sin commitear: `specs/comparison_experiment/draft-checkpoints/`. Contiene:
  - un archivo por checkpoint con la versión final de cada uno, en español;
  - `for-reviewers.md`;
  - el borrador del issue.
- Se escribió el prompt final del worker en el formato de Juan. Está commiteado en `specs/comparison_experiment/worker/prompt-final.md`, en la rama `cv/docs-worker-spec-final` (pusheada).
- Se publicó el issue #22 con:
  - el disclaimer de Ciro, en español;
  - la tabla de 13 cambios contra el #20, cada uno con su porqué;
  - las generaciones y horas;
  - los pasos previos al primer lanzamiento;
  - la copia del spec.
- Se escribió el prompt de arranque [[2026-11-06-ciro-harness-gaps-final-spec]] para la sesión de relevamiento del harness.

## Decisiones

Decididas por Ciro, 2026-11-06:

**Alcance**
- dLLM vs AR se toma de la literatura. El bloque E2 medido (Q2.1–Q2.9) se reemplaza por el smoke de latencia de Juan, reforzado: τ = 0.9 contra Qwen, MGSM, es y en, batch 1, 8 y 16. Motivo: interesa ver el throughput en español sin volver a medir todo E2.
- La comparación es vs en del smoke es descriptiva, sin etiqueta. Motivo: Juan deja una sola etiqueta en todo el entregable.
- MMLU-ProX, Dream, Nemotron y Llama-3-8B quedan fuera.
  - Motivo general: recortar costo.
  - Llama-3-8B: era la pareja AR de LLaDA, y LLaDA quedó solo como control. Qwen es la base de Fast-dLLM v2.
- LLaDA queda solo como control de familia: k = 1 y 4, 25 % de los ítems (FLORES+: 240, redondeado hacia abajo), batch 1. Motivo: no tiene KV cache en nuestro harness.

**Ejecución y harness**
- El harness se completa antes del primer lanzamiento: mergear #17, #19 y #21 y construir el decoder batcheado en CPU. Motivo: el harness no está lejos de estar completo.
- Se usa un batch global de 16 (u 8 si no entra), sin barrido por modelo ni por benchmark. Motivo: un barrido completo sería infactible, y el batch útil parece estar en 8–16 [hipótesis].

**Planners y celdas**
- Se agrega threshold τ = 0.9 de Fast-dLLM v2 (piloto, smoke y una celda en el checkpoint 1). Motivo: es la configuración por defecto y la más citada.
- Se agrega PARD con un solo punto, en su configuración oficial (τ = 0.9), sin calibración, en la frontera. Motivo: es el único planner publicado y probado con Fast-dLLM v2 en bloque 32 y sub-bloque 8 que encontró el subagente.
- SetCommit queda fuera por ahora. Motivo: con k = 4 tiene poco margen para elegir y se superpone con no-adjacent-pair. Se reconsidera si E3b pasa a k = 2.
- El piso AR de palabras rotas (Qwen) se descartó. Motivo: es redundante, porque Fast-dLLM v2 sale de Qwen. Qwen vuelve al checkpoint 3 como ancla.

**Análisis y anotación**
- La calidad queda como guard descriptivo, y Q3b.1 sin etiqueta. Motivo: los humanos interpretan el plot 32.
- En la tabla 37 la etiqueta sale como "unvalidated". Pasa a "validated" si la planilla humana da precision ≥ 0.80 y kappa ≥ 0.60. τ_Z queda fijo en 1.5.
- Planilla de anotación por idioma: 100 palabras marcadas y 50 no marcadas, con doble etiqueta en 50 + 50 (~250 etiquetas por idioma). Recall no se estima. **Tamaño pendiente del ok de Ciro.** Las palabras que falten en inglés salen de las salidas k = 8 del checkpoint 1.
- E3b en inglés va con todos los brazos, como propone Juan.

**Orden**
- Checkpoint 3: frontera → PARD → Qwen. Motivo: si el tope corta, sobrevive la parte de investigación.

## Hallazgos

- **Sub-bloque de 8.** Fast-dLLM v2 solo revela posiciones del sub-bloque activo de 8 [fuente: `tests/support/official_v2.py:76-118`, copia del `generate` oficial].
  - Con k = 4 hay una sola elección real por sub-bloque: elegir 4 de 8 da 70 conjuntos [calculado]. El segundo paso es forzado.
  - no-adjacent-pair tiene solo 5 conjuntos posibles en el primer paso [calculado].
  - Con k = 2 hay 28, 15 y 6 conjuntos posibles en los tres primeros pasos [calculado].
  - Ninguno de los dos planes justificaba k = 4 frente a esta restricción. Este k viene de nuestro spec-final y Juan lo heredó.
- **Regla oficial del threshold.** Revela las posiciones con confianza > τ y siempre la más confiable. Por eso τ = 1 equivale a un token por paso [fuente: `official_v2.py:113-115`].
- **Batching.** Ninguna rama tiene batching de dLLM [medido: `git grep` de `use_block_cache=True` y `batch_sample` en `main` y en las tres PRs]. El PR #21 batchea solo los AR [fuente: subagente].
- **Memoria y batch en la L4** [hipótesis: aritmética de un subagente sobre `config.json` y la ficha de la L4; nada medido]:
  - la memoria probablemente no limita (Fast-dLLM v2 ≥ 32 en IFEval);
  - la saturación de cómputo deja el batch útil de la difusión por bloques en ~8–16;
  - es consistente con lo que reporta Kim et al. (2510.04146 §3.5, sobre A100).
- **PARD (2607.24306).** Le gana al threshold por 4,4 puntos en promedio sobre Fast-dLLM v2 con c = 0.9 [fuente: §5.2, Tabla 1, leída por un subagente; no verificada por un humano].
- **Planilla.** Con 100 palabras marcadas y p̂ = 0,80, la cota inferior de Wilson da 0,711. Un recall ajustado necesitaría más de 1.500 etiquetas por idioma [calculado por un subagente].
- **Harness sin mergear.** La rama local `cv/docs-harness-log` (worktree `../dllm-planners-harness`) tiene el log de la tanda 1 del harness y el prompt de la tanda 2 (`2026-11-03-ciro-harness-wave2`), que no están en `main`. El prompt nuevo lo reemplaza.
- **Sin revisión humana más allá de Ciro:** todas las conclusiones de los subagentes, las horas (modelo de costo a batch 1, sin medir) y el prompt final.

## Archivos y ramas tocados

- Rama: `cv/docs-worker-spec-final`, creada desde `origin/main` (`c647795`) y pusheada.
- Commits: `167f768` (`docs(spec): final worker prompt for the comparison experiment`) y el commit de este log.
- Issue: #22 (publicado). PR: ninguno.
- Sin commitear, a propósito: `specs/comparison_experiment/draft-checkpoints/`, que son borradores de trabajo en español.
- Sin pushear, de antes de esta sesión: la rama `cv/docs-experiment-spec`, con 2 commits (estimación de horas y recortes propuestos).

## Problemas / bloqueos

- El MCP de GitHub falló la autenticación, así que se usó `gh` CLI.
- Bloqueo: falta la respuesta de Juan en el #22. Las preguntas son:
  - el k de E3b (4 o 2) y SetCommit;
  - cambios al plan;
  - su skill de research.

## Próximos pasos

- Esperar la respuesta de Juan en el #22. Después, en esta misma sesión:
  - ajustar `prompt-final.md`;
  - cerrar el k de E3b y SetCommit;
  - dar el ok al tamaño de la planilla.
- Investigación profunda con subagentes para buscar correcciones al plan:
  - la configuración oficial de PARD;
  - si el paper de Fast-dLLM v2 estudia el tamaño del sub-bloque;
  - los números citados de papers.
- En paralelo, una sesión nueva desde [[2026-11-06-ciro-harness-gaps-final-spec]]: mergear #17, #19 y #21 y relevar lo que le falta al harness.
