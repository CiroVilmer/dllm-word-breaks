---
type: log
status: active
created: 2026-11-06
updated: 2026-11-10
author: ciro
written_by: claude-code
tags: [log, experiment-spec, issue-20, issue-22, worker-prompt, batching, checkpoint-0, checkpoint-1, l4]
stage: both
branch: "cv/docs-worker-spec-final"
prompt: "[[2026-11-10-ciro-checkpoint2-prep]]"
related: ["[[2026-11-10-comparison-checkpoints-0-1]]", "[[2026-11-09-vm-prelaunch-checks]]", "[[2026-11-06-ciro-harness-gaps-final-spec]]", "[[2026-11-02-ciro-comparison-spec-one-shot]]", "[[2026-11-02-ciro-harness-wave1]]", "[[2026-11-02-harness-readiness-audit]]"]
---

# 2026-11-06 Spec final del worker: punto intermedio entre el plan de Juan (#20) y spec-final (#18)

> Sesión larga, del 2026-11-06 al 2026-11-10: spec final (06), preparación y lanzamiento del checkpoint 0 (08-09), análisis y checkpoint 1 (09-10). Juan no respondió el #22 en ese lapso. Consumió el prompt [[2026-11-09-ciro-checkpoint0-launch]].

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

**2026-11-08 a 2026-11-10 (lanzamiento y checkpoints 0 y 1):**
- Revisión del estado del harness con subagentes y reescritura del prompt [[2026-11-08-ciro-harness-launch-readiness]] (Tier A / B, pruebas cortas en la VM). Otra sesión construyó el Tier A.
- Revisión previa al lanzamiento (3 subagentes + 2 relecturas del prompt "como el worker"): arreglos al launcher (`--basetemp`, fugas de la key, tope de gasto, key fuera del repo) y al prompt (orden de trabajos, repeticiones, pares del piloto, checklist de entregables).
- En la VM: pasos 5-7, canario de permisos, `claude` CLI, unificación de la cache de HF (se borró `~/hf-home`), VM pasada de SPOT a estándar. Ver [[2026-11-09-vm-prelaunch-checks]].
- Checkpoint 0 lanzado (2026-11-09 19:28 UTC) y terminado en 4,12 h. Resultados y plots commiteados.
- Auditoría de la métrica sobre el piloto: los duplicados eran bucles de repetición; las palabras rotas reales (non_word + splice) dan un efecto estable. Se cambió la métrica primaria y se arreglaron 3 bugs del detector (`det2`).
- Checkpoint 1 lanzado (2026-11-10 02:32 UTC), terminado en 21,3 h con `DONE`; vigilante de auto-apagado en la VM. Resultados, plots (subagente) y planillas de anotación con `det2` commiteados. Informe PDF borrador (subagente Opus xhigh) en rama aparte.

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

**2026-11-08 a 2026-11-10** (Ciro):
- El worker usa una API key con tope de gasto (USD 80 por checkpoint), no la cuenta Max. Motivo: el límite de 5 h de la suscripción cortaría una corrida desatendida.
- Push denegado al worker. Motivo: revisión humana entre checkpoints y no poner un token de GitHub en la VM.
- La VM pasa a modo estándar (no SPOT). Motivo: que no la detengan a mitad de un checkpoint.
- Métrica primaria de la tabla 37 = palabras rotas (non_word + splice); duplicados aparte como repetición. Motivo: auditoría del piloto; decidido antes de ver datos principales.
- IFEval se queda en la decisión poolada, sin los ítems que piden otro idioma.
- Batch 16 se mantiene, sin réplica a batch 1. Motivo: el contraste de palabras rotas casi no cambia con el batch en el piloto.
- Planillas de anotación regeneradas con `det2`; las de `det1` no se usan.
- Los resultados de cada checkpoint se commitean a `main`; el borrador del informe va a una rama propia.
- El scrub de credenciales del subproceso queda apagado (`=0`). Motivo: con `=1` Claude Code mete cada comando en un sandbox bubblewrap (medido en el canario).

**2026-11-12** (Ciro; todavía no está escrito en `prompt-final.md`, se aplica en la sesión de preparación del checkpoint 2):
- El checkpoint 2 queda como está: los brazos de E3b con k = 2 (k fijado en [[2026-11-12-ciro-checkpoint2-prep]]). El checkpoint 3 usa k más alto y los planners que mejor funcionen en el 2.
- SetCommit pasa al checkpoint 3, no al 2. Motivo: con k = 2 su retención `ceil(0,75·q)` conserva todo el top-k y elige lo mismo que `co-reveal` [fuente: código oficial leído por un subagente, sin ejecutar; ver [[2026-11-08-e3b-arms-pard-word-rule]]]. Con k = 4 puede cambiar a lo sumo 1 posición por paso, y con k = 8 a lo sumo 2 [calculado]. No está en el harness: hay que implementarlo ("solo selección", sin re-enmascarado).
- La familia de umbral (umbral τ = 0,9, reutilizado del checkpoint 1, y PARD τ = 0,9) también queda en el checkpoint 3. Se compara contra su propia referencia (PARD menos umbral al mismo τ); contra la familia k, solo en la frontera.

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
- **Checkpoints 0 y 1:** resultados en [[2026-11-10-comparison-checkpoints-0-1]]. Tabla 37: +7,75 palabras rotas cada 100, IC 95 % [+6,50, +9,04], "Yes", sin validar `[medido]`.
- **Costo real:** checkpoint 0 = 3,85 L4-h y USD 24,5 de API; checkpoint 1 = 20,85 L4-h y USD 17,8 `[medido]`. Muy por debajo de la estimación a batch 1.
- **Velocidad:** la ventaja de Fast-dLLM v2 sobre Qwen desaparece con el batch, y en español a batch 16 pierde (0,69×) `[medido, n = 48]`.
- **Batch:** batch 16 cambia los tokens de casi todas las salidas, también sin caché (causa probable: numérica bf16 `[hipótesis]`).
- **Métrica:** la auditoría encontró 3 bugs del detector y que los duplicados eran bucles de repetición `[juicio de agente]`. Notas: [[2026-11-10-word-break-primary-metric]], [[2026-11-10-broken-words-v2-detector-fixes]].
- **Operación:** stockout de L4 frecuente en `us-central1-a` (SPOT y estándar); el worker modificó código a mitad del checkpoint 1 (documentado, solo análisis).

## Archivos y ramas tocados

- Rama: `cv/docs-worker-spec-final`, creada desde `origin/main` (`c647795`) y pusheada.
- Commits: `167f768` (`docs(spec): final worker prompt for the comparison experiment`) y el commit de este log.
- Issue: #22 (publicado). PR: ninguno.
- Sin commitear, a propósito: `specs/comparison_experiment/draft-checkpoints/`, que son borradores de trabajo en español.
- Sin pushear, de antes de esta sesión: la rama `cv/docs-experiment-spec`, con 2 commits (estimación de horas y recortes propuestos).
- 2026-11-08 a 11-10, en `main` (pusheado): `4c84bbd` prompt de lanzamiento; `8344491`, `f73c918`, `82dcf03`, `73b3553`, `8b3b75a` launcher y prompt-final; `ea1c319` nota de la VM; `a6ddd6e`, `9c3a940` resultados y plots del checkpoint 0; `16c5ae1`, `6276f06` detector det2, métrica de palabras rotas y prompt del checkpoint 1; `b5d9364`, `d5a0576` código del worker; `c42e19c` resultados del checkpoint 1; `f3a096e` plots del checkpoint 1; `ec412ce` planillas det2.
- Rama `cv/exp-cp1-draft-analysis` (`8025779`, pusheada): informe PDF borrador en `reports/2026-11-10-cp0-cp1-draft/`. Worktree local `../dllm-planners-analysis` con las salidas crudas de Fast-dLLM v2 del checkpoint 1.

## Problemas / bloqueos

- 2026-11-08 a 11-10: stockout de L4 en `us-central1-a` (hasta 52 intentos para arrancar); la sesión de `gcloud` venció dos veces durante la noche; `CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1` rompía el lanzamiento (hacía falta bubblewrap). Error mío: calculé mal la hora del tope de 40 h (lo di como del mismo día).

- El MCP de GitHub falló la autenticación, así que se usó `gh` CLI.
- Bloqueo: falta la respuesta de Juan en el #22. Las preguntas son:
  - el k de E3b (4 o 2) y SetCommit;
  - cambios al plan;
  - su skill de research.

## Próximos pasos

- Sesión nueva desde [[2026-11-10-ciro-checkpoint2-prep]]: relevar los resultados de los checkpoints 0 y 1, cerrar el k de E3b (sigue esperando a Juan en el #22) y preparar el checkpoint 2.
- Etiquetado humano de las planillas `det2` (`results/comparison-final/checkpoint-0/annotation-det2/`) para la tabla 36.
- Actualizar el informe borrador con los datos finales del checkpoint 1 (LLaDA incluido).
- Rotar la API key del worker al terminar el experimento.
