---
type: log
status: active
created: 2026-11-12
updated: 2026-11-12
author: ciro
written_by: claude-code
tags: [log, comparison-experiment, checkpoint-1, checkpoint-2, e3b, vm-setup]
stage: both
branch: "cv/docs-session-wrapup-cp1"
prompt: "[[2026-11-12-ciro-franco-vm-setup]]"
related: ["[[2026-11-10-ciro-checkpoint2-prep]]", "[[2026-11-10-comparison-checkpoints-0-1]]", "[[2026-11-06-ciro-final-worker-spec]]", "[[ADR-0014-e3b-arms-and-pard]]", "[[runbook-gcp-l4]]"]
---

# 2026-11-12 Revisión del checkpoint 1 y preparación del checkpoint 2

> Consumió el prompt [[2026-11-10-ciro-checkpoint2-prep]]. Hubo otra sesión de Ciro en paralelo sobre el mismo directorio: commiteó `3df783d` en esta rama (decisiones del checkpoint 3 en [[2026-11-06-ciro-final-worker-spec]]).

## Objetivo de la sesión

Revisar con Ciro los resultados de los checkpoints 0 y 1, aprobar el 1 y dejar listo el checkpoint 2 (brazos de E3b) para lanzarlo con el worker.

## Qué se hizo

- Chequeo de drift: `main` no se había movido, pero el commit del prompt de arranque (`998113e`) estaba solo en `cv/docs-session-wrapup-cp1`. El worktree `../dllm-planners-analysis` tiene cambios sin commitear (rescoring del checkpoint 1), que no tocan estos archivos.
- Lectura de los RESULT, COST, plots y tablas de los checkpoints 0 y 1 y repaso con Ciro. Verificado con `git diff 6276f06 d5a0576`: los commits del worker a mitad del checkpoint 1 no tocan `decoding/`, `models/`, `tokenization/` ni `bench/execute.py` `[medido]`.
- Issue #22: Juan no respondió el k de E3b. Lo decidió Ciro.
- Ciro aprobó el checkpoint 1: `results/comparison-final/checkpoint-1/HUMAN_APPROVED` se creó en la laptop y va commiteado. El checkpoint 2 corre en otra VM, y un checkout nuevo queda con fecha posterior al `LAUNCH END` del 2026-11-10, que es lo que compara `run.sh`.
- `prompt-final.md`, actualizado para el checkpoint 2:
  - k = 2;
  - `co-reveal` reutiliza la celda k = 2 del checkpoint 1;
  - mismo flujo que el checkpoint 1 (mismos archivos `-main` con es + en, batch 16, mismas tandas);
  - orden de celdas por importancia;
  - métrica de palabras rotas;
  - plot 32, tabla 38 y actualizaciones de 34 y 41 ausentes, para renderizar después;
  - frontera del checkpoint 3 en k = 4 y 8.
  - Lo del setup de la VM nueva se sacó de ahí, a pedido de Ciro.
- Borrador de la spec de MGSM con los cuatro brazos a k = 2: `bench.py plan` da "no problems" (5 celdas `k2`, `k2-gopw`, `k2-grp`, `k2-gnap`, `k2-gsb`) `[medido, laptop]`.
- ADR-0014: anotado el visto bueno de Ciro a los fallos del controlador y el k de E3b. Sigue `proposed`.
- Prompt de arranque para la sesión de Franco: [[2026-11-12-ciro-franco-vm-setup]]. Cubre preparar su VM (ya creada igual a la de Ciro), dar acceso SSH a Ciro y dejar los comandos de lanzamiento.
- Tests en la laptop: `uv run pytest -q` 3080 passed, 27 skipped, 0 failed; `uv run ruff check .` sin errores `[medido]`.

## Decisiones

Todas de Ciro, 2026-11-12:
- Checkpoint 1 aprobado. Motivo: el costo entra (20,85 de 99 L4-h), los números coinciden con un rescoring independiente en CPU y las tablas sirven. La falta de validación humana no bloquea el checkpoint 2.
- E3b con k = 2, no k = 4 ni los dos. Motivo: con k = 2 alcanza para ver diferencias entre formas de revelar; correr los dos lleva demasiado tiempo.
- El checkpoint 3 sube la frontera de `one-per-word` a k = 4 y 8; el punto k = 2 sale del checkpoint 2.
- Visto bueno a los seis fallos del controlador de ADR-0014 y al hash de `random-paced`.
- La métrica de los brazos es la de la tabla 37: palabras rotas (non_word + splice, det2, τ_Z 1,5), con la repetición al lado. Todo descriptivo.
- Sin FLORES+ en E3b.
- Mismo flujo que el checkpoint 1: mismos archivos y batch 16, sin separar idiomas. Motivo: las tandas se arman por largo de prompt sobre todo el archivo; otro archivo cambia las tandas y el batch cambia los tokens.
- No se vuelve a correr `co-reveal` k = 2 en la VM nueva. Motivo: misma GPU y mismos componentes. La sesión de Franco compara versiones y avisa si algo difiere.
- Los contrastes brazo − `co-reveal` se calculan después, en la laptop, como los plots del checkpoint 1.
- El checkpoint 2 corre en la VM de Franco. Motivo: a Ciro le quedan pocos créditos de GCP.
- El setup de la VM va en el prompt de arranque de Franco, no en `prompt-final.md`.
- Ciro tiene que poder entrar a la VM de Franco para revisar.
- El backup de las corridas crudas de la VM de Ciro se ve después.

## Hallazgos

- `table37.py` excluye a propósito las celdas de brazos (`is_plain_topk`), y ningún script calcula brazo − `co-reveal` con intervalos `[medido: código]`. `table37.py scores` sí cubre cualquier setting.
- Proyección del checkpoint 2 a k = 2: de 9,7 a 14,9 L4-h para los cuatro brazos en MGSM + IFEval `[hipótesis: cada brazo entre el costo medido de co-reveal k = 2 y el de k = 1, COST.md del checkpoint 1]`. La premisa de que "k = 2 duplica el costo" no se sostiene, porque el techo de los dos k es el costo de k = 1.
- Plot 34: a k = 4, una palabra sin co-revelado se rompe ~31 de cada 100 veces, contra ~9 con τ = 0,9 `[medido]`. `[hipótesis]` El co-revelado explicaría parte de las roturas, no todas.
- LLaDA cae menos con k que Fast-dLLM v2. `[hipótesis]` En su celda LL-k elige entre todo el canvas; v2 elige dentro de un sub-bloque de 8.
- Riesgo abierto: reutilizar la celda k = 2 del checkpoint 1 supone que las dos VMs dan los mismos tokens con la misma configuración `[hipótesis, no medido]`. Lo cubre el chequeo de versiones del setup de Franco.
- Sin revisión humana: las proyecciones de costo, las lecturas marcadas como hipótesis y el prompt de Franco (no se probó en una VM).

## Archivos y ramas tocados

- Rama: `cv/docs-session-wrapup-cp1`, mergeada a `main` y pusheada al cierre (pedido de Ciro).
- Archivos:
  - `specs/comparison_experiment/worker/prompt-final.md`;
  - `results/comparison-final/checkpoint-1/HUMAN_APPROVED`;
  - `vault/40-decisions/ADR-0014-e3b-arms-and-pard.md`;
  - `vault/70-prompts/2026-11-10-ciro-checkpoint2-prep.md` (consumido);
  - `vault/70-prompts/2026-11-12-ciro-franco-vm-setup.md` (nuevo);
  - este log.
- Commits previos en la rama: `998113e` (log del 10-11) y `3df783d` (otra sesión de Ciro).
- PR: ninguno.

## Problemas / bloqueos

- `gcloud` no está autenticado en la laptop de Ciro.
- La primera corrida de `pytest` la cortó un `timeout 900` mío; la segunda, sin límite, pasó.
- Dos sesiones sobre el mismo directorio y la misma rama: riesgo de pisarse.

## Próximos pasos

- Franco: sesión nueva desde [[2026-11-12-ciro-franco-vm-setup]]. Ciro entra por SSH, revisa y después se lanza el worker como siempre.
- Escribir en `prompt-final.md` las decisiones del checkpoint 3 (SetCommit, familia de umbral, "k más alto y los planners que mejor funcionen en el 2"; ver [[2026-11-06-ciro-final-worker-spec]]) antes de preparar el checkpoint 3.
- Backup de `runs/` de la VM de Ciro (checkpoint 0, LLaDA, JSON de velocidad, trazas del worker) antes de que se terminen sus créditos.
- Etiquetado humano de las planillas `det2` (tabla 36).
- Después del checkpoint 2: traer resultados (runbook E5), commitearlos a `main` y renderizar plot 32 y tabla 38 en la laptop.
