---
type: log
status: active
created: 2026-12-09
updated: 2026-12-09
author: ciro
written_by: claude-code
tags: [log, paper, gpu, l4, vm, runs, preregistration, codex-review]
stage: both
branch: "cv/exp-paper-gap-runs (mergeada a main); cierre en cv/docs-paper-gap-runs-wrapup"
prompt: "[[2026-12-09-ciro-paper-gap-runs-analysis]]"
related: ["[[2026-12-09-ciro-paper-gap-runs]]", "[[2026-12-09-paper-gap-runs]]", "[[2026-12-09-paper-gap-runs-plan]]", "[[2026-12-09-paper-contribution-plan]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# 2026-12-09 Corridas que cierran los huecos del paper: preparación y lanzamiento

> Arrancó del prompt [[2026-12-09-ciro-paper-gap-runs]] (consumido). **Nada de esta sesión tiene revisión humana**, salvo las decisiones de Ciro marcadas como tales.

## Objetivo de la sesión

Preparar, listas para lanzar en una L4, las corridas de GPU y CPU que cierran los huecos H1-H7 de [[2026-12-09-paper-contribution-plan]] §7. Fijar el análisis de cada celda nueva antes de lanzar, y lanzar con el OK de Ciro.

## Qué se hizo

- **Chequeo de drift:** `main` = `origin/main` = `31c51e4`, sin cambios no anunciados; todos los worktrees eran anteriores al ancla.
- **Investigación** ([[2026-12-09-paper-gap-runs]]): dónde está cada corrida, qué scripts existen y qué falta por hueco.
- **Specs nuevas.** Todas pasan `bench.py plan --check-prompts` sin problemas `[medido]`:
  - `gap-h2-mgsm`: k = 2 y PARD de Fast-dLLM v2, con los `cell_id` de sus originales;
  - `gap-h3-ftes-rep`: M0, M1 y M2 a τ 0,9, con los `cell_id` de ft-es checkpoint 1;
  - `gap-h4-nemo-mgsm5` y `gap-h4-v2-mgsm5`: es, en, de, fr, ru × k = 1 y k = 4;
  - `ft-es-c3-tau`: más M0 a τ 0,6 y 0,55.
- **Lanzador** `specs/paper_gaps/run_gpu.sh`: una spec por vez, tope de horas, chequeo de muestras completas antes de reportar, log, marca `GPU_DONE` y apagado solo si la GPU responde y está libre. Se probó con dobles falsos de `nvidia-smi` y `uv`.
- **Preregistro** `specs/paper_gaps/preregistration.md` y **plan** [[2026-12-09-paper-gap-runs-plan]].
- **Dos evaluaciones con subagentes** (evidencia en `specs/paper_gaps/evidence/`):
  - qué aporta Fast-dLLM v2 a H4: descomposición por mezcla de palabras;
  - qué τ agregar a M0: contrafáctico de un paso sobre las trazas, calibrado.
- **Revisión de Codex** (GPT-6.2-Astra, high, configuración personal):
  - primera pasada: 10 hallazgos (2 altos), todos confirmados y arreglados;
  - revisión de control: 4 hallazgos más sobre los arreglos, también arreglados;
  - veredicto final `needs-attention` sobre lo que después se corrigió; los últimos 4 arreglos no los volvió a revisar.
- **Tests:** suite completa con 4 workers: 4221 passed, 3 failed. Dos pasan solos (efecto del paralelismo); el tercero es un permiso de Windows para crear symlinks (`WinError 1314`), ajeno a estos cambios `[medido]`.
- **Merge y push** a `main` (`b445842`, después `f881851`).
- **Lanzamiento:** VM nueva `cv-l4` en el proyecto `dllm-planners-baltasar`, us-central1-c. `run_gpu.sh` arrancó a las 18:59:18Z con las 5 specs y `GAPS_SHUTDOWN=1` `[medido: RUNLOG]`.

## Decisiones

- **(Ciro)** H2 sin IFEval y sin repetir planners que no hagan falta. Primero quedó una sola celda (k = 2); con el cambio de VM se sumó la réplica de PARD, para conectar las dos VMs viejas a través de la nueva.
- **(Ciro)** H4 en los dos modelos, después de la evaluación del subagente: la evidencia para sumar v2 es débil (IC solapados).
- **(Ciro)** M0 suma τ 0,6 y 0,55. A 0,5 lo vio bajo; el contrafáctico muestra que tampoco alcanzaría el punto de M2 a 0,7.
- **(Ciro)** H6: `flores_extract` como columna secundaria; el corte oficial sigue siendo el primario.
- **(Ciro)** H5 y H7 fuera de este lanzamiento, a conversar.
- **(Ciro)** H1: lo que menos trabajo humano pida → etiquetar las hojas det2 que ya existían. El prompt no las conocía: `checkpoint-0/annotation-det2/`, 2026-11-11, mismo diseño de la tabla 36.
- **(Ciro)** Al encontrar la facturación desactivada: usar el proyecto de Baltasar, con su acuerdo. VM Estándar; H3 sin el worker (no hay clave de API en la VM); las dos réplicas de cambio de máquina.
- Las réplicas llevan reglas fijadas antes de correr: preregistro §2 y §4. Si M0/M1/M2 a τ 0,9 difieren de ft-es checkpoint 1, la curva de τ usa los de la VM nueva.

## Hallazgos

- **Facturación desactivada** en `dllm-planners` (la cuenta de educación de Ciro figura cerrada) y en `dllms-planners-franco` (`fs-l4`) el 2026-12-09 `[medido: gcloud billing]`. `dllm-research-l4` y `fs-l4`, con sus discos (pesos, corridas, el worktree de ft-es), quedan inaccesibles hasta que alguien la reactive.
- **Falta de stock de L4 Estándar:** 14 zonas en 7 regiones de EE. UU. y Europa daban `STOCKOUT` / `ZONE_RESOURCE_POOL_EXHAUSTED`. Se consiguió en us-central1-c a los ~15 min de reintentos `[medido]`.
- **VM nueva:** driver 580.196.07 (las viejas: 580.178.04), imagen `v20261208`, uv 0.13.13, Python 3.11.18; torch 2.9.1+cu128 y transformers 4.57.6 iguales `[medido: setup_vm.log]`. Las réplicas de H2 y H3 dirán si eso cambia tokens.
- **Con greedy, la semilla no cambia los tokens** de top-k, threshold ni PARD (`bench/execute.py`): H7 como «segunda semilla» no mide nada `[hipótesis por construcción]`.
- **Mezcla de palabras** `[medido, exploratorio]`: las palabras rotas caen solo en palabras de varios tokens, y a igual cantidad de tokens por palabra el español rompe 1,8-2,3× más que el inglés en Fast-dLLM v2 y 1,4-1,7× en Nemotron.
- **Contrafáctico de τ:** M0 a τ 0,7 llega a ~3,03 tokens por forward, el borde del punto de M2 a τ 0,9 (3,08) `[hipótesis calibrada: reproduce τ 0,9 exacto y las corridas con conf_scale]`.
- Los `items.csv` del experimento 1 no tienen `mgsm_final_answer` `[medido]`. Las corridas del checkpoint 1 están en la copia hermana `../dllm-planners-analysis/runs/` `[medido]`.
- **Incidente:** al probar el apagado del lanzador con un doble mal armado, el script llamó a `sudo shutdown -h now` en la laptop de Windows. Windows lo rechazó (salida 5) y no pasó nada. Ese camino no se volvió a probar en la laptop.

## Archivos y ramas tocados

- **Rama:** `cv/exp-paper-gap-runs`, mergeada (fast-forward) y pusheada a `main`. Cierre del vault en `cv/docs-paper-gap-runs-wrapup`.
- **Commits:** `281093d`, `d127de8`, `d82d534`, `b445842`, `f881851`.
- **PR:** no hubo (cambio chico según AGENTS.md); la nota de investigación está enlazada en el commit.
- **Archivos:**
  - `configs/experiments/gap-*.yaml`, `ft-es-c3-tau.yaml`;
  - `specs/paper_gaps/` (preregistro, `run_gpu.sh`, evidencia);
  - `specs/ft_es_experiment/{preregistration.md,worker/prompt.md}`, `tests/unit/test_ft_es_specs.py`;
  - [[2026-12-09-paper-gap-runs]], [[2026-12-09-paper-gap-runs-plan]].
- **No tocados** (de otra sesión): `note21.md`, la nota y el prompt del plan del paper, las notas de outline y escritura.

## Problemas / bloqueos

- **Facturación** de las VMs viejas (arriba). Hay que avisar a Franco: su proyecto quedó sin facturación.
- **La VM se apaga sola al terminar** (`GAPS_SHUTDOWN=1`), así que para traer los resultados hay que volver a arrancarla. Con falta de stock de L4 eso puede tardar. Alternativa sin GPU: cambiar el tipo de máquina a uno sin GPU con la VM detenida `[hipótesis: no probado]`.
- **Codex:** la terminal del revisor (`t65`) sigue abierta hasta que Ciro acepte el resultado.

## Próximos pasos

Handoff: [[2026-12-09-ciro-paper-gap-runs-analysis]].
1. Esperar `GPU_DONE` o el apagado de `cv-l4`; leer `results/paper-gaps/RUNLOG.md`.
2. Traer las corridas y hacer las comparaciones de réplica (G1, G2), el reporte de ft-es checkpoint 3 y el análisis de H4 (antes, el test que reproduce la tabla 37).
3. Trabajo de CPU: H6 (C3) y `rows` (C4); H1, etiquetado por personas.
4. Conversar H5 y H7 con Ciro.
5. Borrar `cv-l4` cuando no haga falta (el disco cobra).

## Sin revisión humana

Todo lo de arriba salvo las decisiones de Ciro: los costos, los argumentos de las réplicas, las estimaciones de los subagentes, los arreglos de la revisión de Codex y el diseño del lanzador.

## Addendum 2026-12-10: la corrida terminó

- **Avance:** Ciro preguntó dos veces cómo iba.
- **Copia sin apagar la VM** (aprobado por Ciro): se copiaron las 4 specs terminadas mientras v2 corría. Un proceso mínimo en la GPU (`keeper.sh`) evitó el apagado automático: `RUNLOG` registra «not stopping the VM: GPU state is 'busy'». Así se copió v2 y la VM se detuvo a mano a las 01:10Z.
- **Réplicas:** 5 de 5 idénticas `[medido]`.
- **ft-es checkpoint 3:** `ft_report.py` en la laptop y RESULT.md.
- **H4:** un subagente escribió `analysis/gap_h4.py` y su test, que reproduce la fila MGSM de la tabla 37. Los commiteó (`27deb6f`) antes de leer los números, y después los corrió (`99f455a`).
- **Resultados** (commit `98e6cbd`, rama `cv/exp-paper-gap-results`, sin push): resumen en [[2026-12-09-paper-gap-runs-plan]], «Resultados».
- Reporte PDF en español: `reports/paper_gaps/huecos-paper-resultados.pdf` (11 páginas, 5 figuras, `check_numbers` OK). Lo armó un subagente (commits `58b962e`, `4d4e58c`, `8b94f92`, `0f1816b`). A pedido de Ciro incluye una sección «Resultados sin restas»: palabras rotas y aciertos por modelo, idioma y decodificador, con los tokens por forward medidos; el gráfico une solo los decodificadores de la misma familia. Sin revisión humana.
