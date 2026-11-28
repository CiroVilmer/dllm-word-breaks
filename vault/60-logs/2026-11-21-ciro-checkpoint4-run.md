---
type: log
status: active
created: 2026-11-21
updated: 2026-11-25
author: ciro
written_by: claude-code
tags: [log, comparison-experiment, checkpoint-4, issue-27, l4, gcp, launch, monitoring]
stage: 2
branch: "cv/docs-checkpoint4-run-log, cv/exp-checkpoint4-analysis"
prompt: "[[2026-11-25-ciro-nemotron-next-steps]]"
related: ["[[2026-11-20-ciro-checkpoint4-launch]]", "[[2026-11-21-checkpoint4-analysis]]", "[[2026-11-20-ciro-checkpoint4-audit]]", "[[2026-11-20-audit-checkpoint4]]", "[[runbook-gcp-l4]]", "[[2026-11-13-franco-vm-setup]]", "[[2026-11-14-franco-checkpoint2-results]]", "[[open-questions]]"]
---

# 2026-11-21 Checkpoint 4: lanzamiento en `fs-l4`, seguimiento y descarga

> Consumió el prompt [[2026-11-20-ciro-checkpoint4-launch]]. La sesión empezó el 2026-11-20 a la noche (hora de Argentina) y corrió casi entera el 2026-11-21 en UTC. Claude Code en la laptop de Ciro, con su `gcloud`; cada arranque de la VM lo aprobó Ciro. **Ningún humano revisó los resultados del worker ni este log.**

## Objetivo de la sesión

Correr el checkpoint 4 (issue #27) con el worker autónomo en la VM `fs-l4` de Franco, seguirlo cada 30 minutos hasta el final y traer a la laptop la rama del worker y las filas por ítem.

## Qué se hizo

- **Drift** [medido]: `main` en `2bb1f98`. La preregistración tiene la §13, `checkpoint-3` tiene `HUMAN_APPROVED` y `DONE`, y `checkpoint-4/` no existía. Tests del prompt (`test_worker_scripts`, `test_checkpoint4`, `test_threshold_prefix`): 90 passed y 1 skipped en la laptop, 91 passed en la VM.
- **`gcloud`**: el token estaba vencido; Ciro hizo `! gcloud auth login` (Windows, con navegador) y funcionó.
- **VM**: estaba `TERMINATED` desde el 2026-11-15, con un tope de 2 h. `set-scheduling --max-run-duration=22h --instance-termination-action=STOP`, después `start` en bucle; arrancó al intento 11 (stockout), a las **02:26:23Z** [medido].
- **Repo de la VM a `main`**:
  - estaba en la rama `cv/exp-comparison-cp3` (`c1f400e`) con 88 archivos sin trackear del checkpoint 3;
  - los 88 eran idénticos byte a byte a los de `main` (comparación de blobs con `git hash-object`) [medido];
  - `git switch main` se negó por esos archivos; con OK de Ciro: backup en `~/cp3-untracked-backup.tgz` (88 entradas), borrado de esos 88 y `git switch main`;
  - HEAD `2bb1f98`, árbol limpio, `uv sync --locked` en 2 s;
  - el bundle fue `3c525c4..main`, 8,4 MB, sha256 `e33185eb…`.
- **Chequeos antes de lanzar** [medido, 02:31Z]:
  - L4, driver 580.178.04, GPU libre, 63 GB libres;
  - FLORES+ (3 archivos) y 48 diccionarios;
  - archivo de la key con permisos 600 y una línea `sk-ant-` (no se imprimió);
  - run dir PARD MGSM del cp3 presente (400 samples, 92 MB);
  - claude 2.1.319, uv 0.13.8, Python 3.11.18, torch 2.9.1+cu128, transformers 4.57.6;
  - `settings_sha256` `e1388ddb…`, igual al del cp3;
  - el gate de `HUMAN_APPROVED` pasaba (mtime del checkout, más nuevo que el último `LAUNCH END`).
- **Lanzamiento**:
  - `run.sh` en tmux `worker`, por `gcloud compute ssh` + `sudo -iu franco`, a las **02:33:04Z**, con `WORKER_MAX_BUDGET_USD=80`;
  - `launch-env.txt`: `checkpoint: 4`, commit `2bb1f98`, `dirty: false`;
  - auto-stop en tmux `autostop` con `AUTOSTOP_CHECKPOINT=4`; el log viejo se guardó en `~/autostop.log.before-cp4`;
  - script de chequeo de solo lectura en `/home/franco/cp4-check.sh`.
- **Seguimiento**: loop de Claude Code cada 30 minutos (cron `7,37 * * * *`), 9 chequeos entre las 02:35Z y las 06:45Z, todos sanos. A las 07:15Z la VM estaba `TERMINATED`.
- **Por qué se apagó** [medido]: `gcloud compute operations list` muestra `compute.instances.guestTerminate` (usuario `system`) a las 07:12:43Z, o sea el auto-stop. Ciro aprobó un segundo arranque, con tope de 2 h: arrancó al intento 6, a las **12:33:02Z**.
- **Estado final en la VM** [medido]:
  - `DONE` a las 07:06Z;
  - en `RUNLOG.md` los tres jobs salieron con exit 0 y `LAUNCH END exit=0` está a las 07:06:14Z;
  - `~/autostop.log` llegó a 3/3 idle y apagó a las 07:12:05Z;
  - la sesión del worker terminó con `subtype: success`, 169 turnos y **16,28 USD**.

  | Job | START (Z) | Segundos | Exit |
  |---|---|---|---|
  | `cp4-dllm-mgsm` (L2R + replicado PARD) | 02:37:25 | 2771 | 0 |
  | `cp4-dllm-flores` (L2R + PARD) | 03:23:48 | 3084 | 0 |
  | `cp4-dllm-ifeval` (solo L2R) | 04:15:30 | 9718 | 0 |
- **Descarga a la laptop** (un `gcloud compute scp` por archivo; los sha256 coinciden con los de la VM) [medido]:
  - `cp4.bundle` = `2bb1f98..cv/exp-comparison-cp4`, 2,4 KB, `88af304f…`;
  - `cp4-results.tgz` = `checkpoint-4/` + `results/cp4-dllm-*/` sin `metrics/`, 0,7 MB, `53b48ee1…`. Trae `RESULT.md`, `COST.md`, las tablas, `report.json`, los `summary*.csv` y los tres `items.csv`;
  - `cp4-worker-runs.tgz` = `runs/worker`, 2,3 MB, `172d3008…`.
- **En la laptop**:
  - `git fetch` del bundle: rama local `cv/exp-comparison-cp4` = `add67c9`, que agrega los tres specs `cp4-dllm-*.yaml` sobre `main`;
  - tars extraídos en la raíz con `--skip-old-files` (los `items.csv` y `runs/` son gitignored; `checkpoint-4/` y `results/cp4-dllm-*/` quedan sin trackear y sin commitear);
  - en `add67c9`: `uv run pytest -q` dio 3140 passed, 0 failed, 37 skipped, 88 deselected, 3 xfailed (24 min 52 s), y `uv run ruff check .` quedó limpio [medido].
- **Datos crudos**: Ciro pidió traer también los run dirs (1,1 GB) y `metrics/` (1,2 GB) antes de apagar. En ese momento no se pudo, porque el proyecto había quedado con `billingEnabled: false` (ver Problemas). Cuando Franco restableció el billing y prendió la VM (15:32Z), los empaqueté en la VM (224 MB y 57 MB comprimidos), los bajé con los sha256 verificados, los extraje en el repo y detuve la VM a las 15:45:26Z [medido].

- **Análisis de resultados (pedido de Ciro, misma sesión):**
  - Rama `cv/exp-checkpoint4-analysis` (desde `cv/docs-checkpoint4-run-log`). Nota de investigación escrita antes del código: [[2026-11-21-checkpoint4-analysis]].
  - `scripts/checkpoint4.py --pard-ifeval cp3` → `checkpoint-4/analysis/tables/` (no a `tables/`, para no pisar el `scores.csv` del worker).
  - Dos subagentes en paralelo:
    - el mecanismo de la §8 (`analysis/divergence.py`, 19 tests, y `checkpoint-4/analysis/mechanism.py`);
    - las figuras de la §10 y los extras (`checkpoint-4/plots/make_plots.py`).
  - Al mirar las salidas crudas agregué `examples.py` y `flores_preamble.py`.
  - PDF en español: `reports/checkpoint_4/checkpoint-4-analisis.pdf` (24 páginas; reutiliza `reports/experiment_1/pdfkit.py`; cada número sale de un CSV, salvo las 4,33 L4-horas, que se citan de `COST.md`).

- **Discusión del Cuadro 13 y segunda ronda de medición (2026-11-22):**
  - Ciro planteó sus hipótesis: que Fast-dLLM v2 es un fine-tune en inglés y perdió el español, y que el objetivo de difusión va en otra dirección que next-token prediction.
  - Dos agentes de investigación revisaron el paper de Fast-dLLM v2 (la Tabla 1 y el control Nemo-FT, verificados en el PDF), la construcción de IFEval_es y de MGSM, y la literatura sobre olvido multilingüe.
  - Con el OK de Ciro: FLORES+ re-puntuado con la línea de la traducción, IFEval por tipo de instrucción, MGSM con `strict-match` (no sirve: da 0 % en todo) y el idioma de una muestra de LLaMA-Nemotron (0 de 1.600 en español).
  - Documento corto `reports/checkpoint_4/checkpoint-4-lectura-critica.pdf` (7 páginas, para el equipo y el profesor); el análisis completo quedó en `reports/checkpoint_4/completo/`, como pidió Ciro.
  - Revisión de Ciro sobre ese documento: no usar G (la diferencia de diferencias) sino los puntajes reales de cada modelo e idioma; sacar de la propuesta el paso de corregir la medición; agregar el plan de entrenamiento del issue #27 (control en 1.5B, como autoregresivo y como difusión, y conversión con datos en español). Hecho. El análisis completo conserva G porque es parte del análisis preregistrado.
  - Segunda revisión de Ciro: el documento corto queda solo con los puntajes oficiales; los puntajes corregidos de FLORES+ (línea de la traducción: no descarta ítems, cambia el texto puntuado en 153 de 962 salidas en español de L2R y PARD, los mismos ítems en los dos planners) y de IFEval quedan solo en el completo, porque confunden y el efecto ya es chico.
  - **2026-11-22: Ciro revisó el documento corto** (`reports/checkpoint_4/checkpoint-4-lectura-critica.pdf`, 8 páginas) y lo dio por revisado. El análisis completo (`completo/`) y los scripts no tuvieron una revisión humana tabla por tabla. Pidió mergear a `main` para que el equipo siga desde ahí.
  - **2026-11-23: issue #29 publicado para Juan** (https://github.com/CiroVilmer/dllm-planners/issues/29), con el visto bueno de Ciro: resultados del checkpoint 4, la rama del modelo según la regla del #27 y dónde está cada archivo. Se borraron las ramas locales ya mergeadas (`cv/docs-checkpoint4-run-log`, `cv/exp-checkpoint4-analysis`, `cv/exp-comparison-cp4`).
  - **Trabajo en paralelo:** Franco tiene `fs/exp-cp4-mechanism` (2026-11-22), con su propio análisis de primera divergencia en `results/comparison-final/checkpoint-4/mechanism/`. No choca con `checkpoint-4/analysis/mechanism/`, pero es el mismo análisis hecho dos veces: hay que compararlos.
  - **2026-11-25:** Juan abrió el #30 (Nemotron-Labs-Diffusion-3B y un modelo de latencia de la brecha de velocidad del español). Prompt de relevo para la próxima sesión: [[2026-11-25-ciro-nemotron-next-steps]].

## Decisiones

- Tope de 22 h para la corrida (20 L4-horas del checkpoint + 10 %, runbook E2) y de 2 h para el segundo arranque, que era solo de descarga (Ciro aprobó arrancar; el tope de 2 h lo elegí yo por ser más seguro).
- Liberar `git switch main` con backup + borrado de los 88 archivos idénticos, sin `-f` ni `git clean` (Ciro, 2026-11-21).
- `run.sh` con `| tee -a ~/cp4-run.out` dentro del tmux, para ver la salida si fallaba antes de `launch-env.txt`. Es la única diferencia con el comando del prompt.
- Copia del `autostop.log` viejo antes de sobrescribirlo, porque es la evidencia del apagado real del cp2 citada en el runbook.
- El log se llama `2026-11-21-ciro-checkpoint4-run` y no `…-checkpoint4-launch`, porque ese basename ya lo usa el prompt y el wikilink sería ambiguo.
- `metrics/` no fue en la primera descarga porque se regenera desde `runs/` con `bench.py score`. Después Ciro pidió todos los datos crudos, pero el billing lo bloqueó.

- Reorientar la línea principal al lado modelo, con el planner como línea secundaria de integridad del texto: es la propuesta del documento corto. Ciro pidió que el documento proponga una dirección concreta (2026-11-22); la decisión final es del equipo con el profesor.

## Hallazgos

- **Lo que reporta el worker** (`results/comparison-final/checkpoint-4/RESULT.md`), solo descriptivo, **sin revisión humana**:
  - replicado PARD MGSM contra el checkpoint 3: **400/400 ítems con tokens idénticos** (es 200/200, en 200/200). La rama de IFEval quedó **sin rerun de PARD**: el spec de IFEval tiene solo L2R y se usa la celda PARD del cp3;
  - el L2R check pasó: 327/327 (es) y 346/346 (en) pasos en las dos primeras trazas, y después ninguna violación en las 3306 trazas L2R;
  - celdas completas: MGSM 2 × 400, FLORES+ 2 × 1924, IFEval 982;
  - GPU: 4,33 L4-horas, contra unas 5,1 proyectadas en la preregistración §7.
- **Advertencia del worker** (RESULT.md, Failures): el replicado no responde la pregunta entre VMs para la que estaba pensado. El checkpoint 3 corrió en la misma `fs-l4` (consistente con el prompt de arranque y con el `launch-env.txt` del cp3), así que el 400/400 es identidad **en la misma máquina**. La pregunta entre VMs sigue abierta (actualizada en [[open-questions]]). Esto afecta cómo se lee la §7 de la preregistración; lo tiene que decidir Ciro.
- Sobre la mecánica de la VM:
  - lanzar `run.sh` por SSH desde Claude Code funciona [medido, n = 1];
  - segundo apagado real del auto-stop [medido, n = 1];
  - un `~` sin comillas en `--command` se expande al home del usuario SSH.

  Los tres van al runbook ([[runbook-gcp-l4]] E3, E6 y "Si algo falla").
- **Horas de VM de `fs-l4`** [medido: timestamps de GCP]:
  - corrida: de 02:26:23Z a 07:13:07Z, unas **4,78 h** (los jobs GPU suman 4,33 h según `COST.md`);
  - segundo arranque (descarga): de 12:33:02Z a 13:17:33Z, unas 0,74 h. Lo detuvo Google: `stop` por `gce-control-project-clh-flows@prod.google.com` y `cloud-cluster-manager@prod.google.com` (`gcloud compute operations list`);
  - arranques de Franco: de 15:01:23Z a 15:03:25Z (los detuvo él), y de 15:32:08Z a 15:45:26Z (la detuve yo después de la descarga de datos crudos).
- No revisado por una persona: todo lo de arriba, los números del worker y su inferencia sobre la misma máquina.

- **Análisis del checkpoint 4** [medido; nadie lo revisó; detalle en el PDF]:
  - FLORES+: Q1 +0,40 [+0,29; +0,50] y Q2 +0,23 [+0,10; +0,36] chrF++, los dos «presentes», no relevantes: fila 3 de la §6.
  - Accuracy (MGSM + IFEval): Q1 +0,72 [−0,87; +2,32] pp, «no distingue 0 de 2 pp».
  - Palabras rotas en FLORES+ (PARD − L2R): +0,47 [+0,38; +0,56] por 100 palabras; la métrica no está validada.
  - Ninguna primera divergencia cae en un token que PARD reveló solo.
  - **No preregistrado:** el corte de FLORES+ puntúa un preámbulo en 15,9 % de las salidas en español de L2R y PARD. Sin esos pares, G(L2R) en FLORES+ baja de +4,05 a −0,32 chrF++. Puede afectar a los checkpoints 1 a 3 ([[open-questions]]).

- **Segunda ronda** [medido, sin revisión humana]:
  - Con la línea de la traducción, la brecha extra del español en FLORES+ desaparece para k = 1, threshold, L2R y PARD, y sigue para co-reveal con k ≥ 2.
  - La brecha extra en IFEval baja de +5,1 a +2,4 pp sin `no_comma` ni `end_checker`, las dos instrucciones que chocan con las despedidas nuevas.
  - MGSM (+15 pp) es la única brecha extra robusta.
  - Los datos de adaptación no tienen español en la muestra.
  - Ver [[fast-dllm-v2-paper]].

## Archivos y ramas tocados

- Rama: `cv/docs-checkpoint4-run-log` (desde `main`), con este log, el prompt consumido, el prompt de relevo, [[runbook-gcp-l4]] y [[open-questions]].
- `main`: Franco mergeó `add67c9` (specs del worker) y `513f5cf` (resultados del cp4: 54 archivos idénticos byte a byte a la descarga de la VM, más la traza del worker pasada por `redact_trace.py`). En `origin/main` no hay ni `sk-ant-` ni `ANTHROPIC_API_KEY=` [medido]. Esta rama está rebaseada sobre `513f5cf`.
- **Datos crudos en la laptop** (gitignored), del arranque de las 15:32Z [medido]:
  - `cp4-run-dirs.tgz`, 224 MB, sha256 `2463dbd2…`, con los 5 run dirs `runs/cp4-dllm-*` completos (400, 400, 1924, 1924 y 982 samples, cada uno con `manifest.json`);
  - `cp4-metrics.tgz`, 57 MB, `4d57c4df…`, con `results/cp4-dllm-*/metrics/`;
  - los `items.csv`, los logs de cada job, `notes.log` y `runs/worker/20261121T023304Z-ckpt-4/` vienen de la primera descarga.
  - Para el análisis de mecanismo (§8) ya no falta nada del cp4.
- PR: ninguno.
- VM `fs-l4`, como `franco`:
  - repo en `main` (`2bb1f98`), con la rama `cv/exp-comparison-cp4`;
  - `~/cp3-untracked-backup.tgz`, `~/cp4.bundle`, `~/cp4-download/`;
  - los scripts `~/cp4-{check,compare,switch,prelaunch,after,pack}.sh`;
  - `~/cp4-run.out` y `~/autostop.log.before-cp4`.
- Como `cirov`: copias de los paquetes en `/home/cirov/`.

## Problemas / bloqueos

- **Billing desactivado en `dllms-planners-franco`**: `gcloud billing projects describe` da `billingEnabled: false` (el proyecto sigue `ACTIVE`; el billing de `dllm-planners` de Ciro sigue activo), y `describe`, `ssh` y `scp` fallan con "This API method requires billing to be enabled".
  - **Cuándo** [medido: logs locales de `gcloud`, `%APPDATA%\gcloud\logs\2026.11.21\`]: el último comando OK fue un `scp` a las 12:35:15Z y el primer error es de las 13:34:10Z. No tiene relación con el apagado de las 07:12Z, que fue el auto-stop al terminar (`~/autostop.log`: "idle checks 3/3… stopping the VM").
  - **SSH directo** a la última IP externa (`34.71.244.153`, sin pasar por la API): timeout a las ~14:25Z [medido]. Probablemente la VM está detenida `[hipótesis]`.
  - **Causa: desconocida.** Ciro no tiene permisos sobre el billing account `01BBBC-…` ni sobre los logs del proyecto.
    - Estimación del gasto en `fs-l4` `[hipótesis]`: unas 34 h de VM entre el cp2, el cp3 y el cp4, a unos 0,85 USD/h (precio de terceros en [[2026-10-22-gcp-education-credits-gpu]], no verificado), más el disco de 150 GB. Da unos 33 USD de un cupón de hasta 50 USD, así que el fin del crédito no se explica solo con esto.
    - Otras causas posibles `[hipótesis]`: precio real más alto, cupón de menos de 50 USD, otros consumos en esa cuenta, o una desvinculación manual.
    - Lo puede ver Franco en la consola: Billing → Overview/Credits (crédito restante, cuenta abierta o cerrada) y la Activity del proyecto entre las 12:35 y las 13:34Z.
  - **Hora precisa del corte** [medido: `gcloud compute operations list`]: Google detuvo la VM a las 13:17:33Z, lo que encaja con que el billing se haya caído ahí.
  - **Resuelto:** Franco vinculó el proyecto a otro billing account (`01CC41-…`, antes `01BBBC-…`) y la VM volvió a arrancar; los datos crudos estaban intactos y se bajaron. Por qué se cayó el billing sigue sin saberse.
- Stockout de L4 en us-central1-a en los dos arranques: intentos 11 y 6.

## Próximos pasos

- Ciro: leer el PDF del análisis y decidir qué hacer con el preámbulo de FLORES+ (¿cambiar el corte y recalcular FLORES+ de los checkpoints 1 a 4?), antes de llevar las lecturas al profesor.
- Hecho en esta misma sesión: la descarga del prompt [[2026-11-21-ciro-checkpoint4-raw-data]] (queda `consumed`). `fs-l4` está `TERMINATED` desde las 15:45:26Z.
- Ciro: revisar `RESULT.md` y `COST.md` del checkpoint 4 y decidir cómo se lee el replicado en la misma máquina frente a la §7 de la preregistración. Los resultados ya están en `main` (Franco).
- Franco: averiguar por qué se cayó el billing account `01BBBC-…` (crédito, cuenta cerrada o desvinculación).
- Después, los humanos: correr `scripts/checkpoint4.py` (preregistración §5 y §6). En esta sesión no se corrió ni se sacó ninguna conclusión.
