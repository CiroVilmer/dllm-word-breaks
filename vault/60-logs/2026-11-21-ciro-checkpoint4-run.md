---
type: log
status: active
created: 2026-11-21
updated: 2026-11-21
author: ciro
written_by: claude-code
tags: [log, comparison-experiment, checkpoint-4, issue-27, l4, gcp, launch, monitoring]
stage: 2
branch: "cv/docs-checkpoint4-run-log"
prompt: "[[2026-11-21-ciro-checkpoint4-raw-data]]"
related: ["[[2026-11-20-ciro-checkpoint4-launch]]", "[[2026-11-20-ciro-checkpoint4-audit]]", "[[2026-11-20-audit-checkpoint4]]", "[[runbook-gcp-l4]]", "[[2026-11-13-franco-vm-setup]]", "[[2026-11-14-franco-checkpoint2-results]]", "[[open-questions]]"]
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
- **Datos crudos**: Ciro pidió traer también los run dirs (1,1 GB) y `metrics/` (1,2 GB) antes de apagar. No se pudo: el proyecto quedó con `billingEnabled: false` (ver Problemas).

## Decisiones

- Tope de 22 h para la corrida (20 L4-horas del checkpoint + 10 %, runbook E2) y de 2 h para el segundo arranque, que era solo de descarga (Ciro aprobó arrancar; el tope de 2 h lo elegí yo por ser más seguro).
- Liberar `git switch main` con backup + borrado de los 88 archivos idénticos, sin `-f` ni `git clean` (Ciro, 2026-11-21).
- `run.sh` con `| tee -a ~/cp4-run.out` dentro del tmux, para ver la salida si fallaba antes de `launch-env.txt`. Es la única diferencia con el comando del prompt.
- Copia del `autostop.log` viejo antes de sobrescribirlo, porque es la evidencia del apagado real del cp2 citada en el runbook.
- El log se llama `2026-11-21-ciro-checkpoint4-run` y no `…-checkpoint4-launch`, porque ese basename ya lo usa el prompt y el wikilink sería ambiguo.
- `metrics/` no fue en la primera descarga porque se regenera desde `runs/` con `bench.py score`. Después Ciro pidió todos los datos crudos, pero el billing lo bloqueó.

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
  - segundo arranque (descarga): desde las 12:33:02Z; el fin es **desconocido** (ver Problemas).
- No revisado por una persona: todo lo de arriba, los números del worker y su inferencia sobre la misma máquina.

## Archivos y ramas tocados

- Rama: `cv/docs-checkpoint4-run-log` (desde `main`), con este log, el prompt consumido, el prompt de relevo, [[runbook-gcp-l4]] y [[open-questions]].
- Rama local `cv/exp-comparison-cp4` (`add67c9`, del worker, traída por bundle): sin merge, sin push.
- Sin commitear en la laptop: `results/comparison-final/checkpoint-4/`, `results/cp4-dllm-{mgsm,flores,ifeval}/` (con los `items.csv`, gitignored) y `runs/worker/20261121T023304Z-ckpt-4/` (gitignored).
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
  - Consecuencias:
  - los run dirs (1,1 GB) y `metrics/` (1,2 GB) quedaron solo en el disco de la VM;
  - no sé si la VM se detuvo ni a qué hora, así que las horas del segundo arranque quedan sin cerrar;
  - qué hace GCP con el disco de un proyecto sin billing, y en qué plazo, no lo verifiqué.
- Stockout de L4 en us-central1-a en los dos arranques: intentos 11 y 6.

## Próximos pasos

- Franco: revisar el billing del proyecto y confirmar el estado de la VM. Después, con el prompt [[2026-11-21-ciro-checkpoint4-raw-data]], traer los run dirs y `metrics/`, y dejar la VM detenida.
- Ciro: revisar `RESULT.md` y `COST.md` del checkpoint 4, decidir cómo se lee el replicado en la misma máquina frente a la §7 de la preregistración, y decidir si los resultados se commitean en `main` (como en el cp3) y si `cv/exp-comparison-cp4` se mergea.
- Después, los humanos: correr `scripts/checkpoint4.py` (preregistración §5 y §6). En esta sesión no se corrió ni se sacó ninguna conclusión.
