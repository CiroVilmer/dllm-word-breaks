---
type: log
status: active
created: 2026-11-13
updated: 2026-11-13
author: franco
written_by: claude-code
tags: [log, comparison-experiment, checkpoint-2, l4, gcp, vm-setup]
stage: both
branch: "fs/chore-vm-setup-ckpt2"
prompt: "[[2026-11-13-franco-checkpoint2-review]]"
related: ["[[2026-11-12-ciro-franco-vm-setup]]", "[[2026-11-12-ciro-checkpoint2-prep]]", "[[runbook-gcp-l4]]", "[[2026-11-09-vm-prelaunch-checks]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# 2026-11-13 Setup de la VM L4 de Franco para el checkpoint 2

> Consumió el prompt [[2026-11-12-ciro-franco-vm-setup]]. Todo lo `[medido]` de abajo es n = 1 VM, una repetición, corrido por Claude Code con aprobación de Franco. Ciro revisó la VM y confirmó que está lista para empezar (2026-11-13, mensaje relayado por Franco); el resto del log no lo revisó una persona.

## Objetivo de la sesión

Dejar la VM L4 del proyecto de Franco (`dllms-planners-franco`) lista para que el worker corra el checkpoint 2 igual que en la VM de Ciro, y darle acceso SSH a Ciro. No se lanza el worker.

## Qué se hizo

- **Drift:** `main` en `67c9159`, limpio; `checkpoint-1/HUMAN_APPROVED` presente; `prompt-final.md` dice "the grouping arms (E3b) at k = 2". Laptop: `uv run pytest -q` 3050 passed, 0 failed, 57 skipped, 3 xfailed; `ruff check .` limpio [medido].
- **La VM no existía** (el prompt suponía que sí): el proyecto no tenía instancias ni discos [medido]. Con OK de Franco se creó `fs-l4`. Cuotas `GPUS_ALL_REGIONS`, `NVIDIA_L4_GPUS`, `PREEMPTIBLE_NVIDIA_L4_GPUS` = 1 [medido].
- **Stockout:** g2-standard-8 + 1 L4 sin stock en us-central1-a, b y c (las únicas zonas de la región con L4); un bucle de reintento la creó en **us-central1-a** al intento 28, ~21 min después (13:35 UTC) [medido].
- **Creación** (CLI):
  ```
  gcloud compute instances create fs-l4 --zone=us-central1-a --machine-type=g2-standard-8 \
    --accelerator=type=nvidia-l4,count=1 --provisioning-model=STANDARD --maintenance-policy=TERMINATE \
    --max-run-duration=4h --instance-termination-action=STOP \
    --image-project=deeplearning-platform-release --image=common-cu129-ubuntu-2404-nvidia-580-v20261019 \
    --boot-disk-size=150GB --boot-disk-type=pd-balanced --metadata=install-nvidia-driver=True
  ```
  La imagen se fijó a `v20261019` (deprecada, se acepta con aviso) porque era la vigente de la familia `common-cu129-ubuntu-2404-nvidia-580` cuando Ciro creó su VM (2026-10-24); la familia hoy apunta a `v20261111`. Que sea exactamente la de Ciro es `[hipótesis]`: Ciro lo confirma con `gcloud compute disks describe dllm-research-l4 --zone us-central1-a --format='value(sourceImage)'`.
- **Dentro de la VM** (usuario `franco`, home `/home/franco`): uv 0.13.8; repo por bundle completo (`git bundle create main.bundle main`, 13 MB, `git clone` + `git checkout main`) en `~/dllm-planners`, HEAD `67c9159`, limpio, `origin` = el bundle (sin credenciales de git); `uv sync --locked` 3 min 31 s; `git config --global user.name/email`; tmux 3.4 (venía con la imagen); `DISABLE_AUTOUPDATER=1` en `~/.bashrc` para que claude no cambie de versión; sin `HF_HOME` (caché única `~/.cache/huggingface`) [medido].
- **Secretos** (los escribió Franco con `read -rsp` desde `gcloud compute ssh`, nunca en el chat del agente): `~/dllm-planners/.env` con `HF_TOKEN` (600; `whoami` OK, acceso a `openlanguagedata/flores_plus` OK) y `~/.config/dllm-worker/anthropic.env` con `ANTHROPIC_API_KEY` (600, una línea `sk-ant-`). Verificados con `grep -c`, sin imprimirlos. La key de Anthropic **no** se probó contra la API (gastaría crédito de Ciro) [medido: formato y permisos solamente].
- **Datos:** `build_benchmarks.py build flores-plus-devtest`: 2024 ítems, piloto 100, main 1924; sha256 del main `8b40adb4fb1d…` = el `dataset_sha` de `results/cp1-main-flores/report.json` (mismo archivo que el checkpoint 1) [medido]. `fetch_dictionaries.py`: 48 archivos en `.cache/hunspell/`. `download_models.py fast-dllm-v2-7b`: 89 s, 14,20 GiB.
- **Claude CLI** 2.1.319 con el instalador nativo (`bash install.sh 2.1.319`), igual que Ciro [medido].
- **Chequeos** (logs crudos en la VM, `~/prelaunch/`; corrieron en tmux):

  | Paso | Exit | Tiempo | Resultado |
  |---|---|---|---|
  | `uv run pytest -q` | 1 | 492 s | 3033 passed, **2 failed**, 72 skipped (ver Hallazgos) |
  | `check_env.py --forward fast-dllm-v2-7b` | 0 | 13 s | logits finitos, bf16 nativo, pico 14,25 GiB |
  | `DLLM_PARITY_MODEL=fast-dllm-v2-7b pytest -m gpu tests/gpu/test_parity_gpu.py -rA` | 0 | 92 s | **15 passed** (Ciro: 15) |
  | `pytest -m gpu tests/gpu/test_batch_v2_gpu.py -rA` | 0 | 49 s | **2 passed** (Ciro: 2) |

  Pico de `nvidia-smi memory.used` en todo el bloque: 15 204 MiB.
- **Checklist de lanzamiento (lo que mira `run.sh`)**, todo OK [medido 2026-11-13T14:0x]: checkpoints 0 y 1 `DONE`, 2 sin `DONE`; `HUMAN_APPROVED` (mtime = hora del clon) más nuevo que el último `LAUNCH END` y que todo `end_epoch` del checkpoint 1; 0 jobs `RUNNING` del checkpoint 1; 104 GB libres (mínimo 40); 3 archivos `flores-plus-devtest-v1*.jsonl`; 48 diccionarios; archivo de la key (600); `claude`, `uv`, `nvidia-smi` en el PATH y `nvidia-smi` responde; `CLAUDECODE` sin definir; checkout limpio.
- **Auto-stop** `~/autostop.sh`: escrito, probado en dry-run en la laptop y en la VM (5 casos, ver [[runbook-gcp-l4]] E6) y documentado en la Parte E6 del runbook. `sudo -n true` funciona. No se probó un apagado real.
- **IAM para Ciro** (con OK de Franco), sobre su cuenta institucional (no se escribe acá): `roles/compute.instanceAdmin.v1` y `roles/compute.osAdminLogin` en el proyecto, `roles/iam.serviceAccountUser` sobre la service account default de Compute. Verificado con `get-iam-policy` [medido]. Base: doc de GCP "Set up OS Login", tabla "Assign OS Login IAM roles" `[fuente: docs.cloud.google.com/compute/docs/oslogin/set-up-oslogin]`. OS Login no está activado (sin `enable-oslogin` en metadata de proyecto ni de instancia) [medido]; la cuenta de Ciro es de la misma organización, así que no hace falta `osLoginExternalUser`.

## Entorno: fs-l4 vs VM de Ciro

| | `fs-l4` (Franco) [medido] | `dllm-research-l4` (Ciro) [de launch-env.txt y el runbook] |
|---|---|---|
| Zona / máquina | us-central1-a, g2-standard-8, 1 L4, **STANDARD** | us-central1-a, g2-standard-8, 1 L4, SPOT (según [[2026-11-09-vm-prelaunch-checks]]) |
| Imagen | `common-cu129-ubuntu-2404-nvidia-580-v20261019` | familia `common-cu129-ubuntu-2404-nvidia-580` (versión sin registrar) |
| Disco | 150 GB pd-balanced | 150 GB pd-balanced |
| OS | Ubuntu 24.04.5 LTS | Ubuntu 24.04 |
| Driver / GPU | 580.178.04, NVIDIA L4 23034 MiB | 580.178.04, NVIDIA L4 23034 MiB |
| Python | **3.11.18** | **3.11.17** |
| torch / CUDA | 2.9.1+cu128 / 12.8 | 2.9.1+cu128 |
| transformers | 4.57.6 | 4.57.6 |
| claude | 2.1.319 | 2.1.319 |
| uv.lock | el de `67c9159` | el del commit de cada lanzamiento |

Diferencias para Ciro: Python 3.11.18 vs 3.11.17 (patch de CPython; que no cambie tokens es `[hipótesis]`, no se midió), STANDARD vs SPOT (no toca la numérica) y la versión exacta de la imagen (sin confirmar).

## Decisiones

- Crear la VM con la imagen fijada a `v20261019` y no la última de la familia, para acercarse al driver y al sistema de la VM de Ciro (Franco, 2026-11-13).
- Nombre `fs-l4` (convención `<iniciales>-l4` del runbook).
- La VM **queda prendida** al final de la sesión, por pedido de Franco (2026-11-13), en vez de detenida como decía el prompt. Igual tiene `--max-run-duration=4h` con STOP desde las 13:35 UTC: se detiene sola a las ~17:35 UTC.
- El ajuste del test (abajo) va en la rama y en `main` de la laptop; la VM queda en `67c9159`, el commit del prompt.

## Hallazgos

- **Fallo del test solo en una L4** `[medido]`: `tests/integration/test_run_writer.py` simula un cambio de GPU poniendo `hardware.gpu = "NVIDIA L4"`; en una L4 ese es el valor real, el manifiesto no cambia y fallan `test_reopening_with_another_provenance_is_refused[hardware.gpu-…]` y `test_allowed_provenance_change_appends_a_session_and_continues[hardware.gpu-…]`. Es un defecto del test, no del harness. Se cambió el valor a `"Fake GPU (never real hardware)"`; el archivo pasa 27/27 en la laptop y en la VM (probado con el archivo copiado y revertido después). No afecta al worker.
- `git clone` de un bundle completo avisa "remote HEAD refers to nonexistent ref" (el bundle no trae `HEAD`); `git checkout main` lo resuelve [medido].
- El SSH del navegador entraría con otro usuario de VM que `gcloud compute ssh` desde WSL (`franco`); los secretos se escribieron desde `gcloud compute ssh` para que queden en `/home/franco` [hipótesis sobre el usuario del navegador: no se probó].
- En WSL, `gcloud auth login` no abre el navegador y `! gcloud auth login --no-launch-browser` dentro de Claude Code no tiene stdin (EOFError); funcionó un login en segundo plano que leía el código desde un archivo [medido].

## Archivos y ramas tocados

- Rama `fs/chore-vm-setup-ckpt2`: `vault/70-prompts/2026-11-12-ciro-franco-vm-setup.md` (consumido), `vault/55-runbooks/runbook-gcp-l4.md` (Parte C pasos 4 y 5; Parte E6 auto-stop nueva), `tests/integration/test_run_writer.py` (valor de GPU del test), este log.
- VM `fs-l4`: `~/dllm-planners` (limpio en `67c9159`), `~/autostop.sh`, `~/prelaunch.sh` y `~/prelaunch/` (logs), `~/test_autostop.sh`, `~/main.bundle`, `~/.bashrc` (`DISABLE_AUTOUPDATER=1`).

## Horas de VM

- 13:35Z a 14:23Z (~0,8 h): setup y chequeos.
- 14:23Z: detenida para cambiar el tope (GCP no deja cambiar `--max-run-duration` con la VM prendida: "Max run duration cannot be changed while the instance is running" [medido]); `set-scheduling --max-run-duration=41h --instance-termination-action=STOP` (147600 s).
- `start` con stockout en us-central1-a: arrancó al intento 12, a las 14:37Z [medido]. Después del arranque: GPU, driver, HEAD `67c9159` limpio, secretos (600), `~/autostop.sh`, 15 GB de caché HF, 105 GB libres y claude 2.1.319 intactos [medido].
- Queda **prendida** (pedido de Franco) desde 14:37Z, con tope de 41 h: se detiene sola a más tardar ~2026-11-15T07:37Z.

## Comandos de lanzamiento (los corre una persona)

El tope de 41 h ya está puesto desde el arranque de las 14:37Z (el reloj corre desde el arranque, no desde el lanzamiento del worker). Si se lanza mucho más tarde, o después de cualquier detención, repetir en la laptop (runbook E2):
```
gcloud compute instances stop fs-l4 --zone us-central1-a
gcloud compute instances set-scheduling fs-l4 --zone us-central1-a --max-run-duration=41h --instance-termination-action=STOP
gcloud compute instances start fs-l4 --zone us-central1-a
```
Entrar: `gcloud compute ssh fs-l4 --zone us-central1-a`.
En la VM, en tmux (ventana 1 el worker, ventana 2 el auto-stop, **después** de arrancar el worker):
```
tmux new -s worker
cd ~/dllm-planners && WORKER_MAX_BUDGET_USD=80 bash specs/comparison_experiment/worker/run.sh
# Ctrl-b c  (ventana nueva)
bash ~/autostop.sh
# Ctrl-b d  (desacoplar)
```
Si hay stockout al hacer `start`, reintentar en bucle (la VM está atada a us-central1-a; no se mueve de zona sin recrearla).

## Lanzamiento del checkpoint 2

- Franco lanzó `run.sh` en tmux (`worker`) a las **2026-11-13T14:47:05Z** [medido: `checkpoint-2/launch-env.txt`]: commit `67c9159`, `dirty: false`, claude 2.1.319, `claude-opus-5-5` xhigh, budget USD 80, `settings_sha256` `e1388ddb…` (igual al del checkpoint 1), L4 580.178.04. Sesión `runs/worker/20261113T144705Z-ckpt-2/`.
- Primer job GPU `cp2-arms-mgsm` arrancó a las 14:48:40Z; a los ~2 min, GPU al 100 % y 16 GB usados [medido]. El worker creó la rama local `cv/exp-comparison-cp2`.
- `stderr.log`: "Ignoring 17 permissions.allow entries from .claude/settings.json: this workspace has not been trusted". Son las reglas del repo para sesiones humanas; los permisos del worker vienen de `worker/settings.json` (`--settings`). En el checkpoint 1 de Ciro también se denegaron `git branch -a` y `ruff format --check`, que están en esas 17 reglas, así que **probablemente** allá también se ignoraban `[hipótesis: no hay stderr del checkpoint 1 en el repo]`. Denegaciones hasta 14:50Z: `ls ~/.cache/huggingface/hub`, `git checkout -b` (el worker usó `git switch -c`, que sí está permitido), `pytest -q tests/unit -rs`. Ninguna bloquea.
- Un `~/autostop.sh` lanzado fuera de tmux antes del worker se cortó (lo corté yo para empezar limpio). Después Franco lo relanzó en una terminal SSH común (fuera de tmux: muere al cerrarla), así que lo dejé además en su propia sesión de tmux: `tmux new -d -s autostop "bash ~/autostop.sh 2>&1 | tee -a ~/autostop.log"` (14:54:45Z; vigila el checkpoint 2) [medido]. Dos copias no se estorban: las dos apagan con la misma condición.
- Estado a las 14:54Z [medido]: `run.sh`, `ticker.sh` y `claude -p` vivos; `cp2-arms-mgsm` en el brazo `one-per-word` (celda `…-k2-gopw-b16-s0`), batch 4, ~48 s por batch de 16; GPU 76–100 %, 16,3 GB; 105 GB libres; sin denegaciones nuevas.

## Problemas / bloqueos

- Stockout de L4 en las tres zonas de us-central1 durante ~21 min.
- Ninguno abierto en el setup. La revisión humana del checkpoint 2 queda pendiente.

## Cómo mirar el avance

Desde la laptop: `gcloud compute instances describe fs-l4 --zone us-central1-a --format="value(status)"` (RUNNING / TERMINATED). En la VM (`gcloud compute ssh fs-l4 --zone us-central1-a`, después `cd ~/dllm-planners`):
```
bash specs/comparison_experiment/worker/job.sh status        # un job por línea: RUNNING / DONE / FAILED / LOST
cat results/comparison-final/checkpoint-2/RUNLOG.md          # START / END de cada job y LAUNCH END al terminar
tail -n 5 results/comparison-final/checkpoint-2/PROGRESS.md  # ticker, una línea cada 15 min
tail -n 3 results/comparison-final/checkpoint-2/jobs/*/log   # batches del job en curso
tail -n 3 ~/autostop.log                                     # qué ve el auto-stop
ls results/comparison-final/checkpoint-2/DONE                # existe cuando el worker terminó el checkpoint
```
Ver el worker en vivo: `tmux attach -t worker` (salir con `Ctrl-b d`, nunca `Ctrl-c`).

## Próximos pasos

- Cuando aparezca `DONE` (o la VM se detenga), seguir [[2026-11-13-franco-checkpoint2-review]]: traer los resultados (runbook E5) y revisar.
- Revisar el checkpoint 2 cuando el worker escriba `DONE` y crear `HUMAN_APPROVED` (una persona).
- Ciro no registró la versión exacta de imagen de su VM; queda como diferencia posible sin confirmar.
- No revisado por una persona: todo lo de este log.
