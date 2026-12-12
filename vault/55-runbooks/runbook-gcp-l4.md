---
type: map
status: active
created: 2026-10-22
updated: 2026-12-12
author: ciro
written_by: claude-code
tags: [map, gpu, runbook, cloud, gcp]
stage: both
related: ["[[2026-10-22-gcp-education-credits-gpu]]", "[[2026-10-17-cloud-gpu-options]]", "[[runbook-gpu-4090]]", "[[models-comparison]]", "[[ADR-0010-model-handling]]", "[[2026-11-08-launch-readiness]]", "[[open-questions]]", "[[project-overview]]"]
---

# Runbook: GPU L4 en Google Cloud con los créditos de la materia

> Guía práctica para usar una NVIDIA L4 (24 GB) en Compute Engine con los créditos educativos (50 USD por persona). Investigación y fuentes: [[2026-10-22-gcp-education-credits-gpu]]. **Probado hasta `check_env.py`**: los pasos 1 a 5 los hizo Ciro el 2026-10-22 y la Parte B y la Parte C hasta la puerta 6 el 2026-10-24, en su proyecto `dllm-planners` (VM `dllm-research-l4`) [medido: n = 1 cuenta, 1 VM]. Lo que sigue (descargar pesos, corridas, scp, costos reales) no se probó: está en `[hipótesis]` hasta que alguien lo corra y corrija acá. La Parte E (lanzar el worker autónomo del experimento de comparación) se escribió el 2026-11-08 a partir de scripts con tests de CPU y de la documentación de Google y de Claude Code; ningún paso de la Parte E se corrió todavía en la VM `[hipótesis]`. Los nombres de menú están como los muestra la consola en español. Sin revisión humana.

## Cómo nos ayuda

- **Una segunda GPU de 24 GB, aparte de la 4090.** La 4090 la comparten cuatro personas; con esto cada uno tiene una L4 propia en su proyecto, sin coordinar turnos. Con 50 USD son ~65-70 h de `g2-standard-4` on-demand por persona (~270 h entre los cuatro) `[hipótesis]`, aritmética con precios de terceros.
- **Misma VRAM y misma arquitectura que la 4090.** L4 y RTX 4090 son Ada (cc 8.9): bf16 nativo y 24 GB. Lo que entra en la 4090 debería entrar en la L4: según la aritmética de [[models-comparison]] `[hipótesis]`, Dream-7B, LLaDA-8B y Fast-dLLM v2 7B en bf16 sin cuantizar. Las GPUs de desarrollo locales (6 GB) no los cargan.
- **Para probar.** Smoke tests de modelos grandes, pins de torch y transformers con pesos reales (pregunta abierta en [[open-questions]]), paridad en bf16 (hasta ahora solo hay paridad en fp16 en la 2060) y cuánto cambian las salidas entre fp16 y bf16 (ver [[H-001-co-reveal-broken-words]] y [[2026-10-19-ciro-fast-dllm-v2-first-runs]]).
- **Para benchmarks de planners.** Comparaciones de planners (calidad vs NFE real) si la comparación entera corre en la misma L4. Ver "Reglas para benchmarks" abajo: el reloj de la L4 no se compara con el de la 4090.

### Estado del harness para la comparación

`configs/models.yaml` fija las revisiones de `fast-dllm-v2-7b`, `llada-8b-instruct` y `qwen2.5-7b-instruct-ar` (además de `dream-7b-instruct`, `fast-dllm-v2-1.5b`, `qwen3-0.6b-mdlm` y otros chicos) [medido: `configs/models.yaml`, 2026-11-08]. El experimento de comparación lo corre un worker autónomo (`claude -p`) con `specs/comparison_experiment/worker/prompt-final.md`; el lanzador, el wrapper de jobs y el ticker están en `specs/comparison_experiment/worker/` (Parte E).

## Costos (resumen)

| Qué | Precio | Cuándo se cobra |
|---|---|---|
| `g2-standard-4` (4 vCPU, 16 GB RAM, 1 L4) | ~0.71 USD/h on-demand; Spot ~0.33-0.65 USD/h `(terceros)` | por segundo (mínimo 1 min) **solo con la VM encendida** |
| `g2-standard-8` (8 vCPU, 32 GB RAM, 1 L4) | ~0.85 USD/h on-demand `(terceros)` | idem |
| Disco pd-balanced | ~0.10 USD/GB-mes `(terceros)`; 100 GB ≈ 10 USD/mes | **siempre**, aunque la VM esté apagada |
| IP externa efímera | ~0.005 USD/h `[no verificado]` | con la VM encendida |
| Tráfico de entrada (bajar pesos de HF, PyPI) | gratis `[no verificado]` | - |
| Tráfico de salida a internet | ~0.12 USD/GB `[no verificado]` | traer resultados (son chicos) |

Si se acaba el crédito, las VMs se detienen y los discos se borran a los 30 días; sin tarjeta no hay cargo extra `[fuente: FAQ higher-ed de Google]`.

## Parte A: configurar la consola (una vez por persona)

### 1. Canjear el cupón

- Abrir el link del mail del cupón **logueado con el mail institucional**. Crea un billing account con el nombre del curso.
- **No activar el Free Trial de 300 USD**: con él no se puede pedir cuota de GPU `[fuente: doc de cuotas]`. Si la consola pide tarjeta, estás en el Free Trial, no en el cupón.
- El cupón no se puede mover a otra cuenta y los créditos de los cuatro no se pueden juntar.

### 2. Crear el proyecto y vincularlo al billing account

- Selector de proyectos (arriba) → **Proyecto nuevo**. Nombre sugerido: `dllm-planners-<nombre>`.
- **Facturación → Mis proyectos** (o "Administrar cuentas de facturación"): vincular el proyecto al billing account del curso.
- **Un proyecto por persona. No cambiar después el billing account del proyecto**: resetea las cuotas a sus valores por defecto `[fuente: doc de cuotas]` y habría que pedir la de GPU de nuevo.

### 3. Habilitar la Compute Engine API

- **APIs y servicios → Biblioteca** → buscar "Compute Engine API" → **Habilitar**. Tarda un par de minutos.

### 4. Alertas de presupuesto

- **Facturación → Presupuestos y alertas → Crear presupuesto**: alcance = el proyecto, monto = 50 USD, avisos al 50 %, 80 % y 100 %.
- Las alertas avisan por mail; no cortan el gasto.

### 5. Pedir la cuota de GPU

Lo que se vio en el proyecto de Ciro [medido: n = 1, 2026-10-22]:

| Cuota | Dimensión | Valor por defecto | Hace falta |
|---|---|---|---|
| `GPUs (all regions)` | global | **0** | **pedir 1** |
| `NVIDIA L4 GPUs` | `region : us-central1` | 1 | nada (VM Standard) |
| `Preemptible NVIDIA L4 GPUs` | `region : us-central1` | 1 | nada (VM Spot) |

Las de `Committed` (contratos de 1-3 años), `Virtual Workstation` (escritorios gráficos) y las filas "Límite del sistema" por zona no nos importan.

Pasos:

1. **IAM y administración → Cuotas y límites del sistema**.
2. Ojo con la barra de filtro: escribir texto suelto (por ejemplo "gpus") busca en todas las columnas y devuelve miles de filas. Hacer clic en la barra y elegir la propiedad (**Nombre**, **Servicio**, **Dimensiones**), o buscar textos específicos como `all regions` o `NVIDIA L4`.
3. Marcar la fila `GPUs (all regions)` → **Editar cuotas** → valor nuevo `1`.
4. Justificación, por ejemplo: *"Academic NLP research project at Universidad de San Andrés (Argentina). Inference only with open-source language models on a single NVIDIA L4 GPU in us-central1. Funded by Google Cloud education credits."*
5. Enviar. Llega un mail de recepción y otro con la respuesta. A Ciro se la aprobaron el mismo día; la consola puede tardar hasta 15 minutos en reflejarlo.
6. Verificar las regionales filtrando por `NVIDIA L4`: si en tu proyecto están en 0, pedir 1 también.

Si el campo de valor no deja pasar de 0, o la respuesta es un rechazo o "contact Sales", anotarlo en [[open-questions]] y avisar al equipo: hay reportes de rechazos en cuentas educativas (ver la nota de investigación).

### 6. Instalar el `gcloud` CLI en la laptop

- Instalar el Google Cloud SDK (instalador oficial para Windows) y después:
  ```
  gcloud auth login
  gcloud config set project <PROJECT_ID>
  gcloud config set compute/zone us-central1-a
  ```
- En Linux o WSL: tarball oficial `google-cloud-cli-linux-x86_64.tar.gz` (URL en la página de instalación de Google; la ruta sin `/downloads/` da 404), extraer en `~`, `~/google-cloud-sdk/install.sh --quiet` y poner `gcloud` en el PATH; no necesita sudo [medido: 2026-10-28, Franco, SDK 591.0.0]. `gcloud auth login` es interactivo: correrlo en una terminal propia.
- Con eso se entra por SSH (`gcloud compute ssh`) y se copian archivos (`gcloud compute scp`) sin manejar claves a mano. Alternativa sin CLI: el botón **SSH** de la consola abre una terminal en el navegador.

## Parte B: crear la VM (cada vez que se vaya a usar, o una sola vez y apagarla)

**Compute Engine → Instancias de VM → Crear instancia**:

- **Nombre**: `<iniciales>-l4`.
- **Región / zona**: `us-central1`, zona `a`, `b` o `c` (las tres tienen G2 `[fuente: GPU regions and zones]`). São Paulo no tiene L4. Si una zona dice "sin recursos" (stockout), probar otra.
- **Configuración de la máquina** → pestaña **GPUs** → tipo **NVIDIA L4**, cantidad 1 → tipo de máquina **`g2-standard-8`** (32 GB de RAM) para modelos de 7-8B, porque cargar ~16 GB de pesos con 16 GB de RAM de CPU puede quedar justo `[hipótesis]`; `g2-standard-4` alcanza para los modelos chicos.
- **Modelo de aprovisionamiento**: *Spot* para pruebas (más barato; Google la puede cortar en cualquier momento), *Estándar* para corridas que no se pueden cortar. En Spot, acción al cortar = **Detener** (no borrar).
- **Disco de arranque** → **Cambiar** → sistema operativo **Deep Learning on Linux** → versión **"Deep Learning VM with CUDA M132 — Ubuntu 24.04, CUDA 12.9, Python 3.12"** (la variante **sin** PyTorch: el repo instala su propio torch con `uv sync`; Ubuntu 24.04 como el servidor de la 4090). La imagen resultante fue `common-cu129-ubuntu-2404-nvidia-580` [medido: VM de Ciro, 2026-10-24]. Tipo **pd-balanced**, tamaño **150 GB** si se van a bajar los tres modelos grandes (~48 GB de pesos según [[models-comparison]], `[hipótesis]`); la imagen ocupa ~17 GB de 144 GB utilizables [medido: ídem, antes de `uv sync`].
- **Firewall**: no marcar HTTP ni HTTPS (solo SSH, que viene abierto por defecto en la red `default`).
- No reservar IP estática.
- **Crear**. Desde ese momento cobra por segundo.

Equivalente por CLI, a verificar `[hipótesis]` (sobre todo la familia de imagen, que hay que listar primero). La VM de Ciro se llama `dllm-research-l4`; para la comparación la VM se usa **detenida y vuelta a iniciar**, no se recrea (ver "E2. Tope de tiempo" en la Parte E):

```
gcloud compute images list --project deeplearning-platform-release --no-standard-images --filter="family~cu12" --format="value(family)" | sort -u
gcloud compute instances create <iniciales>-l4 \
  --zone=us-central1-a --machine-type=g2-standard-4 \
  --provisioning-model=SPOT --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --image-project=deeplearning-platform-release --image-family=<familia-elegida> \
  --boot-disk-size=100GB --boot-disk-type=pd-balanced \
  --metadata=install-nvidia-driver=True
```

## Parte C: entorno dentro de la VM (puertas en orden)

Parar en la primera puerta que falle y anotarlo acá. Es el mismo flujo de [[runbook-gpu-4090]] (sección 2), en una máquina propia sin cuotas de disco ni otros usuarios.

1. **Entrar**: `gcloud compute ssh <iniciales>-l4`. La primera vez la imagen puede ofrecer instalar el driver NVIDIA: aceptar. **Pegar los comandos de a uno**: el instalador de uv termina con `exec $SHELL` si se lo encadena así, y eso descarta el resto de lo pegado [medido: 2026-10-24]. Trabajar en `~`, no en `/home`.
2. **Driver**: `nvidia-smi`. Tiene que mostrar la L4 y un driver >= 570.26, que es lo que pide la wheel `cu128` de torch del repo (ver [[runbook-gpu-4090]], puerta 3). Con la imagen de arriba: driver 580.178.04, L4 con 23034 MiB [medido: 2026-10-24].
3. **uv**: `curl -LsSf https://astral.sh/uv/install.sh | sh` y reabrir la sesión. El repo usa Python 3.11 (`.python-version`); uv lo baja solo. `uv` queda en `~/.local/bin`, que **no** está en el PATH de un shell no interactivo [medido 2026-11-09, VM de Ciro]; `worker/run.sh` agrega `~/.local/bin` al PATH y anota `command -v uv` en `launch-env.txt`.
4. **Llevar el código a la VM.** El repo es privado y la VM **no tiene credenciales de git**: `git pull` se cuelga esperando usuario [medido 2026-11-09, VM de Ciro]. El código llega por `git bundle`, sin credenciales en la VM:
   ```
   # en la laptop (raíz del repo): <commit-de-la-VM> es el HEAD que tiene la VM (git rev-parse HEAD allá)
   git bundle create main.bundle <commit-de-la-VM>..main
   gcloud compute scp main.bundle cvilmer@dllm-research-l4:/home/cvilmer/main.bundle --zone us-central1-a --strict-host-key-checking=no
   # en la VM
   cd ~/dllm-planners && git fetch ~/main.bundle main:refs/remotes/bundle/main && git merge --ff-only bundle/main
   uv sync --locked
   ```
   Eso se midió con una VM que ya tenía el repo [medido 2026-11-09]. Para una VM nueva sin repo, con un bundle completo (`git bundle create main.bundle main`): `git clone ~/main.bundle dllm-planners` y `git checkout main` (el clon avisa "remote HEAD refers to nonexistent ref" porque el bundle no trae `HEAD`; `checkout main` lo resuelve) [medido 2026-11-13, VM `fs-l4` de Franco, n = 1]. No dejar tokens en el disco.
5. **Variables**: **no** definir `HF_HOME`; usar solo la caché por defecto `~/.cache/huggingface`. En la VM de Ciro `HF_HOME=~/hf-home` dejó una segunda caché que desperdició 45 GB [medido 2026-11-09, [[2026-11-09-vm-prelaunch-checks]]] (decisión de Ciro, 2026-11-12, en [[2026-11-12-ciro-checkpoint2-prep]]). Los secretos van en archivos con `chmod 600` (ver la Parte E), no en el shell ni en el historial: escribirlos con `read -rsp` desde una sesión `gcloud compute ssh` del mismo usuario de la VM (el SSH del navegador entra con otro usuario, derivado de la cuenta de Google, y deja el archivo en otro home) [medido 2026-11-13, VM `fs-l4`].
6. **Chequeo del entorno**: `uv run python scripts/check_env.py`. Tiene que ver CUDA y la L4.
7. **Forward de un modelo chico** (descarga ~3 GB; avisar antes, AGENTS.md): `uv run python scripts/check_env.py --forward fast-dllm-v2-1.5b`.
8. **Modelos grandes**: tienen entrada en `configs/models.yaml` (ver "Estado del harness para la comparación"). La descarga de más de 2 GB se pregunta antes (AGENTS.md); para la comparación se hace en la Parte E.

## Parte D: correr, traer resultados, apagar

- **Correr dentro de tmux**, para que sobreviva a la desconexión (si la VM es Spot, el corte por preemption mata el proceso igual):
  ```
  tmux new -s <iniciales>-<run>
  uv run --locked python scripts/run.py --model fast-dllm-v2-1.5b --prompt "..." --chat --planner threshold --tau 0.9 --dtype bf16
  # desacoplar: Ctrl-b, luego d; volver: tmux attach -t <iniciales>-<run>
  ```
- **Traer los resultados** a la laptop (`runs/` no se commitea; el clon local fuera de OneDrive, [[ADR-0002-repo-and-environment]]). Lo que funcionó [medido: 2026-10-25, Windows]: empaquetar en la VM y copiar un solo archivo.
  ```
  # en la VM
  cd ~/dllm-planners && tar czf ~/runs.tgz runs
  # en la laptop (PowerShell, raíz del repo)
  gcloud compute scp --zone us-central1-a <usuario-vm>@<iniciales>-l4:/home/<usuario-vm>/runs.tgz .
  tar xzf runs.tgz
  del runs.tgz
  ```
  Ojo en Windows: `gcloud` entra con el usuario de Windows (otro home en la VM) y `pscp` no expande `~`. Hay que poner el usuario con el que se trabajó en la VM (el del SSH del navegador; el de Ciro es `cvilmer`) y la ruta completa. La primera vez `gcloud compute scp` genera las claves SSH y pregunta si confía en el host. Si `gcloud` no está instalado: `winget install Google.CloudSDK`, reabrir PowerShell y `gcloud init` (elige cuenta, proyecto y zona). Alternativa sin `gcloud`: el botón "Descargar archivo" de la ventana SSH del navegador.
  Después se abren con el trace viewer ([[runbook-trace-viewer]]).
- **Apagar al terminar**: **Instancias de VM → ⋮ → Detener**, o `gcloud compute instances stop <iniciales>-l4`. Detenida no cobra GPU ni CPU, pero el disco sí (~10 USD/mes por 100 GB).
- **Si no se va a usar por semanas**: borrar la VM y su disco (**Borrar**, o `gcloud compute instances delete <iniciales>-l4`). Se pierden el entorno y los pesos; se rearma con la Parte C.
- **Red de seguridad opcional**: **Compute Engine → Programas de instancias** para detenerla a una hora fija, por si alguien se olvida `[no verificado]` en la consola.

## Parte E: lanzar el worker autónomo de la comparación

> Fuentes: `specs/comparison_experiment/worker/` (scripts y `prompt-final.md`), [[2026-11-08-launch-readiness]] sección (a), y las páginas de Google "limit-vm-runtime" y "spot" `[fuente: documentación de Google Cloud, leída por la investigación del 2026-11-08]`. Los scripts tienen tests de CPU (`tests/unit/test_worker_scripts.py`); **nada de esto se corrió todavía en la VM** `[hipótesis]`. Sin revisión humana.

### E1. Preparar la VM (una vez)

1. VM `dllm-research-l4` con las Partes A a C hechas (`uv sync --locked`, `check_env.py`).
2. **`.env`** en la raíz del repo de la VM (gitignored). Contiene `HF_TOKEN=...` (con acceso a FLORES+, que es gated) y `ANTHROPIC_API_KEY=...`. No pegar ninguno de los dos en el shell. `chmod 600 .env`. Va en `~/dllm-planners/.env` de la VM [medido 2026-11-09]. Ojo: `gcloud compute ssh` en Windows no pasa stdin (plink se lo come), así que `echo ... | gcloud compute ssh ...` no escribe el archivo: pasar los valores dentro de `--command`, o escribirlos desde una sesión SSH del navegador [medido 2026-11-09]. `run.sh` lee solo `ANTHROPIC_API_KEY` de `.env` si no está en el entorno; `HF_TOKEN` lo leen los scripts de Python por su cuenta, pero el `build_benchmarks.py` del paso siguiente necesita tenerlo exportado: `set -a; . ./.env; set +a` [medido 2026-11-09].
3. **FLORES+**: `set -a; . ./.env; set +a` y después `uv run python scripts/build_benchmarks.py build flores-plus-devtest` (con el nombre explícito; sin nombres, `build` lo saltea sin avisar). Tiene que quedar `datasets/gated/flores-plus-devtest-v1*.jsonl`. Si falta, el lanzador aborta.
4. **Diccionarios Hunspell** (para `broken_words@2`): `uv run python scripts/fetch_dictionaries.py`. Quedan en `.cache/hunspell/`; si faltan, el lanzador aborta.
5. **Pesos** (más de 2 GB: avisar antes, AGENTS.md): `uv run python scripts/download_models.py fast-dllm-v2-7b llada-8b-instruct qwen2.5-7b-instruct-ar`. Son ~48 GB según [[models-comparison]] `[hipótesis]`; con 150 GB de disco deberían entrar, pero en la VM quedaban unos 77 GB libres antes de la descarga de Qwen y unos 15 GB más se fueron después [medido 2026-11-09, no revisado por una persona: [[2026-11-09-vm-prelaunch-checks]]], así que se mira el espacio real (paso 8).
6. **Claude CLI** en la VM (Node y `claude`); `claude --version` queda anotado en `launch-env.txt`. La autenticación es `ANTHROPIC_API_KEY`, no el login por navegador ni `CLAUDE_CODE_OAUTH_TOKEN` (si hubiera los dos, gana la API key sin avisar).
7. **Sin credenciales de git en la VM**: no hay token ni clave de GitHub (ver Parte C, paso 4), así que el worker no puede hacer `push` aunque quisiera [medido 2026-11-09: `git pull` se cuelga sin credenciales]. Además tiene `git push` denegado en `settings.json`, pero una regla de prefijo no es una barrera de seguridad `[fuente: documentación de permisos de Claude Code]`; la barrera real es que no existan credenciales. No agregar ninguna para esta corrida.
8. **Espacio en disco** (antes de cada lanzamiento): `df -h .` en la raíz del repo. `run.sh` exige 40 GB libres (`WORKER_MIN_DISK_GB=<GB> bash specs/comparison_experiment/worker/run.sh` cambia el mínimo) y sale con 1 si hay menos. El valor por defecto se bajó de 100 a 40 GB el 2026-11-09 porque en la VM había unos 77 GB libres antes de bajar Qwen [medido, [[2026-11-09-vm-prelaunch-checks]], no revisado por una persona]; es un piso de arranque, no una estimación de lo que necesitan los runs. Si `df` muestra poco más del piso, liberar espacio o agrandar el disco antes de lanzar (los modelos y `runs/` crecen durante el checkpoint).

### E2. Tope de tiempo de la VM (antes de cada arranque)

El tope duro lo pone Compute Engine. El reloj **se reinicia en cada arranque**: se calcula como último inicio + duración y se borra al detener `[fuente: limit-vm-runtime]`. Entonces `--max-run-duration` limita una corrida de la VM, no el gasto total: las horas L4 acumuladas hay que llevarlas a mano (anotarlas en el log de sesión después de cada corrida).

```
gcloud compute instances stop dllm-research-l4 --zone us-central1-a
gcloud compute instances set-scheduling dllm-research-l4 --zone us-central1-a \
  --max-run-duration=<tope del checkpoint + 10%> --instance-termination-action=STOP
gcloud compute instances start dllm-research-l4 --zone us-central1-a
```

- `STOP`, no `DELETE`: así sobreviven los pesos y `runs/`. El tope mínimo es 30 s y el corte puede empezar hasta 30 s tarde `[fuente: limit-vm-runtime]`.
- Duración: el tope en horas L4 de `prompt-final.md` para ese checkpoint más 10 %, en formato `Nh` (por ejemplo `110h`). Hacerlo **antes de cada** `start`, también después de un corte por preemption.
- Si la VM es Spot y Google la corta, queda `TERMINATED` con el disco; nada la relanza sola: hay que hacer `start` a mano y volver a correr `run.sh` `[fuente: documentación de Spot de Google]`.

### E3. Lanzar

Dentro de tmux, desde la raíz del repo, en una terminal común (no dentro de Claude Code):

```
tmux new -s worker
bash specs/comparison_experiment/worker/run.sh
# desacoplar: Ctrl-b, luego d
```

El lanzador (`run.sh`) hace, en este orden: rechaza correr dentro de Claude Code; exige `ANTHROPIC_API_KEY`; elige el primer `results/comparison-final/checkpoint-N` (N de 0 a 3) sin `DONE`; si N > 0 exige `checkpoint-(N-1)/HUMAN_APPROVED` y, si falta, imprime una línea y sale con 0 sin llamar a Claude (ver E4 para cuándo lo acepta); verifica `claude`, `nvidia-smi`, `uv`, 40 GB libres (`WORKER_MIN_DISK_GB`), FLORES+ y diccionarios; toma un lock; guarda el número en `.worker_state/checkpoint`; escribe `launch-env.txt` (fecha, commit, dirty, versión de claude, modelo, esfuerzo, sha256 de `settings.json`, GPU); arranca `ticker.sh`; y corre `claude -p` con modelo `claude-opus-5-5`, esfuerzo `xhigh`, sin modelo de respaldo, `--permission-mode dontAsk` y los permisos de `worker/settings.json`.

Qué mirar mientras corre:

- `results/comparison-final/checkpoint-N/PROGRESS.md`: una línea cada 15 minutos que escribe el ticker aunque el modelo se cuelgue (que el ticker siga escribiendo y no haya jobs corriendo es en sí una señal).
- `results/comparison-final/checkpoint-N/RUNLOG.md`: lo escribe `job.sh`, no el modelo; cada `START` y `END` con su código de salida. Un `START` sin `END` es un job que murió con la VM; `job.sh status` lo muestra como `LOST`.
- `runs/worker/<ts>-ckpt-N/session.jsonl` (`tail -f`): la traza en vivo; `stderr.log` al lado.
- `bash specs/comparison_experiment/worker/job.sh status`: una línea por job (`RUNNING`, `DONE`, `FAILED`, `LOST`).

**Lanzado por SSH desde Claude Code** (checkpoint 4, VM `fs-l4`) [medido 2026-11-21, n = 1, ver [[2026-11-21-ciro-checkpoint4-run]]]: desde la laptop, `gcloud compute ssh fs-l4 --zone us-central1-a --command "sudo -iu franco bash -c 'tmux new -d -s worker \"cd ~/dllm-planners && WORKER_MAX_BUDGET_USD=80 bash specs/comparison_experiment/worker/run.sh 2>&1 | tee -a ~/cp4-run.out\"'"`. `CLAUDECODE` no pasa por SSH, así que `run.sh` no se niega; el tmux sobrevive al cerrar el SSH. Ojo: dentro de `--command`, un `~` sin comillas se expande al home del usuario SSH (`/home/cirov`) antes del `sudo`; usar rutas absolutas (`/home/franco/...`).

Si el worker se cae (límite de rate, preemption, error): volver a correr `run.sh`. El worker arranca con `job.sh list`, retoma los jobs de la corrida anterior y no repite lo terminado. El lanzador nunca mata jobs en curso al salir: los imprime.

### E4. Puerta entre checkpoints

Cuando el worker termina un checkpoint escribe `DONE`. **Solo una persona crea `checkpoint-N/HUMAN_APPROVED`**, a mano, después de revisar los chequeos de `prompt-final.md`. El worker no puede crearlo con `Write`/`Edit` (regla `deny` en `settings.json`), pero varios comandos permitidos aceptan una ruta de salida (`--json`, `--out-csv`, `git diff --output`), así que el lanzador solo acepta el archivo si su fecha de modificación es posterior al último `LAUNCH END` de `checkpoint-(N-1)/RUNLOG.md` y al fin de cada job de ese checkpoint, y si no queda ningún job de ese checkpoint en `RUNNING`. Por eso `HUMAN_APPROVED` se crea (o se hace `touch`) **después** de leer los resultados y de que el lanzador anterior terminó; un archivo creado antes se rechaza con una línea y salida 1 (`not newer`). Si el `RUNLOG.md` no tiene ninguna línea `LAUNCH END` (el lanzador murió sin limpiar), también se rechaza: revisar esa corrida, agregar a mano `- <ISO UTC> LAUNCH END exit=manual` y volver a crear `HUMAN_APPROVED`. Con todos los checkpoints en `DONE` el lanzador lo dice y sale con 0. Al terminar el último, detener la VM.

### E5. Traer los resultados

El worker puede hacer `git commit` en su rama local pero no `push`. Dos caminos, ambos sin credenciales de escritura en la VM (`gcloud compute scp` y `tar` [medido 2026-10-25]; el bundle con base explícita, en el checkpoint 2: Ciro creó `cp2.bundle` = `67c9159..cv/exp-comparison-cp2` y un tar de 613 MB en `fs-l4`, y en la laptop (WSL) `git bundle verify` y `git fetch <bundle> cv/exp-comparison-cp2:cv/exp-comparison-cp2` funcionaron, con un `gcloud compute scp` por archivo [medido 2026-11-14, n = 1; ver [[2026-11-14-franco-checkpoint2-results]]]):

```
# en la VM
# <base> = el commit que figura en `commit:` de checkpoint-N/launch-env.txt (el HEAD con el que arrancó el worker)
git bundle create ~/ckpt-N.bundle <base>..HEAD
# para lo que no se commitea (trazas y runs)
tar czf ~/worker-runs.tgz runs/worker
# en la laptop (PowerShell)
gcloud compute scp --zone us-central1-a --strict-host-key-checking=no <usuario-vm>@dllm-research-l4:/home/<usuario-vm>/ckpt-N.bundle .
git fetch .\ckpt-N.bundle <rama>:<rama>
```

Si `gcloud compute scp` falla en Windows porque usa `pscp` (no expande `~` y no acepta host nuevo), poner la ruta completa y `--strict-host-key-checking=no`. Último recurso, con el SSH del navegador, el truco de base64 por ssh: en la VM `base64 -w0 archivo` y copiar la salida; en la laptop decodificarla con `[IO.File]::WriteAllBytes(<ruta>, [Convert]::FromBase64String(<texto>))` `[hipótesis]`; sirve solo para archivos chicos (la salida tiene que entrar en el terminal).

### E6. Auto-stop al terminar el checkpoint

La VM de Ciro tenía un auto-stop que nunca se escribió; este es el de la VM `fs-l4` (2026-11-13). Vive en `~/autostop.sh` de la VM, fuera del repo. Apaga la VM (`sudo shutdown -h now`; la VM queda `TERMINATED` con el disco, igual que con STOP) cuando, en 3 chequeos seguidos cada 120 s: la última línea no vacía de `results/comparison-final/checkpoint-N/RUNLOG.md` es un `LAUNCH END`, `WORKER_STATUS_CHECKPOINT=N job.sh status` no muestra ningún job `RUNNING` y el pid del lock de `run.sh` (`.worker_state/lock`) no está vivo. Variables: `AUTOSTOP_CHECKPOINT` (por defecto 2), `AUTOSTOP_REPO` (`~/dllm-planners`), `AUTOSTOP_INTERVAL`, `AUTOSTOP_CONFIRM`, `AUTOSTOP_DRY_RUN=1` (imprime en vez de apagar y sale).

- **Lanzarlo después de `run.sh`**, en otra ventana de tmux: `bash ~/autostop.sh`. `run.sh` no escribe una línea de inicio en `RUNLOG.md`, así que si se relanza el worker con el auto-stop ya corriendo, el `LAUNCH END` de la corrida anterior cuenta como idle; los 3 chequeos (~6 min) dan margen para que `run.sh` tome el lock. Si el worker se cae y no queda ningún job corriendo, la VM se apaga: es a propósito (no pagar una VM ociosa); se relanza con E2 y E3.
- **Probado en dry-run** con un repo falso y `job.sh` real, en la laptop y en la VM: sin `RUNLOG`, última línea `START`, `LAUNCH END` con un job `RUNNING`, job terminado con el lock vivo (los cuatro siguen esperando) y todo idle (imprime `DRY RUN` y sale con 0) [medido 2026-11-13, n = 1 por caso]. `sudo -n true` funciona en la VM. **Apagado real probado** en el checkpoint 2: `LAUNCH END` a las 02:00:28Z del 2026-11-14, idle 1/3 a 3/3 a las 02:00:47, 02:02:47 y 02:04:47Z, `stopping the VM` a las 02:04:47Z; GCP registró `compute.instances.guestTerminate` a las 02:05:25Z y la VM quedó `TERMINATED` [medido: `~/autostop.log` y Cloud Logging, n = 1; ver [[2026-11-14-franco-checkpoint2-results]]]. De nuevo en el checkpoint 4 con `AUTOSTOP_CHECKPOINT=4`: `LAUNCH END exit=0` a las 07:06:14Z del 2026-11-21, 3/3 a las 07:12:05Z, `guestTerminate` a las 07:12:43Z [medido: `~/autostop.log` y `gcloud compute operations list`, n = 1; ver [[2026-11-21-ciro-checkpoint4-run]]]. Desde la laptop, sin permisos de Cloud Logging, `gcloud compute operations list --zones us-central1-a --filter="targetLink~fs-l4"` alcanza para distinguir el auto-stop (`guestTerminate`, usuario `system`) de un `stop` humano.

```bash
#!/usr/bin/env bash
# Stops the VM once the comparison worker has finished a checkpoint and no job of it is still running.
set -uo pipefail
REPO="${AUTOSTOP_REPO:-$HOME/dllm-planners}"
N="${AUTOSTOP_CHECKPOINT:-2}"
INTERVAL="${AUTOSTOP_INTERVAL:-120}"
CONFIRM="${AUTOSTOP_CONFIRM:-3}"
DRY="${AUTOSTOP_DRY_RUN:-0}"
RUNLOG="$REPO/results/comparison-final/checkpoint-$N/RUNLOG.md"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) autostop: $*"; }
idle() {
  [ -f "$RUNLOG" ] || { REASON="no $RUNLOG yet"; return 1; }
  local last
  last="$(grep -v '^[[:space:]]*$' "$RUNLOG" | tail -n 1)"
  [[ "$last" == *" LAUNCH END "* ]] || { REASON="last RUNLOG line is not LAUNCH END"; return 1; }
  if [ -f "$REPO/.worker_state/lock" ] && kill -0 "$(cat "$REPO/.worker_state/lock")" 2> /dev/null; then
    REASON="run.sh lock pid is alive"; return 1
  fi
  local running
  running="$(cd "$REPO" && WORKER_STATUS_CHECKPOINT="$N" bash specs/comparison_experiment/worker/job.sh status 2> /dev/null | grep ' RUNNING ' || true)"
  [ -z "$running" ] || { REASON="jobs RUNNING: $(echo "$running" | tr '\n' ';')"; return 1; }
  REASON="idle: $last"
  return 0
}
log "watching checkpoint $N ($RUNLOG), every ${INTERVAL}s, $CONFIRM consecutive idle checks, dry_run=$DRY"
hits=0
while true; do
  REASON=""
  if idle; then hits=$((hits + 1)); else hits=0; fi
  log "$REASON (idle checks $hits/$CONFIRM)"
  if [ "$hits" -ge "$CONFIRM" ]; then
    if [ "$DRY" = 1 ]; then log "DRY RUN: would run 'sudo shutdown -h now'"; exit 0; fi
    log "stopping the VM"
    sudo shutdown -h now
    exit 0
  fi
  sleep "$INTERVAL"
done
```

## Reglas para benchmarks

- **Una comparación entera en la misma GPU.** Los planners que se comparan corren en la misma máquina (mismo tipo de GPU, imagen, driver, `uv.lock`). No mezclar la mitad en la 4090 y la otra mitad en una L4.
- **El reloj no se compara entre la L4 y la 4090.** Son placas distintas: la L4 es una placa de datacenter de menor consumo y, por specs, más lenta `[hipótesis]`, no medido. NFE y calidad en bf16 deberían coincidir `[hipótesis]`: hay un reporte de logits distintos entre dos GPU con el mismo código (issue #131 de LLaDA, en [[models-comparison]]).
- **Antes de mezclar resultados de las dos GPUs**: una corrida de referencia en ambas (mismo prompt, semilla, revisión y dtype) comparando tokens y NFE. Esa sería la primera evidencia `[medido]` de comparabilidad.
- **bf16 siempre** para números que se reporten (la L4 lo soporta nativo). Pasar `--dtype bf16` explícito.
- **Registrar el hardware.** Anotar en el log de sesión el modelo de GPU, el tipo de máquina, la zona, la imagen y el driver.
- **Spot y corridas largas.** Spot puede cortar en cualquier momento. Para un barrido largo, guardar por prompt (un run por prompt ya es así) y reanudar los que falten, o usar *Estándar*.

## Si algo falla (guía, sin probar)

- **"Quota exceeded" o `GPUS_ALL_REGIONS` al crear la VM**: la cuota global no está aprobada o no se propagó (esperar 15 min). Revisar el paso 5.
- **"The zone does not have enough resources"**: stockout de L4 en esa zona; probar otra zona de `us-central1` o crearla como Spot o Estándar, según la que falló.
- **`torch.cuda.is_available()` da `False`**: el driver no está instalado o es viejo para `cu128`. Volver a la puerta 2.
- **Sin memoria de CPU al cargar un modelo grande**: pasar a `g2-standard-8`; se cambia con la VM detenida (**Editar → tipo de máquina**) `[hipótesis]`.
- **`nvidia-smi` falla después de un reinicio ("couldn't communicate with the NVIDIA driver")**: las actualizaciones automáticas de Ubuntu instalaron un kernel nuevo (en `fs-l4`, 7.0.0-1018-gcp el 2026-12-04) sin su módulo de NVIDIA (`linux-modules-nvidia-580-server-open-<kernel>`), y la VM arrancó con ese kernel [medido 2026-12-05, `fs-l4`]. Arreglo usado: arrancar el kernel anterior con su módulo (GRUB_DEFAULT en `/etc/default/grub.d/99-ftes-kernel.cfg`, `update-grub`), congelar los paquetes `linux-*gcp` con `apt-mark hold` y reiniciar desde adentro (`sudo systemctl reboot`: la instancia no se libera). Script y cómo revertirlo: `results/ft-es/launch/fix-kernel-1017.sh`. Ver [[2026-12-05-ft-es-eval]]. Si la GPU falla con la VM prendida, apagarla antes de decidir qué hacer.
- **"This API method requires billing to be enabled"** en `describe`, `ssh` o `scp`: el proyecto quedó con `billingEnabled: false` (se ve con `gcloud billing projects describe <proyecto>`); desde ese momento no se puede ni mirar la VM [medido 2026-11-21 en `dllms-planners-franco`, a mitad de una descarga; causa sin verificar]. Lo resuelve el dueño del billing account en la consola.
- **Facturación desactivada en dos proyectos a la vez** (2026-12-09): `dllm-planners` (la cuenta de educación de Ciro figura `OPEN False`) y `dllms-planners-franco`. Se ve con `gcloud billing projects describe <proyecto>` y `gcloud billing accounts list`; ni `instances list` responde [medido]. Se siguió en `dllm-planners-baltasar` (facturación activa, cuota de 1 L4), con una VM nueva `cv-l4`: [[2026-12-09-paper-gap-runs-plan]].
- **Falta de stock de L4 Estándar** (2026-12-09): 14 zonas en us-central1, us-east1, us-east4, us-west1, us-west4, europe-west1 y europe-west4 daban `STOCKOUT` o `ZONE_RESOURCE_POOL_EXHAUSTED`. Un reintento cada 3 min sobre todas las zonas la consiguió en us-central1-c al quinto intento (~15 min) [medido, n = 1]. La imagen de ese día (`common-cu129-ubuntu-2404-nvidia-580-v20261208`) trae el driver 580.196.07, no el 580.178.04 de las VMs viejas.
- **Un job lanzado en tmux por `gcloud compute ssh` murió sin error** (2026-12-12, `cv-l4`): a los 10 minutos del arranque corrió `apt-daily-upgrade` (unattended-upgrades), actualizó `libc6` y `dbus`, re-ejecutó systemd y se llevó las sesiones del usuario, incluido el servidor tmux con el job. No hubo OOM, reinicio ni kernel nuevo [medido: `journalctl` 03:07-03:11Z y `/var/log/dpkg.log`, n = 1]. Arreglo usado: `sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer` (solo hasta el próximo arranque) y lanzar el job como servicio del sistema, que no depende de las sesiones SSH: `sudo systemd-run --unit=<nombre> --uid=<usuario> --gid=<usuario> --working-directory=/home/<usuario>/dllm-planners --setenv=HOME=/home/<usuario> --setenv=PATH=/home/<usuario>/.local/bin:/usr/local/bin:/usr/bin:/bin /bin/bash -c 'bash <script> >> <log> 2>&1'`; se mira con `systemctl is-active <nombre>`. `bench.py run` retomó desde las muestras ya escritas [medido]. En `cv-l4` el repo y la caché de HF están bajo el usuario `cirov` (`gcloud compute ssh cirov@cv-l4`), no `cvilmer`.
- **Te quedaste sin crédito**: la VM se detiene. Pedirle más al docente, que lo pide a CloudEduGrants@google.com `[fuente: FAQ higher-ed]`.

## Qué no se probó (checklist para quien lo corra primero)

- [x] Crear la VM con L4 en `us-central1`, Spot (2026-10-24, Ciro, `g2-standard-8`, 150 GB). Falta probar Estándar.
- [x] Imagen `common-cu129-ubuntu-2404-nvidia-580`, driver 580.178.04.
- [x] `uv sync --locked` (Python 3.11.17, torch 2.9.1+cu128, transformers 4.57.6; ~3 min) y `check_env.py`: CUDA disponible, L4, 22.0 GiB, cc 8.9, bf16 nativo [medido: 2026-10-24, n = 1 VM].
- [x] Corridas de `run.py` en bf16 con los tres modelos grandes y paridad 15/15 (Fast-dLLM v2 7B), 14/14 (LLaDA), 14/14 (Dream, 585 s) [medido: 2026-10-24 y 25, Ciro]. Falta anotar la memoria pico.
- [x] Traer corridas a la laptop con `gcloud compute scp` (ver Parte D) [medido: 2026-10-25].
- [ ] Precio real de Spot en la factura y costo de disco e IP del primer día.
- [ ] Que los otros tres integrantes obtengan la cuota. Franco: `GPUs (all regions)` = 1 pedida y aprobada; las dos de L4 en `us-central1` están en 1 (no se registró si venían así) [medido: 2026-10-28, `gcloud compute project-info describe` y `regions describe`]. Faltan Baltasar y Lorenzo.
- [ ] Corrida de referencia L4 vs 4090 (tokens y NFE iguales o no).
- [ ] `set-scheduling --max-run-duration=... --instance-termination-action=STOP` (Parte E2): con la VM prendida GCP lo rechaza ("Max run duration cannot be changed while the instance is running"); con la VM detenida lo acepta (41 h en `fs-l4`) [medido 2026-11-13, Franco]. Al detenerla se libera la L4: el `start` siguiente puede chocar con stockout (12 intentos, ~14 min, en us-central1-a). Falta ver que corte de verdad.
- [ ] Un dry run de `run.sh` en la VM sin jobs de GPU, para ver con una corrida real que `dontAsk` deniega `git push` y la escritura de `HUMAN_APPROVED` (los tests de CPU no lo prueban).
- [ ] Que los jobs lanzados con `job.sh` sobrevivan al corte del proceso `claude` (`setsid`, Parte E3).
