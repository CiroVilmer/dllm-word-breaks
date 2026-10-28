---
type: map
status: active
created: 2026-10-22
updated: 2026-10-28
author: ciro
written_by: claude-code
tags: [map, gpu, runbook, cloud, gcp]
stage: both
related: ["[[2026-10-22-gcp-education-credits-gpu]]", "[[2026-10-17-cloud-gpu-options]]", "[[runbook-gpu-4090]]", "[[models-comparison]]", "[[ADR-0010-model-handling]]", "[[open-questions]]", "[[project-overview]]"]
---

# Runbook: GPU L4 en Google Cloud con los créditos de la materia

> Guía práctica para usar una NVIDIA L4 (24 GB) en Compute Engine con los créditos educativos (50 USD por persona). Investigación y fuentes: [[2026-10-22-gcp-education-credits-gpu]]. **Probado hasta `check_env.py`**: los pasos 1 a 5 los hizo Ciro el 2026-10-22 y la Parte B y la Parte C hasta la puerta 6 el 2026-10-24, en su proyecto `dllm-planners` (VM `dllm-research-l4`) [medido: n = 1 cuenta, 1 VM]. Lo que sigue (descargar pesos, corridas, scp, costos reales) no se probó: está en `[hipótesis]` hasta que alguien lo corra y corrija acá. Los nombres de menú están como los muestra la consola en español. Sin revisión humana.

## Cómo nos ayuda

- **Una segunda GPU de 24 GB, aparte de la 4090.** La 4090 la comparten cuatro personas; con esto cada uno tiene una L4 propia en su proyecto, sin coordinar turnos. Con 50 USD son ~65-70 h de `g2-standard-4` on-demand por persona (~270 h entre los cuatro) `[hipótesis]`, aritmética con precios de terceros.
- **Misma VRAM y misma arquitectura que la 4090.** L4 y RTX 4090 son Ada (cc 8.9): bf16 nativo y 24 GB. Lo que entra en la 4090 debería entrar en la L4: según la aritmética de [[models-comparison]] `[hipótesis]`, Dream-7B, LLaDA-8B y Fast-dLLM v2 7B en bf16 sin cuantizar. Las GPUs de desarrollo locales (6 GB) no los cargan.
- **Para probar.** Smoke tests de modelos grandes, pins de torch y transformers con pesos reales (pregunta abierta en [[open-questions]]), paridad en bf16 (hasta ahora solo hay paridad en fp16 en la 2060) y cuánto cambian las salidas entre fp16 y bf16 (ver [[H-001-co-reveal-broken-words]] y [[2026-10-19-ciro-fast-dllm-v2-first-runs]]).
- **Para benchmarks de planners.** Comparaciones de planners (calidad vs NFE real) si la comparación entera corre en la misma L4. Ver "Reglas para benchmarks" abajo: el reloj de la L4 no se compara con el de la 4090.

### Limitación actual del harness

Hoy `configs/models.yaml` y `scripts/run.py` solo tienen `fast-dllm-v2-1.5b` y `qwen3-0.6b-mdlm` [medido: `run.py --help`, 2026-10-22]. Para correr un modelo grande hay que agregar primero su entrada en el registro y su adapter, con su test de paridad. Fast-dLLM v2 7B usa el mismo código que el 1.5B, así que probablemente alcance con una entrada nueva más la paridad `[hipótesis]`. Dream y LLaDA necesitan adapters nuevos. Mientras tanto, la L4 sirve para los modelos chicos en bf16 y para verificar el entorno.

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

Equivalente por CLI, a verificar `[hipótesis]` (sobre todo la familia de imagen, que hay que listar primero):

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
3. **uv**: `curl -LsSf https://astral.sh/uv/install.sh | sh` y reabrir la sesión. El repo usa Python 3.11 (`.python-version`); uv lo baja solo.
4. **Clonar el repo.** Es privado: hace falta autenticarse en GitHub desde la VM, por ejemplo con `gh auth login` o un token personal de solo lectura. **No dejar tokens en el disco al borrar la VM.**
   ```
   git clone https://github.com/CiroVilmer/dllm-planners.git && cd dllm-planners
   uv sync --locked
   ```
5. **Variables** (en `~/.bashrc` o dentro de tmux): `export HF_HOME=$HOME/hf-home`.
6. **Chequeo del entorno**: `uv run python scripts/check_env.py`. Tiene que ver CUDA y la L4.
7. **Forward de un modelo chico** (descarga ~3 GB; avisar antes, AGENTS.md): `uv run python scripts/check_env.py --forward fast-dllm-v2-1.5b`.
8. **Modelos grandes**: solo cuando tengan entrada en `configs/models.yaml` y adapter (ver "Limitación actual"). La descarga de más de 2 GB se pregunta antes (AGENTS.md).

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
