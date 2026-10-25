---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [map, gpu, runbook, ssh]
stage: both
related: ["[[ADR-0010-model-handling]]", "[[2026-10-17-model-handling]]", "[[ADR-0002-repo-and-environment]]", "[[ADR-0008-model-set]]", "[[models-comparison]]", "[[open-questions]]", "[[project-overview]]"]
---

# Runbook: RTX 4090 compartida por SSH

> Guía práctica para usar la 4090 (servidor Ubuntu 24.04.5 compartido de la universidad). **Nada de lo que sigue se probó en esa máquina**: el agente que lo escribió no tiene acceso a ella. Todo comando y toda suposición está en `[hipótesis]` hasta que alguien lo corra y lo corrija acá. Los placeholders `<...>` hay que reemplazarlos con los datos reales (host, usuario, rutas). Antes de lanzar un job largo hay que avisar al equipo (AGENTS.md, "Ask first": la 4090 la comparten cuatro personas). Sin revisión humana todavía.

## Qué cubre

Cómo conectarse, preparar el entorno la primera vez (en orden de "puertas": si una falla, se frena ahí), lanzar un job que sobreviva a la desconexión, ver quién más usa la GPU, traer resultados y convivir con los demás. El porqué de las decisiones (SSH, `HF_HOME` por persona, uv, dtype) está en [[ADR-0010-model-handling]] y los datos de versiones en [[2026-10-17-model-handling]].

## 1. Conectarse

- Entrada por SSH con clave. Una entrada en `~/.ssh/config` evita repetir datos (en Windows, `C:\Users\<vos>\.ssh\config`): `[hipótesis]`

```
Host gpu4090
    HostName <host>
    User <usuario>
    ServerAliveInterval 30
    ServerAliveCountMax 4
```

- `ssh gpu4090`. Si la universidad exige VPN o un host de salto (`ProxyJump`), agregarlo acá. No sabemos si hace falta: `[no verificado]`.
- **VS Code Remote-SSH** (extensión oficial) sirve para editar y para abrir terminales en el servidor. Para jobs largos hay que usar `tmux` igual, incluso desde la terminal de VS Code, porque esa terminal depende de la conexión `[hipótesis]`. VS Code instala su servidor en el home remoto (`~/.vscode-server`), que cuenta para la cuota y necesita salida a internet desde el servidor `[hipótesis]`.

## 2. Primera vez: puertas en orden

Parar en la primera que falle y avisar; no seguir "a ver si anda".

1. **Salida a internet desde el servidor.** Necesitamos HF, PyPI, `download.pytorch.org` y la descarga de Python de uv. `[hipótesis]`
   ```
   curl -sI https://huggingface.co | head -1
   curl -sI https://pypi.org/simple/ | head -1
   curl -sI https://download.pytorch.org/whl/cu128/ | head -1
   ```
   Si algo está bloqueado, hay que pedir excepción o usar un proxy. Si uv no puede bajar Python, usar el de sistema (`python3 --version`) o `UV_PYTHON_DOWNLOADS=never`.
2. **Disco y cuota.** `[hipótesis]`
   ```
   df -h ~ /tmp
   quota -s 2>/dev/null
   ```
   Los pesos del set grande son ~15-16 GB por modelo de 7-8B en bf16 (aritmética de [[models-comparison]], no medida); el set base ronda el orden de 50 GB por persona, y cuatro personas son ~200 GB si cada una baja los suyos. Si el home tiene cuota chica, hay que ubicar el clon, el entorno virtual, el cache de uv y `HF_HOME` en un disco con espacio (`/scratch`, `/data`, lo que haya: `[no verificado]`). **Pregunta abierta, no decidida:** ¿una caché de HF compartida y de solo lectura entre las cuatro personas en lugar de `HF_HOME` por persona? La decisión vigente es por persona ([[ADR-0010-model-handling]]); esto se plantea al equipo, no se cambia acá.
3. **Driver de NVIDIA.** Decide qué wheel CUDA de torch se puede usar. `[fuente: notas de CUDA, vía WebFetch]` para los mínimos.
   ```
   nvidia-smi | head -4
   ```
   cu128 pide driver >= 570.26 en Linux; cu130 pide rama R580 o mayor. Anotar la versión de driver en el log de sesión. Si es menor a 570, ninguna de las dos sirve y hay que hablar con quien administra el servidor (no podemos cambiarlo). La línea "CUDA Version" de `nvidia-smi` es lo máximo que soporta el driver, no lo que está instalado.
4. **uv.** Instalarlo en el home (sin sudo) y reabrir la sesión. Seguir las instrucciones oficiales de https://docs.astral.sh/uv/getting-started/installation/ (no verificado por mí; el script de instalación habitual es `curl -LsSf https://astral.sh/uv/install.sh | sh`). `uv --version`.
5. **Clon y entorno.** Clonar **fuera de OneDrive** (en el servidor no hay OneDrive; el clon de desarrollo local sigue en `C:\dev\dllm-planners`, [[ADR-0002-repo-and-environment]]):
   ```
   git clone <url-del-repo> <ruta-con-espacio>/dllm-planners
   cd <ruta-con-espacio>/dllm-planners
   uv sync --locked
   ```
   Si el home tiene cuota, antes de sincronizar: `export UV_CACHE_DIR=<ruta>/uv-cache` y `export UV_PROJECT_ENVIRONMENT=<ruta>/venv` (variables que existen según la referencia de uv `[fuente: referencia de uv, vía WebFetch]`; funcionamiento con nuestro repo, sin probar). Si el cache y el entorno quedan en sistemas de archivos distintos, uv puede copiar en vez de enlazar (`UV_LINK_MODE=copy` para silenciar el aviso `[hipótesis]`).
6. **`.env` (no se commitea).** Nada lo carga todavía (pendiente de `scripts/check_env.py` y del loader). Contenido propuesto, `[hipótesis]`:
   ```
   HF_HOME=<ruta-con-espacio>/hf-home
   PYTHONUTF8=1
   ```
   `HF_HOME` por persona y fuera de OneDrive en las máquinas de desarrollo. `PYTHONUTF8=1` porque `modeling_sdar.py` imprime un emoji al importarse y rompió bajo la codificación cp1252 de Windows `[medido ad hoc]` ([[2026-10-17-model-handling]]); en Linux no hace falta pero no molesta. Hasta que exista el loader, exportar las variables a mano en la sesión de tmux (o en `~/.bashrc`).
7. **Probar torch y la GPU** (cuando el entorno tenga torch; hoy el repo no lo declara):
   ```
   uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
   ```
   Esperado `[hipótesis]`: `True` y una lista que incluya `sm_89` o una arquitectura compatible. Si dice `False` o falla con "driver version is insufficient", volver a la puerta 3.
8. **Descargar pesos solo con permiso.** Un modelo de más de 2 GB se pregunta antes (AGENTS.md). Fijar siempre la revisión (SHA de [[ADR-0008-model-set]]).

## 3. Ver quién usa la GPU antes de lanzar

```
nvidia-smi
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
who
ps -eo user,pid,etime,cmd --sort=-etime | grep -i python | head
```

`[hipótesis]` Que la lista de procesos de GPU muestre a los demás usuarios depende de la configuración del servidor (contenedores, permisos); si no se ve, usar `memory.used` como señal. Reglas de bolsillo: no lanzar si hay otro job grande corriendo sin hablar antes; calcular la memoria que necesita el nuestro (pesos + logits + cache, ver [[models-comparison]]) y dejar margen; mirar `nvidia-smi` de nuevo a los pocos minutos de empezar, porque los picos de memoria aparecen después de la carga.

Si el servidor tiene una sola GPU, `CUDA_VISIBLE_DEVICES=0` es redundante pero documenta la intención; si tiene varias, **usar solo la asignada** y no tocar las demás: `CUDA_VISIBLE_DEVICES=<n> uv run ...`. `[no verificado]` cuántas GPU tiene.

## 4. Lanzar un job que sobreviva

```
tmux new -s <iniciales>-<run>        # primera vez
cd <ruta>/dllm-planners
CUDA_VISIBLE_DEVICES=0 uv run --locked python scripts/<script>.py --config configs/<config>.yaml \
    2>&1 | tee -a runs/<run_id>/stdout.log
# desacoplar: Ctrl-b, luego d
tmux ls                              # ver mis sesiones
tmux attach -t <iniciales>-<run>     # volver
```

- Los scripts y configs de esos nombres **todavía no existen**; esto es la forma del comando. Cada corrida escribe su manifest en `runs/<run_id>/` (AGENTS.md: git SHA, dirty flag, modelo y revisión, config, semilla, versiones, dtype).
- `screen` sirve igual si `tmux` no está instalado `[hipótesis]`.
- Nombrar la sesión con iniciales y run evita pisar las de otras personas y deja claro de quién es cada una.
- Usar `uv run --locked` en el servidor para que el entorno no cambie solo (`--locked` falla si el lock está desactualizado `[fuente: documentación de uv, vía WebFetch]`).

## 5. Traer los resultados

- Las salidas de `runs/<run_id>/` quedan en el servidor y están en `.gitignore`; **no se commitean**. Lo que se quiere conservar son agregados chicos en `results/` (decisión de [[ADR-0002-repo-and-environment]]).
- Copiar a la máquina de desarrollo (en Windows no hay `rsync` por defecto, así que el camino por defecto es `scp` o `tar` por SSH):
  ```
  scp -r gpu4090:<ruta>/dllm-planners/runs/<run_id> runs/
  # o, para muchos archivos chicos:
  ssh gpu4090 "tar -C <ruta>/dllm-planners/runs -cf - <run_id>" | tar -C runs -xf -
  ```
  Comprobar en la copia local que el run tiene su manifest. `rsync` es una opción si hay WSL o Git Bash con rsync `[hipótesis]`.
- El clon local vive fuera de OneDrive ([[ADR-0002-repo-and-environment]]): no copiar `runs/` a una carpeta sincronizada.
- No commitear pesos, caché de HF, `.env`, `runs/` ni datos grandes (AGENTS.md).

## 6. Convivencia

- Preguntar antes de lanzar un job largo; avisar cuándo empieza y cuándo termina.
- Mirar `nvidia-smi` antes y durante; no matar procesos de otras personas.
- No dejar sesiones de tmux o procesos colgados; cerrar lo que no se usa y liberar disco que ya no haga falta.
- No bajar modelos "por las dudas" (cuota, ancho de banda y la regla de los 2 GB).
- Comparaciones de planners solo sin cuantizar y con el dtype registrado ([[ADR-0008-model-set]]); la cuantización es para pruebas de humo.

## 7. Cómo reservar la GPU: opciones (decisión del equipo, pendiente)

No se decide acá. Opciones para discutir:

- **Calendario compartido** con franjas por persona. Simple y visible; no impide pisarse.
- **Mensaje de reserva** en el canal del equipo ("me quedo con la 4090 de X a Y"). Cero herramientas; se pierde en el historial.
- **Archivo de reserva** en el servidor (por ejemplo una línea con usuario y hora en un archivo de texto compartido, o un lock con `flock`). Visible desde SSH; requiere un directorio donde todos puedan escribir `[no verificado]`.
- **Cola de jobs liviana** (por ejemplo una herramienta de cola de usuario en el servidor). Ordena sin reservas manuales; requiere poder instalarla y que todos la usen `[no verificado]`.
- **Un issue o una nota de vault por franja.** Deja registro; el mecanismo de coordinación del equipo (Issues o vault) todavía no está decidido ([[open-questions]]).

## 8. Si algo falla (solo guía, sin probar)

- `CUDA out of memory`: mirar `nvidia-smi`; puede ser otro usuario. Bajar batch o longitud; la 4090 tiene 24 GB y el set grande cabe sin cuantizar por aritmética de pesos, con poco margen en algunos modelos ([[models-comparison]]).
- "no kernel image is available": la wheel de torch no incluye la arquitectura de la GPU. Revisar `torch.cuda.get_arch_list()`.
- "driver version is insufficient" o torch sin CUDA: volver a la puerta 3 y elegir otra wheel (cu128 en vez de cu130) o pedir el driver.
- Sesión SSH caída: el job sigue si estaba en tmux; reconectar y `tmux attach`.

## Qué no se probó (checklist para quien lo corra primero)

Todo lo de arriba: SSH y VPN, salida a internet, cuota y rutas, driver y versión de CUDA, instalación de uv sin sudo, `uv sync --locked` (el repo aún no declara torch), `torch.cuda.get_arch_list()` en la 4090, visibilidad de procesos ajenos en `nvidia-smi`, VS Code Remote-SSH, tmux, número de GPU, copia de resultados. Quien lo pruebe corrige este mapa y deja el dato en su log de sesión.
