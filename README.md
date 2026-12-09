# dllm-planners

**Español** | [English](README.en.md)

## Descripción general

Proyecto de investigación en la Universidad de San Andrés (UDESA) sobre **planners** para modelos de lenguaje de difusión enmascarada (dLLMs como LLaDA, Dream y Fast-dLLM). Un dLLM completa una secuencia revelando varios tokens por paso de denoising, y un planner decide qué posiciones revelar en cada paso.

**La pregunta.** Los tokens revelados en el mismo paso se muestrean de forma independiente, así que tokens que dependen entre sí, como las piezas de una misma palabra, podrían revelarse de forma inconsistente. No está medido con qué frecuencia ocurre ni cuánto cuesta. Medirlo es el objetivo de la Etapa 1. Después preguntamos qué planner revela los tokens juntos de mejor manera.

**Por qué español.** El español es un idioma de alta fertility: es más probable que una palabra se parta en varios tokens que en inglés, así que el efecto, si existe, debería ser mayor. El material del proyecto reporta esto para el tokenizador de LLaDA, pero todavía no lo volvimos a medir (ver `vault/50-maps/open-questions.md`).

**Dos etapas.**

1. **Investigación**: observar cómo los modelos y los planners publicados revelan tokens en español vs inglés, medir y formular hipótesis.
2. **Planners eficientes**: comparar planners en velocidad, calidad y robustez a cómputo real equivalente, y diseñar uno mejor.

**Qué contiene el repo.**

- Un **harness** (`src/dllm_planners/`): un único decode loop, adapters de modelos, planners intercambiables y traces por paso.
- Un **vault** (`vault/`): un vault de Obsidian con literatura, conceptos, hipótesis, decisiones y logs.
- Un **trace viewer** (`web/`): una app Next.js que consume una API local de solo lectura en Python (FastAPI, `src/dllm_planners/api/`), según ADR-0012. La API, la lógica de traces y las páginas del viewer (lista de corridas, visor de una corrida, comparador) están construidas (etapa 1, en `main` desde el 2026-10-21). La sección Benchmarks (lista de experimentos, vista de un experimento con tasas, intervalos y diferencias pareadas, y vista de un prompt en todas las celdas) y el selector de muestras del visor también están construidos, pendientes de revisión humana; la API lee además `results/`, `configs/experiments/` y `datasets/` (ADR-0013, propuesto), y toda métrica se muestra como provisoria. Para levantarlo: `uv run python scripts/serve.py` y `pnpm --dir web dev`, y abrir http://localhost:3000 (detalle en `web/README.md`). Para el proyecto de ingeniería de la materia también están las páginas Chat (pedidos al servidor de dLLMs, con la respuesta reproducida en el visor; necesita `serve.py --chat-model`, en GPU), Agentes, Personas y Conceptos (sesiones de los agentes con cada evento etiquetado por el concepto de agentic AI que muestra), construidas y probadas solo en CPU, sin revisión humana.

## Plan

A definir. El equipo todavía no discutió el plan y lo va a definir en conjunto; las preguntas abiertas están en `vault/50-maps/open-questions.md`.

## Instalación

Windows primero (el entorno del equipo); las diferencias en Linux se indican en el texto.

**1. Requisitos previos**

- `git` y [`uv`](https://docs.astral.sh/uv/) (uv instala la versión de Python fijada en `.python-version`, 3.11).
- Una GPU NVIDIA y su driver. `pyproject.toml` trae torch del índice cu128 e indica un driver >= 570.65 (Windows) / 570.26 (Linux). `scripts/run.py` requiere CUDA.
- Las GPUs Turing (por ejemplo la RTX 2060) no tienen bf16 nativo: `--dtype auto` elige fp16 ahí y bf16 en compute capability 8.0 o superior.

**2. Clonar en una carpeta local fuera de OneDrive/Dropbox** (las unidades sincronizadas arriesgan corromper git):

```powershell
git clone https://github.com/CiroVilmer/dllm-planners.git dllm-planners
cd dllm-planners
```

**3. Instalar dependencias y el git hook**

```powershell
uv sync
uv run pre-commit install
```

`uv sync` instala por defecto los grupos `dev` y `api` (FastAPI y uvicorn, para la API local).

**4. Configurar `.env`** (ignorado por git; los scripts lo cargan solos)

```powershell
copy .env.example .env      # Linux/macOS: cp .env.example .env
```

Descomentá `HF_HOME` y apuntalo a una carpeta local rápida fuera de cualquier unidad sincronizada, por ejemplo `<drive>:\hf-cache` en Windows o `/home/<user>/hf-cache` en Linux. Si queda sin definir, Hugging Face usa su cache por defecto en la carpeta de usuario. Dejá `HF_TOKEN` vacío salvo que un modelo gated lo necesite.

**5. Descargar pesos** (no se carga ningún modelo; las revisiones están fijadas en `configs/models.yaml`; el script imprime la carpeta y su tamaño al terminar)

```powershell
uv run python scripts/download_models.py fast-dllm-v2-1.5b
```

`AGENTS.md` pide consultar al equipo antes de descargar algo de más de 2 GB. El vault estima los pesos en 16 bits de Fast-dLLM v2 1.5B en unos 3,1 GB (calculado a partir de la cantidad de parámetros, no es un tamaño de descarga medido). Los modelos del registro usan `trust_remote_code: true`; el código que se ejecuta está fijado por SHA de revisión.

**6. Verificar el entorno** (imprime SO, torch, GPU, dtype elegido y qué snapshots están presentes; no carga ningún modelo)

```powershell
uv run python scripts/check_env.py
```

`--forward <key>` además carga ese modelo en la GPU para un forward pass.

**7. Primera corrida** (carga pesos en la GPU)

```powershell
uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat --planner threshold --tau 0.9 --max-new-tokens 64
```

| Flag | Significado |
|---|---|
| `--model` | clave del registro; `fast-dllm-v2-1.5b`, `fast-dllm-v2-7b`, `qwen3-0.6b-mdlm`, `llada-8b-instruct` y `dream-7b-instruct` tienen adapter |
| `--prompt TEXT` o `--prompt-file PATH` | se requiere exactamente uno |
| `--chat` | envuelve el prompt en el chat template |
| `--planner threshold\|topk` | por defecto `threshold`, que necesita `--tau` (`>` estricto, más el mejor token). `topk` necesita `--k`; en `qwen3-0.6b-mdlm` acepta `--steps N` en lugar de `--k`. El flag que no corresponde se rechaza |
| `--steps N` | solo `qwen3-0.6b-mdlm` con `--planner topk`: el calendario de pasos del sampler oficial de dLLM para `--max-new-tokens` máscaras (`top-k-schedule`; el NFE es la cantidad de pasos no vacíos, a lo sumo `N`). Excluyente con `--k` |
| `--block-size N` | solo `qwen3-0.6b-mdlm` (por defecto **32**, la receta del `chat.py` de los autores): decodifica en bloques semi-autorregresivos de `N` tokens, de izquierda a derecha, con el calendario de `--steps` reiniciado en cada bloque (`ceil(steps / bloques)` pasos por bloque). Un solo bloque (`N >= --max-new-tokens`) llena la cola con `<\|endoftext\|>` y las respuestas quedan de unas pocas palabras. No exige divisibilidad: el último bloque puede ser parcial. Con `--planner threshold` o `--planner topk --k` también aplica (bloques de 32 por defecto), pero solo restringe los candidatos al bloque actual: `--tau` y `--k` no cambian y rigen por paso dentro del bloque. Esa combinación no tiene oráculo oficial (el sampler de dLLM solo tiene el calendario de `--steps`) |
| `--max-new-tokens N` | Fast-dLLM v2: múltiplo de 32, al menos 32; `qwen3-0.6b-mdlm`: al menos 1 (por defecto 128) |
| `--dtype auto\|fp16\|bf16` | por defecto `auto` |
| `--pairs-with KEY` | solo modelos autorregresivos: el dLLM que controlan; fija los stop ids y de dónde sale el prompt. Opcional si el modelo tiene un solo par, obligatorio si tiene más de uno |
| `--seed`, `--runs-dir` | por defecto `0` y `runs/` |

Qwen3-0.6B MDLM con la receta por defecto (bloques de 32, 128 pasos en total):

```powershell
uv run python scripts/run.py --model qwen3-0.6b-mdlm --prompt "¿Por qué el cielo es azul?" --chat --planner topk --steps 128 --max-new-tokens 128
```

Con un solo bloque el modelo llena la cola con `<|endoftext|>` antes de escribir contenido (en las pruebas con el sampler oficial: 10 tokens de contenido en promedio contra 111 con bloques de 32). `--block-size` igual a `--max-new-tokens` reproduce ese comportamiento de un solo bloque.

El comando imprime el directorio de la corrida, la cantidad de tokens, el NFE por rol, el motivo de parada y el texto decodificado. La salida queda en `runs/<run_id>/` (ignorado por git); si el run id colisiona, se le agrega un sufijo `-2`, `-3`, ... Estructura: tema 5 en [Harness explicado](#harness-explicado).

**8. Tests**

```powershell
uv run pytest                # solo CPU; los tests que necesitan un tokenizador en cache se saltean si falta
uv run ruff check .
uv run pytest -m gpu         # carga pesos en la GPU: lo corre solo una persona
```

Consultá al equipo antes de correr `uv run pytest -m gpu` en la 4090 compartida.

## Estado

El núcleo del harness está implementado: un decode loop, adapters de Fast-dLLM v2 (block diffusion) y de Qwen3-0.6B MDLM (full diffusion), las count rules `top-k`, `top-k-schedule` (el calendario del sampler de dLLM) y `threshold` con la grouping rule `co-reveal`, trace v0 y `scripts/run.py`.

| Clave del modelo (`configs/models.yaml`) | En el registro | Adapter: corre de punta a punta con `scripts/run.py` |
|---|---|---|
| `fast-dllm-v2-1.5b` | sí | **sí** |
| `fast-dllm-v2-7b` | sí | **sí** (mismo código que el 1.5B; paridad en GPU: 15 de 15 en una L4, bf16) |
| `qwen3-0.6b-mdlm` | sí | **sí** (oráculo en CPU y paridad en GPU: 38 casos en una RTX 2060, fp16) |
| `llada-8b-instruct` | sí | **sí** (adapter MDLM generalizado; oráculo en CPU contra el sampler de dLLM; paridad en GPU: 14 de 14 en una L4, bf16) |
| `dream-7b-instruct` | sí | **sí** (adapter propio con muestreo; necesita `--planner topk --steps N`; oráculos en CPU contra el `generate` oficial; paridad en GPU: 14 de 14 en una L4, bf16) |
| `qwen3-0.6b-ar` | sí | **sí, con pesos reales en la laptop** (2026-10-28: smoke, paridad en GPU y velocidad; ver `vault/30-experiments/2026-10-28-ar-laptop-smoke.md`, sin revisión humana) |
| `qwen2.5-1.5b-instruct-ar` | sí | **sí, con pesos reales en la laptop** (2026-10-28: smoke y paridad en GPU; misma nota) |
| `qwen2.5-7b-instruct-ar` | sí | no probado: pesos no descargados en la laptop de Ciro, 2026-10-27 (solo tokenizer y config en cache) |
| `llama-3-8b-instruct-ar` | sí (gated) | no probado con pesos: acceso aprobado el 2026-10-27; pesos no descargados; stop ids y template verificados el 2026-10-31 en la revisión fijada (sin pesos) |
| `nemotron-labs-diffusion-3b` | sí | **parcial**: adapter de difusión con paridad de tokens en GPU contra el `generate` remoto (tau 0.9; 30/32 prompts en bf16, 4/4 en fp32, 512 tokens, en una L4, 2026-11-28; medido, sin revisión humana: `vault/30-experiments/2026-11-28-nemotron-smoke.md`). No verificado de punta a punta con `scripts/run.py`; batching propuesto (padded, B = 32), pendiente de aprobación |
| `nemotron-labs-diffusion-3b-ar` | sí | **parcial**: mismos pesos en modo AR, con paridad de tokens en GPU contra el `ar_generate` remoto (32/32 prompts, 512 tokens, en una L4, 2026-11-28; medido, sin revisión humana). Batching propuesto (padded, B = 32), pendiente de aprobación |

Baselines autoregresivos (`paradigm: autoregressive`, plan en `docs/plans/2026-10-27-ar-baselines.md`): un adapter AR dentro del mismo loop, con un token por forward y sin máscara. Su co-revelado es cero por construcción: es un control, no un efecto medido. El experimento de comparación agrega contrastes pareados dLLM vs AR (planeado, `specs/comparison_experiment/`). En un experimento se declara con `rate: {kind: autoregressive}` y `pairs_with`. Para velocidad está `scripts/speed_ar.py`: solo AR, decodifica en GPU y la corre una persona; no da números de dLLM, porque el loop de trazas está instrumentado. Con pesos reales corrieron en la laptop de Ciro, el 2026-10-28, el smoke de `qwen3-0.6b-ar` y `qwen2.5-1.5b-instruct-ar`, la paridad en GPU (3 de 3 funciones de test) y la velocidad de `qwen3-0.6b-ar` (batch 1 a 8) `[medido: ver la nota de vault/30-experiments/2026-10-28-ar-laptop-smoke.md]`. Pendientes: la medición en L4 y los modelos de 7B y 8B. Cómo correrlos: `vault/55-runbooks/runbook-ar-baselines.md`.

Otras grouping rules, métricas y análisis están planificados, no implementados. Verificaciones medidas: la paridad con el `generate()` oficial de Fast-dLLM v2 1.5B (14 casos de generación en una RTX 2060, fp16, Windows; ver el tema 6 en [Harness explicado](#harness-explicado)) y, el 2026-10-24 en una NVIDIA L4 en bf16, la de Fast-dLLM v2 7B (15 de 15) y LLaDA-8B-Instruct (14 de 14), corridas por Ciro (`vault/10-research/investigations/2026-10-24-large-model-adapters.md`). Esas conclusiones todavía no fueron revisadas por otra persona del equipo. El adapter de Qwen3-0.6B MDLM se verificó contra una transcripción textual del sampler de dLLM sobre un stub en CPU (`tests/oracle/test_qwen3_mdlm_stub.py`), y en GPU con los pesos reales (`tests/gpu/test_parity_qwen3_mdlm_gpu.py`): 38 de 38 casos iguales en tokens y NFE, en una RTX 2060, fp16, Windows (ver `vault/60-logs/2026-10-20-ciro-qwen3-mdlm-gpu-parity.md` y `vault/60-logs/2026-10-20-ciro-qwen3-mdlm-blocks.md`).

## Datos crudos del experimento 1

Las generaciones, las trazas por paso (`runs/`), los `items.csv`, las filas de puntuación por palabra (`metrics/`) y las trazas del worker de los checkpoints 0 a 3 no están en git por su tamaño (unos 2,8 GB comprimidos). Están en un dataset de Hugging Face: **https://huggingface.co/datasets/CiroVil/dllm-planners-experiment-1**. La página es pública; para bajar los archivos hay que pedir acceso ("Request access") con una cuenta de Hugging Face, y se aprueba a mano. Las claves de las planillas de anotación no están incluidas.

Un archivo por checkpoint (`cp0-raw.tar.zst`, `cp1-raw.tar.zst`, `cp2-raw.tgz`, `cp3-light.tar.zst` y `cp3-heavy.tar.zst`) más `SHA256SUMS`. Las rutas de adentro son relativas a la raíz del repo. Desde la raíz del repo, con el acceso aprobado:

```bash
uv run hf auth login                                   # token de lectura de una cuenta aprobada
uv run hf download CiroVil/dllm-planners-experiment-1 --repo-type dataset --local-dir ../dllm-planners-raw
(cd ../dllm-planners-raw && sha256sum -c SHA256SUMS)   # verificar antes de descomprimir
tar -I zstd -xf ../dllm-planners-raw/cp1-raw.tar.zst   # igual con cp0, cp3-light y cp3-heavy
tar xzf ../dllm-planners-raw/cp2-raw.tgz
```

`items.csv` y `metrics/` también se regeneran en CPU desde `runs/` (sin GPU), con la spec de cada celda en `configs/experiments/` (`cp0-*`, `cp1-*`, `cp2-arms-*`, `cp3-*`):

```bash
uv run python scripts/bench.py score configs/experiments/cp1-main-mgsm.yaml --metric broken_words@2 --taus 1.5,2.0
uv run python scripts/bench.py aggregate configs/experiments/cp1-main-mgsm.yaml --metric broken_words@2
uv run python scripts/bench.py rows configs/experiments/cp1-main-mgsm.yaml
```

Tablas, gráficos e informe:

```bash
uv run python scripts/table37.py table --items results/cp1-main-mgsm/items.csv results/cp1-main-flores/items.csv results/cp1-main-ifeval/items.csv --out-dir results/comparison-final/checkpoint-1/tables
uv run python scripts/table37.py scores --items <items.csv de los checkpoints> --out-dir <carpeta>
# gráficos de cada checkpoint: results/comparison-final/checkpoint-N/plots/make_plots.py (cómo correrlo, en el README.md de esa carpeta)
uv run --no-project --with reportlab --with pillow python reports/experiment_1/build_pdf.py
```

## Harness explicado

Hacé clic en un tema para expandirlo. Fuentes: `ARCHITECTURE.md`, el código en `src/dllm_planners/` y la nota de diseño `vault/10-research/investigations/2026-10-19-harness-design.md`.

<details>
<summary><b>1. Arquitectura: quién es dueño de qué</b></summary>

```mermaid
flowchart LR
    CLI["scripts/run.py"] --> REG["Registry<br/>configs/models.yaml<br/>revisión HF fijada por SHA"]
    REG --> AD["Adapter del modelo<br/>models/fast_dllm_v2.py, qwen3_mdlm.py"]
    CLI --> PL["Planner<br/>grouping rule + count rule"]
    CLI --> WP["Window policy<br/>AbsoluteAlignedBlocks, SingleWindow, GenerationBlocks"]
    AD --> LOOP["Decode loop único<br/>decoding/loop.py"]
    PL --> LOOP
    WP --> LOOP
    LOOP --> RUN["runner.py<br/>run_and_write"]
    RUN --> TW["Trace writer<br/>trace/io.py"]
    TW --> OUT["runs/run_id/<br/>manifest.json, steps.jsonl, result.json"]
```

Invariantes (de `ARCHITECTURE.md`):

- Un solo loop es dueño del forward pass, el cache y el contador de NFE. Nada más llama al modelo.
- `Planner.select` es una política pura: nunca llama al modelo ni muta estado, y devuelve un subconjunto no vacío de los candidatos enmascarados.
- Los planners nunca ven los internos del modelo; los adapters nunca ven los planners.
- Los ids de máscara y de stop se verifican por adapter, nunca se asumen; los modelos de HF se fijan por SHA de revisión.
- El NFE (cantidad de forward passes) se cuenta en el loop, nunca por fórmula.

</details>

<details>
<summary><b>2. Un paso de decodificación</b></summary>

```mermaid
sequenceDiagram
    participant L as Loop
    participant A as Adapter
    participant P as Planner
    L->>A: forward_window(state, window)
    A-->>L: StepView (pos, tok, conf, entropy, top_ids, top_p, cost)
    Note over L: cuenta 1 forward (NFE) y su tiempo de pared
    L->>P: select(view, state)
    Note over P: pura: grouping rule, luego count rule
    P-->>L: Selection (positions, why, units)
    Note over L: valida: no vacía, sin duplicados, dentro de los candidatos
    Note over L: state.reveal(positions, tokens)
    Note over L: agrega StepRecord
```

Una window repite esto hasta que no le quedan posiciones enmascaradas o se cumple la regla de parada. El `StepView` lleva, para cada posición enmascarada de la window, el token argmax y su probabilidad (`conf`), además de la entropía y los 5 mejores candidatos. El loop, no el planner, escribe los tokens en el estado.

</details>

<details>
<summary><b>3. Fast-dLLM v2: bloques, windows y reveals forzados</b></summary>

```mermaid
flowchart LR
    PRE["Prompt<br/>n tokens"] --> PF["Prefill forward<br/>primeros (n // 32) * 32 tokens<br/>solo si n > 32"]
    PF --> B1
    subgraph B1["Bloque 1: 32 posiciones alineadas a la posición absoluta"]
        direction LR
        W1["window 1<br/>8 posiciones"] --> W2["window 2<br/>8"] --> W3["window 3<br/>8"] --> W4["window 4<br/>8"]
    end
    B1 --> C1["Commit forward<br/>bloque completo, cache actualizado"]
    C1 --> F1["Primer token forzado<br/>argmax, sin threshold"]
    F1 --> B2["Bloque 2: las siguientes 32 posiciones, misma forma"]
```

- Los bloques son de 32 posiciones alineadas a la posición **absoluta**, no al inicio de la generación. Por eso el primer bloque incluye la cola del prompt (`len(prompt) % 32` posiciones); las windows formadas solo por tokens del prompt no tienen candidatos enmascarados y no cuestan ningún forward.
- Cada bloque se divide en sub-windows de 8 posiciones, decodificadas de izquierda a derecha. En cada decode forward se le pasa al modelo el bloque entero, pero solo las posiciones enmascaradas de la window actual son candidatas.
- El cache es solo de prefijo (`use_block_cache=False`). `prefill` hace forward de los primeros `(n // 32) * 32` tokens del prompt cuando `n > 32`; si `n` es múltiplo de 32 además revela un token forzado (argmax del último logit) como primer token generado.
- Al final de cada bloque que no terminó en stop, un forward de **commit** escribe el bloque terminado en el cache y fuerza el primer token del siguiente bloque. Los reveals forzados se registran con `why` = `forced:prefill_argmax` o `forced:commit_argmax`.
- Un prompt de exactamente 32 tokens no tiene prefill, así que nunca entra al cache. Esta rareza del código oficial se reproduce a propósito para tener paridad; el caso de paridad `chat-es-medium` tiene un prompt así.
- Parada: la corrida termina cuando se revela un stop token (`<|im_end|>`) y nada anterior sigue enmascarado (`stopped_by = stop_token`); si no, después de `max_new_tokens // 32` bloques (`length`).
- En `qwen3-0.6b-mdlm` (full diffusion, `early_exit=False`) el loop nunca termina antes de tiempo, como el sampler oficial: el NFE es el largo del calendario (con bloques, la suma de los calendarios de cada bloque; un stop token en un bloque temprano no saltea los siguientes). `stopped_by = stop_token` significa que se generó un marcador de fin (`<|im_end|>`) y que la salida se corta ahí, no que la decodificación se haya detenido antes; es distinto de Fast-dLLM v2, donde sí corta la corrida.

El tamaño de bloque 32 y el de window 8 son las constantes `BLOCK_SIZE` y `WINDOW_SIZE` de `src/dllm_planners/runs/profiles.py`, no flags de la línea de comandos.

</details>

<details>
<summary><b>4. Planners: grouping rule x count rule</b></summary>

```mermaid
flowchart LR
    V["StepView<br/>candidatos enmascarados de la window"] --> G["Grouping rule<br/>candidatos a units"]
    G --> C["Count rule<br/>cuántas units revelar"]
    C --> S["Selection<br/>posiciones a revelar"]
```

Un planner es la composición de una grouping rule y una count rule (nombres según ADR-0001, provisionales). Solo pueden correr combinaciones de reglas implementadas:

| Tipo | Implementadas | Planificadas (no implementadas) |
|---|---|---|
| Grouping rule | `co-reveal`: una unit por posición, nada mira palabras ni vecinos | `one-per-word`, `word-serial`, `word-gated`, `random-paced` |
| Count rule | `top-k` (las `k` mejores units por paso, empates al índice más bajo); `top-k-schedule` (`top-k` con el `k` de cada paso tomado del calendario del sampler de dLLM; desempata como `torch.topk` sobre el vector del canvas, no al índice más bajo); `threshold` (units con score estrictamente mayor que `tau`, más la mejor unit para que un paso nunca quede vacío) | `factor` |

`scripts/run.py --planner topk --k K` arma `top-k x co-reveal`; `--planner threshold --tau T` arma `threshold x co-reveal`. El código marca como hipótesis que `co-reveal` coincide con la regla nativa de Fast-dLLM v2 (mapeo de ADR-0001, provisional); el mapeo de los planners publicados a familias de grouping no está verificado.

Regla del proyecto: con un token por paso todos los planners deben ser idénticos.

</details>

<details>
<summary><b>5. Archivos de trace: qué escribe una corrida</b></summary>

```text
runs/<run_id>/                  # ignorado por git; run_id = timestamp UTC + modelo + planner + parámetro
├── manifest.json               # una vez por corrida
└── samples/
    └── s0/                     # id de sample (scripts/run.py escribe un sample, "s0")
        ├── steps.jsonl         # una línea por forward
        └── result.json         # tabla por token y totales
```

- `manifest.json` (`schema_version: "trace/0"`): `run_id`, `created_at`, `git` (SHA, flag dirty, branch), `model` (key, `hf_id`, `revision`, ids de máscara y stop), `dtype`, `regime` (tamaño de bloque y de window, modo de cache, `max_new_tokens`, política de stop), `planner` (reglas y parámetros), `sampling`, `hardware`, `versions`, `dataset`, `oracle`.
- `steps.jsonl`: una fila por forward, con `role` (`prefill`, `decode` o `commit`). Las filas decode tienen los candidatos que vio el planner (`cand`, `conf`, `entropy`, `top_ids`, `top_p`) y lo que eligió (`chosen`, `tok`, `why`, `chosen_conf`, `chosen_rank`, `group`, `units`), más `cost` (tokens procesados, largo de contexto, tiempos de forward y select, NFE acumulado).
- `result.json`: ids y texto del prompt y de la salida, `stopped_by`, una tabla `tokens` (`pos`, `piece`, `reveal_fwd`, `reveal_group`, `reveal_unit`, `conf`, `rank`, `forced`, `word_id_true`, `is_word_start_true`) y `totals` (`nfe_by_role`, `nfe_total`, `nfe_per_token`, `wall_s`, ...). La definición de palabra es provisional (una secuencia de caracteres que no son espacios en blanco).

Cada fila lleva la versión del esquema; los cambios agregan campos y nunca reinterpretan los viejos. Solo se commitean pequeños agregados derivados de las corridas, en `results/`.

</details>

<details>
<summary><b>6. Validación y paridad</b></summary>

- **Tests en CPU** (`uv run pytest`): un stub del modelo v2, `tests/support/official_v2.py` (una transcripción del `generate()` oficial usada como oráculo), tests de contrato de planners, tests de window y de stop, y round-trips de trace. Para Qwen3 MDLM: `tests/support/official_mdlm.py` (copia textual de `MDLMSampler.sample` de dLLM en el commit fijado, con su hash verificado por un test) contra el adapter y el loop sobre un stub, en fp32, fp16 y bf16: mismos ids y misma cantidad de forwards. Medido en CPU, no con los pesos reales.
- **Paridad en GPU de Qwen3 MDLM** (`uv run pytest -m gpu tests/gpu/test_parity_qwen3_mdlm_gpu.py`, la corre una persona): 6 prompts (chat en español e inglés, uno crudo) x 4 configuraciones de `(max_new_tokens, steps)` en un solo bloque, 4 prompts de chat x 3 recetas con bloques `(max_new_tokens, block_size, steps)` = (128, 32, 128), (128, 32, 64) y (256, 64, 256) (la del `chat.py` de los autores, la misma con la mitad de pasos y la de la model card) y 2 casos con el token de máscara suprimido; compara el canvas completo y el NFE con el sampler oficial. Estado: 38 de 38 en una RTX 2060, fp16 (26 en un solo bloque, 12 con bloques).
- **Paridad en GPU** (`uv run pytest -m gpu tests/gpu`, la corre una persona): compara el harness con el `generate()` oficial del Fast-dLLM v2 1.5B fijado (o del 7B con `DLLM_PARITY_MODEL=fast-dllm-v2-7b`), en 7 prompts (chat en español e inglés, más prompts crudos de 20, 32, 40 y 64 tokens que cubren cada rama de prefill) y 2 valores de `tau` (1.0 y 0.5). Verifica que los ids de salida sean idénticos y que el NFE del harness sea igual a la cantidad de llamadas a `forward` del oficial.
- **Resultado medido** (borrador del log del vault `vault/60-logs/2026-10-20-ciro-harness-gpu-parity.md`, corrido por Ciro el 2026-10-20): 14 de 14 casos idénticos en ids y NFE; greedy, fp16, RTX 2060, Windows, una revisión del modelo.
- **No demostrado**: bf16, otras GPUs o kernels, otros planners (solo el `threshold x co-reveal` nativo tiene un oráculo oficial), otros modelos. Todavía no revisado por una persona.

</details>

<details>
<summary><b>7. Agregar un modelo</b></summary>

1. Agregá una entrada a `configs/models.yaml` (`hf_id`, `revision` fijada, `mask_token_id`, `paradigm`, `loader`, `trust_remote_code`, `default_dtype`, `note`).
2. Implementá el protocolo `ModelAdapter` (`decoding/protocols.py`) en `models/`: un `ModelSpec` (id de máscara, ids de stop, bloque nativo, logit shift), `prefill`, `forward_window` que devuelva un `StepView`, y `after_window` para cualquier forward forzado. Verificá los ids de máscara y de stop contra el tokenizador en el loader, como hace `load_fast_dllm_v2`.
3. Elegí una window policy (`AbsoluteAlignedBlocks` para block diffusion, `SingleWindow` o `GenerationBlocks` para full diffusion) y agregá un `ModelProfile` al dict `PROFILES` de `src/dllm_planners/runs/profiles.py` (loader, window policy, stop policy, regime, kwargs del chat template; el ejemplo full diffusion es `qwen3-0.6b-mdlm`, con `StopPolicy(early_exit=False)` y la count rule `top-k-schedule`).
4. Agregá un test de paridad contra la implementación de referencia y un test con stub en CPU.

</details>

<details>
<summary><b>8. Agregar un planner</b></summary>

1. Agregá una clase de regla nueva, no una rama nueva en el loop: una count rule en `decoding/planners/count.py` (`choose`, `params`) o una grouping rule en `decoding/planners/grouping.py` (`units`). Los nombres siguen ADR-0001 (nunca letras).
2. Conectá el nombre en `build_planner` de `decoding/planners/planner.py`, y en las opciones de `--planner` de `scripts/run.py` si debe ser alcanzable desde la CLI.
3. Agregá tests de contrato en `tests/unit/test_planners.py`: pureza (sin mutar estado), un subconjunto no vacío de los candidatos, y la identidad con un token por paso.

</details>

## Fine-tune ft-es (Nemotron en español)

Un experimento de LoRA sobre `nemotron-labs-diffusion-3b`: se entrena en español por autodestilación desde su propio modo AR. Plan por etapas: `docs/plans/2026-12-02-nemotron-spanish-finetune.md` (S1 a S6, al final). Diseño: `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`. La decisión de incluir entrenamiento en el alcance del proyecto es ADR-0016, **propuesto, no aceptado**.

Estado [medido: tests en CPU, sin revisión humana]: los datos, el entrenamiento, los diagnósticos, el reporte y el caso `ft-es` del worker están construidos y probados en CPU con un modelo chico de pesos aleatorios. Nada corrió todavía con pesos reales [no ejecutado]. Hasta S3 quedan en `HUMAN-FILL`: los 8 `fingerprint` de `configs/models.yaml` (`-ft-m1`, `-ft-m2` y sus `-p25`, `-p50`, `-p75`), esas mismas 8 filas de `specs/ft_es_experiment/preregistration.md`, las predicciones de Ciro y Juan en esa preregistración, y las 3 filas de tope del prompt del worker. Mientras tanto el loader rechaza las claves de adapter y el worker se niega a arrancar [hipótesis: leído del código, no ejecutado].

Reglas de ejecución: cada comando que carga pesos en GPU es human-run; pedir permiso al grupo antes. Los pasos del worker (S4 y S6) corren por `job.sh` en la L4 y no se repiten a mano salvo pedido. Las salidas de datos y adapters van a `datasets/ft-es/` y `artifacts/ft-es/`, ignoradas por git. La clave de la auditoría no se comparte ni se commitea.

Los gradientes se recortan por defecto a norma L2 1.0 (`--max-grad-norm`, Ciro 2026-12-03); se registra la norma previa al recorte.

Orden del flujo:

1. **S1, smoke con datos piloto (humano, GPU).** Generar el piloto y filtrarlo. Probar el adapter en GPU con el test por defecto, sin `FT_RECORD`. Medir memoria, throughput y resume con `ft_train.py` en una carpeta fuera de `artifacts/ft-es/m1` (esa es la ruta del registro). Decidir el LR. Requisitos de S1 y S2: el modelo fastText de `scripts/fetch_lid.py`; un token de HF con acceso a FLORES+ en `.env` (dataset gated); los diccionarios Hunspell de `scripts/fetch_dictionaries.py` (`ft_report` re-puntúa FLORES con ellos); y los pesos de NLD (unos 7,76 GB, pedir permiso al grupo antes de bajarlos). Después una persona revisa y crea `results/ft-es/smoke/HUMAN_APPROVED`.
2. **S2, datos completos (humano).** Generar el set completo con `ft-es-gen.yaml`, filtrar, auditar (una persona etiqueta `sheet.csv`) y congelar `train-v1.jsonl` por sha256.
3. **S3, entrenamiento (humano, GPU).** Antes de empezar: las predicciones de Ciro y Juan, escritas y congeladas. Después: M1 y M2 desde el mismo adapter inicial congelado, en `artifacts/ft-es/m1` y `artifacts/ft-es/m2`, con `--stop-at` y luego `--resume`; en el laboratorio, correrlo dentro de tmux con `--stop-at`, porque SIGHUP no se maneja y un segundo Ctrl-C se absorbe. Antes de evaluar, comparar `lora_init_sha256` en el `manifest.json` de ambos brazos: tienen que ser iguales. Luego: copiar `artifacts/ft-es/` y `datasets/ft-es/val-v1.jsonl` (con su sha256) a la L4; calcular los 8 fingerprints con `adapter_fingerprint` de `models/nemotron_lora.py` sobre cada `ckpt-p*` (todavía no hay script para eso); reemplazar los `HUMAN-FILL` de `configs/models.yaml`, de la preregistración y del prompt; y, en un checkout limpio de la L4, correr `bench.py plan` para cada spec de ft-es. Commitear el registro, la preregistración y el prompt ya completos antes del primer lanzamiento del worker: el launcher registra el flag dirty de git, y un commit posterior bloquea retomar celdas a medio correr. Antes de S4, como ensayo en la VM, correr `bench.py score` sobre una spec de Nemotron existente con `HF_HUB_OFFLINE=1`, para comprobar que el scoring anda offline (los jobs del worker corren así).
4. **S4, worker checkpoint 1 (L4, vía `job.sh`).** Después de `results/ft-es/smoke/HUMAN_APPROVED`, el worker corre en orden: el gate estricto de los adapters entrenados, las dos specs c1, `bench.py score` y `rows`, D1 con `--ar-teacher`, D2b, el timing y el `ft_report` del checkpoint. Todo queda bajo `results/ft-es/checkpoint-1/`. El gate solo acepta su propio registro: un JSON escrito a mano en esa carpeta no cuenta. Una persona revisa y crea `results/ft-es/checkpoint-1/HUMAN_APPROVED`.
5. **S5, informe en PDF (humano).** Modelos lado a lado con columnas de diferencia. Una persona etiqueta la hoja de auditoría de MGSM-es; después se vuelve a correr `ft_report` con las etiquetas, en una carpeta de salida nueva, para agregar la Q2 corregida.
6. **S6, worker checkpoints 2 (E5) y 3 (E2).** El checkpoint 2 necesita `results/ft-es/checkpoint-1/HUMAN_APPROVED`; el 3, `results/ft-es/checkpoint-2/HUMAN_APPROVED`.

Specs: `configs/experiments/ft-es-gen-pilot.yaml` y `ft-es-gen.yaml` (decodifican los datos en modo AR), `ft-es-c1-mgsm-es.yaml`, `ft-es-c1-mgsm-en.yaml`, `ft-es-c2-flores.yaml` y `ft-es-c3-tau.yaml` (evaluación), y `specs/ft_es_experiment/preregistration.md`.

```bash
# S1-S2: datos (sin GPU). --offline: solo caché de HF
uv run python scripts/ft_data.py prompts --out datasets/ft-es/prompts-pilot-v1.jsonl --pilot
uv run python scripts/ft_data.py prompts --out datasets/ft-es/prompts-v1.jsonl
uv run python scripts/bench.py run configs/experiments/ft-es-gen-pilot.yaml --no-report   # GPU: humano, pedir permiso (S1); en S2, configs/experiments/ft-es-gen.yaml
uv run python scripts/ft_data.py filter --run runs/<run_id> --dataset datasets/ft-es/prompts-pilot-v1.jsonl --out-dir datasets/ft-es --tag pilot-v1
uv run python scripts/ft_data.py filter --run runs/<run_id> --dataset datasets/ft-es/prompts-v1.jsonl --out-dir datasets/ft-es --tag v1
uv run python scripts/ft_data.py audit --run runs/<run_id> --dataset datasets/ft-es/prompts-v1.jsonl --out-dir datasets/ft-es/audit-v1 --key-dir datasets/ft-es/audit-v1-key

# S1, S3: entrenamiento. GPU: humano, pedir permiso. --resume continúa con los mismos argumentos
uv run python scripts/ft_train.py --arm m1 --data datasets/ft-es/train-pilot-v1.jsonl --out artifacts/ft-es/smoke-m1 --lr LR --max-steps H --micro-batch N --stop-at HH:MM   # S3: --data datasets/ft-es/train-v1.jsonl --out artifacts/ft-es/m1; M2: --arm m2 --out artifacts/ft-es/m2

# S1: test del adapter con el default (adapter aleatorio, sin FT_RECORD). GPU: humano, pedir permiso
uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py

# S5: informe y auditoría (sin GPU). Las salidas de auditoría van a rutas ignoradas por git
uv run python scripts/ft_report.py --items results/ft-es-c1-mgsm-es/items.csv results/ft-es-c1-mgsm-en/items.csv --runs-dir runs --out-dir results/ft-es/report-s5 --audit-out datasets/ft-es/audit-eval   # escribe datasets/ft-es/audit-eval/sheet.csv; la clave va a artifacts/ft-es/eval-audit-key/
uv run python scripts/ft_report.py --items results/ft-es-c1-mgsm-es/items.csv results/ft-es-c1-mgsm-en/items.csv --runs-dir runs --out-dir results/ft-es/report-s5-q2 --audit-labels <hoja etiquetada>.csv --audit-key artifacts/ft-es/eval-audit-key/eval_audit_key.csv

# S4, S6: worker, HUMAN-RUN en la L4 (job.sh). Lo que sigue lo corre el worker; no repetirlo a mano sin pedido
WORKER_EXPERIMENT=ft-es bash specs/comparison_experiment/worker/run.sh
# gate del checkpoint 1 (job.sh start c1-gate --gpu -- ...): el único comando que escribe adapter_acceptance.json
FT_REQUIRE_KEYS=1 FT_ADAPTER_KEYS=nemotron-labs-diffusion-3b-ft-m1,nemotron-labs-diffusion-3b-ft-m2 FT_RECORD=results/ft-es/checkpoint-1/adapter_acceptance.json uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py
uv run python scripts/ft_diagnostics.py commits --runs <corridas M0, M1 y M2 PARD tau 0.9 de ft-es-c1-mgsm-es> --out results/ft-es/checkpoint-1/tables/d1/commits.csv --ar-teacher
uv run python scripts/ft_diagnostics.py argmax-compare --a nemotron-labs-diffusion-3b-ft-m1 --b nemotron-labs-diffusion-3b-ft-m2 --data datasets/ft-es/val-v1.jsonl --n-blocks all --seed 0 --out results/ft-es/checkpoint-1/tables/d2b/argmax.csv
uv run python scripts/ft_diagnostics.py timing --spec configs/experiments/ft-es-c1-mgsm-es.yaml --models nemotron-labs-diffusion-3b nemotron-labs-diffusion-3b-ft-m1 nemotron-labs-diffusion-3b-ft-m2 --out results/ft-es/checkpoint-1/tables/timing/timing.csv
uv run python scripts/ft_report.py --items results/ft-es-c1-mgsm-es/items.csv results/ft-es-c1-mgsm-en/items.csv --runs-dir runs --out-dir results/ft-es/checkpoint-1/tables/report-<UTC>

# Opciones de velocidad del modelo con adapter (vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md). GPU: humano, pedir permiso
# fase 1: microbenchmark de un forward por implementación del LoRA y B, fidelidad de las decisiones de PARD, compactación
uv run python scripts/fwd_bench.py --spec configs/experiments/ft-es-c1-mgsm-es.yaml --model nemotron-labs-diffusion-3b-ft-m2 --base-model nemotron-labs-diffusion-3b --batch-sizes 1,2,4,8,16,32 --ctx 150,450 --warmup 10 --repeats 50 --fidelity-every 4 --fidelity-max 40 --profile --out results/ft-es/speed/fwd-bench
# fase 2: tiempo de punta a punta por configuración (modelo, lora_impl, decode_rows, finished_rows), dos pasadas de ida y vuelta, salidas por ítem en JSONL
uv run python scripts/ft_diagnostics.py timing --spec configs/experiments/ft-es-c1-mgsm-es.yaml --config nemotron-labs-diffusion-3b --config nemotron-labs-diffusion-3b,decode_rows=active --config nemotron-labs-diffusion-3b-ft-m2 --config nemotron-labs-diffusion-3b-ft-m2,lora_impl=fused-bf16,decode_rows=active --passes 2 --out runs/speed/ft-es-phase2/b32.csv
# fase 3 (sin GPU): lee las salidas del timing: velocidad, aciertos, tokens por forward, NFE, salidas idénticas, IC pareados
uv run python scripts/speed_report.py --timing runs/speed/ft-es-phase2/b32.csv --dataset datasets/mgsm-cot-0shot-v1-main.jsonl --out-dir results/ft-es/speed/phase2-b32
```

Códigos de salida de `ft_train.py`: 0 termina normal (el resumen dice si divergió); 3 parada ordenada (`--stop-at`, SIGTERM o SIGINT), que se continúa con `--resume`; 4 pérdida o gradiente no finito. Los argumentos completos de cada script están en `--help`.

## Mapa del repo

`ARCHITECTURE.md` tiene el codemap y la intención de diseño; `scripts/README.md` documenta los scripts (incluido `scripts/speed_ar.py`, la velocidad de los baselines AR, que corre una persona en GPU); `docs/plans/2026-10-19-harness-core.md` registra qué se construyó y por qué. `web/` contiene el trace viewer en Next.js (ver `web/README.md` y `web/AGENTS.md`); la API local de solo lectura que lo alimenta está en `src/dllm_planners/api/` (ADR-0012). Las reglas para agentes están en `AGENTS.md` (Claude Code lee `CLAUDE.md`, que lo importa).

## Vault (Obsidian)

Todo el conocimiento del proyecto (literatura, conceptos, hipótesis, decisiones, experimentos) vive en `vault/`. En Obsidian elegí "Open folder as vault" y seleccioná la carpeta `vault/` (no la raíz del repo). Empezá por `vault/README.md`. Las notas están en español.

## Equipo

Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door, Franco Sandri.

## Documentación

- `vault/50-maps/project-overview.md`: punto de entrada del proyecto
- `vault/40-decisions/`: decisiones (ADRs)
- `vault/90-attachments/`: PDFs fuente
- `.github/pull_request_template.md`: checklist de PR (se requiere el link a una nota de investigación)
