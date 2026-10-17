---
type: research
status: draft
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [research, models, environment, vendoring, gpu]
stage: both
related: ["[[ADR-0010-model-handling]]", "[[runbook-gpu-4090]]", "[[ADR-0008-model-set]]", "[[ADR-0002-repo-and-environment]]", "[[models-comparison]]", "[[open-questions]]", "[[llada-8b]]", "[[dream-7b]]", "[[fast-dllm-v2]]", "[[qwen3-0.6b-mdlm]]", "[[sdar]]", "[[llada-moe-7b-a1b]]"]
---

# Manejo de modelos: vendoring, entorno único, torch y GPU remota

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). **Ningún humano revisó estas conclusiones.** Las pruebas propias de esta nota las corrió un agente en una sola máquina Windows, en CPU, con configs diminutas de pesos aleatorios; no hay ninguna corrida con pesos reales, con CUDA ni en la 4090. Por eso casi nada está `[medido]` en el sentido de [[ADR-0007-claims-and-evidence]] (corrida identificable en el repo): lo medido acá se marca `[medido ad hoc]` y su script está en el apéndice, fuera del repo. Hay que reproducirlo como experimento antes de citarlo en el paper.

## Pregunta

El equipo ya decidió el *qué* (ver [[ADR-0010-model-handling]]): vendorear el código de cada modelo, un solo entorno si se puede, la 4090 por SSH en Ubuntu, defaults de registry y de `HF_HOME`. Esta nota investiga el *cómo*: qué versiones de transformers y torch sirven a los modelos del set, qué licencias hay que respetar al copiar, cómo vendorear bien, cómo resolver torch+CUDA en Windows+Turing y Ubuntu+Ada con un solo `uv.lock`, y cómo trabajar sobre una GPU remota compartida.

## Notas del vault y código existente consultados

- Leídos: `AGENTS.md`, `ARCHITECTURE.md`, `vault/_meta/conventions.md`, `frontmatter.md`, plantillas `research` y `decision`, [[ADR-0002-repo-and-environment]], [[ADR-0008-model-set]], [[models-comparison]] y las seis notas de modelo (SHAs, pins de los autores, necesidades de flash-attn, licencias).
- Repo: `pyproject.toml` no declara torch ni transformers (hay un bloque comentado con el índice `cu128`); `.pre-commit-config.yaml` corre `ruff-format`, `end-of-file-fixer` y `trailing-whitespace` sobre todo el repo; `.gitattributes` fuerza `eol=lf`. `src/dllm_planners/models/` existe sin código. No hay nada vendoreado todavía.
- Ya existe un precedente de vendoring de estos mismos modelos: ZHZisZZ/dllm (ver más abajo).

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Archivos de HF a la revisión fijada (modeling, configuration, config.json, README, tokenizer_config.json, lista de archivos) | `https://huggingface.co/<hf_id>/raw/<sha>/<archivo>` y `https://huggingface.co/api/models/<hf_id>/revision/<sha>` (SHAs en [[ADR-0008-model-set]]) | Imports reales de cada `modeling*.py`, `auto_map`, `transformers_version` guardado, archivos `.py` presentes, ausencia de LICENSE/NOTICE en los repos de HF. Leídos por mí con `curl`. |
| Fast-dLLM `v2/requirements.txt` y `v1/requirements.txt` | `https://github.com/NVlabs/Fast-dLLM` (commit `a9b81e4c...`) | `transformers==4.53.1` (v2), `4.49.0` (v1). Leído por mí vía `gh api`. |
| dLLM (ZHZisZZ) `pyproject.toml`, `dllm/pipelines/*/models/`, `dllm/utils/models.py` | `https://github.com/ZHZisZZ/dllm` (commit `ca176752...`) | `transformers==4.57.0`, `accelerate==1.11.0`, `flash-attn==2.8.3` opcional; vendorea llada, lladamoe, dream, a2d y fastdllm; excluye esos directorios de `black`. Leído por mí. |
| Dream README | `https://github.com/HKUNLP/Dream` | `transformers==4.46.2` y `torch==2.5.1`, "other versions ... not been fully tested". Leído por mí. |
| SDAR README | `https://github.com/JetAstra/SDAR` | `transformers>=4.52.4`, flash-attn. Leído por mí. |
| LLaDA README (sección LICENSE), issue #133 | `https://github.com/ML-GSAI/LLaDA`, `.../issues/133` | Licencia MIT declarada solo para los pesos; segfault de carga con transformers >= 5. Leídos por mí. |
| PyPI transformers y torch | `https://pypi.org/pypi/transformers/json`, `https://pypi.org/pypi/torch/json` | Última 4.x = 4.57.6 (2026-01-16); última 5.x = 5.20.1; torch más nuevo 2.14.1. Leído por mí. |
| Índices de wheels de PyTorch | `https://download.pytorch.org/whl/cu128/torch/`, `.../cu129/torch/`, `.../cu130/torch/` | Qué versiones de torch existen para `cp311` en `win_amd64` y `manylinux_2_28_x86_64` (ver tabla). Leído por mí. |
| Aviso de PyTorch: CUDA 12.6 y Volta | `https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432` | Las builds CUDA 13.x cubren Turing (7.5) en adelante. `[fuente: URL, vía WebFetch (resumen de un modelo chico, no cotejado a mano)]` |
| Aviso de PyTorch: Volta fuera de CUDA 12.8 en la 2.11 | `https://dev-discuss.pytorch.org/t/dropping-volta-support-from-cuda-12-8-binaries-for-release-2-11/3290` | Para la 2.11, el mínimo es Turing (sm_75) tanto en 12.8.1 como en 13.0.0, Linux x86 y Windows. `[fuente: URL, vía WebFetch]` |
| Notas de CUDA Toolkit | `https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html` | Driver mínimo: CUDA 12.8 GA 570.26 (Linux) / 570.65 (Windows); 12.9 GA 575.51.03 / 576.02; CUDA 13.0 = rama R580. `[fuente: URL, vía WebFetch]` |
| Guía de uv para PyTorch | `https://docs.astral.sh/uv/guides/integration/pytorch/` | Índice `explicit = true` + `[tool.uv.sources]` con `marker` por plataforma; extras con `conflicts` para cpu/cuda. `[fuente: URL, vía WebFetch]` |
| uv: variables de entorno y `sync` | `https://docs.astral.sh/uv/reference/environment/`, `https://docs.astral.sh/uv/concepts/projects/sync/` | `UV_CACHE_DIR`, `UV_PROJECT_ENVIRONMENT`, `UV_PYTHON_INSTALL_DIR`, `UV_LINK_MODE`; `--locked`/`--frozen`. `[fuente: URL, vía WebFetch]` |
| huggingface_hub: variables de entorno | `https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables` | `HF_HOME`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE`. La página es de hub v2.2.0; nuestro entorno de prueba resolvió hub 0.36.2 (por transformers 4.57.6), así que solo se citan variables que existen en ambas. `[fuente: URL, vía WebFetch]` |
| transformers: modelos custom | `https://huggingface.co/docs/transformers/custom_models` | Una clase propia = `PreTrainedModel` + `config_class`; `auto_map` y `trust_remote_code` solo hacen falta para cargar código desde el Hub. `[fuente: URL, vía WebFetch]` |

## Hallazgos

### 1. Qué transformers y torch piden los modelos

Pins de los autores (todos `[fuente]` leídos por mí o recogidos de las notas de modelo):

| Modelo | transformers que piden o con que se guardó | torch | flash-attn |
|---|---|---|---|
| LLaDA-8B | README: `4.38.2`; `config.json` guardado con `4.46.3`; issue #133: segfault al cargar con >= 5, se evita con `>=4.46,<5` | sin pin | no (SDPA) |
| Dream-7B | README: `4.46.2`; reportes de fallas con otras versiones (#26, #61, #83); un usuario resolvió respuestas vacías con `4.53.3` (#61) | `2.5.1` | no (SDPA fijo) |
| Fast-dLLM v2 (1.5B y 7B) | `requirements.txt`: `4.53.1` (también en `config.json`) | `>=2.0.1` en requirements; el modeling importa `flex_attention` al cargar | no |
| Qwen3-0.6B-mdlm (repo dLLM) | `4.57.0` | sin pin | opcional (`2.8.3`) |
| SDAR (1.7B / 4B) | README `>=4.52.4` | sin pin | **sí, import duro** (Ampere o superior) |
| LLaDA-MoE | `config.json` guardado con `4.53.2`; sin pin explícito | sin pin | no en la ruta HF |

**Prueba propia (build en dispositivo `meta` con el config real, tamaño completo, sin pesos) `[medido ad hoc]`.** Código de cada modelo a la revisión fijada, torch 2.9.1+cpu, Python 3.11.3, Windows 10, `trust_remote_code` desde carpeta local:

| Modelo | 4.53.1 | 4.56.2 | 4.57.6 | 5.20.1 |
|---|---|---|---|---|
| LLaDA-8B | ok | ok | ok | ok (solo el build; el segfault #133 ocurre al cargar pesos y esta prueba no lo ejerce) |
| Dream-7B | ok | ok | ok | `KeyError: 'default'` en `modeling_dream.py:120` |
| Fast-dLLM v2 1.5B y 7B | ok | ok | ok | `KeyError: 'default'` en `modeling.py:376` |
| Qwen3-0.6B-mdlm | **falla**: `cannot import name 'TransformersKwargs' from 'transformers.utils'` | ok | ok | ok |
| LLaDA-MoE | ok | ok | ok | `AttributeError: property 'hidden_size' of 'LLaDAConfig' object has no setter` |
| SDAR-1.7B-Chat | ver abajo | ver abajo | ver abajo | falla |

- SDAR no importa de fábrica: exige `flash_attn` (import duro, L49), importa `LossKwargs` de `transformers.utils` (ausente en 4.56.2, 4.57.6 y 5.20.1 `[medido ad hoc]`; no se probó el original sin parchear en 4.53.1, donde un `print` con emoji rompió el import bajo cp1252 de Windows, así que hace falta `PYTHONUTF8=1` o `-X utf8`) e imprime un aviso con emoji. Con un shim de `LossKwargs` y un stub de `flash_attn` en torch puro, **el modelo se construye** en 4.53.1, 4.56.2 y 4.57.6; el forward de la prueba falló en `attention_mask.all()` porque la llamé sin máscara (artefacto de mi arnés), así que **el forward de SDAR no está verificado**.
- **Forward y generación con configs diminutas de pesos aleatorios** (2 capas, vocab 300, fp32, CPU) `[medido ad hoc]`: LLaDA forward ok y Dream `diffusion_generate` (`alg="entropy"`) ok en 4.53.1, 4.56.2 y 4.57.6; LLaDA-MoE forward ok en las tres; Qwen3-mdlm forward ok en 4.56.2 y 4.57.6; Fast-dLLM v2 forward con cache, `generate()` y `generate(use_block_cache=True)` ok en las tres (esto ejerce `DynamicCache` indexado `[layer][0]`, el punto que la nota de modelo marcaba como riesgo `[hipótesis]`: **no rompe hasta 4.57.6**).
- **Cuelgue de `generate()` de Fast-dLLM v2 con pesos aleatorios, diagnosticado.** Con 6 semillas, 4 colgaban más de 25 s (pila dentro del forward) y 2 terminaban; al poner `-inf` al logit del `mask_id` antes del argmax, las 4 semillas que colgaban terminaron. Conclusión `[medido ad hoc]` + `[hipótesis]` sobre la causa: con pesos aleatorios el argmax cae en el `mask_id` (que está dentro del vocabulario), la posición nunca se revela y el `while True` de `generate()` no termina. No es un problema de versión. Consecuencia para el harness: **el código oficial no excluye el token de máscara del muestreo; nuestro loop debe hacerlo** (coincide con lo que dice [[models-comparison]] para SDAR). Con pesos reales es poco probable pero no está descartado.
- **Nombres de pesos** `[medido ad hoc]`: para los siete checkpoints a su SHA (LLaDA-8B-Instruct, Dream-Instruct, Fast-dLLM v2 1.5B y 7B, Qwen3-mdlm, SDAR-1.7B-Chat, LLaDA-MoE-Instruct), el conjunto de claves del índice de safetensors (o del encabezado, por range request, en los de archivo único) coincide exactamente con `state_dict()` del modelo construido, con una sola excepción esperada: Fast-dLLM v2 1.5B no trae `lm_head.weight` y su config tiene `tie_word_embeddings: true`. Solo nombres, no formas ni dtypes. Esto reduce el riesgo de inicialización aleatoria silenciosa de claves sin match, pero no lo elimina (ver "Qué verificar corriendo").

**Interpretación (`[hipótesis]`, no revisada por un humano).** Existe un rango de transformers 4.x que sirve a todos los modelos salvo SDAR: 4.56.x a 4.57.x. El pin de Fast-dLLM v2 (4.53.1) rompe Qwen3-mdlm; el de Dream (4.46.2) y el de LLaDA (4.38.2) están fuera de lo probado y no se prueban acá. Con 4.57.x el código custom de LLaDA, Dream, Fast-dLLM v2, Qwen3-mdlm y LLaDA-MoE se construyó y corrió en miniatura sin cambios. transformers 5.x queda descartado por tres roturas independientes (rope `'default'`, config de LLaDA-MoE, y el segfault de carga de LLaDA #133, este último solo `[fuente]` del issue, no reproducido por nosotros). **El vendoring no evita #133**: seguimos cargando los pesos con el cargador de transformers.

Qué APIs cambian entre versiones, según lo observado: `transformers.utils.TransformersKwargs` aparece entre 4.53.1 y 4.56.2 (lo usa `modeling_qwen3.py`); `transformers.utils.LossKwargs` desaparece antes de 4.56.2 (lo usa SDAR); `ROPE_INIT_FUNCTIONS['default']` ya no existe en 5.x (lo usan Dream y Fast-dLLM v2); la `PretrainedConfig` de 5.x tiene `hidden_size` como propiedad sin setter (rompe la config de LLaDA-MoE). Qué importa cada `modeling*.py` de transformers: ver imports de cada archivo a su SHA (`activations`, `cache_utils`, `modeling_outputs`, `modeling_rope_utils`, `modeling_utils`, `modeling_layers`, `processing_utils`, `integrations.use_kernel_forward_from_hub`, `modeling_flash_attention_utils`, `modeling_attn_mask_utils`).

**Conflicto que fuerza entornos por modelo:** ninguno entre LLaDA, Dream, Fast-dLLM v2, Qwen3-mdlm y LLaDA-MoE en lo probado. SDAR es la única excepción real y es opcional ([[ADR-0008-model-set]]): necesita flash-attn (no hay wheels oficiales para Windows y no corre en Turing) o una copia parcheada (RMSNorm en torch, decode por SDPA, shim de `LossKwargs`), cuya equivalencia numérica no está verificada. No fuerza un entorno aparte mientras se use la copia parcheada; si no se parchea, queda fuera del entorno compartido.

### 2. Pin set propuesto (provisional, `[hipótesis]`)

Estos números **no** van en el ADR (un ADR `accepted` no se edita); viven acá y, cuando se verifiquen, en `pyproject.toml` y `uv.lock`.

| Componente | Propuesta | Confianza | Por qué |
|---|---|---|---|
| Python | 3.11 (ya en [[ADR-0002-repo-and-environment]]) | media | Existen wheels `cp311` de torch para `win_amd64` y `manylinux_2_28_x86_64` en las versiones de abajo. |
| transformers | `==4.57.6` (última 4.x al 2026-10-17; alternativa `==4.57.0`, igual al pin de dLLM). Guarda `<5`. | media para "carga y construye", baja para paridad numérica | Probado solo en miniatura en CPU (ver arriba). |
| torch | `==2.9.1` | baja a media | Es la versión de la prueba CPU. Existe como `+cu128` y `+cu130` para ambas plataformas. Las 2.10.0 y 2.11.0 también existen en ambos índices. No se probó ninguna build CUDA. |
| CUDA de la wheel | `cu128` por defecto; `cu130` solo si el driver lo permite y hay motivo | baja | cu128 exige driver >= 570.26 en Linux (570.65 en Windows); cu130 exige >= 580. El driver del servidor es desconocido y no podemos cambiarlo: **la elección depende de `nvidia-smi`** (primer paso del runbook). |
| einops | sin pin propio (lo resuelve uv) | alta | Lo importa `modeling.py` de Fast-dLLM v2; no figura en el README de los autores. |
| flash-attn | no se instala | media | Ningún modelo del set, salvo SDAR, lo necesita. |
| huggingface_hub, tokenizers, safetensors | los que resuelva uv bajo transformers 4.57.6 (en la prueba: 0.36.2, 0.22.2, 0.8.0) | media | Son consecuencia del pin de transformers. |
| accelerate | **por verificar** | n/a | Probable que `device_map`/carga a GPU lo pida; no se probó. |

Índices de wheels `cp311` verificados por mí `[fuente: índices de download.pytorch.org]` (win_amd64 y manylinux_2_28_x86_64 presentes en ambos): cu128 de 2.7.0 a 2.11.0; cu130 de 2.9.1 a 2.14.1; cu129 solo tiene `win_amd64` hasta 2.9.0. Versiones comunes a cu128 y cu130: 2.9.1, 2.10.0, 2.11.0.

### 3. Licencias

| Modelo | Pesos | Código | Qué hay que conservar al copiar |
|---|---|---|---|
| LLaDA-8B (Base/Instruct) | **MIT**, declarado en la etiqueta de HF (`license: mit`) y en la sección `## LICENSE` del README de GitHub ("LLaDA-8B-Base and LLaDA-8B-Instruct are under MIT LICENSE") | **No confirmada.** El repo `ML-GSAI/LLaDA` no tiene archivo LICENSE y la API de GitHub devuelve `license: null`; los repos de HF tampoco traen LICENSE; `modeling_llada.py` y `configuration_llada.py` no tienen encabezado de licencia ni de copyright | Ver el riesgo abajo. |
| Dream-7B | Apache-2.0 (etiqueta de HF) | Apache-2.0: `HKUNLP/Dream` tiene `LICENSE`; los `.py` de HF traen encabezado con "Copyright 2024 The Dream team, HKUNLP Group and the HuggingFace Inc. team" | Copia del LICENSE, encabezados de copyright, aviso de cambios en archivos modificados. |
| Fast-dLLM v2 1.5B/7B | Apache-2.0 (etiqueta de HF; el README dice "following the base Qwen2.5 license") | Apache-2.0: `NVlabs/Fast-dLLM` tiene `LICENSE`; `modeling.py` no tiene encabezado | Copia del LICENSE de NVlabs. Que `modeling.py` derive del Qwen2 de transformers es `[hipótesis]` (por nombres de clases y funciones, sin cotejar). |
| Qwen3-0.6B-mdlm | Apache-2.0 (etiqueta de HF y model card) | Apache-2.0: `ZHZisZZ/dllm` tiene `LICENSE`; `modeling_qwen3.py` de HF no tiene encabezado | Copia del LICENSE de dLLM. |
| SDAR | Apache-2.0 (etiqueta de HF) | **MIT** en `JetAstra/SDAR` ("Copyright (c) 2025 JetAstra"); `modeling_sdar.py` dice "modified based on ... transformers v4.52.4 ... qwen3" con "Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team" bajo Apache-2.0 | Los **dos** avisos: MIT de JetAstra y el encabezado Apache de Qwen/HF. |
| LLaDA-MoE | Apache-2.0 (etiqueta de HF) | Apache-2.0 en `inclusionAI/dInfer` (el repo trae `LICENSE`; el de HF no); `modeling_lladamoe.py` sin encabezado | Copia del LICENSE de dInfer. |

Qué exige copiar según los textos que leí `[fuente: LICENSE de Dream a su commit, §4; LICENSE de SDAR]`: Apache-2.0 §4 pide (a) entregar una copia de la licencia, (b) que los archivos modificados lleven un aviso visible de que se cambiaron, (c) conservar los avisos de copyright, patente, marca y atribución del código fuente, y (d) incluir el contenido del archivo NOTICE si el original lo trae. Ninguno de los repos GitHub listados trae un `NOTICE` (en la raíz, según el listado de contenidos) `[no verificado]` en subcarpetas. MIT pide conservar el aviso de copyright y el permiso en copias o porciones sustanciales.

**Riesgo principal: la licencia del código de LLaDA no está confirmada.** La licencia MIT está escrita para los *modelos* (README y HF). El código (`modeling_llada.py`, `configuration_llada.py`) no tiene licencia explícita ni encabezado. MIT, además, exige un aviso de copyright que acá no existe. Si ese archivo se copia al repo, lo que vendorear implica es `[hipótesis]` (no es asesoría legal): sin licencia explícita de código, copiar y redistribuir no está claramente permitido. Lo que conviene hacer, para que lo decida una persona (ver [[open-questions]]):

1. Abrir un issue en `ML-GSAI/LLaDA` pidiendo un `LICENSE` explícito para el código (no lo hace este agente).
2. Mientras tanto, registrar en el README de vendor: la frase del README de LLaDA citada con URL y commit `91824937...`, y marcarlo como "pendiente de confirmación".
3. Revisar si el repo `dllm-planners` es público o privado y si las copias vendoreadas se redistribuyen (paper, release). Un repo privado de grupo reduce pero no elimina el riesgo `[hipótesis]`.
4. ZHZisZZ/dllm (Apache-2.0) redistribuye `modeling_llada.py` en su repo; es un precedente de práctica, **no** una concesión de licencia.

Además, ninguno de los repos de HF trae LICENSE ni NOTICE, así que "conservar el LICENSE" se cumple copiando el de los repos de GitHub que lo tienen (Dream, Fast-dLLM, dLLM, SDAR, dInfer); para LLaDA hay que escribir un archivo de texto que cite el README, marcado para revisión humana.

### 4. Vendoring: buenas prácticas y diseño propuesto

Precedente leído `[fuente: ZHZisZZ/dllm @ ca176752]`: vendorea `llada/models/{configuration,modeling}_llada.py`, `lladamoe`, `dream/models/{configuration,modeling,generation_utils,tokenization}_dream.py`, `a2d/models/qwen3` y una variante `fastdllm/`, expone las clases en un `__init__.py` (`LLaDAModelLM`, `LLaDAMoEModelLM`, ...) y excluye esos directorios de `black` en `pyproject.toml`. Los qué-parchó-cada-uno son `[hipótesis]` hasta hacer un diff (útil como objetivo de comparación, no como fuente de verdad). Su `get_model` carga con `AutoModelForMaskedLM`/`AutoModel.from_pretrained(path, config=...)`, o sea, registra las clases con las Auto y no usa `trust_remote_code` `[hipótesis]` (lo vi en `dllm/utils/models.py`; no vi el `register`).

Propuesta (opciones, la decide quien implemente):

- **Layout.** `src/dllm_planners/models/vendor/<model>/` con `__init__.py` (vacío o con reexports), los archivos `.py` del modelo con su nombre original, `LICENSE` (copia del upstream o texto propio para LLaDA) y, si hay avisos, `NOTICE`. Un `vendor/README.md` con una tabla: modelo, repo y commit de código, HF id y revisión de pesos, archivo, sha256 del upstream (sobre los bytes tal cual), licencia, y la lista de **parches locales** (cada uno con motivo y línea). Los archivos modificados llevan un encabezado visible de cambio (exigido por Apache-2.0 §4(b)).
- **Archivos por modelo a su SHA** (sha256 de los bytes de HF, primeros 16 hex; en el vendor README irían completos) `[medido ad hoc]`:

| Modelo | Archivos | sha256 (16) |
|---|---|---|
| LLaDA-8B-Instruct | `modeling_llada.py` (1505 líneas), `configuration_llada.py` (463) | `98bac7e53fef0bb7`, `c947a64d8b735aff` |
| Dream-Instruct | `modeling_dream.py` (823), `generation_utils.py` (463), `configuration_dream.py` (86), `tokenization_dream.py` (no descargado) | `3166e789f0d69beb`, `7f8ad01484898946`, `24d038962ccf1636` |
| Fast-dLLM v2 1.5B y 7B | `modeling.py` (866), `configuration.py` (98); **idénticos entre 1.5B y 7B** | `7eced912363bdfa2`, `760e76af3a1fdf23` |
| Qwen3-mdlm | `modeling_qwen3.py` (172) | `624175f036b6552d` |
| SDAR-1.7B-Chat | `modeling_sdar.py` (865), `configuration_sdar.py` (212), `tokenization_qwen2.py` y `tokenization_qwen2_fast.py` (no descargados) | `1b274a20da0952ea`, `eb2830b7c5841c05` |
| LLaDA-MoE | `modeling_lladamoe.py` (1186), `configuration_lladamoe.py` (97) | `b4323caf7eed2deb`, `6370ad5bb8b69fb8` |

- **Tokenizers: "sin `trust_remote_code`" también los alcanza.** `[medido ad hoc]` sobre `tokenizer_config.json` y la lista de archivos a cada SHA: Dream trae `auto_map` con `tokenization_dream.DreamTokenizer` (clase lenta, sin `tokenizer.json`) y SDAR con `tokenization_qwen2.Qwen2Tokenizer` propio; LLaDA y LLaDA-MoE usan `PreTrainedTokenizerFast` (con `tokenizer.json`), Fast-dLLM v2 y Qwen3-mdlm `Qwen2Tokenizer` estándar. Decisión pendiente para Dream y SDAR: vendorear su clase de tokenizer, o construir un `Qwen2TokenizerFast` estándar desde `vocab.json` y `merges.txt` (que daría `offset_mapping`, hoy faltante en Dream, ver [[open-questions]]); que ambos produzcan exactamente los mismos ids es `[hipótesis]` sin probar.
- **Excluir de herramientas.** `ruff` (`extend-exclude` en `pyproject.toml`, ya se usa para `vault`) y, más importante, **excluir de los hooks de pre-commit** `ruff-format`, `end-of-file-fixer` y `trailing-whitespace`. `[medido ad hoc]` sobre los bytes de HF: `modeling_llada.py` y `generation_utils.py` de Dream no terminan en salto de línea, y hay archivos con trailing whitespace (41 líneas en `modeling.py` de Fast-dLLM v2, 11 en `generation_utils.py` de Dream). Esos hooks reescribirían los archivos y harían divergir el hash del upstream. Los archivos de HF usan LF (verificado), así que `.gitattributes` (`eol=lf`) no cambia bytes; igual conviene marcar el directorio vendor como `-text` si algún día aparece un CRLF.
- **Tests de integridad (propuesta).** (1) Offline: un `MANIFEST` con sha256 upstream y sha256 local de cada archivo; el test verifica que el local coincide con lo declarado y que todo archivo modificado figura en la lista de parches. (2) Con red, fuera de CI por defecto (`@pytest.mark.network`): bajar el archivo upstream a la revisión fijada, comprobar el sha256 upstream, aplicar los parches guardados como `.patch` y comprobar que el resultado es byte a byte la copia versionada. (3) Un test de claves: construir el modelo en `meta` y comparar con el índice del checkpoint (lo que hice a mano, en el apéndice), y cargar con `output_loading_info=True` fallando ante cualquier clave faltante o inesperada.
- **Cargar pesos de HF con la clase local sin `trust_remote_code`.** `[medido ad hoc]` en tiny: LLaDA, Dream y Fast-dLLM v2, copiados a un paquete local `vendor/`, se guardaron con `save_pretrained` y se recargaron con `LocalClass.from_pretrained(dir, config=LocalConfig.from_pretrained(dir))` (sin `trust_remote_code`, sin Auto) en 4.53.1 y 4.57.6, con logits idénticos. El `config.json` de LLaDA conserva el `auto_map` pero la clase directa lo ignora. Para los pesos reales: `LocalClass.from_pretrained("<hf_id>", revision="<sha>", config=LocalConfig.from_pretrained("<hf_id>", revision="<sha>"))`; el ejemplo oficial de transformers para modelos custom confirma que `trust_remote_code` es solo para cargar código desde el Hub `[fuente: custom_models, vía WebFetch]`. Qwen3-mdlm, SDAR y LLaDA-MoE no se probaron en este recorrido de guardado y recarga.

### 5. torch + CUDA con un solo `uv.lock`

- Config de uv `[fuente: guía de uv, vía WebFetch]`: un `[[tool.uv.index]]` con `explicit = true` y `[tool.uv.sources]` con `marker = "sys_platform == 'linux' or sys_platform == 'win32'"` para torch (el `pyproject.toml` del repo ya trae ese esqueleto comentado para `cu128`). Con la guía, macOS cae a PyPI. Si CI (sin GPU) debe evitar bajar la rueda CUDA, la guía propone extras `cpu`/`cuXXX` con `conflicts`; decisión para quien implemente.
- sm_75 (Turing): según los avisos de PyTorch, el mínimo de las builds CUDA 12.8 y 13.0 es Turing, en Linux x86 y en Windows (para la 2.11) `[fuente: URLs de arriba, vía WebFetch]`. **Que `torch==2.9.1+cu128` incluya sm_75 no está medido por mí**: el aviso habla de la 2.11. Se verifica con `torch.cuda.get_arch_list()` en la máquina con Turing.
- sm_89 (Ada, la 4090): los avisos listan Ampere 8.0/8.6, Hopper 9.0 y Blackwell, no 8.9 explícito. Que el binario sm_86 corra en sm_89 es `[hipótesis]` (compatibilidad binaria dentro de una misma generación según la documentación de CUDA, que no leí en esta sesión) y se verifica corriendo en la 4090.
- Drivers `[fuente: notas de CUDA, vía WebFetch]`: cu128 pide >= 570.26 (Linux) / 570.65 (Windows); cu130 pide rama R580 o mayor. Una GPU Turing en Windows con un driver viejo puede no alcanzar para cu130.
- En el entorno de prueba CPU con torch 2.9.1, `from torch.nn.attention.flex_attention import ...` (import a nivel de módulo en `modeling.py` de Fast-dLLM v2 y en SDAR) **funcionó en Windows** `[medido ad hoc]`; la nota [[fast-dllm-v2]] lo tenía como `[no verificado]`. Con la build CUDA no se probó.

### 6. Flujo con la GPU remota (compartida, Ubuntu 24.04.5, por SSH)

Casi todo esto es práctica general que **no probé en esa máquina**; está en [[runbook-gpu-4090]] marcado como `[hipótesis]`/no probado. Puntos de diseño:

- `tmux` (o `screen`) para que el job sobreviva a la desconexión, incluso si se entra por VS Code Remote-SSH (la terminal integrada se cae con la sesión si no se usa tmux `[hipótesis]`).
- `uv` instalado en el servidor y `uv sync --locked` desde el clon; `UV_CACHE_DIR`, `UV_PROJECT_ENVIRONMENT` y `UV_PYTHON_INSTALL_DIR` existen `[fuente: referencia de uv, vía WebFetch]` para sacar el cache y el entorno de un home con cuota.
- Caché de HF: `HF_HOME` (o `HF_HUB_CACHE`) por persona, fuera de OneDrive en las máquinas de desarrollo; en el servidor, en un disco con espacio. El set grande pesa ~15-16 GB por modelo de 7-8B en bf16 (aritmética de [[models-comparison]], no medida): cuatro personas por cuatro modelos grandes son cientos de GB si no se comparte la caché. Un caché compartido de solo lectura es una pregunta abierta, no una decisión (la decisión del lead es `HF_HOME` por persona).
- `CUDA_VISIBLE_DEVICES` y `nvidia-smi` antes de lanzar: ver el runbook; el AGENTS.md ya exige preguntar antes de lanzar un job largo en la 4090.
- Resultados: `runs/<run_id>/` (gitignored) queda en el servidor; traerlo con `scp -r` o `tar` por SSH (en Windows no hay `rsync` por defecto); lo que se conserva va a `results/` como agregado chico y se commitea.
- Reservas: opciones sin decidir en el runbook.

## Qué existe

Reutilizar, no construir: la lista de imports y pins de los autores, el precedente de vendoring de dLLM (copiar la estructura y el criterio de exclusión; diffear contra sus copias para ver qué parchó), la guía de uv para PyTorch y las variables de uv/HF. Construir: el `MANIFEST` y los tests de integridad, el `README` de vendor, y (más adelante, fuera de esta nota) `configs/models.yaml` y `scripts/check_env.py`.

## Enfoque elegido

Ver [[ADR-0010-model-handling]]. Resumen: vendorear los cinco modelos que comparten entorno, un solo `transformers` 4.x y un solo `torch` en `uv.lock` (números provisionales arriba), SDAR aparte (opcional, copia parcheada), la 4090 por SSH. Alternativas descartadas por el lead: `trust_remote_code` en tiempo de ejecución, un entorno por modelo desde el principio.

## Qué verificar corriendo (nada de esto está hecho)

1. Cargar **pesos reales** con la clase vendoreada, con `output_loading_info=True`, sin claves faltantes ni inesperadas y con las formas y dtypes esperados: LLaDA-8B, Dream-7B, Fast-dLLM v2 1.5B y 7B, Qwen3-mdlm, LLaDA-MoE (y SDAR parcheado si se mantiene).
2. **Paridad numérica** frente al entorno de los autores (por ejemplo Dream con transformers 4.46.2 y torch 2.5.1; Fast-dLLM v2 con 4.53.1): mismos logits del primer paso y mismo token elegido, con tolerancia declarada. Las 4.57.x podrían cambiar numéricamente detalles de RoPE, SDPA o caché sin romper nada visible.
3. `torch.cuda.get_arch_list()` y un forward real en **Turing** (fp16, máscara booleana en SDPA, `isfinite(logits)`) y en la **4090** (bf16).
4. Que LLaDA cargue en Windows con 4.57.x (el #133 es de >= 5; falta confirmarlo con nuestros pesos y nuestra máquina).
5. En el servidor: driver (decide cu128 o cu130), acceso saliente a HF, a `download.pytorch.org` y a la descarga de Python de uv, cuota y espacio en disco.
6. Tokenizers de Dream y SDAR sin código remoto (clase vendoreada o `Qwen2TokenizerFast`) y que den los mismos ids que la clase original.
7. Que ningún hook de pre-commit toque el directorio vendor y que el test de sha256 pase en Windows y en Ubuntu.
8. Si la copia parcheada de SDAR es numéricamente equivalente a la ruta con flash-attn.
9. Si `accelerate` hace falta y con qué versión.

## Preguntas abiertas

- **Licencia del código de LLaDA** (no confirmada): quién escribe a los autores y qué se hace mientras tanto. Ver el riesgo en la sección de licencias.
- ¿Se publica el repo (o las copias vendoreadas) con el paper? Cambia el peso de las licencias.
- Estrategia de tokenizer de Dream y SDAR (clase vendoreada o fast estándar).
- ¿`transformers` 4.57.6 o 4.57.0? Sin diferencia observada en lo probado; 4.57.0 coincide con lo que fijan dLLM y los metadatos de Qwen3-mdlm.
- Caché de HF compartida en el servidor y cuánto espacio hay.
- Convención de reservas de la 4090 (en el runbook, solo opciones).
- Si SDAR vale el costo de mantener una copia parcheada (es opcional y de baja prioridad en [[ADR-0008-model-set]]).

## Apéndice: scripts de las pruebas ad hoc (fuera del repo)

Entorno de prueba: Windows 10, Python 3.11.3, `uv venv` por versión de transformers (4.53.1, 4.56.2, 4.57.6, 5.20.1) con `torch==2.9.1` (rueda CPU de `https://download.pytorch.org/whl/cpu`) y `einops`. Código de cada modelo descargado a carpetas locales con su `config.json`, a las revisiones de [[ADR-0008-model-set]], y cargado con `trust_remote_code=True` desde la carpeta, `HF_HUB_OFFLINE=1`, `python -I -X utf8`. Para SDAR y Qwen3-mdlm hubo que stubear `flash_attn` y `dllm` (el chequeo de dependencias de transformers los detecta aunque `import dllm` solo aparezca en un ejemplo del archivo) y, para SDAR, definir `LossKwargs` como `TypedDict` vacío en una copia.

Build en `meta` (resumen del script de la tabla de §1):

```python
import sys, os, torch, transformers
from transformers import AutoConfig
root = sys.argv[1]
cases = [("llada","AutoModel"),("dream","AutoModel"),("fd2_15","AutoModel"),("fd2_7b","AutoModel"),
         ("qwen3","AutoModelForMaskedLM"),("sdar","AutoModel"),("lmoe","AutoModel")]
for name, loader in cases:
    cfg = AutoConfig.from_pretrained(os.path.join(root, name), trust_remote_code=True)
    with torch.device("meta"):
        m = getattr(transformers, loader).from_config(cfg, trust_remote_code=True)
    print("OK", name, type(m).__name__, sum(p.numel() for p in m.parameters()) / 1e9)
```

Forward en miniatura: se sobrescribe el config (2 capas, hidden 64 o 128, vocab 300, `pad_token_id=0`) y se corre `m(input_ids=...)`; para Dream `diffusion_generate(..., alg="entropy", steps=4, mask_token_id=299)`; para Fast-dLLM v2 con `AutoModelForCausalLM`: forward, forward con `use_cache=True, update_past_key_values=True, block_size=32`, `generate(input_ids, max_new_tokens=64, mask_id=299, stop_token=298, threshold=0.9[, use_block_cache=True])`. Para evitar el cuelgue descrito, poner `-inf` en el logit 299 de la salida de `lm_head` con un forward hook. Nota: el cuelgue depende de la semilla, y `torch.manual_seed` al inicio no alcanza si antes se construyeron otros modelos en el mismo proceso.

Claves de pesos: por modelo, leer `model.safetensors.index.json` (o el encabezado del `model.safetensors`: 8 bytes little-endian con el largo del JSON, luego el JSON, por range request) en `https://huggingface.co/<id>/resolve/<sha>/`, y comparar `set(index)` con `set(model.state_dict().keys())` del modelo construido en `meta`.

Cargar con clase local: copiar `modeling_*.py` y `configuration_*.py` a un paquete `vendor/<m>/` con `__init__.py`, construir un modelo diminuto, `save_pretrained(dir)` y `Model.from_pretrained(dir, config=Config.from_pretrained(dir))`, y comparar logits con `torch.equal`.

Estas pruebas no pasan por el repo ni por `uv.lock` ni por CI: reproducirlas como experimento (nota en `30-experiments/` y script en `scripts/`) antes de apoyar una decisión en ellas.
