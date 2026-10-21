---
type: research
status: draft
created: 2026-10-19
updated: 2026-10-19
author: ciro
written_by: claude-code
tags: [research, harness, trace-schema, adapters, planners, telemetry]
stage: both
related: ["[[planner]]", "[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[fast-dllm-v2]]", "[[qwen3-0.6b-mdlm]]", "[[llada-8b]]", "[[dream-7b]]", "[[fast-dllm-v1]]", "[[H-001-co-reveal-broken-words]]", "[[2026-10-19-ciro-fast-dllm-v2-first-runs]]", "[[2026-10-17-compute-accounting]]", "[[2026-10-17-model-handling]]", "[[ADR-0001-planner-naming]]", "[[ADR-0009-web-stack]]", "[[ADR-0011-load-pinned-remote-code]]", "[[open-questions]]", "[[project-overview]]"]
---

# Diseño del harness: adapters, loop único, planners y esquema de traza

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). Ninguna conclusión fue revisada por un humano; no debe alimentar decisiones ni el paper antes de esa revisión ([[ADR-0007-claims-and-evidence]]). No se corrió ningún modelo ni código para escribirla: todo es lectura de código y de notas. No hay ningún `[medido]` nuevo. Los números de tamaño de la sección 4 son `[derivado]` (aritmética mía, sin medir). Las decisiones no se toman acá: las opciones están en la sección 7 con un default recomendado.

## Pregunta

Cómo construir un harness donde cualquier modelo se enchufe con un adapter, los planners (count rule x grouping rule) sean políticas intercambiables, y cada corrida deje la telemetría necesaria para ver cómo trabaja un planner. Además, qué contrato de traza le damos al visualizador de `web/`.

## Notas del vault y código existente consultados

- Notas leídas: `AGENTS.md`, `ARCHITECTURE.md`, `configs/models.yaml`, `scripts/check_env.py`, [[project-overview]], [[open-questions]], [[stage-1-investigation]], [[stage-2-efficient-planners]], [[2026-10-17-compute-accounting]], [[2026-10-17-model-handling]], las notas de [[fast-dllm-v2]], [[qwen3-0.6b-mdlm]], [[llada-8b]] y [[dream-7b]] (secciones de inferencia), [[H-001-co-reveal-broken-words]], [[2026-10-19-ciro-fast-dllm-v2-first-runs]], [[ADR-0001-planner-naming]], [[ADR-0011-load-pinned-remote-code]] y los `__init__.py` de `src/dllm_planners/`. No leí completas [[fast-dllm-v1]], [[sdar]] ni [[llada-moe-7b-a1b]].
- Búsqueda en el repo: `src/dllm_planners/**` son solo docstrings (nada implementado); `tests/test_smoke.py` y `scripts/check_env.py` es todo el código. No hay nada que reutilizar adentro.
- Código oficial leído en esta sesión: `modeling.py` de Fast-dLLM v2 1.5B en la revisión fijada (`forward` L440-520 y `generate` L653-870) y, por GitHub API, `dllm/core/samplers/{base,mdlm}.py`, `dllm/pipelines/fastdllm/llada/sampler.py` (ZHZisZZ/dllm @ `ca17675`) y `python/dinfer/decoding/parallel_strategy.py` (inclusionAI/dInfer, rama `master`). De LLaDA y Dream uso lo que dicen las notas del vault (lectura previa), sin releer el código.

## 1. Objetivo y requisitos

**Objetivo (del líder):** cualquier modelo que queramos probar se integra al harness y obtenemos toda la telemetría para ver cómo funcionan los planners. Las trazas alimentan un visualizador Next.js en `web/` (sin diseñar): el esquema de traza es el contrato entre ambos.

**Requisitos funcionales**

| #   | Requisito                                                                                                                                                                                   | Origen                                                   |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| R1  | Un solo loop posee el forward, el cache y el contador de NFE; los planners nunca llaman al modelo                                                                                           | `ARCHITECTURE.md` (invariante)                           |
| R2  | `Planner.select(...)` es pura; planner = count rule x grouping rule                                                                                                                         | `ARCHITECTURE.md`, [[ADR-0001-planner-naming]]           |
| R3  | Modelo nuevo = un adapter + una entrada en `configs/models.yaml` + un test de paridad; sin tocar loop ni planners                                                                           | objetivo del líder, `ARCHITECTURE.md` (extension points) |
| R4  | Cubrir al menos tres regímenes: block-causal con cache y sub-bloques (Fast-dLLM v2), full diffusion con pasos fijos (Qwen3-mdlm, LLaDA, Dream) y, después, cache aproximado de Fast-dLLM v1 | notas de modelo                                          |
| R5  | `snapshot()` / `restore()` bit-equivalentes (incluido RNG) para contrafactuales                                                                                                             | `ARCHITECTURE.md`                                        |
| R6  | Reproducible: semilla, manifest, dtype, revisión del modelo, commit                                                                                                                         | `AGENTS.md`                                              |

**Requisitos de telemetría** (explícitos; la corrida de Ciro mostró que sin ellos H-001 no se puede atribuir)

- T1. Para cada token generado: en qué forward se reveló, qué otros tokens se revelaron en el mismo forward, y su confianza y rank al momento del reveal. [fuente: [[2026-10-19-ciro-fast-dllm-v2-first-runs]], interpretación 3: "atribuir requiere telemetría por token"]
- T2. Si los tokens co-revelados eran piezas de la misma palabra. Hay dos versiones y las dos se registran: la que **veía el planner** (límite de palabra predicho a partir del top-1 de posiciones aún enmascaradas) y la **verdadera** calculada después sobre el texto final (offsets de caracteres). La diferencia mide qué tan bien funciona la heurística `Ġ` que proponen [[grouping-rule]] y [[open-questions]] (estrategia de frontera de palabra). [hipótesis] de diseño.
- T3. Costo por forward: tokens procesados, largo de contexto atendido, posiciones con logits, rol del forward (prefill / decode / commit / refresh), hit de cache, tiempo de pared con sincronización CUDA. NFE se reporta **por token generado**, y tokens procesados por forward y por token generado, porque el NFE total no es comparable entre salidas de distinto largo (tabla de la corrida: fp16 th=0.7 tuvo más NFE que th=1.0 con 159 vs 95 tokens). [medido: n=1, ver el log]
- T4. Manifest con dtype efectivo (la política de dtype queda como campo de config, no decidida), `softmax_dtype`, versiones, revisión del modelo, hardware y commit.
- T5. Por paso: candidatas, elegidas, y **por qué** (regla que las eligió, puntaje, si fue un reveal forzado como el argmax mínimo de `threshold`). Sin esto el visualizador solo ve el resultado, no la decisión.
- T6. Pasos con cero reveals y forwards que no deciden nada (prefill) quedan registrados, no omitidos.

## 2. Reutilizar vs construir

Criterios: ¿puede alojar nuestros planners como políticas enchufables?, ¿expone estado por paso?, ¿contador de NFE?, licencia, mantenimiento, ¿cubre Fast-dLLM v2?

| Candidato                                                                                                                        | Planner enchufable                                                                                                                                                                                                                                 | Estado por paso / NFE                                                                                                                                                                                                                             | Licencia y mantenimiento                                                                                                                                                                                                  | Veredicto                                                                                                                                                                                                                              |
| -------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **ZHZisZZ/dllm** (`MDLMSampler`, `FastdLLMLLaDASampler`) [fuente: código leído @ `ca17675`]                                      | No: la política está embebida en `sample()` (top-k con calendario o `_get_transfer_index` con `threshold`/`factor`); la única perilla es un string `remasking` o parámetros. El contrato `BaseSampler` es solo `sample()` e `infill()`             | `histories` = lista de copias de `x` (tokens, sin scores, sin confianza, sin cache role); sin contador de NFE (la búsqueda de `nfe` en `mdlm.py` y en el sampler fastdllm no dio resultados; los forwards son llamadas sueltas `self.model(...)`) | Apache-2.0; último push 2026-07-17, 2712 estrellas, 21 issues abiertos [fuente: GitHub API, 2026-10-19]. Sampler Fast-dLLM solo para LLaDA y Dream; no hay Fast-dLLM v2 en `pipelines/fastdllm/` [fuente: árbol del repo] | **No usar como base.** Sí usar como oráculo de paridad para Qwen3-mdlm (mismo modelo, mismo sampler que la model card) y como fuente de funciones puras copiables con atribución (p. ej. `get_num_transfer_tokens`, la regla `factor`) |
| **Fast-dLLM v2** `generate()` (HF `modeling.py`, NVlabs/Fast-dLLM/v2) [fuente: código leído, rev. fijada]                        | No: una sola función con 4 sitios de forward y la política en L805-815                                                                                                                                                                             | Sin contador; `output_scores` devuelve logits crudos de cada forward, no decisiones                                                                                                                                                               | Apache-2.0; `generate()` sin cambios de lógica desde 2025-10 según [[fast-dllm-v2]]                                                                                                                                       | **Oráculo de paridad** de v2 y fuente de la semántica (windows, commit, shift de logits). No base                                                                                                                                      |
| **Fast-dLLM v1** (`v1/llada/generate.py`, `v1/dream/model/generation_utils*.py`) [fuente: árbol de GitHub; no leí el código acá] | No (según [[llada-8b]], [[dream-7b]]: política hardcodeada)                                                                                                                                                                                        | Sin NFE uniforme según [[models-comparison]]                                                                                                                                                                                                      | Apache-2.0; último push 2026-05-30, 35 issues                                                                                                                                                                             | Referencia para el cache prefix/dual (etapa 2); no base                                                                                                                                                                                |
| **LLaDA** `generate.py` y **Dream** `diffusion_generate`                                                                         | No: el hook de tokens de Dream corre después del commit; `generate.py` no tiene hooks [fuente: notas del vault, código leído antes]                                                                                                                | No                                                                                                                                                                                                                                                | LLaDA: sin LICENSE explícito para el código (`license: null` en la API); Dream Apache-2.0, último push 2025-11-21                                                                                                         | Oráculos de paridad futuros; con [[ADR-0011-load-pinned-remote-code]] no copiamos el código                                                                                                                                            |
| **inclusionAI/dInfer** [fuente: `parallel_strategy.py` leído]                                                                    | Parcial: existe `ParallelDecoder.decode(logits, block_start, block_end, x)` con subclases (`ThresholdParallelDecoder`, `FixedParallelDecoder`, `HierarchyDecoder`, `CreditThresholdParallelDecoder`); es el diseño más cercano a nuestro `Planner` | `decode` **muta `x` in place** (no es pura) y recibe `logits` crudos; sin trazas por paso (no verifiqué un contador de NFE)                                                                                                                       | Apache-2.0; último push 2026-02-11, 488 estrellas [fuente: GitHub API]. Orientado a Linux/GPU grandes y a sus propios modelos (LLaDA-MoE) [no verificado en profundidad]                                                  | **Referencia de diseño**, no dependencia. Confirma que "estrategia de decodificación como objeto" es un patrón usado por otros                                                                                                         |
| **lm-evaluation-harness**                                                                                                        | no aplica                                                                                                                                                                                                                                          | no aplica                                                                                                                                                                                                                                         | MIT                                                                                                                                                                                                                       | Para benchmarks de calidad más adelante (dLLM lo extiende, [[qwen3-0.6b-mdlm]]); fuera de este harness                                                                                                                                 |

No encontré con una búsqueda web general (1 consulta) ni con `gh search repos` (2 consultas, vacías) un codebase de investigación de planners/samplers adaptativos que ofrezca estado por paso y planners enchufables. Es un negativo de pocas búsquedas, no una prueba. [no verificado]

**Recomendación (a revisar por el equipo):** construir el loop propio y delgado de `ARCHITECTURE.md`; **reutilizar** (a) los modelos tal cual vía `trust_remote_code` fijado al SHA ([[ADR-0011-load-pinned-remote-code]]), (b) los samplers oficiales **solo como oráculo de paridad** en tests, y (c) funciones puras pequeñas copiadas con atribución. Motivo: ninguno de los candidatos expone planners puros ni telemetría por paso, así que alojar nuestros planners en ellos implica subclasear y copiar el loop de todos modos, y dllm no cubre Fast-dLLM v2, el modelo diario. Qué refutaría la recomendación: que el trabajo de adapters de LLaDA/Dream resulte mayor que adaptar el sampler de dllm (se vería recién en el PR 8 del plan).

## 3. Arquitectura propuesta

### 3.1 Piezas

```
configs/*.yaml ──► RunConfig ──► loop.decode(adapter, planner, regime, sample) ──► TraceWriter ──► runs/<run_id>/
                                       │  único que llama adapter.forward y cuenta NFE
   ModelAdapter (por modelo) ◄─────────┤  devuelve StepView (resumen del forward)
   Planner = CountRule x GroupingRule ◄┘  select(view, state) -> Selection (pura)
   WordMap (tokenization/): word ids verdaderos (offsets) y límites predichos (top-1)
```

Resolución de una tensión en `ARCHITECTURE.md`: el loop "posee" el forward y el adapter "posee los internals". Propuesta: el adapter expone primitivas (`prefill`, `forward_window`, `commit_forward`, `snapshot_cache`) pero **solo el loop las invoca**, y el contador envuelve cada llamada. El cache es un objeto opaco guardado en `DecodeState.cache` que solo el adapter sabe leer y escribir.

### 3.2 Qué implementa cada ModelAdapter

| Método / atributo | Contenido |
|---|---|
| `spec: ModelSpec` | `mask_id` y `eos_ids` (verificados contra el tokenizer al cargar, nunca asumidos), `paradigm`, `native_block` (32 en v2, `None` en full diffusion), `logit_shift` (True en v2: el logit de `i-1` predice `i`; False en Qwen3-mdlm [fuente: [[qwen3-0.6b-mdlm]]]), modos de cache soportados |
| `load(entry, dtype)` | carga por `loader`/`revision` de `configs/models.yaml`; devuelve el modelo y el tokenizer; registra versiones |
| `start(prompt_ids, regime) -> DecodeState` | arma el canvas (prompt + máscaras), corre el prefill si el modelo lo tiene (v2: forward sobre `prompt[: len//32*32]`) |
| `forward_window(state, window) -> StepView` | un forward contado: logits solo de las posiciones de `window`, ya desplazados si corresponde; calcula en fp32 (configurable) top-k, probabilidad del top-1, entropía; devuelve el `ForwardCost` |
| `after_window(state) -> list[Forced]` | hook para forwards o reveals que **no** decide el planner: en v2, el forward de commit del bloque lleno y el reveal por argmax del primer token del bloque siguiente (L729-747 de `modeling.py`). Cada uno se registra con `reason="forced:commit_argmax"` y costo propio |
| `snapshot_cache` / `restore_cache` | copia del `DynamicCache` o, alternativa, reconstrucción por re-prefill con costo marcado como `replay` (fuera del NFE) |
| información de palabra | el adapter no la calcula: usa `tokenization/WordMap` con el tokenizer del modelo (Qwen y Dream/Qwen3/v2 comparten vocab; LLaDA tiene el suyo [fuente: [[fast-dllm-v2]]]). El adapter solo declara cómo obtener offsets (Dream no tiene tokenizer rápido, sin `offset_mapping`: [[open-questions]]) |

Defensa obligatoria en `forward_window`: poner `-inf` al logit de `mask_id` antes de elegir el top-1. `generate()` oficial de v2 no lo hace y con pesos aleatorios colgó [medido ad hoc, [[2026-10-17-model-handling]]]; con pesos reales no se probó. Para paridad el default replica el oficial (sin exclusión) y se activa con un flag; si un test de paridad con pesos reales no se ve afectado, conviene dejarlo siempre activo. [hipótesis]

### 3.3 DecodeState, StepView, Selection (esbozo, solo firmas)

```python
@dataclass(frozen=True)          # inmutable: commit() devuelve un estado nuevo
class DecodeState:
    tokens: Tensor               # [L] ids; mask_id donde falta revelar (batch = 1)
    prompt_len: int
    window: Window               # block_start/end, win_start/end, step_in_window, n_masked_at_entry
    cache: object                # opaco, lo maneja el adapter
    rng: torch.Generator
    counters: Counters           # nfe_by_role, tokens_processed, cache_hits, fwd_idx

@dataclass(frozen=True)
class StepView:                  # lo único que ve un planner
    pos: Tensor                  # [n] posiciones absolutas candidatas (enmascaradas dentro de la window)
    top_ids: Tensor; top_p: Tensor   # [n, K], fp32
    entropy: Tensor              # [n]
    pred_word_start: Tensor      # [n] bool, límite de palabra predicho desde top_ids[:, 0]
    revealed_words: WordMap      # palabras ya reveladas (para serializar o chequear piezas previas)
    cost: ForwardCost

class Planner(Protocol):
    count: CountRule; grouping: GroupingRule
    def select(self, view: StepView, state: DecodeState) -> Selection: ...

@dataclass(frozen=True)
class Selection:
    positions: Tensor            # no vacío, subconjunto de view.pos
    why: list[str]               # p.ej. "gt_tau", "forced_min", "serial_head"
    detail: dict                 # unidades, umbrales usados, k (va a la traza)
```

`DecodeState.window` guarda `n_masked_at_entry` y `step_in_window`, así `TopK` calcula su k por paso como función del estado (calendario tipo `get_num_transfer_tokens`) sin que el planner guarde nada: sigue puro.

### 3.4 El loop genérico

```
state = adapter.start(prompt, regime)                    # prefill contado
for window in regime.windows(state):                     # política de ventanas, ver abajo
    while state.has_masked(window) and not stop(state):
        view = adapter.forward_window(state, window)     # <- único forward de decodificación, NFE += 1
        sel  = planner.select(view, state)               # pura
        state = state.commit(sel, view)                  # actualiza tokens, window.step, counters
        trace.write_step(state, view, sel)
    for forced in adapter.after_window(state):           # commit forward / primer token del bloque (v2)
        state = state.apply(forced); trace.write_forced(state, forced)
```

**¿Un loop o dos variantes?** Propuesta: **un solo loop**, porque las diferencias caen en tres puntos que ya son parámetros, no en la estructura:

| Aspecto | Fast-dLLM v2 (1.5B / 7B) | Qwen3-mdlm / LLaDA / Dream |
|---|---|---|
| Candidatas | posiciones enmascaradas del sub-bloque de 8, dentro de un bloque de 32 anclado a la posición **absoluta** (el bloque incluye la cola del prompt: `len(prompt) % 32`); el forward procesa los 32 igual aunque solo 8 sean candidatas [fuente: `generate` L749-798] | Qwen3-mdlm: bloque de `block_size` desde el fin del prompt (eval oficial: un solo bloque de 256); LLaDA: `block_length` o pure diffusion; Dream: una sola ventana. El forward procesa toda la secuencia [fuente: [[qwen3-0.6b-mdlm]], [[llada-8b]], [[dream-7b]]] |
| Cuántos por paso | nativo: `threshold` + mínimo 1 dentro de la ventana | nativo: `top-k` con calendario precalculado (`steps` fijos; con `steps > L` hay pasos con 0 reveals en Dream y LLaDA) |
| Forwards extra | prefill, y por bloque un forward de commit + argmax forzado del primer token | ninguno; el forward de prefill no existe (cada paso reprocesa todo) |
| Cache | exacto entre bloques (`past_key_values`); `use_block_cache` aproximado dentro del bloque | sin cache; Fast-dLLM v1 agrega prefix/dual aproximado sobre LLaDA y Dream |
| Parada | `<|im_end|>` con todo lo anterior ya revelado | fin cuando no quedan máscaras; EOS es un problema aparte en LLaDA Instruct |

Cómo lo absorbe el loop: (a) `regime.windows` es una política con dos implementaciones, `AbsoluteAlignedBlocks(block=32, sub=8)` para v2 y `GenerationBlocks(block_length)` / `SingleWindow` para el resto; el adapter declara qué políticas acepta (v2 solo la primera, porque el modelo se entrenó con bloque 32 y la Tabla 4 del paper reporta degradación con otros tamaños [fuente: [[fast-dllm-v2]]]). (b) `after_window` es vacío en los full-diffusion. (c) `Forced` y el rol del forward son conceptos de primera clase en el trace. Riesgo `[hipótesis]`: los cache modes de v1 (prefix/dual), donde el forward de refresh también decide, pueden pedir un tercer tipo de forward; por eso `ForwardCost.doubles_as_decode_step` existe desde el principio ([[2026-10-17-compute-accounting]]). Si al llegar al PR 9 no cabe, se parte el loop entonces, no antes.

### 3.5 Planner: cómo se componen count rule y grouping rule

No es una composición lineal simple: `word-gated` decide con un umbral **por grupo**, o sea el grouping necesita al count. Propuesta:

1. `GroupingRule.units(view, state) -> list[Unit]`: parte las candidatas en **unidades atómicas de reveal**; una `Unit` = conjunto de posiciones que se revelan juntas, con puntaje (por defecto, el mínimo de las confianzas de sus piezas). `co-reveal` = una unidad por posición (identidad, es el baseline). `one-per-word` = la mejor pieza por palabra. `word-serial` = solo la pieza más a la izquierda aún no revelada de cada palabra. `word-gated` = el grupo completo si todas las piezas superan τ_g, si no la pieza líder. `random-paced` = necesita el ritmo de una corrida `word-serial` previa (secuencia de cantidad de reveals por paso) pasado por config; es el caso abierto (sección 7, D5).
2. `CountRule.choose(units, view, state) -> list[Unit]`: `top-k` toma unidades hasta k posiciones, `threshold` toma las que superan τ más la mejor (replica L810-813 de v2), `factor` según su fórmula (cotejar con el paper antes de implementar; en dllm es `1 - factor/(rank+1)` [fuente: `fastdllm/llada/sampler.py` L83-90]).
3. Con k = 1 todos los planners dan el mismo resultado (test de identidad de `ARCHITECTURE.md`).

Pregunta abierta heredada ([[2026-10-17-compute-accounting]], fila 2): con `top-k` y un grouping restrictivo, ¿se completa k con otras unidades o se revela menos? La interfaz lo permite (parámetro `fill: bool` en la count rule), pero la elección cambia qué mide el barrido de `steps`.

## 4. Esquema de traza v0

Principios: versionado (`schema_version: "trace/0"`), append-only (los campos se agregan, no se reinterpretan), **un registro por forward** (no por paso del planner) para no perder prefill ni commit, e independiente del modelo.

### 4.1 `manifest.json` (uno por corrida)

| Campo | Tipo | Nota |
|---|---|---|
| `schema_version` | str | `"trace/0"` |
| `run_id`, `created_at` | str | `YYYYMMDD-HHMMSS-<slug>`; UTC |
| `git` | `{sha, dirty, branch}` | `dirty` = hay cambios sin commitear |
| `model` | `{key, hf_id, revision, paradigm, mask_id, eos_ids, vocab_size}` | `key` de `configs/models.yaml` |
| `dtype` | `{requested, effective, softmax_dtype, attn_impl}` | política sin decidir: `requested` viene de config |
| `regime` | `{block_size, window_size, cache_mode, steps, max_new_tokens, stop_policy}` | todos explícitos; no hay defaults implícitos (las notas muestran defaults inconsistentes entre fuentes) |
| `planner` | `{name, count: {rule, params}, grouping: {rule, params}}` | nombres de [[ADR-0001-planner-naming]] |
| `sampling` | `{temperature, top_p, seed}` | |
| `trace_level` | `0 | 1 | 2` | L0 = reveals; L1 = + confianza/entropía de candidatas; L2 = + top-k |
| `topk` | int | K del L2 (default 5) |
| `hardware` | `{gpu, vram_gib, compute_capability, driver, gpu_exclusive: bool?}` | la 4090 es compartida; `gpu_exclusive` se declara a mano |
| `versions` | `{python, torch, transformers, cuda, harness}` | |
| `dataset` | `{name, split, n, prompt_ids}` | |
| `oracle` | `{checked: bool, against: str}` | si la corrida pasó el test de paridad con el sampler oficial |

### 4.2 `samples/<sample_id>/result.json` (resumen denormalizado, lo primero que carga el visualizador)

`prompt_ids`, `prompt_text`, `output_ids`, `output_text`, `stopped_by`, y una lista `tokens[i]` con: `pos`, `id`, `piece` (string del token), `reveal_fwd` (índice de forward en que se reveló), `reveal_group` (id del conjunto co-revelado), `conf`, `rank`, `word_id_true`, `is_word_start_true`, `char_span`, `forced` (bool). Más totales: `nfe_decode`, `nfe_total`, `nfe_per_token`, `tokens_processed_per_fwd`, `tokens_processed_per_token`, `words_out`, `wall_s`. Una palabra "rota" (métrica de H-001) se calcula offline en `analysis/`; la definición sigue abierta ([[H-001-co-reveal-broken-words]]).

### 4.3 `samples/<sample_id>/steps.jsonl` (una línea por forward)

| Campo | Tipo | Nota |
|---|---|---|
| `fwd` | int | índice global de forward (0, 1, 2, ...) |
| `role` | str | `prefill`, `decode`, `commit`, `refresh`, `cached` |
| `doubles_as_decode_step` | bool | el forward también decidió (refresh de v1) |
| `block`, `win` | int, `[start, end)` | posiciones absolutas |
| `n_masked_total`, `n_masked_win` | int | |
| `cand` | `int[]` | posiciones candidatas (L0 ya las incluye) |
| `conf`, `entropy` | `float[]` alineados con `cand` | L1 |
| `top_ids`, `top_p` | `int[][]`, `float[][]` `[n, K]` | L2 |
| `pred_ws` | `bool[]` | límite de palabra que veía el planner |
| `chosen` | `int[]` | posiciones reveladas (vacío = paso sin reveals) |
| `tok` | `int[]` | ids revelados, alineados con `chosen` |
| `why` | `str[]` | regla que eligió cada una: `gt_tau`, `forced_min`, `topk`, `serial_head`, `forced:commit_argmax` |
| `units` | `int[][]` o null | cómo agrupó el grouping rule (detalle del planner) |
| `cost` | objeto | `q_tokens`, `n_ctx`, `n_logit_pos`, `cache_hit`, `t_forward_ms`, `t_select_ms` (con `cuda.synchronize`), `nfe_total`, `nfe_decode` acumulados |

Notas: (a) los logits se reportan **de las posiciones candidatas del window**; con v2 el forward calcula las 32 del bloque aunque 8 sean candidatas, y un flag `log_block_top1` guarda también el top-1 de las otras 24 para contrafactuales ("qué habría hecho `threshold` con ventana completa", L798 de `modeling.py`). (b) El reveal de los tokens usa el mismo `softmax` que decide; se registra `softmax_dtype` porque cambia los cruces de umbral entre fp16 y bf16 ([[fast-dllm-v2]], §dtype). (c) Un contrafactual (`snapshot` / `restore`) escribe sus ramas como muestras hijas con `parent: {sample_id, fwd}`.

### 4.4 Tamaño estimado `[derivado]` (aritmética, sin medir; 1 muestra, 256 tokens nuevos, top-5)

Supuestos: v2 con ~270 registros (NFE/token ~1 con τ=1: 256 de decode + ~8 commits + 1 prefill), ~4.5 candidatas promedio por forward (ventana de 8 que se vacía), ~110 B por candidata en JSONL con L2 y ~400 B fijos por registro.

| Caso | L0/L1 JSONL | L2 JSONL | L2 binario (npz fp16/int32) |
|---|---|---|---|
| v2 1.5B, ventana de 8 | ~0.15 MB | ~0.25 MB | ~0.1 MB |
| v2 con `log_block_top1` (~16 candidatas) | ~0.3 MB | ~0.6 MB | ~0.2 MB |
| full diffusion 256 pasos (~128 masked promedio) | ~1.5 MB | ~3.6 MB | ~1 MB |

Para 1000 prompts: v2 ~0.25 GB en L2; full diffusion ~3.6 GB en L2 (JSONL) contra ~1 GB binario. Compresión gzip típica de 4x a 8x `[hipótesis]`, sin medir. Recomendación en D4: L2 solo para pilotos y subconjuntos que se visualizan; L1 para barridos de benchmark.

### 4.5 Formato de archivo (JSONL vs Parquet vs npz)

| Formato | Ventajas | Contras |
|---|---|---|
| JSONL (+ `.gz`) | append-only, a prueba de crashes (cada línea es autosuficiente), legible, el visualizador lo lee con `fetch` sin dependencias | verboso; los arrays densos pesan |
| Parquet | columnar y comprimido; ideal para análisis (pandas/duckdb) | se escribe por row group y se cierra al final (mal para append en corridas largas) `[conocimiento general, no verificado en esta sesión]`; el navegador no lo lee sin librería; agrega `pyarrow` (dependencia: preguntar, `AGENTS.md`) |
| npz | compacto para tensores `[n_fwd, n_cand, K]`; sin dependencias nuevas (numpy) | no append, no legible por el navegador sin conversión |

Recomendación: **JSONL canónico** (contrato con `web/`), `candidates.npz` opcional solo para L2 denso, y **tablas Parquet derivadas offline** por `analysis/` (una fila por token revelado, una por forward) si el análisis lo pide. No encontré una fuente primaria que compare los tres para este caso; el criterio es de ingeniería. [hipótesis]

### 4.6 Layout y lo que necesita el visualizador

```
runs/<run_id>/
  manifest.json            config.resolved.yaml      summary.json
  samples/<sample_id>/result.json  steps.jsonl[.gz]  [candidates.npz]
```

El visualizador (static export, [[ADR-0009-web-stack]]) necesita sin recalcular: (1) reconstruir el canvas en cada forward desde `chosen` + `tok` (por eso el estado es derivable y no se guarda entero); (2) `reveal_fwd` y `reveal_group` por token para colorear co-reveals; (3) `word_id_true` para resaltar palabras y piezas; (4) `cand`/`conf`/`top_ids` para mostrar la decisión (puntaje contra umbral); (5) costo acumulado por forward para la curva NFE/tokens procesados; (6) ramas contrafactuales enlazadas. Propuesta: el esquema vive como **JSON Schema versionado** en `src/dllm_planners/trace/schema/trace-0.schema.json` y los tipos TypeScript de `web/` se generan de ahí; así Python y web comparten una sola fuente (D6). Para desarrollar `web/` en paralelo, el PR del esquema incluye trazas de ejemplo generadas por el adapter falso (sección 5), sin GPU.

## 5. Validación

**Prueba clave: paridad token a token con el `generate()` oficial** (R3). Harness + planner nativo equivalente deben reproducir la salida oficial bajo greedy:

- **Fast-dLLM v2 primero**, con `use_block_cache=False`: planner `Threshold(τ) x CoReveal` con ventana `AbsoluteAlignedBlocks(32, 8)`, `temperature=0`. Hay que reproducir las manías del oficial, todas leídas en `modeling.py`: comparación estricta `>` y argmax forzado (L810-813); `x1_p = -inf` fuera de las enmascaradas; desplazamiento `cat([logits[:, :1], logits[:, :-1]])`; el forward va sobre `x_t[:, -32:]` (incluye la cola del prompt); forward de commit y argmax del primer token del bloque siguiente; corte por `<|im_end|>` solo cuando todo lo anterior está revelado; truncado tras el primer EOS; prefill solo si `len > 32`.
- **Segundo chequeo, también exacto: el NFE.** Envolver `model.forward` en la corrida oficial para contar llamadas (como hizo Ciro en su diagnóstico manual) y exigir que coincida con el contador del harness, incluyendo prefill y commit.
- **Numérica:** el softmax oficial corre en el dtype del modelo sin upcast (L839-841 según [[fast-dllm-v2]]). La paridad exige `softmax_dtype=native`; el default de producción puede ser fp32 después (D3). Aun así, la paridad exacta pide **mismas formas de entrada** en cada forward (si no, SDPA puede elegir otro kernel y un empate cercano de argmax puede cambiar); se acepta como criterio "idéntico en N prompts cortos en la misma GPU y dtype", y la prueba exacta determinista corre en CPU fp32 con un modelo diminuto de pesos aleatorios (ya probado que construye: [[2026-10-17-model-handling]]), con `-inf` en `mask_id` activado en ambos lados por el cuelgue ya medido.
- **Qwen3-mdlm:** contra `MDLMSampler` de dllm fijado en `ca17675`, `steps = max_new_tokens = block_size`, `temperature=0`, `remasking="low_confidence"`; el calendario de k se toma de `get_num_transfer_tokens`. Aviso de [[qwen3-0.6b-mdlm]]: los defaults de las fuentes difieren, todo explícito.
- **LLaDA y Dream:** contra su `generate.py` / `diffusion_generate` en la 4090, más adelante.

**Tests baratos sin GPU** (adapter falso con logits generados desde una semilla o tabla; el tokenizer real se puede leer de `tokenizer.json` sin torch si hace falta):

1. Contrato del planner: `select` devuelve un subconjunto no vacío de `view.pos`; no muta el estado ni llama al adapter (el adapter falso lanza si se lo invoca desde un planner).
2. Identidad: con k = 1 todos los planners (todas las combinaciones count x grouping) dan la misma secuencia.
3. `snapshot` / `restore` son bit-equivalentes, incluyendo RNG.
4. El NFE del loop es igual a las llamadas que cuenta el adapter falso por su cuenta (dos contadores independientes).
5. Invariantes de traza: cada posición generada se revela exactamente una vez; la unión de `chosen` es el conjunto generado; `sum(chosen)` por paso es >= 1 salvo pasos con calendario k=0 (registrados); el canvas reconstruido desde la traza es igual al final.
6. Ida y vuelta del trace (escribe, lee, valida contra el JSON Schema); campos nuevos no rompen un lector viejo.
7. Word ids sobre ejemplos de español a mano: `Increíblemente`, `¿Cómo estás?`, `(hola) "casa"`, números partidos en dígitos ([[fast-dllm-v2]] §Tokenizer los documenta como casos donde `Ġ` falla). Compara offsets de caracteres contra la heurística `Ġ`.
8. Reglas de grouping en casos mínimos (serial, one-per-word, gated con τ_g) y la regla `threshold` forzando el mínimo.

## 6. Plan de implementación incremental

Pasos del tamaño de un PR, cada uno con tests y sin romper el anterior:

| PR | Contenido | Necesita GPU |
|---|---|---|
| 1 | Tipos y protocolos (`DecodeState`, `StepView`, `Selection`, `Planner`, `ModelAdapter`, `Regime`) sin lógica; congela las interfaces | no |
| 2 | Esquema de traza: JSON Schema, `TraceWriter`/`Reader`, manifest, trazas de ejemplo | no |
| 3 | `tokenization/WordMap`: word ids por offsets, límite predicho por `Ġ`, tests de español | no (tokenizer) |
| 4 | Loop + count rules (`TopK`, `Threshold`, `Factor`) + `CoReveal` + adapter falso + tests 1-6 | no |
| 5 | Adapter Fast-dLLM v2 con `use_block_cache=False` + prueba de paridad y de NFE | sí (2060 alcanza para el 1.5B) |
| 6 | Adapter Qwen3-mdlm + paridad contra dllm | sí (2060) |
| 7 | CLI `scripts/run.py` + config YAML + layout de `runs/` + manifest completo | no / sí |
| 8 | Grouping rules: `one-per-word`, `word-serial`, `word-gated`, `random-paced` (esta última según D5) | no |
| 9 | Adapters LLaDA y Dream (carga por código remoto fijado), paridad en la 4090 | 4090 |
| 10 | Cache: `use_block_cache` de v2 y prefix/dual de v1 con roles de forward | sí |
| 11 | `metrics/` (NFE/token, tokens procesados, palabras rotas, palabras por forward) y Parquet derivado | no |

**Primer modelo: Fast-dLLM v2 1.5B** (PR 5): es el que Ciro ya corrió, entra en 6 GB, tiene el régimen "bloques + τ + cache" de la etapa 2 y el oficial se puede envolver para contar NFE. Qwen3-mdlm sigue como segundo, para cubrir full diffusion sin la 4090.

**Paralelización entre las 4 personas** (después de que una persona deje congelado el PR 1, ~1 día):

- Persona 1: PR 1 y luego PR 4 (loop y planners).
- Persona 2: PR 2 (esquema + ejemplos) y después arranca el visualizador de `web/` contra las trazas de ejemplo (no depende del modelo).
- Persona 3: PR 3 (word ids) y PR 11 (métricas de palabra rota); define con el equipo qué es "palabra rota" ([[H-001-co-reveal-broken-words]]).
- Persona 4: PR 5 (adapter v2 y paridad; usa la GPU local, no bloquea a los demás).
- Luego: PR 6 y 8 en paralelo; PR 9 y 10 dependen de la 4090 compartida y se coordinan por turno (la regla de reservas sigue abierta en [[open-questions]]).

## 7. Decisiones abiertas para el equipo

Ninguna se decide acá y ninguna se escribe como ADR (el equipo reduce su uso, y varias se mueven mientras medimos). Si alguna pasa a ser contrato estable (esquema de traza, interfaz de planner), se propone el ADR a una persona, según `_meta/conventions.md`.

| # | Decisión | Opciones | Default recomendado |
|---|---|---|---|
| D1 | Base del harness | loop propio / construir sobre dllm | Loop propio; dllm y los samplers oficiales como oráculo de paridad (sección 2) |
| D2 | Un loop o dos | un loop con `regime.windows`, `after_window` y forwards forzados / dos variantes (bloques vs full) | Un loop; revisar en el PR 10 si el cache de v1 no cabe |
| D3 | dtype y `softmax_dtype` | `auto` (bf16 si hay soporte, si no fp16) / bf16 fijo / fp16 fijo; softmax nativo / fp32 | Campo de config sin política; para calidad, bf16 (la hipótesis fp16 degrada sigue sin confirmar, [[2026-10-19-ciro-fast-dllm-v2-first-runs]]); `softmax_dtype=native` en tests de paridad y fp32 en producción, registrado siempre |
| D4 | Nivel de traza por defecto | L0 / L1 / L2 | L1 en barridos y L2 en pilotos y visualización |
| D5 | `random-paced` bajo `threshold` y `grouping` restrictivo bajo `top-k` | completar k vs revelar menos; ritmo reproducido de una corrida `word-serial` previa vs ritmo teórico | Registrar ambas variantes con un flag; no elegir hasta tener datos de Etapa 1 (ya está en [[open-questions]]) |
| D6 | Fuente única del esquema | JSON Schema generando tipos TS / dataclasses Python + tipos TS a mano / pydantic | JSON Schema versionado; dataclasses en Python validadas contra él en tests |
| D7 | Contabilidad de NFE de prefill y commit de v2, y parada en EOS | contar todo con roles y reportar por separado / solo decode | Contar todo con `role`; los reportes muestran `nfe_decode` y `nfe_total`; parada en EOS fijada en el protocolo |
| D8 | Primer token de cada bloque de v2 (argmax forzado) | tratarlo como parte del planner / fijarlo | Fijarlo como `forced:commit_argmax` registrado, igual al oficial, y comparar planners con ese reveal fuera de su control |
| D9 | `dllm` como dependencia de desarrollo para la paridad de Qwen3 | `uv add --dev dllm @ commit` / copiar solo el calendario `get_num_transfer_tokens` | Copiar la función con atribución (Apache-2.0); evitar traer `deepspeed` y similares (`AGENTS.md`: preguntar antes de agregar dependencias) |
| D10 | Snapshot del cache | copiar `DynamicCache` / re-prefill (costo `replay`) | Re-prefill, para no copiar tensores de cache y mantener el NFE limpio; medir el costo antes de fijarlo |
| D11 | Parquet y `pyarrow` | agregar / no | No hasta que el análisis lo pida |
| D12 | Batch | solo 1 / batch variable | Solo 1 (v2 `generate()` solo soporta batch 1 y el visualizador lo asume); revisar para los benchmarks de la 4090 |

## 8. No verificado

- Que el loop único alcance para el cache prefix/dual de Fast-dLLM v1 (no leí `v1/llada/generate.py`); que el forward de commit de v2 sea el único forward "extra" relevante en las otras variantes.
- Que `restore()` por re-prefill sea bit-equivalente con `DynamicCache` y con la versión de transformers fijada.
- Los tamaños de la sección 4.4 son aritmética; hay que medirlos con una traza real.
- Que dInfer y Fast-dLLM v1 carezcan de contador de NFE: en dInfer no lo busqué con un grep; en Fast-dLLM v1 sigo a [[models-comparison]] sin releer.
- Que no exista un codebase de planners adaptativos con estado por paso: 3 búsquedas.
- Comportamiento de Parquet con append y rendimiento de gzip sobre JSONL: conocimiento general, no leído en una fuente primaria en esta sesión.
- Que el paper de dLLM (arXiv 2602.22661) describa los samplers como enchufables en el sentido que necesitamos: lo leído es el código, no el paper entero.

## Fuentes

| Fuente | URL | Qué aporta |
|---|---|---|
| ZHZisZZ/dllm (commit `ca176752fbceec49c6b4777a2c18ae88e4eb10ed`) | https://github.com/ZHZisZZ/dllm | `dllm/core/samplers/base.py` (contrato `BaseSampler`, `histories`), `mdlm.py`, `pipelines/fastdllm/llada/sampler.py` (`threshold`, `factor`, cache prefix/dual); licencia, fecha de push |
| Paper dLLM | https://arxiv.org/abs/2602.22661 | framework de samplers y evaluación (solo resumen consultado) |
| NVlabs/Fast-dLLM | https://github.com/NVlabs/Fast-dLLM | `v1/llada/generate.py`, `v2/`; Apache-2.0 |
| Fast-dLLM v2 en HF (rev. `25093b6f63300adfd57f72145083c8a528fe4f16`) | https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_1.5B | `modeling.py` leído local: `forward` L440-520, `generate` L653-870 |
| inclusionAI/dInfer | https://github.com/inclusionAI/dInfer | `python/dinfer/decoding/parallel_strategy.py` (`ParallelDecoder`); Apache-2.0 |
| ML-GSAI/LLaDA | https://github.com/ML-GSAI/LLaDA | `generate.py`; sin LICENSE de código (API de GitHub) |
| HKUNLP/Dream | https://github.com/HKUNLP/Dream | `diffusion_generate`; Apache-2.0 |
| Notas internas | [[2026-10-17-compute-accounting]], [[2026-10-17-model-handling]], [[fast-dllm-v2]], [[qwen3-0.6b-mdlm]], [[llada-8b]], [[dream-7b]], [[2026-10-19-ciro-fast-dllm-v2-first-runs]] | contabilidad de cómputo, versiones, hooks de cada modelo, telemetría requerida |
