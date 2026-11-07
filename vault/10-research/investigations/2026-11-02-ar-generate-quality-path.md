---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-03
author: ciro
written_by: claude-code
tags: [research, ar-baseline, quality, generate, batching, batch-sweep, experiment-spec, issue-14]
stage: 2
related: ["[[2026-11-02-ar-quality-output-path]]", "[[2026-10-27-ar-baselines-harness]]", "[[2026-10-31-harness-cost-metrics-audit]]", "[[2026-10-28-ar-laptop-smoke]]", "[[open-questions]]", "[[ADR-0007-claims-and-evidence]]", "[[ADR-0004-research-before-doing]]"]
---

# Camino de calidad AR por HF `generate` (con barrido de batch): diseño

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). Escrita por un agente el 2026-11-02 en la rama `cv/feat-ar-generate-quality` (desde 671ffa0). Las sondas de CPU las corrió el agente; no se usó GPU ni pesos. **Ningún humano revisó esta nota.**
>
> **Estado (2026-11-02, más tarde):**
> - Ciro aprobó el diseño: opción A, la sintaxis del spec, replay, timing amortizado, la regla de lotes, la derivación del par Dream "por ahora" y la regla de aceptación de la decisión 8.
> - Agregó dos pedidos: aceptar cualquier lista de batch sizes positivos, y registrar un OOM por celda sin cortar la corrida.
> - El diseño se implementó (Task 9). Lo construido y medido está en la sección "Implementación" al final.
> - Las secciones de diseño quedan como estaban, salvo donde la implementación las corrige.

## Pregunta

Decisión de Ciro (2026-11-02): los outputs de calidad AR (MGSM, IFEval/IFEval_es, MMLU-ProX-Lite, FLORES+) salen de HF `generate`, greedy, con nuestra `GenerationConfig` explícita (`use_model_defaults=False`), los mismos prompt ids y stop ids que hoy, cortados en el primer stop, y escritos como el mismo `result.json` que leen los scorers; el loop propio queda como chequeo sobre una submuestra. Además, "vamos a hacer barrido de batchs también". ¿Cómo se enchufa eso en el bench, qué traza produce, qué invariantes mantiene, cómo se resuelve la doble corrida de Qwen2.5-7B, cómo se valida en CPU y en la L4, y qué hay que aprobar?

Esto reemplaza la recomendación de [[2026-11-02-ar-quality-output-path]] (que proponía el loop a batch 1 para calidad). El motivo del cambio, según el orquestador: `generate` es lo que usa la literatura, y un bug en nuestro loop no puede penalizar al AR si la calidad no sale de ahí `[hipótesis: argumento, no medición]`.

## Notas del vault y código consultados

- `AGENTS.md`, `ARCHITECTURE.md` (tabla de paradigmas, "AR in trace/0", invariante `use_model_defaults=False`), `vault/_meta/conventions.md`, `vault/_meta/frontmatter.md`, plantilla `research.md`.
- [[2026-11-02-ar-quality-output-path]], [[2026-10-27-ar-baselines-harness]] (pareo de prompts, hashes de template, fuga del generation config), [[2026-10-31-harness-cost-metrics-audit]].
- `specs/comparison_experiment/decisions/01-experiments-and-questions.md` (Q2.3, Q2.4, Q2.5, Q2.6, Q2.7), `02-metrics.md` §1.1 y §1.3, `03-models.md` §1, `04-benchmarks.md` (caps).
- Código: `models/ar.py` (`generate_greedy`, `harness_generation_config`, `ARAdapter`, `load_ar`), `speed/ar.py` y `scripts/speed_ar.py`, `bench/{spec,plan,execute}.py`, `runner.py`, `decoding/{loop,records,stop}.py`, `trace/{sample,schema,io}.py`, `runs/{config,profiles}.py`, `speed/{cost,hardware}.py`, `scoring/lm_eval_replay.py` (`scoring_text` corta en `manifest.model.stop_ids`), `data/benchmarks.py`, `configs/models.yaml`, `tests/support/tiny_ar.py`, `tests/oracle/test_ar_tiny_parity.py`, `tests/gpu/test_parity_ar_gpu.py`.

## Fuentes externas

| Fuente | URL / ubicación | Qué aporta |
|---|---|---|
| transformers 4.57.6, `generation/utils.py` (instalado en `.venv`, leído por el agente) | github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/utils.py | L604: `position_ids = attention_mask.long().cumsum(-1) - 1`; L2802: logits del último token pasados a fp32; L2837: una fila terminada recibe `pad_token_id`; L2844-2845: la fila termina por los stopping criteria y el batch corta cuando todas terminaron `[fuente: archivo, líneas citadas]` |
| transformers 4.57.6, `masking_utils.py` `_ignore_causal_mask_sdpa` (L224-262, leído) | ídem, `masking_utils.py` | si el padding mask es todo unos, se omite la máscara y SDPA corre con `is_causal`; con padding a la izquierda la máscara explícita se mantiene `[fuente: L244-259]` |
| lm-evaluation-harness v0.4.13, `lm_eval/models/huggingface.py` | raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/v0.4.13/lm_eval/models/huggingface.py | `generate_until` ordena por largo de contexto descendente (`-len(toks)`), agrupa por `gen_kwargs`, padding a la izquierda por defecto, `batch_size` 1 por defecto, greedy = `do_sample=False` `[fuente: leído vía WebFetch, resumen del fetch]` |
| Thinking Machines, "Defeating Nondeterminism in LLM Inference" | thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ | la mayoría de las matmul no son batch-invariantes; RMSNorm con split-reduction y atención split-KV rompen la invariancia; Qwen3-235B a T=0: 80 salidas distintas en 1000, primera divergencia en el token 103; no habla de padding `[fuente: leído vía WebFetch]` |
| `Qwen/Qwen2.5-7B-Instruct@a09a3545/generation_config.json` (caché HF) | huggingface.co/Qwen/Qwen2.5-7B-Instruct | `eos_token_id: [151645, 151643]`, `pad_token_id: 151643`, `repetition_penalty: 1.05`, `transformers_version: 4.37.0` `[fuente: archivo]` |
| `meta-llama/Meta-Llama-3-8B-Instruct@8afb486c/generation_config.json` (caché HF) | huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct | `eos_token_id: [128001, 128009]`, sin pad `[fuente: archivo]` |
| Peng et al. 2510.18480 §4.2.2 (largo forzado en timing) | arxiv.org/abs/2510.18480 | `[fuente: vía decisions/01 y [[2026-11-02-ar-quality-output-path]]; no lo releí]` |

## Qué existe (reusar vs construir)

- **Reusar:** `harness_generation_config`; `left_pad` y `count_new_tokens` de `speed/ar.py`; la celda `autoregressive` del bench (cell ids, `pairs_with`, `prompt_encoder` con la ruta `dllm-ids`); `RunWriter` (tmp + rename por muestra, sesiones, chequeo de procedencia); el loop (`decode`) y `build_result` para producir la traza; `speed/cost.py` sin cambios.
- **No existe:** un `generate` por batch que devuelva lo que pide `result.json` (conf, rank, entropía, top-k por token); batching en el bench; celdas derivadas; agrupación por largo de prompt (`speed/ar.py` rellena el último batch ciclando prompts, sin buckets).
- **Construir:** ver "Enfoque elegido".

## Sondas hechas para este diseño

Todas en CPU, sin pesos; scripts en el scratchpad de la sesión (no commiteados).

1. **¿Los dos pares de Qwen2.5-7B reciben los mismos prompt ids?** Se compararon con el `prompt_encoder` del repo (ruta `dllm-ids`; tokenizers en caché, `HF_HUB_OFFLINE=1`) los ids de `pairs_with: fast-dllm-v2-7b` y `pairs_with: dream-7b-instruct`, ítem por ítem. El resultado es **0 de 9590 ítems distintos**. Entran los 16 `.jsonl` commiteados (7566 ítems: MGSM 0/8-shot, IFEval, MMLU-ProX-Lite, sus splits y `es-handwritten-v1`) y FLORES+ devtest en ambas direcciones (2024 ítems), armado en memoria con `build_flores()` desde la caché y nunca escrito a disco `[medido: sonda CPU, 2026-11-02, transformers 4.57.6]`.
   - El tokenizer de Dream es `DreamTokenizer` (lento, código remoto) y el de Fast-dLLM v2 es `Qwen2TokenizerFast`. Igual dan los mismos ids en todos esos ítems.
   - Ambos renderizan el system `You are a helpful assistant.` `[medido]`.
   - Pad de los tres tokenizers: 151643. eos: 151645 en Qwen y Fast-dLLM v2, 151643 en Dream `[medido]`.
2. **`generate` por batch vs batch 1 vs loop** (modelos aleatorios chicos `qwen2`, `qwen3` y `llama` de `tests/support/tiny_ar.py`; fp32; SDPA y eager; 8 prompts de 3 a 31 tokens; 24 tokens nuevos):
   - Loop == `generate` b1, y b2, b4 y b8 con padding a la izquierda == b1, **token por token** en las 6 combinaciones, cortando por posición en el primer stop.
   - El pad elegido era un token de contenido real (no stop), para probar que el corte por posición no lo come.
   - `[medido: sonda CPU; fp32 no dice nada de bf16 en GPU]`.
3. **Grabador como `LogitsProcessor`** que devuelve los scores sin tocarlos y guarda por paso p(elegido), entropía y top-5:
   - Coincide con el `conf` del loop con un error máximo de 3,7e-9, y top-5 idéntico, a b8 `[medido: sonda CPU]`.
   - No es bit a bit: los floats de `steps.jsonl` difieren en ~1e-9 entre caminos.
4. **Regla de derivación del par Dream.**
   - "Generar con stop {a} y cortar en el primero de {a, b}" == "generar con stop {a, b}", a b1 y a b8, en las 6 combinaciones.
   - En 1-2 filas por familia la segunda parada cambió de verdad la salida, así que el caso se ejercitó `[medido: sonda CPU]`.
5. **Fuga del eos del modelo.** Se puso en el `generation_config` del modelo chico `eos_token_id = [a, b]` y `pad = b`, como Qwen, con `transformers_version` 4.37.0 y 4.57.6. `generate` con la config del harness (stop `(a,)`) **no paró en b**: la fila siguió después de b, con `use_model_defaults=False` y también sin el flag (qwen2 y llama). Además, en las 4 filas, la salida cortada en el primer `a` es igual a la de una corrida sin eos del modelo, y todo lo que sigue a una fila terminada es el pad del harness (0), no el `pad_token_id` del modelo (b) `[medido: sonda CPU, re-corrida con chequeo de todas las filas]`. Una primera versión de la sonda dio "salida distinta" en qwen2: eran otras filas que contenían `a` y paraban ahí, como corresponde. Sin esto, la celda del par Fast-dLLM se cortaría en 151643 y la derivación no valdría.

## Enfoque elegido (propuesta, a aprobar)

### 1. Dónde se enchufa: un `engine` en la celda `autoregressive`

Spec (YAML):

```yaml
cells:
  # celda existente: loop propio, batch 1. Cell id y run id SIN cambios (queda como chequeo)
  - model: qwen2.5-7b-instruct-ar
    pairs_with: fast-dllm-v2-7b
    rate: {kind: autoregressive}
  # nuevo: HF generate; una celda por tamaño de batch
  - model: qwen2.5-7b-instruct-ar
    pairs_with: fast-dllm-v2-7b
    rate: {kind: autoregressive, engine: hf-generate, batch: [1, 16]}
  # nuevo: par Dream derivado de la celda de arriba con el mismo batch (no carga modelo)
  - model: qwen2.5-7b-instruct-ar
    pairs_with: dream-7b-instruct
    rate: {kind: autoregressive, engine: hf-generate, batch: [16]}
    derive_from: fast-dllm-v2-7b
    tag: dream
```

- `engine` admite `loop` (por defecto; la celda de hoy) o `hf-generate`. `batch` es una lista de enteros >= 1 y solo vale con `hf-generate`. `derive_from` solo vale con `hf-generate` y nombra el `pairs_with` de una celda fuente del mismo modelo, engine y batch.
- Slugs: `ar` (sin cambio), `ar-gen-b<B>`, más `-<tag>`. Dos celdas del mismo modelo con distinto `pairs_with` ya chocan hoy en run id (plan lo reporta), y por eso la derivada lleva `tag`.
- **Cell id** (dos opciones, decide Ciro):
  - **(A, recomendada).** Campos nuevos en `RunConfig`: `engine: str = "loop"`, `batch_size: int = 1`, `derive_from: str | None = None`. Van a `OMIT_WHEN_DEFAULT` (`bench/spec.py`), así que los cell ids AR existentes no cambian (`engine=loop`, `batch_size=1` no entran al hash). Cell id, `group_key`, manifest y validación salen de `RunConfig` como todo lo demás. `validate_config` rechaza `engine`, `batch_size` y `derive_from` en dLLMs, y en `scripts/run.py` mientras no se pidan ahí.
  - **(B).** `RunConfig` intacto y un bloque `engine` extra en el payload del cell id (como hoy `pair` en `_ar_pair_payload`), solo cuando `engine != loop`. Toca menos la interfaz pública, pero agrega un camino paralelo a `Cell` y al manifest.
- Con `batch_size > 1`, el `limit` de la celda **entra al cell id** (ver §3: con B > 1 el lote depende del conjunto de ítems). Con B = 1 sigue afuera, como hoy.
- Una carga de modelo sirve a la celda loop, a `gen-b1` y a `gen-b16` (mismo `group_key`: modelo, dtype, `pair`). Las celdas derivadas no cargan modelo.

Opción descartada: un script aparte (`scripts/ar_quality.py`). Duplicaría reanudación, manifests, `finalize` y el pareo de celdas que el bench ya resuelve.

### 2. Cómo se produce `result.json`: `generate` real + replay por el loop

Interfaces nuevas (módulo `models/ar_generate.py`):

```python
@dataclass(frozen=True)
class RowRecord:            # una fila del batch, cortada en el primer stop de la celda fuente
    prompt_len: int
    tokens: tuple[int, ...]
    conf: tuple[float, ...]            # p(token elegido), softmax fp32
    entropy: tuple[float, ...]
    top_ids: tuple[tuple[int, ...], ...]
    top_p: tuple[tuple[float, ...], ...]

class StepRecorder(transformers.LogitsProcessor): ...   # devuelve scores sin tocar

def generate_batch(model, prompts: Sequence[torch.Tensor], *, stop_ids, pad_id,
                   max_new_tokens, top_k=5, sync) -> tuple[list[RowRecord], float]:
    """left pad + attention_mask, harness_generation_config, use_model_defaults=False,
    un sync() antes y uno después; devuelve filas y el wall del batch."""

class ReplayARAdapter:      # cumple ModelAdapter; no llama a ningún modelo
    def __init__(self, row: RowRecord, *, name, stop_ids, vocab_size, top_k=5): ...
```

- La traza **no se sintetiza a mano**. Para cada fila se corre el `decode()` de siempre, con `ReplayARAdapter`, `TopK(k=1)`, `OneSlotWindow` y el `StopPolicy` de la celda.
  - El prefill devuelve `Forced(pos=P, token=tokens[0], conf=conf[0])` y `ForwardCost(P, P, 1)`.
  - Cada `forward_window` devuelve el `StepView` del paso k con `ForwardCost(1, slot, 1)`, el mismo costo que `ARAdapter` (`cache_len + 1 == slot`).
  - Así el NFE lo **cuenta el loop**, y no una fórmula (regla de AGENTS.md). Las filas de `steps.jsonl` (`why`, `group`, `units`, `n_masked_*`) salen del mismo código que hoy. `stopped_by` y el corte los decide `StopPolicy`. `build_result` arma `result.json`.
  - `trace/schema.py` no cambia, y los scorers, la API y `speed/cost.py` leen lo mismo que hoy.
- Matiz sobre el invariante "un loop es dueño del forward": con `hf-generate` los forwards reales los hace `generate` y el loop los **re-ejecuta como replay** para la traza. Hay que escribirlo así en `ARCHITECTURE.md`.
- `n_ctx` es el largo lógico por secuencia (sin el padding del batch), igual que en el loop. Los FLOPs analíticos de `speed/cost.py` son entonces los de la secuencia, no los del batch con padding. Se aclara en el manifest (`regime.engine.cost_rows = "per sequence, unpadded"`).
- **Timing dentro de la traza** (a aprobar):
  - `totals.wall_s = totals.t_forward_s` = wall del `generate` del batch / filas del batch (segundos amortizados por muestra; solo para las estimaciones de `plan`).
  - En `steps.jsonl`, `t_forward_ms = t_select_ms = 0.0`, con `regime.engine.per_forward_timing: false`. El replay mide su propio tiempo, que no significa nada.
  - Ninguno de estos números es una medición de velocidad. Q2.3 y Q2.4 salen de `speed/ar.py` (§6).
- Memoria del grabador: B × (2k + 2) floats por paso en GPU, con un solo `.cpu()` al final del batch. No se usan `output_scores`/`output_logits`: con B = 16, 1280 pasos y V = 152k en fp32 serían unos 12 GB `[hipótesis: aritmética]`.

### 3. Lotes, orden, reanudación, `--limit`, `--max-hours`

- **Lotes canónicos.** Son función solo de los ítems de la celda (`select_items(spec.items, cell.limit)`), de sus prompt ids y de B.
  - Se ordenan por (largo del prompt descendente, id) y se parten en trozos de B, como el collator de lm-eval.
  - El último lote corre con su tamaño real: nunca se ciclan prompts, porque se escribirían duplicados.
  - El manifest guarda la lista completa (`regime.engine.batches: [[item_id, ...], ...]`), el `bucket_rule` y `padding_side: left`. `RunWriter.open` la recalcula al reanudar y se niega a seguir si difiere.
  - Con B = 1 el lote es trivial y nada depende de la composición.
- **Reanudación.** Un lote con alguna muestra faltante se vuelve a correr **entero**, con la misma composición. Se escriben solo las filas faltantes (tmp + rename por muestra, como hoy).
  - Las filas ya escritas se comparan con lo regenerado. Una diferencia se registra en `runs/<run_id>/regen_mismatch.jsonl` y nunca se sobreescribe. Es una medición gratis de no-determinismo entre corridas.
- **`--limit N` de sesión.** Con B = 1 funciona como hoy. Con B > 1 corre los primeros ⌈N/B⌉ lotes canónicos: un prefijo de lotes, anidado al crecer N. Como los lotes van de prompt más largo a más corto, ese prefijo son los prompts más largos (en su mayoría en español), así que **no es un subconjunto estratificado ni sirve de piloto**. `plan` y `bench.py run --help` lo dicen.
- **`--max-hours`.** Se chequea después de cada lote: se termina el lote en curso y se para.
- **`plan`.**
  - `setting_key` suma `engine` y `batch_size`, para que el loop y `generate` no compartan historia.
  - `s/sample` = mediana de `wall_s` amortizado. Sin historia, `unmeasured`, como el AR de hoy.
  - Las celdas derivadas cuentan 0 h de GPU.
- **Semillas.** Greedy no sortea nada. Se mantiene `seed` por muestra en `result.json` (`sample_seed(cell_seed, item_id)`, para el esquema y la API). El RNG se siembra una vez por lote con `sample_seed(cell_seed, primer_id_del_lote)`, y así queda escrito en el manifest.

### 4. Determinismo e invariantes

- **`use_model_defaults=False`** en el `generate` de `generate_batch`. Es un call site nuevo: va a la lista del invariante en `ARCHITECTURE.md` y se le agrega su control negativo (test abajo).
- **Máscara y posiciones.** Padding a la izquierda + `attention_mask`. `generate` arma `position_ids` desde la máscara (`utils.py` L604) `[fuente]`; en CPU fp32, b8 == b1 `[medido: sonda 2]`.
- **Stop por fila y corte.** El stop es el de la celda (`ar_pair`). Una fila terminada recibe pad (`utils.py` L2837) `[fuente]`. El corte es **por posición**, en el primer token del stop set (inclusive), y lo hace `StopPolicy` en el replay. Nunca se borran tokens pad por valor.
  - Qwen: pad 151643 es stop del par Dream y contenido válido del par Fast-dLLM.
  - Llama: sin pad, `load_ar` usa 128009, que es stop.
  - Las dos situaciones quedan cubiertas porque todo lo posterior al primer stop se descarta.
- **eos del modelo.** El eos de la config del harness manda y el del `generation_config` del modelo no se suma a los criterios de parada `[medido: sonda 5, CPU]`. Va como test.
- **Grabador.** El test exige que la lista de logits processors efectiva sea solo el grabador, para que los scores grabados sean los logits crudos (con la config greedy del harness no debería haber otro `[hipótesis: a verificar en el test]`).
- **Kernel de atención y batch quedan confundidos** `[fuente: masking_utils.py L244-259]`.
  - A b1 (máscara toda unos) SDPA corre con `is_causal`. Con padding corre con máscara explícita, y en GPU puede elegir otro backend `[hipótesis: no medido en la L4]`.
  - Una diferencia b1 vs bB mide "batch + kernel" junto. Para decidir el batch de producción eso alcanza, porque producción usa padding. Para explicarla, no.
  - El manifest registra `attn_implementation` y el gate reporta el backend SDPA activo si se puede leer.

### 5. La doble corrida de Qwen2.5-7B

- **Hallazgo:**
  - Los prompt ids de los dos pares son idénticos en los 9590 ítems de todos los benchmarks `[medido: sonda 1]`.
  - Los caps de `04-benchmarks.md` son por benchmark, no por modelo, y el spec tiene un solo `max_new_tokens`. Dream no corre IFEval (decisión A de `04`), así que su par solo necesita MGSM, MMLU-ProX-Lite y FLORES+.
- **Análisis de exactitud:**
  - En un AR greedy, el token k depende solo del prompt y de los tokens < k.
  - La corrida con stop {151645} y la del par Dream ({151645, 151643}) hacen la misma cuenta hasta que alguna para. La de Dream nunca va más lejos que la otra, porque tiene el mismo cap y un stop set que la contiene.
  - Por eso **la salida del par Dream es exactamente la salida del par Fast-dLLM cortada en el primero de {151645, 151643}**, llegue o no al cap. La regla general: un derivado vale si su stop set contiene al de la fuente y su cap es <= el de la fuente (se corta también en el cap).
  - A b1 es exacto por construcción, siempre que la misma cuenta en la misma GPU dé lo mismo dos veces. Es el mismo supuesto que la reanudación `[hipótesis para GPU]`.
  - A B > 1 los lotes son los mismos (mismos ítems, mismos largos), pero las filas terminadas reciben pad en una corrida y tokens reales en la otra. Que eso no toque a las otras filas es independencia entre filas (las matmul son por fila; la invariancia es de forma, no de contenido) `[hipótesis]`. En CPU fp32 se cumple `[medido: sonda 4]`.
- **Cómo se registra sin romper el pareo:**
  - La celda derivada es una celda real: su cell id incluye `derive_from`, su `pairs_with` es `dream-7b-instruct` y su `manifest.model.stop_ids` es [151645, 151643]. Los scorers cortan por ese stop set (`scoring_text`) y `analysis/` la parea con Dream como cualquier celda AR.
  - Se construye por replay de los `steps.jsonl` de la fuente con el `StopPolicy` del par Dream. No es un relabel: se recalculan tokens, totals, `stopped_by` y NFE.
  - `regime.derived_from = {run_id, cell_id, source_stop_ids: [151645], rule: "prefix up to the first stop of this cell's stop set, or the cap"}`. Va en `regime` (dict libre) y no en `ExperimentInfo` ni `SampleResult`, que son estrictos (`extra="forbid"`) y pedirían cambiar el esquema y regenerar `web/openapi.json`.
  - `plan` exige, antes de derivar: misma `model`, engine, batch, dtype y cap; stop set que contenga al de la fuente; ruta `dllm-ids` en ambos pares; y **prompt ids iguales ítem por ítem**, chequeados con los tokenizers como en la sonda 1 (obligatorio, no solo con `--check-prompts`); **mismo conjunto de ítems** (mismo `limit`) y **mismos lotes canónicos**, comparando `regime.engine.batches` de los dos manifests (con B > 1 una derivada con otro `limit` pediría filas que la fuente no generó, o tendría otra composición de lote).
  - Timing de una muestra derivada: `totals.wall_s = t_forward_s = 0.0`, con `regime.derived_from.timing: "none (no GPU work; see the source run)"`; `plan` la cuenta en 0 h.
- **Ahorro:** unas 11 h de L4 a b1 `[hipótesis: §7]`.
- **Chequeo en GPU:** el gate corre la celda Dream directa sobre la submuestra (§7, brazo G4) y la compara con la derivada.

### 6. Timing (Q2.3, Q2.4, Q2.6) y qué comparte con el camino de calidad

- **Comparten código, no corridas.** Lo común: `left_pad`, el armado de lotes por largo (módulo nuevo `speed/batching.py`, usado por el bench y por `speed/ar.py`), `harness_generation_config` y el wrapper de `generate` con `use_model_defaults=False`.
- **Calidad.** Corta en el stop, escribe trazas en `runs/<run_id>/` y graba conf. Su wall no es una medición: no tiene warmup, incluye el grabador y sincroniza por lote.
- **Timing.** Largo forzado (`min_new_tokens = N`), sin grabador, archivos `runs/speed/*.json` con `scope: ar-only`.
- **Brechas de `speed/ar.py` contra el protocolo decidido** (`01` Q2.4/Q2.5, `02` §1.3):

  | Protocolo decidido | `speed/ar.py` hoy |
  |---|---|
  | un bucket de largo de prompt por lote | cicla prompts en orden del bench, sin buckets |
  | 5 warmup + 10 medidas | 2 + 3 por defecto |
  | `max_memory_allocated` y `max_memory_reserved` + un `nvidia-smi` | solo `allocated` |
  | exclusividad de GPU registrada | no |
  | por idioma (es / en) | mezcla los ítems del spec |
  | de 1 hasta OOM | escalera 1, 2, 4, ... `--max-batch`, corta en OOM (ya está) |

- Propuesta para Q2.4 (decisiones abiertas abajo):
  - Lotes de un solo idioma y un solo bucket de largo de prompt, con solo lotes completos.
  - N forzado fijo (por ejemplo 256).
  - Palabras/s = tokens/s × palabras por token medidas en las salidas de calidad del mismo modelo e idioma. Las palabras de una salida forzada más allá del EOS no significan nada.
- Q2.3 (batch 1, largo natural) = `speed_ar.py` a b1 sin `--fixed-length`, con 5/10.
- Q2.6 (profiler): ni el camino de calidad ni `speed/ar.py` lo tienen. Queda fuera de este paquete.

## 7. Paridad: oráculo CPU y gate GPU

**Tests CPU** (modelos chicos aleatorios; sin pesos):

1. `test_generate_path_trace_matches_loop` (qwen2, qwen3, llama; b1). Comparación de `result.json` y `steps.jsonl`:
   - Todos los enteros y strings iguales (ids, `why`, `group`, `cost.q_tokens/n_ctx/n_logit_pos`, NFE, `stopped_by`).
   - Floats con tolerancia de 1e-6, porque no son bit a bit `[medido: sonda 3]`.
   - Sin los campos de timing.
   - `read_sample_cost` exactamente igual.
2. `test_generate_batched_left_pad_matches_b1`: b2, b4 y b8, con largos de prompt mezclados; filas que paran en el primer token, a mitad de camino y en el cap; último lote corto.
3. `test_pad_is_stop_and_pad_is_content`: pad dentro del stop set (Dream, Llama) y pad como token de contenido (par Fast-dLLM). El corte es por posición.
4. `test_model_eos_does_not_leak`: `generation_config.eos_token_id` del modelo con un token que aparece en la salida. No debe parar ahí (sonda 5).
5. `test_generate_batch_generation_config_leak`: control negativo en el call site nuevo, con un modelo chico que trae `repetition_penalty` 1.05 y `transformers_version` >= 4.50.
6. `test_derived_equals_direct`: la derivada por replay es igual a la corrida directa con el stop set unión, en b1 y b8.
7. `test_logits_processors_only_recorder`.
8. Bench con un `generate` falso:
   - Los cell ids AR existentes no cambian (los de `results/h001-smoke`).
   - Lotes canónicos estables al reanudar.
   - Un lote parcial se re-corre y escribe solo lo faltante; `regen_mismatch` se registra.
   - `--limit` con B > 1 toma un prefijo de lotes; `--max-hours` corta entre lotes.
   - `plan` deja de mezclar engines; las derivadas cuentan 0 h.
   - `plan` rechaza una derivada con distintos prompt ids, cap mayor o stop set que no contiene al de la fuente.
9. `score_results` sobre una celda `hf-generate` y una derivada (CPU).

**Gate GPU en la L4 (lo corre un humano).**
- Submuestra: los splits `-pilot` de `datasets/`, 50 pares, o sea **50 ítems por idioma** de MGSM 0-shot, IFEval, MMLU-ProX-Lite y FLORES+ (50 por dirección). Son 400 ítems por modelo, con los caps de `04` (512, 1280, 512 y 128).
- Va como un spec `configs/experiments/ar-gate-<bench>.yaml` por benchmark (el spec tiene un solo dataset).

| Brazo | Qué compara | Modelos |
|---|---|---|
| G1 | loop b1 (celda `ar` de hoy) vs `hf-generate` b1 | Qwen2.5-7B (par v2), Llama-3-8B |
| G2 | `hf-generate` b1 vs b1 repetido (`tag: rep`), sobre 20 ítems por idioma y benchmark: el piso de no-determinismo entre corridas | ídem |
| G3 | `hf-generate` b1 vs b2, b4, b8, b16 | ídem |
| G4 | celda Dream derivada vs celda Dream directa, b1 y b16 (MGSM, MMLU y FLORES) | Qwen2.5-7B |

- Reporte por benchmark × idioma × brazo:
  - % de ítems token-idénticos.
  - Distribución del primer índice de divergencia.
  - En los ítems distintos, la diferencia de score pareada (con el bootstrap de `analysis/contrasts.py`).
  - El efecto en el contraste es−en.
  - Backend SDPA y memoria pico.
- Herramienta: un comparador CPU de dos run dirs (`scripts/ar_gate.py compare <run_a> <run_b>`), nuevo.
- Umbrales de aceptación de B > 1 para producción: los fija Ciro antes de correr (decisión abajo).
- **Potencia del gate** `[hipótesis: aritmética]`: con 50 ítems por celda, la diferencia pareada de un score 0/1 tiene error estándar ≈ √(d/50), donde d es la fracción de ítems discordantes. Con d = 4 % (2 ítems), el IC 95 % es ≈ ±5,5 puntos. Un criterio "IC dentro de ±2 puntos" solo pasaría con 0 ítems discordantes. Por eso el criterio propuesto (decisión 8) es de discordancia, no de equivalencia de score.

**Estimación de horas de L4** `[hipótesis: aritmética del agente, nada medido]`:
- Cota de bandwidth a b1: pesos bf16 / 300 GB/s (`speed/hardware.py`). Qwen2.5-7B ~15,2 GB → 51 ms/token; Llama-3-8B ~16,1 GB → 54 ms/token. Suponiendo ~70 % de esa cota: ~75 ms/token.
- Largos medios supuestos (de [[2026-11-02-ar-quality-output-path]]): MGSM 200, IFEval 350, MMLU 300, FLORES 50 tokens. Submuestra por modelo: 100 × (200 + 350 + 300 + 50) = 90 k tokens.
- Un lote cuesta (largo máximo del lote) pasos de ~75 ms. Supuesto máx/medio: 1,3 (b2), 1,6 (b4), 1,8 (b8), 2,0 (b16). Es optimista para IFEval (cap 1280): si un ítem por lote llega al cap, el factor sube a ~3-4 y el brazo b16 de IFEval se duplica, aproximadamente.

| Brazo | Cuenta | h por modelo |
|---|---|---|
| G1 loop b1 | 90 k × 75 ms × (1,0-1,3 de overhead del loop) | 1,9-2,4 |
| G1/G3 `generate` b1 | 90 k × 75 ms | 1,9 |
| G2 b1 repetido (40 % de la submuestra) | 0,4 × 1,9 | 0,75 |
| G3 b2 / b4 / b8 / b16 | 90 k × {1,3/2, 1,6/4, 1,8/8, 2,0/16} × 75 ms | 1,2 / 0,75 / 0,42 / 0,23 |
| Suma por modelo | | ~7,2-7,7 |
| G4 (solo Qwen): Dream directo b1 + b16 | 100 × (200 + 300 + 50) = 55 k × 75 ms; más ~0,15 | ~1,3 |

- **Total: ~16 h para los dos modelos** (rango ~14-19 h con factores máx/medio de 2-4), ~13 h sin b2. Con la carga de modelos (dos cargas de unos 2-5 min cada una) no cambia el orden.
- **Producción** (para dimensionar el ahorro):
  - Por modelo: 500 × 200 + 1082 × 350 + 1176 × 300 + 2024 × 50 ≈ 0,93 M tokens → **~19 h a b1**. Los dos AR, con Qwen una sola vez gracias a la derivación: ~39 h. Sin derivar, ~50 h, y el par Dream suma ~11,5 h.
  - A b16, si el gate lo acepta: ~2,4 h por modelo.
- Q2.4 (aparte): cada punto son 15 llamadas de N = 256 pasos (~19 s a b1). Unos 7 tamaños × 2 idiomas → ~1,5-2 h por modelo.
- Memoria: KV de Llama-3-8B ~128 KB/token, de Qwen2.5-7B ~56 KB/token. b16 con prompt + 1280 entra en 24 GB, y el OOM de Llama con N = 256 cae cerca de b64 `[hipótesis: aritmética]`.

## 8. Archivos, interfaces y tareas

**Interfaces públicas que cambian (a aprobar):** formato del spec (`rate.engine`, `rate.batch`, `derive_from`); `RunConfig` (opción A: `engine`, `batch_size`, `derive_from`); el contenido de `manifest.regime` (`engine`, `derived_from`); la semántica de `totals.wall_s` y `cost.t_forward_ms` para `hf-generate`. **Sin cambio:** `trace/schema.py`, los scorers, `speed/cost.py`, la API y la web.

| Tarea | Archivos | Tamaño |
|---|---|---|
| Task 1: spec y cell id (`engine`, `batch`, `derive_from`, slugs, `OMIT_WHEN_DEFAULT`, `limit` en el id con B > 1) + test de ids sin cambio | `bench/spec.py`, `runs/config.py`, `runs/profiles.py`, tests unit | S-M |
| Task 2: `generate_batch`, `StepRecorder`, `ReplayARAdapter`, `RowRecord` + tests CPU 1-7 | `models/ar_generate.py` (nuevo), `speed/batching.py` (nuevo; mueve `left_pad`), tests oracle | M |
| Task 3: camino `hf-generate` en `execute` (lotes canónicos, manifest, reanudación por lote, `regen_mismatch`, `--limit`, `--max-hours`) | `bench/execute.py`, `runner.py` (si hace falta escribir una muestra sin decode propio) | M-L |
| Task 4: celdas derivadas (chequeos de `plan`, replay desde `steps.jsonl`) | `bench/plan.py`, `bench/execute.py`, tests | M |
| Task 5: estimaciones de `plan` (`setting_key`, wall amortizado, derivadas en 0 h) | `bench/plan.py` | S |
| Task 6: specs del gate + `scripts/ar_gate.py compare` (CPU) | `configs/experiments/ar-gate-*.yaml`, `scripts/` | S-M |
| Task 7: `speed/ar.py` al protocolo (buckets por idioma, 5/10, reserved, `nvidia-smi`, exclusividad) | `speed/ar.py`, `scripts/speed_ar.py` | S-M |
| Task 8: docs (`ARCHITECTURE.md`: invariante y replay; `AGENTS.md`: comandos; `tests/README.md`) | docs | S |

Orden: 1 → 2 → 3 → (4, 5 en paralelo) → 6 → 8. La 7 es independiente. PR único: cambia un contrato compartido (spec y `RunConfig`).

## Riesgos

- Greedy en bf16 con batch puede no ser batch-invariante: bB distinto de b1 `[hipótesis; fuente general: Thinking Machines]`. Si es así, producción vuelve a b1 (~39 h en vez de ~5 h) `[hipótesis]`.
- El cambio de kernel SDPA (máscara explícita con padding vs `is_causal` a b1) está confundido con B `[fuente: masking_utils.py]`. Sirve para decidir, no para explicar.
- El gate tiene poca potencia para diferencias de score a n = 50. Se decide por discordancia (decisión 8).
- El overhead del loop en 7B y 8B no está medido. El brazo G1 lo mide de paso.
- Independencia entre filas para la derivada con B > 1 `[hipótesis]`. G4 la chequea.
- El invariante "un solo loop es dueño del forward" pasa a "el loop cuenta y traza; con `hf-generate` los forwards reales los hace `generate` y el loop los reproduce". Es una reescritura del invariante que tiene que aprobar una persona.
- Las horas dependen del factor máx/medio por lote (2-4) y de los largos medios supuestos. El piloto los reemplaza.
- El grabador agrega softmax y top-k sobre V por paso y por fila. No cambia tokens (es pasivo), pero sí el wall del camino de calidad, que de todos modos no es una medición.

## Decisiones para Ciro antes de implementar

1. Opción A (`RunConfig` con `engine`, `batch_size`, `derive_from`) u opción B (payload aparte).
2. Sintaxis del spec de arriba, slugs `ar-gen-b<B>` y `tag` obligatorio en la derivada.
3. Replay por el loop (NFE contado por el loop) en vez de un escritor sintético.
4. Timing en la traza: `wall_s` amortizado por fila y `t_forward_ms = 0.0`.
5. Lotes canónicos (largo descendente, id); con B > 1, `limit` dentro del cell id y `--limit` de sesión como prefijo de lotes.
6. Derivar el par Dream de Qwen en vez de correrlo, con G4 como chequeo.
7. Tamaños del barrido de calidad en el gate: {1, 2, 4, 8, 16} o el recorte {1, 4, 16}.
8. Umbrales para aceptar B > 1 en producción, fijados antes del gate. Un margen de score a n = 50 no tiene potencia (ver "Potencia del gate"). Propuesta del agente:
   - criterio de discordancia sobre los 400 ítems por modelo, agrupados: la tasa de ítems no token-idénticos de bB contra b1 no supera la de b1 contra b1 repetido (G2) más un margen fijado de antemano (por ejemplo 2 puntos porcentuales; cota superior binomial exacta);
   - y entre los ítems que cambian, que no se vea una dirección: test exacto de McNemar sobre los aciertos que se ganan y se pierden;
   - el cambio de score queda como dato descriptivo, con el margen de lo que E2 puede detectar (7-15 puntos a 250 ítems de MGSM, según `01`).
   - Si no pasa, producción a b1.
9. Submuestra del gate = splits `-pilot` (50 por idioma).
10. Q2.4: N forzado, definición del bucket, y palabras/s vía palabras por token de las salidas de calidad.
11. Que las celdas AR `loop` queden solo en el gate (G1) y no en producción.

## Preguntas abiertas

- ¿Cuánto diverge `generate` bf16 de b1 a bB en la L4 para Qwen2.5-7B y Llama-3-8B, y cuánto de eso es cambio de kernel SDPA (máscara explícita vs `is_causal`) y no batch? Sin medir.
- ¿El piso de no-determinismo entre dos corridas b1 idénticas en la L4 es cero? Sin medir (G2).
- ¿Qwen2.5-7B-Instruct emite 151643 antes de 151645 en algún ítem? La celda derivada lo cuenta; sin medir.
- ¿`speed/cost.py` debería reportar también el costo con padding del lote para las celdas bB? Hoy no hace falta; queda anotado.
- Las tasas (ms/token, largos medios, máx/medio por lote) de §7 son aritmética; las reemplaza el piloto.
- Para agregar a [[open-questions]] cuando Ciro lo revise: las dos primeras.

*Sin revisión humana: ninguna conclusión de esta nota fue revisada por una persona del equipo.*

## Implementación (Task 9, 2026-11-02)

Rama `cv/feat-ar-generate-quality`, commits locales 89f48d3 (Task 1), 78288a8 (Task 2), a65395b (Task 3), 2bb4e26 (Task 4), 8ac76c4 (Task 5) y ffa23b6 (Task 6). Hay un commit más con esta nota. Todo corre en CPU; no se corrió nada en GPU. **Sin revisión humana.**

**Qué se construyó:**
- `RunConfig` tiene `engine` (`loop` | `hf-generate`), `batch_size` y `derive_from`, los tres en `OMIT_WHEN_DEFAULT`.
- El spec acepta `rate: {kind: autoregressive, engine: hf-generate, batch: [..]}`, con cualquier lista de enteros >= 1 distintos, y `derive_from` + `tag` obligatorio. Slug `ar-gen-b<B>[-tag]`. Con B > 1, el `limit` de la celda entra al cell id.
- `models/ar_generate.py`: `generate_batch`, `StepRecorder`, `RowRecord`, `ReplayARAdapter`, `hf_generate` (wrapper compartido con `speed/ar.py`) y `row_from_steps`. `speed/batching.py`: `left_pad` (movido desde `speed/ar.py`, que lo re-exporta) y `canonical_batches`. `runner.replay_one`.
- `bench/execute.py`:
  - corre por lote canónico y guarda los lotes en `manifest.regime.engine.batches`;
  - al reanudar regenera el lote entero y deja las diferencias en `regen_mismatch.jsonl`;
  - `--limit` de sesión con B > 1 toma los primeros ⌈N/B⌉ lotes, y `--max-hours` se chequea entre lotes;
  - un OOM queda en `oom.json`: la corrida sigue con las otras celdas y las sesiones siguientes saltan esa celda hasta que se borre el archivo.
- `bench/derive.py`: celdas derivadas, sin carga de modelo, replay desde `steps.jsonl` de la fuente.
- `bench/plan.py`:
  - la clave de estimación incluye engine, batch y derivada;
  - las derivadas cuentan 0 h y las celdas con OOM aparecen marcadas;
  - chequea la estructura de las derivadas, y los prompt ids con `--check-prompts`.
- `analysis/ar_gate.py` y `scripts/ar_gate.py compare`.
- Specs `configs/experiments/ar-gate-{mgsm,ifeval,mmlu,flores}.yaml` y sus `-rep.yaml`. La lista de batch [1, 2, 4, 8, 16] es provisoria (la fija el plan del experimento).
- `tests/gpu/test_ar_generate_gpu.py` (marcado `gpu`).

**Medido en CPU** `[medido: uv run pytest, 2026-11-02, rama de arriba; modelos aleatorios chicos fp32, sin pesos reales]`:
- Traza del camino `hf-generate` + replay contra el loop, en qwen2, qwen3 y llama, b1 (`tests/oracle/test_ar_generate_parity.py`):
  - ids, strings, conteos de costo, NFE y `stopped_by` iguales;
  - floats dentro de 1e-6;
  - `sample_cost` de `speed/cost.py` idéntico.
- b2, b3 (último lote corto), b4 y b8 == b1 token por token, con SDPA y eager.
- Pad dentro del stop set y pad como token de contenido: sin cambios en la salida.
- El eos del `generation_config` del modelo no corta, con `transformers_version` 4.37.0 y 4.57.6.
- Control negativo de `repetition_penalty` en el call site nuevo: plain `generate` cambia y `generate_batch` no.
- Derivada == directa a b1 y b8 (también reconstruida desde la traza escrita). En el bench, con un registro temporal de stops dentro del vocabulario chico, la derivada y la directa coinciden en `output_ids`, `stopped_by`, `tokens` y totals a b1 y b3 (`tests/integration/test_bench_ar_derived.py`).
- En el bench (`tests/integration/test_bench_ar_generate.py`):
  - las celdas `hf-generate` b1 y b3 dan las mismas salidas que la celda loop, con una sola carga de modelo;
  - un OOM falso a B = 4 queda registrado y las celdas b1 y b2 se completan;
  - `score_results` (lm-eval, tarea de juguete) corre sobre celdas `hf-generate`.
- Cell ids: h001-smoke sin cambio; las celdas loop de Qwen2.5-7B (los dos pares) y de Llama-3-8B fijadas con el código de 671ffa0 y sin cambio (`tests/unit/test_cell_id_stability.py`).
- `bench.py plan --check-prompts` sobre `ar-gate-mgsm.yaml` y `ar-gate-mmlu.yaml`, con los tokenizers reales en caché: sin problemas. Eso incluye el chequeo de prompt ids iguales entre la derivada Dream y su fuente. `ar-gate-flores*.yaml` no se pudo planear acá, porque el archivo gated no existe en el worktree `[no verificado]`.
- `bench.py run` con el camino por defecto (decodifica, puntúa y agrega) sobre una celda loop, `hf-generate` b1 y b3, una celda con OOM (b4) y una derivada: no escribe `finalize_failed.json`, cada cell id aparece en `report.json` con su `n_scored` (0 en la celda OOM) y las filas AR salen `no_reference`.
- Esa prueba encontró un bug, corregido en 125b5cb: `cell_tag` leía `gen-b16` como tag del spec. Ahora `ar-gen-b<B>` se reconoce como slug, y un tag de celda loop no puede empezar con `gen-b<dígitos>`.
- Costo de host fuera de `wall_s`: `replay_one` + escritura de un row de 512 tokens con el tokenizer real de Qwen tarda una mediana de 0,22 s (5 repeticiones) `[medido: laptop de Ciro, AMD Ryzen, 12 hilos, CPU, 2026-11-02]`. Corre en serie por fila después de cada lote y no entra en el `wall_s` amortizado. Las horas que estima `plan` para B > 1 son entonces una cota inferior. Con b16 y ~1,8 s de GPU por muestra, ese costo sumaría ~12 % `[hipótesis: aritmética con las horas de §7]`.
- Suite completa: 1934 passed, 4 skipped, 86 deselected. `ruff check` y `ruff format --check` limpios.

**Margen propuesto para `scripts/ar_gate.py compare --margin`** (no tiene default: lo fija Ciro antes del gate) `[hipótesis: criterio del agente]`:
- `--margin 0.03`, aplicado a los ~400 ítems agrupados por modelo (los cuatro benchmarks, los dos idiomas).
- Con piso de repetición 0, acepta hasta 6 ítems discordantes de 400. La cota superior Clopper-Pearson unilateral al 95 % es <= 0,03 `[medido: cálculo con analysis/ar_gate.py]`.
- Motivo: un ítem cuyo score cambia tiene que ser discordante, así que la discordancia acota el cambio de score por arriba. 3 puntos es menos de la mitad de la diferencia más chica que E2 detecta en MGSM (7-15 puntos con 250 ítems, según `01`).
- Por benchmark (n = 100) ese margen solo acepta 0 discordantes. Por eso la decisión se toma agrupada y lo de cada benchmark e idioma es descriptivo.

**Desvíos del diseño:**
- `scripts/run.py` ahora toma los campos nuevos de `RunConfig` por su default (`getattr(args, name, default)`), porque no tienen flag.
- La probabilidad del token generado se lee exacta de la distribución del paso anterior (el grabador guarda un paso), y no como "máximo de p".
- Las muestras derivadas tienen también `t_forward_s = 0.0`.
- El manifest derivado copia de la fuente el modelo, dtype, planner, `decoding` (con el eos de la celda) y los prompt ids, y usa la procedencia (git, versiones, hardware) del proceso actual.
- Las celdas derivadas corren después de los grupos con modelo, también después de un corte por `--max-hours`.
- El chequeo de prompt ids de la derivada se hace en `plan` solo con `--check-prompts`. `run` lo hace siempre, contra los prompt ids que grabó la corrida fuente.
- G2 va en specs `-rep` separados: un `tag` en el mismo spec daría el mismo cell id con dos run ids.
- McNemar en `compare` necesita `--score --dataset ... --metric`. `--metric` se repite por prefijo de tarea, para que McNemar agrupe todos los benchmarks. Las claves salen de los YAML de lm-eval 0.4.13 `[fuente: lm_eval/tasks/mgsm/native_cot/mgsm_native_cot_es.yaml, mmlu_prox/template/_lang_template_yaml, ifeval/ifeval.yaml, leídos en .venv]`: `mgsm_native_cot=exact_match,flexible-extract`, `mmlu_prox_lite=exact_match,custom-extract` e `ifeval=prompt_level_strict_acc,none`. El sufijo `none` del filtro de IFEval es el default de lm-eval `[hipótesis: no lo corrí; `--list-metrics` lo confirma]`.
- Una celda con OOM conserva las muestras de sus primeros lotes, que son los de prompts más largos. Sus filas son un subconjunto sesgado. Desde la ronda de correcciones queda marcada en `report.json` (ver abajo). Si además `finalize` la excluye es una decisión abierta para Ciro.
- `RowRecord.to_json` (sin uso) se borró dentro del commit de docs b2e238f.
- El test GPU usa el chat template propio de cada modelo, no la ruta `dllm-ids`. Es un smoke test; el gate usa el bench.
- Q2.4 (largo forzado, buckets, palabras/s) no se tocó. `speed/ar.py` solo pasó a usar `hf_generate` y `speed/batching.left_pad`.

## Ronda de correcciones (Task 9, 2026-11-03)

La rama se rebasó sobre 086f0a4 (punta del PR #17, con IFEval_es puntuable). Una revisión independiente confirmó:
- la equivalencia generate + replay vs loop: 0 diferencias de tokens y top-ids en 152 casos fp32;
- los cell ids, el alineamiento del grabador y `use_model_defaults=False`;
- las estadísticas del gate (Clopper-Pearson y McNemar contra scipy);
- la clave `ifeval=prompt_level_strict_acc,none` `[fuente: revisión independiente, sin cotejar por mí]`.

Correcciones, commits ece9d74, 3403e6c y 5dc4374. **Sin revisión humana.**

- **IFEval_es en McNemar.** `--metric ifeval=...` matchea por prefijo `ifeval` y también `ifeval_es`. El McNemar agrupado de IFEval incluye los dos idiomas por modelo, a propósito; lo dicen la ayuda del CLI y el docstring.
- **Una tarea entra a McNemar entera o no entra.** Basta un valor que no sea 0/1 (chrF++ de FLORES) para dejar afuera todos sus ítems, con una nota.
- **Corridas parciales.** `compare` termina con error si `--a` y `--b` no tienen los mismos ítems. Con `--allow-partial` compara los ítems comunes, la decisión queda marcada `partial` y nunca es ACCEPT. Antes, A con 100 ítems y B con 16 daba ACCEPT. La repetición (G2) tiene que ser un subconjunto de la corrida que repite.
- **OOM visible:**
  - `bench.py run` imprime cada celda con OOM;
  - `oom.json` guarda `kept_items` y `total_items`;
  - en `report.json`, la celda lleva `oom: {batch_size, batch_index, kept, total}` (clave aditiva y opcional, `report_version` sigue en 1; los `report.json` viejos cargan igual), más una nota provisional que dice que sus filas son un subconjunto sesgado;
  - el modelo `ReportCell` de la API tiene el campo opcional (`web/openapi.json` re-exportado). `schema.d.ts` lo edité a mano con el formato del generador, porque `pnpm --dir web gen:types` no corre acá: no está `web/node_modules`.
  - Las filas de `summary.csv` y `summary` no cambiaron.
  - Hay test con OOM en el segundo lote (3 de 7 ítems conservados).
- **Heurística de OOM.** También cuenta como OOM un `RuntimeError` cuyo mensaje en minúsculas contiene `cuda out of memory`, `cuda error: out of memory`, `cublas_status_alloc_failed` o `cudnn_status_alloc_failed` (`bench/execute.py`, `OOM_MESSAGE_MARKERS`). Cualquier otro `RuntimeError` sigue cortando la corrida.
- **Subir el `limit` a B = 1 retoma** como el loop: si los lotes de un ítem grabados están todos en la lista nueva, el manifest pasa a guardar la lista nueva; las celdas derivadas también. Cualquier otro cambio de lotes (B > 1) se rechaza, ahora antes de cargar un modelo:
  - `plan` lo detecta con los prompt ids grabados, y con `--check-prompts` re-codificando con el tokenizer;
  - `run` lo detecta siempre con el tokenizer.
  - Con B > 1 un `limit` distinto ya cambia el cell id, y `plan` lo marca como "otra celda".
- **Medido** `[medido: uv run pytest, 2026-11-03]`: 1950 passed, 4 skipped, 86 deselected. `ruff check` y `ruff format --check` limpios.
