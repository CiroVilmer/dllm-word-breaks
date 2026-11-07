---
type: research
status: draft
created: 2026-11-07
updated: 2026-11-07
author: ciro
written_by: claude-code
tags: [research, batching, fast-dllm-v2, kv-cache, decoder, issue-22]
stage: 2
related: ["[[2026-11-07-harness-gaps-final-spec]]", "[[2026-11-07-ciro-harness-gaps]]"]
---

# Cómo decodificar dLLMs en batch correctamente (Fast-dLLM v2 con caché de sub-bloque)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Es la tarea T4 de [[2026-11-07-harness-gaps-final-spec]]. No hay código todavía.
>
> **Método.** Dos subagentes de solo lectura el 2026-11-07: uno leyó código publicado y el otro, papers. Las afirmaciones sobre el código oficial y el modeling de HF las verifiqué yo en las copias descargadas (`generation_functions.py@a9b81e4`, `modeling.py@0661abf5`). Las afirmaciones sobre papers vienen de resúmenes de WebFetch del HTML de arXiv, no del PDF: `[fuente: HTML resumido]`. **Sin revisión humana.**

## Pregunta

¿Cómo construimos el decoder en batch de Fast-dLLM v2 7B que pide `prompt-final.md`? Tiene que cumplir cinco requisitos:
- bloque 32, sub-bloque 8, `use_block_cache=True`, greedy;
- reglas threshold 0,9, top-k, PARD y los brazos E3b;
- batch global de 16 u 8;
- forwards contados por fila;
- reproducir el `batch_sample` oficial (chequeo a) y medir el acuerdo con batch 1 (chequeo d).

## Qué hace el código oficial (verificado por mí)

NVlabs/Fast-dLLM `v2/generation_functions.py@a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b`, `batch_sample`:

- **Prompts de distinto largo.** Se rellenan a la derecha con `mask_id`, no con un token de pad (`v2/eval.py` L228-246 [fuente: subagente]). La caché de prefijo se arma solo con `input_ids[:, :min_len//32*32]` (L36-37), así que no contiene relleno. La parte del prompt más largo que excede ese prefijo se procesa bloque a bloque, junto con la generación.
- **Sin máscara de atención.** El modeling de HF ignora cualquier máscara que le pasen. En eval, `attention_mask` se reemplaza siempre: es `None` en la ruta con caché de bloque, o `eval_mask(...)`, que depende solo del índice de bloque (`modeling.py` L490-496). `position_ids` por defecto es `cache_position.unsqueeze(0)`, compartido entre filas (L487-488).
- **Regla de threshold vectorizada.** `x1_p > threshold`, y la posición de mayor probabilidad se fuerza siempre (L118-121). Las posiciones sin máscara tienen `-inf` (L116). El default de la firma es 0,95 (L27).
- **Refresco de caché a lo ancho del batch.** Si **alguna** fila tiene máscara al inicio del sub-bloque, se recomputa el bloque entero para todas (`.any()`, L102). Si no, se hace un forward parcial con `replace_position` (L108). Una fila puede entonces seguir un camino de caché distinto al que seguiría a batch 1 `[hipótesis desde el código: no probado]`.
- **Salida del sub-bloque.** Solo cuando ninguna fila tiene máscaras en él (`mask_idx[:, start:end].sum() == 0`, L98). Una fila ya completa sigue pasando por los forwards: sus logits se calculan y se descartan.
- **Filas terminadas.** Una fila se marca terminada cuando revela el token de stop (L124-125). Al final del bloque sale del batch y de la KV cache (L142-157), así que el batch se achica durante la corrida.
- **Sincronizaciones implícitas con el host.** `finished_flag.all()`, `if mask_idx.sum() == 0`, `.nonzero()` (L59-98).
- **No devuelve conteos de forwards ni el forward en que se reveló cada token.**

## Qué hacen otros

| Implementación | Relleno | Máscara / pos. ids | Stop por fila | Invariancia de batch | Fuente |
|---|---|---|---|---|---|
| Fast-dLLM v2 oficial | derecha con `mask_id` | ninguna; pos. compartidas | sí, sale al final del bloque | sin test; el eval oficial corre GSM8K a batch 32 con `threshold=1` | `v2/eval.py`, `eval_script.sh` @a9b81e4 [fuente: subagente] |
| Fast-dLLM v1 (LLaDA) | izquierda con pad | arma la máscara pero no la pasa | no | no | `v1/llada/eval_llada.py` [fuente: subagente] |
| ML-GSAI/LLaDA `generate.py` | izquierda | `attention_mask` pasada al modelo | no | no | `@9182493` L122-158 [fuente: subagente] |
| ZHZisZZ/dllm, sampler Fast-dLLM | derecha con EOS | `attention_mask` | threshold por fila | los modos con caché **exigen largos de prompt iguales** ("batch by prompt length") | `pipelines/fastdllm/llada/sampler.py:302-310@ca17675` [fuente: subagente] |
| ZHZisZZ/dllm `bd3lm.py` | izquierda, a múltiplo del bloque | pad excluido; posiciones lógicas por fila | sí | no | `core/samplers/bd3lm.py@ca17675` [fuente: subagente] |
| dInfer | derecha con mask | pos. compartidas | batching dinámico | el test acepta `matching_portion > 0.6`; el assert de igualdad está comentado | `tests/test_bd_serving_batching.py@1ffeb96` [fuente: subagente] |
| SGLang (dLLM) | bloques por request | threshold por fila | sí | el test chequea accuracy de GSM8K > 0,88, no igualdad | `srt/dllm/algorithm/low_confidence.py@ba59064` [fuente: subagente] |

- **Numérica.** Según Thinking Machines ("Defeating Nondeterminism in LLM Inference"), un forward en general no es invariante al tamaño de batch. Su librería `batch_invariant_ops` parchea `mm`, `addmm`, `log_softmax` y `mean`, pero no SDPA [fuente: subagente, blog y repo `@f22b1fb`].
- **Papers** `[fuente: HTML resumido]`:
  - Fast-dLLM v2 (2509.26328) §3.3 rellena a la derecha con [MASK]. La Fig. 5 mide hasta 1,5× (A100) y 1,8× (H100) a batch 64, con τ = 0,9 y caché de sub-bloque. No reporta accuracy por tamaño de batch.
  - 2510.18480 y 2510.04146 miden solo throughput.
  - 2604.13413 (LLaDA): el accuracy agregado es estable al variar el batch, pero a nivel de muestra la desviación es grande. Ojo: ahí "batch" son muestras Monte Carlo, no prompts distintos.
  - Ningún paper leído define el conteo de forwards por muestra bajo batching.

**Conclusión `[hipótesis]`:** nadie publica igualdad entre batch y batch 1 para este tipo de decoder. Lo único defendible es replicar el código oficial y **medir** el desacuerdo, que es lo que ya pide el chequeo d del spec.

## Opciones de alineación de prompts

| | A. Igual que el oficial (relleno a la derecha con mask, sin máscara) | B. Relleno a la izquierda + máscara + pos. ids | C. Agrupar por largo exacto de prompt |
|---|---|---|---|
| Paridad con `batch_sample` (chequeo a) | sí, por construcción | no | sí (caso sin relleno) |
| Igual a batch 1 | no garantizada: refresco compartido, numérica | no garantizada | más cerca: sin relleno, pero igual quedan el refresco compartido y la numérica |
| Cambios al modeling de HF | ninguno | **hay que parchearlo** (el eval descarta la máscara) | ninguno |
| Llena el batch global de 16 | sí | sí | no: los largos de IFEval/MGSM casi nunca se repiten 16 veces `[hipótesis]` |
| Complejidad | baja | alta | baja-media |

## Decisiones propuestas (para Ciro)

1. **Arquitectura: un segundo loop, solo para batch.** `decoding/batch_loop.py` es dueño de sus forwards y sus contadores. `decode()` y el adapter de batch 1 quedan sin cambios, bit-estables. El invariante de `ARCHITECTURE.md` pasa a decir "un loop por modo de ejecución, y cada uno cuenta sus forwards adentro".
   - Alternativa descartada: agregarle una dimensión de batch a `decode()`. Toca a todos los adapters y a los 1600+ tests por un modelo que no la necesita.
2. **Alineación: opción A, igual que el oficial.** El spec dice "built on the official `batch_sample`", y el chequeo a pide reproducirlo token por token. B obliga a parchear el modeling, y C no llena el batch.
3. **Refresco de caché: se mantiene compartido** (`.any()`). Cambiarlo por fila rompe la paridad con el oficial y agrega forwards. El efecto se mide con el chequeo d y se reporta.
4. **Filas terminadas: salen al final del bloque, como en el oficial.** No hay relleno continuo: es batching estático, el mismo que mide el paper. El orden de los ítems en los batches lo fija `speed/batching.canonical_batches` de #21 (largo descendente y después id) y queda en el manifest.
5. **Tres contadores por fila, contados en el loop:**
   - `row_active_fwd`: forwards en los que la fila tenía una máscara en su sub-bloque activo. Es la definición del spec y se usa para forwards por palabra.
   - `row_present_fwd`: forwards en los que la fila estaba en el batch.
   - `batch_fwd`: total del batch.

   La diferencia entre el segundo y el primero es la espera de la fila. Además, cada token guarda el índice del forward del batch que lo reveló.
6. **Dos caminos de selección:**
   - **Vectorizado**, solo threshold τ = 0,9. Es copia del oficial y es el único que se cronometra en el smoke, con un sync por batch y contadores en el dispositivo.
   - **Por fila**, para top-k, PARD y los brazos. Construye un `StepView` por fila y reusa `Planner.select`. Tiene sync por paso y **no se cronometra**: el spec solo pide tiempo de τ = 0,9.
   - Un test en CPU verifica que los dos caminos den los mismos tokens con threshold.
7. **Traza:** una muestra de traza v0 por fila, escrita con `RunWriter` (que ya es atómico), más campos aditivos: `batch_size`, `batch_id`, `slot`, los tres contadores y el forward del batch por token. En el bench, `engine: batched` y `batch: [16]` en los specs de v2, siguiendo el patrón de #21.
8. **Numérica:** no usar `batch_invariant_ops`, porque no cubre SDPA y cuesta velocidad. Se registran GPU, dtype y batch, y el chequeo d informa la proporción de ítems idénticos y el primer paso donde difieren.
9. **Supresión de EOS** (solo para el chequeo de memoria): un flag del loop en batch que pone el logit del stop en −inf hasta el tope. No existe en el oficial; es un desvío documentado y solo para memoria.
10. **LLaDA sigue a batch 1** por `decode()`, como dice el spec. No se batchea.

## Plan de tests en CPU

1. Oráculo textual `tests/support/official_v2_batch.py` (Apache-2.0), con contador de forwards.
2. Stub de v2 con dimensión de batch y caché de bloque.
3. Igualdad de tokens con el oráculo para threshold en batch 1 y en batch 3 con largos mezclados (chequeo a).
4. Batch 1 sin caché con top-k = `decode()` (chequeo b).
5. k = 1: todos los brazos = `co-reveal` (chequeo c).
6. Contadores por fila = conteo por fuerza bruta.
7. Camino vectorizado = camino por fila.
8. Spy de `torch.cuda.synchronize` sobre el camino cronometrado.

## Preguntas abiertas

- ¿Con qué frecuencia el refresco compartido cambia tokens a τ = 0,9? Se mide en el chequeo d (GPU).
- ¿El acceso `past_key_values.key_cache[layer_id]` (L153-155) funciona con la versión pineada de transformers? Sin verificar.
- PARD en batch: ¿el prefijo se calcula sobre el sub-bloque o sobre el bloque? Ver [[2026-11-07-harness-gaps-final-spec]].
- ¿El chequeo d compara con batch 1 bajo el mismo código en batch (B = 1) o con `decode()`? Propuesta: con el mismo código a B = 1, que es lo que mide el efecto del batch.
