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

## Ronda 2: comparabilidad con HF `generate` (2026-11-07)

Ciro pidió dos cosas: un batching del dLLM lo más comparable posible al de HF `generate`, y cubrir por completo Fast-dLLM v2 con caché de sub-bloque. Cuatro subagentes más leyeron los dos papers que comparan batching dLLM vs AR, el camino de caché de v2 línea por línea, y `generate` de transformers 4.57.6 (instalado en `.venv`).

### Qué hacen los dos papers que comparan dLLM y AR en batch

| | Peng et al. 2510.18480 | Kim et al. 2510.04146 |
|---|---|---|
| Lado dLLM | LLaDA-8B (con y sin dual cache) y Fast-dLLM v2-7B (bloque con KV cache; **sin caché de sub-bloque ni tamaño de sub-bloque**) | LLaDA-8B, variante dual cache de Fast-dLLM, G = 32, K = L_g |
| Lado AR | LLaMA-3.1-8B-Instruct (no Qwen), HF Transformers sin nombrar la llamada | LLaMA-3-8B-Instruct, motor no dicho |
| Largo | **forzado igual en los dos lados**: el AR sigue "even after an `<eos>`" "to ensure a fair comparison" (§4.2.2 p. 5; §5.1.1 p. 7) | L_g = 128 fijo; el manejo del EOS no se dice (§3.5) |
| Métrica | tokens generados / reloj de pared, del inicio a la finalización del último token (§4.2.4 p. 6); por los números, parece agregada sobre el batch | tokens/s contra B; la fórmula no se dice |
| Relleno, máscara, pos. ids, prompts distintos o repetidos, warmup, repeticiones, sync | **no se dicen** | **no se dicen** |
| Código | no se encontró | no se encontró |
| Hardware | A800 80 GB, FP16, SDPA (§4.2.1) | A100 80 GB para el barrido de batch (§3.5) |

`[fuente: texto del PDF extraído con pdftotext, leído por los subagentes; las figuras no se leyeron]`

**Conclusión:** ninguno de los dos papers trae un protocolo para copiar. Lo único concreto es **forzar el mismo largo en los dos lados** y medir throughput agregado. El protocolo es nuestro y hay que dejarlo escrito en el manifest.

### Qué hace `generate` (transformers 4.57.6) y en qué difiere el oficial de v2

| Propiedad | HF `generate` (Qwen2) | `batch_sample` oficial de v2 | Fuente |
|---|---|---|---|
| Alineación | relleno a la izquierda + `attention_mask`; las posiciones salen de `cumsum − 1`, así que las filas reales no se ven afectadas matemáticamente | relleno a la derecha con `mask_id`. Esos slots **no son relleno: son las posiciones de generación de la propia fila** (después del corrimiento, `new[j] = logits[j−1]`), y las posiciones compartidas son correctas porque todas las filas arrancan en 0. La parte del prompt largo que sobra se procesa bloque a bloque, inerte | `gen/utils.py:~586-592`; gf:36-46, 61-71, L113 |
| Exactitud por fila | exacta salvo numérica | **aproximada**: los forwards parciales ven K/V viejos de los otros sub-bloques (DualCache); paper §4.3: "no observable effect on model accuracy" | mod:211-231, 493-494; 2509.26328 §3.3, §4.3 |
| Acoplamiento entre filas | solo numérico (kernels y formas) | además algorítmico: el refresco (`.any()`, gf:102), la salida del sub-bloque (gf:98), el forward de commit compartido (gf:81), el presupuesto `num_blocks` compartido (gf:33) | código |
| Filas terminadas | **siguen en el batch** (alimentan pad y gastan cómputo) hasta que termina la más larga o `max_new_tokens` | **salen al final del bloque de 32** (gf:142-157): el batch se achica | `gen/utils.py:2836-2845`; gf |
| Parada dentro de la fila | la fila queda terminada en el paso del EOS | no corta dentro del bloque: decodifica el resto del bloque y la longitud está cuantizada a 32 | gf:74-79 |
| Forzar el largo | `min_new_tokens` (`MinNewTokensLengthLogitsProcessor`) | no existe | `gen/utils.py:1181-1192` |
| Syncs con el host | 1-2 por paso (`unfinished.max() == 0`, `padding_mask.all()`) | varios por sub-paso (gf:59-102, 142-145); `eval_mask` se arma en CPU en cada forward completo `[hipótesis]` | código |
| Caché | `DynamicCache`, eager, sin compile | dos `DynamicCache` (prefijo y bloque) | `gen/utils.py:~1990`; mod:467 |
| Conteo de tokens | el nuestro (`speed/ar.py`, `ar_generate.py`): hasta el primer stop inclusive | `show_speed` cuenta todo lo que no es `mask_id`, pad incluido, y mide el tiempo con `decode` y prints adentro (`eval.py:287-302`): **no lo copiamos** | código |

Otros hallazgos del camino de caché `[fuente: código leído; verificado por mí lo marcado con ✓]`:
- **gf:153-155 falla en transformers 4.57.6:** `DynamicCache` ya no tiene `key_cache` (0 resultados en `cache_utils.py`) ✓. El reemplazo es `batch_select_indices` (`cache_utils.py:844`) ✓. La copia "textual" del oráculo necesita entonces un parche mínimo, registrado como desvío.
- **Hay dos tipos de forward con costos distintos:** completo (32 queries, al refrescar) y parcial (8 queries). El refresco depende de que la primera posición del sub-bloque esté revelada, así que **el costo depende de la regla**: PARD y las reglas que van por la izquierda revelan pronto la primera posición, y top-k por confianza puede dejarla enmascarada y forzar forwards completos repetidos `[hipótesis desde el código]`.
- El prefill calcula logits para todo el prefijo (unos 5 GB a B = 16 con 1000 tokens `[hipótesis]`). Hay que pasar `logits_to_keep=1`.
- Las filas con prompt más corto pueden generar más de `max_new_tokens`, porque el loop corre hasta el `num_blocks` global. Hay que cortar por fila.
- La paridad a batch 1 con caché tiene un oráculo distinto: `generate(use_block_cache=True)` del modeling (mod:765-788). Su manejo del stop difiere del de `batch_sample`.
- **Nuestro lado AR también rompe la comparabilidad:** `speed/ar.py:_batches` completa el último batch repitiendo prompts desde el principio y no usa `canonical_batches` ✓. Hay que pasarlo al mismo armado de batches.

### Contrato de comparabilidad propuesto `[hipótesis: propuesta, sin revisión humana]`

Propiedades que comparten el decoder de v2 y HF `generate` en el smoke de latencia y en los runs de calidad:

1. **Mismos ítems, mismos batches, mismo orden:** `canonical_batches` (largo descendente, después id; último batch corto, sin repetir), el mismo B en los dos lados. Esto obliga a arreglar `speed/ar.py`.
2. **Batching estático, sin relleno continuo.**
3. **Filas terminadas.** Principal: **se quedan en el batch hasta que termina la última**, como en HF (la fila no revela nada más, pero entra en los forwards). Variante "oficial" (salen al final del bloque): solo en el smoke, como fila extra de la tabla 40. Así el ratio principal no le regala al dLLM la reducción del batch, que HF no tiene.
4. **Mismo tope `max_new_tokens`; tokens contados hasta el primer stop inclusive.** En el dLLM se corta por fila (lo generado después del stop o más allá del tope no cuenta).
5. **Mismo largo forzado cuando se fuerza:** HF con `min_new_tokens = tope`; v2 con supresión del EOS hasta el tope. Se usa en el chequeo de memoria y, opcionalmente, en un punto del smoke, como en Peng §4.2.2.
6. **Qué se mide:** una llamada por batch, `sync(); t0; run; sync()`, prefill incluido en los dos lados, warmup excluido, sin instrumentación por paso. El decoder de v2 cronometrado usa contadores en el dispositivo; los syncs que exige su algoritmo (fin de sub-bloque) se quedan y se documentan.
7. **Mismo entorno:** bf16, SDPA, eager, `DynamicCache`, la misma GPU; queda en el manifest.
8. **Throughput:** tokens reales sumados / tiempos sumados. Además, latencia por batch y palabras/s.
9. **Acuerdo con batch 1, simétrico:** el chequeo d mide v2 a B ∈ {8, 16} contra el mismo loop a B = 1. Se agrega la **misma métrica para Qwen** (HF a B contra HF a 1; #21 hoy lo imprime y no lo verifica). Ninguno de los dos lados es invariante al batch; se reporta cuánto difiere cada uno.
10. **Costo por fila:** `row_active_fwd` (definición del spec), `row_present_fwd`, `batch_fwd` y, aparte, **la cantidad de forwards completos y parciales**, porque cuestan distinto (32 frente a 8 queries).

## Decisiones propuestas (para Ciro), revisadas en la ronda 2

1. **Segundo loop solo para batch** (`decoding/batch_loop.py`), dueño de sus forwards y contadores; `decode()` y el adapter de batch 1 no cambian. **Sin cambios.** Ciro estuvo de acuerdo el 2026-11-07.
2. **Alineación igual que el oficial** (relleno a la derecha con `mask_id`). Ronda 2: se confirma que no contamina las filas reales. Esos slots son la generación de la fila, así que cumple el mismo papel que el relleno a la izquierda con máscara de HF. **Sin cambios.**
3. **Refresco de caché compartido, igual que el oficial.** Sin cambios. Su efecto entra en el chequeo d.
4. **Filas terminadas: CAMBIA.** Por defecto se quedan en el batch hasta el final, como HF (contrato 3). La salida al final del bloque, como el oficial, queda como modo `finished_rows: drop`, para el chequeo a y como variante del smoke.
5. **Contadores: se amplía.** A los tres contadores por fila se suman los forwards completos y parciales. Cada token guarda el forward del batch que lo reveló.
6. **Dos caminos de selección:** vectorizado (τ = 0,9, cronometrado) y por fila (top-k, PARD, brazos). Sin cambios. Los dos comparten el mismo calendario de forwards: solo cambia gf:114-123.
7. **Traza y bench:** una muestra de traza v0 por fila con `RunWriter`, campos aditivos, `engine: batched` y `batch: [16]`. Sin cambios.
8. **Numérica:** sin `batch_invariant_ops`. **Se amplía:** el acuerdo con batch 1 se mide para v2 y para Qwen (contrato 9).
9. **Supresión de EOS: se amplía.** Sirve para el chequeo de memoria y para el punto de largo forzado del smoke.
10. **Port del oficial con parches mínimos y registrados (nuevo):** `batch_select_indices` en lugar de `key_cache`, `logits_to_keep=1` en el prefill, corte por fila al tope, y el reemplazo de gf:114-123 por la selección por fila.
11. **Arreglar el armado de batches del AR (nuevo):** `speed/ar.py` pasa a `canonical_batches`, sin repetir prompts.
12. **LLaDA sigue a batch 1** por `decode()`.

## Decisiones confirmadas por Ciro (2026-11-07)

- Las 12 decisiones de la ronda 2 quedan aprobadas.
- **Filas terminadas:** el modo principal es `keep`, igual que HF: la fila terminada queda **inerte** hasta que termina el batch. Sus bloques siguientes se llenan con pad, no con máscaras, así que no dispara el refresco (`.any()`) ni retiene la salida del sub-bloque. Es obligatorio tener un test que muestre que `keep` y `drop` dan los mismos tokens en CPU. El modo `drop` (igual que el oficial) se usa solo en el chequeo a y como fila de sensibilidad de la tabla 40, al batch global, en es y en.
- **Largo forzado:** el ratio principal del smoke usa parada natural en los dos lados. El largo forzado (`min_new_tokens` en Qwen, supresión de EOS en v2) se usa solo en el chequeo de memoria. Se registra como desvío frente a Peng §4.2.2: el largo forzado no es neutral para un dLLM con threshold, cuyo costo depende de la confianza del contenido `[hipótesis]`, y borra la diferencia de largo entre idiomas, que es parte de lo que medimos.

## Decisiones de Ciro sobre lo que encontró la implementación (2026-11-07)

La implementación (plan `docs/plans/2026-11-07-batched-v2-decoder.md`, rama `cv/feat-batched-v2`) se probó solo en CPU, con el modelo de prueba. Encontró tres cosas que cambian decisiones anteriores. Ciro decidió:

1. **`keep` ≠ `drop` con la caché de sub-bloque.** En el `drop` oficial, una fila ya terminada sigue teniendo máscaras en su bloque. Esas máscaras disparan el refresco compartido (`.any()`, gf:102), así que las otras filas pueden recibir forwards completos en vez de parciales y generar otros tokens. `[medido en el stub: un caso con 3 tokens en drop contra 89 en keep; trazado forward por forward]`. Eso reemplaza el "test obligatorio keep = drop" de arriba: la igualdad se exige solo sin caché, y con caché el caso queda fijado como xfail estricto. **Decisión (opción a):** `drop` sigue siendo el oficial. En el smoke, su fila de sensibilidad se reporta junto con la coincidencia de tokens keep-vs-drop (`batch_agreement.py --keep-vs-drop`), para que se vea cuánto de la diferencia de tiempo viene de que generó otras salidas.
2. **Redacción.** Los conteos de decode y commit no dependen del batch solo si los tokens son iguales. Con la caché, los tokens mismos pueden depender del batch, y eso es lo que mide el chequeo d. `[medido en el stub por el revisor final: 68 de 180 filas cambian de tokens en batch frente a solas]`.
3. **Métrica de costo (opción a).** Para comparar entre tamaños de batch, contra batch 1 o contra LLaDA, el costo por palabra es **(decode + commit) forwards por palabra de salida**. El prefill se reporta aparte, porque su conteo depende del largo de los prompts del batch. `[medido en el stub: una fila de prompt 200 cuenta 6 forwards de prefill en el batch [200, 40] y 1 sola, con tokens idénticos]`.

Otras decisiones tomadas durante la implementación, todas en el ledger de la rama y listadas en el PR:
- La cantidad de bloques alcanza para que cada fila llegue a su propio `max_new_tokens` (DIFF 7): el código oficial dejaba filas hasta 31 tokens cortas.
- Los forwards de una fila ya terminada (stop sin máscaras antes) o que llegó a su tope no cuentan como activos.
- Las celdas del bench usan siempre el camino por fila con `keep`.
- `batch_size` en `items.csv` es el tamaño real del batch.
- El chequeo d compara solo el mismo decodificador con la misma configuración, y uno de los lados tiene que ser B = 1.

## Plan de tests en CPU

0. Oráculo de batch 1 con caché: `generate(use_block_cache=True)` del modeling (mod:765-788), con su manejo del stop documentado.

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
- Resuelto: `key_cache` no existe en 4.57.6. Se reemplaza por `batch_select_indices` (decisión 10).
- ¿Cuánto cambia el costo (forwards completos vs parciales) entre top-k, PARD y los brazos? Se mide en el piloto.
- ¿La variante `drop` del smoke vale lo que cuesta en horas de L4 (tope del checkpoint 0: 16 h)?
- PARD en batch: ¿el prefijo se calcula sobre el sub-bloque o sobre el bloque? Ver [[2026-11-07-harness-gaps-final-spec]].
- ¿El chequeo d compara con batch 1 bajo el mismo código en batch (B = 1) o con `decode()`? Propuesta: con el mismo código a B = 1, que es lo que mide el efecto del batch.
