---
type: experiment
status: draft
created: 2026-11-28
updated: 2026-11-28
author: ciro
written_by: claude-code
tags: [experiment, gpu, l4, vm, nemotron, smoke, parity, padding, batching, memory, extractor, stage-2]
stage: 2
hypothesis: "ninguna (smoke E2 del diseño antes de los experimentos A y B)"
model: "nemotron-labs-diffusion-3b y nemotron-labs-diffusion-3b-ar (nvidia/Nemotron-Labs-Diffusion-3B @ 0d51902da1f8869f83413ce642fab402fa5641e0)"
planner: "paridad: regla nativa τ = 0,9 (solo paridad) y AR; resto: PARD (threshold-prefix τ = 0,9 × co-reveal), AR y top-k k = 2 (saturación)"
dataset: "mgsm-cot-0shot-v1-main (es, en), mgsm11-cot-0shot-v1-main (sw y peor caso de memoria), flores-plus-devtest-v1-main (es, en)"
commit: "parity y memory: 954c54f; tests de GPU, padding, quality, agreement y saturation: e51be6c; chequeos del lead: 0532347 y 7f9d244"
result: "Paridad AR 32/32 y batched B = 1 32/32; difusión vs generate oficial 30/32 en bf16 y 4/4 en fp32; la máscara de padding anda (fp32 ≤ 3e-4); B = 64 entra; propuesta padded B = 32. Hallazgo: el scorer de MGSM del experimento 1 (flexible-extract) subestima mucho a Nemotron (en 0,05-0,13 vs 0,89-0,92 con otros extractores). Sin revisión humana."
related: ["[[2026-11-26-nemotron-language-curve-design]]", "[[nemotron-labs-diffusion-3b]]", "[[runbook-gcp-l4]]", "[[2026-11-28-ciro-nemotron-smoke-run]]", "[[2026-11-25-nemotron-next-steps]]"]
---

# Smoke de Nemotron 3B en la L4 (E2 del diseño, 2026-11-28)

> **Sin revisión humana.** Todo lo de abajo es `[medido]` en la VM `fs-l4` (proyecto de Franco, us-central1-a, g2-standard-8, 1 L4, Standard), bf16 salvo donde dice fp32, por Claude Code en una sesión autónoma con la autorización de Ciro del 2026-11-28 (push de la rama, descarga de los pesos del 3B y este smoke). n chico, una repetición. La propuesta de batching del final es una **propuesta**: la decide Ciro y la deja asentada con `results/nemotron/smoke/HUMAN_APPROVED`, que Claude Code no escribe.

Artefactos:
- Informe del smoke: `results/nemotron/smoke/report.md` y `report.json`, con `sections/` y `raw/` (salidas por muestra, gzip; sin texto de FLORES+, que es gated).
- Chequeos del lead: `results/nemotron/smoke-lead-checks/` (paridad fp32 de las dos divergencias, re-puntuación de MGSM, logs de los tests de GPU).

## Objetivo

La etapa E2 del diseño, antes de lanzar los experimentos A y B. Responde cinco preguntas:
1. ¿Nuestro loop reproduce al código oficial (difusión y modo AR) con pesos reales?
2. ¿La máscara de padding funciona?
3. ¿Qué tamaño de batch entra y qué cuesta cada muestra?
4. ¿Padded o agrupado por largo exacto?
5. ¿Los benchmarks saturan?

## Setup

- **Entorno:** torch 2.9.1+cu128, transformers 4.57.6, driver 580.178.04, CUDA disponible; pesos del 3B (7,80 GB) bajados con `scripts/download_models.py`.
- **Código:** un worktree aparte en la VM (`~/dllm-nemotron`, rama `cv/feat-nemotron-experiment`), llevado con `git bundle` porque la VM no tiene credenciales de git. El repo `~/dllm-planners` de la VM quedó intacto (rama del cp4, resultados sin trackear).
- **Comandos:**
  - `uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py`
  - `uv run python scripts/nemotron_smoke.py --out-dir results/nemotron/smoke --sections parity,memory` (en 954c54f)
  - `... --sections padding,quality,agreement,saturation --quality-batch 32 --n-agreement 32` (en e51be6c)
- **Ajustes:** `max_new_tokens` 512 (FLORES+ 128 en saturación, el valor de los specs), greedy, seed 0.
- **Por qué dos commits:** las secciones parity y memory corrieron antes de los arreglos de la revisión final. Esos arreglos no tocan el decode: el chequeo de padding pasó a fp32, se liberan los logits del prefill (solo memoria) y el resto son reglas de reuso y del informe. Cada sección registra su SHA.

## Resultados

### Tests de GPU (`tests/gpu/test_nemotron_gpu.py`, e51be6c)

4/4 pasan:
- difusión vs `generate` oficial con tokens idénticos en 4 prompts (con `|NFE oficial − nuestro| ≤ 2`);
- AR vs `ar_generate`;
- padding en fp32;
- flags de modo restaurados.

En la versión previa (5c64ea1) fallaban dos cosas:
- una cota de NFE que asumía una sola dirección (59 contra 58);
- el chequeo de padding en bf16.

### 1. Paridad a B = 1 (32 prompts de MGSM, 16 es y 16 en, 512 tokens; 1607 s)

| comparación | idénticos | NFE (nuestro − oficial) |
|---|---|---|
| difusión (regla nativa τ = 0,9) vs `generate` oficial | 30/32 | −1 en 26 filas, 0 en 4 (de las idénticas) |
| modo AR vs `ar_generate` | 32/32 | 0 en 32 |
| PARD batched B = 1 vs loop | 32/32 | 0 |
| AR batched B = 1 vs loop | 32/32 | 0 |

- Las dos divergencias de difusión son en el token 44 (mgsm-en-0009) y en el 299 (mgsm-en-0004).
- **Chequeo del lead en fp32**, sobre esas dos y dos de control: en bf16 las divergencias se reproducen en las mismas posiciones; en fp32 (pesos casteados en el lugar, TF32 apagado) las cuatro dan tokens idénticos (`results/nemotron/smoke-lead-checks/parity_fp32_check.json`). Leo las dos divergencias como numéricas de bf16, no como un error de lógica `[hipótesis apoyada por ese chequeo]`.
- **El −1 de NFE en las filas idénticas** es el caso documentado en `NemotronAdapter`: el código oficial hace un commit más cuando el bloque termina con el stop `[fuente: código remoto L501-511]`.

### 2. Padding artificial (8 prompts × relleno de {1, 13, 64}, B = 1; 581 s)

Pasa. Se mide el máximo |Δlogit| en las posiciones reales, comparando el prompt con relleno contra el mismo prompt sin relleno por la misma llamada enmascarada:

| forward | fp32 con padding | fp32 piso de kernel | bf16 con padding | bf16 piso de kernel |
|---|---|---|---|---|
| prefill de difusión | 2,9e-4 | 4,6e-4 | 3,22 | 1,64 |
| bloque | 1,6e-4 | 1,3e-4 | 0,98 | 0,93 |
| commit | 9,7e-5 | 6,2e-5 | 0,59 | 0,53 |
| encoder AR | 2,9e-4 | 4,6e-4 | 3,22 | 1,64 |

- El "piso de kernel" compara la llamada enmascarada sin relleno contra el camino stock, sin ningún padding.
- En fp32 el efecto del padding queda en el orden de 1e-4, como el ruido de kernel: la máscara funciona.
- En bf16 el ruido de kernel solo ya llega a 1,6, así que el máximo en bf16 no distingue ruido de fuga. Por eso el criterio pasó a fp32 (decisión del lead; Codex no está de acuerdo, ver el log de la sesión).
- La identidad del decode completo en bf16, con y sin relleno a B = 1, es de 9/24 (PARD) y 10/24 (AR). Es un dato informativo: muestra que en bf16 el kernel enmascarado cambia tokens en empates cercanos.

### 3. Memoria y segundos por muestra (954c54f; 2317 s)

**Peor caso:** los B prompts más largos de mgsm, mgsm11 y FLORES+ (334 tokens, telugu), 512 tokens nuevos sin stop. Pasan B = 16, 32 y 64 en los dos modos, sin OOM y con todas las filas en el tope:

| modo | B | pico asignado GiB | pico reservado GiB |
|---|---|---|---|
| PARD | 16 / 32 / 64 | 9,29 / 11,42 / 15,70 | 9,90 / 12,67 / 18,12 |
| AR | 16 / 32 / 64 | 8,70 / 10,25 / 13,35 | 10,12 / 15,48 / 21,75 |

AR a B = 64 reserva 21,75 de 22 GiB. Con el arreglo posterior que libera los logits del prefill debería bajar `[hipótesis: no remedido]`.

**Segundos por muestra** (64 ítems de MGSM es+en, camino del bench con `record_steps=True`):

| modo | padded B = 16 | B = 32 | B = 64 | agrupado por largo (B realizado 1,49) |
|---|---|---|---|---|
| PARD | 2,35 | 2,43 | 3,13 | 3,83 |
| AR | 1,83 | 1,67 | 1,67 | 7,67 |

- El batch casi no acelera PARD. Con `finished_rows: keep`, cada bloque espera a la fila más lenta, así que más filas implican más pasos por bloque `[hipótesis sobre la causa]`.
- AR sí escala hasta B = 32.
- El agrupado por largo exacto deja batches de 1,5 filas en promedio y es mucho más caro en AR (4,6 veces).

### 4. Calidad: padded a B = 32 contra B = 1 (100 ítems de MGSM por idioma; 3856 s)

Con el scorer del bench (flexible-extract), la diferencia pareada tiene un IC95 que incluye 0 en las cuatro celdas:

| modo | idioma | flexible-extract B = 1 → B = 32 | IC95 de la diferencia | tokens idénticos |
|---|---|---|---|---|
| PARD | es | 0,27 → 0,23 | −0,11 .. 0,03 | 45/100 |
| PARD | en | 0,05 → 0,06 | −0,02 .. 0,05 | 44/100 |
| AR | es | 0,37 → 0,35 | −0,08 .. 0,04 | 52/100 |
| AR | en | 0,13 → 0,14 | −0,04 .. 0,06 | 39/100 |

**Hallazgo: el scorer del experimento 1 no sirve para Nemotron.**
- Las salidas son correctas en su gran mayoría, pero terminan en LaTeX `$$ \boxed{N} $$`.
- flexible-extract toma el **último** match de `(-?[$0-9.,]{2,})|(-?[0-9]+)` `[fuente: lm-eval 0.4.13, tasks/mgsm/native_cot/mgsm_native_cot_en.yaml]`, que en esas salidas es `$$`.
- Terminan en `$$` el 95-100 % de las salidas en inglés y el 66-78 % de las en español `[medido]`.
- Re-puntuadas con los extractores de la tarea 9 (`scoring/extractors.py`, todavía sin validar contra el etiquetado humano) `[medido: results/nemotron/smoke-lead-checks/rescore_mgsm.txt]`:

| modo | idioma | B = 1 leniente / respuesta final | B = 32 leniente / respuesta final |
|---|---|---|---|
| PARD | es | 0,80 / 0,79 | 0,83 / 0,82 |
| PARD | en | 0,92 / 0,92 | 0,92 / 0,92 |
| AR | es | 0,81 / 0,81 | 0,83 / 0,83 |
| AR | en | 0,89 / 0,89 | 0,92 / 0,92 |

Consecuencias:
- Con flexible-extract, los puntajes de MGSM de Nemotron serían otra cosa y además sesgados por idioma: el inglés quedaría por debajo del español.
- La elección del extractor (E1, HUMAN-FILL en el prompt y el preregistro) tiene que hacerse antes de A, y mirando también salidas de Nemotron. La planilla ciega actual tiene solo Qwen y Fast-dLLM v2.
- Las comparaciones pareadas de esta sección siguen valiendo, porque usan el mismo scorer de los dos lados.

### 5. Acuerdo de tokens: padded vs control sin padding vs agrupado (32 ítems a B = 32; 2990 s)

Contra B = 1, tokens hasta el primer stop:

| modo | padded | control sin padding (mismo B) | agrupado real (B realizado 1,28) |
|---|---|---|---|
| PARD | 15/32 (primera diferencia mediana: token 88) | 13/32 (71) | 26/32 (91,5) |
| AR | 17/32 (64) | 17/32 (149) | 26/32 (39) |

- El control llena cada batch hasta B = 32 con prompts del mismo largo: 25 batches, 596 de relleno del pool y 172 copias.
- Al mismo B, el padding no queda peor que el control: 15 contra 13 en PARD y 17 contra 17 en AR.
- El agrupado real coincide más porque sus batches tienen 1,3 filas, que es casi B = 1.

### 6. Saturación (50 ítems por celda, padded B = 32; 717 s)

El scorer del bench subestima MGSM (ver la sección 4). Por eso la tabla muestra también el extractor leniente `[medido: rescore_mgsm.txt]`:

| modo | dataset | flexible-extract | leniente | tokens generados (media) | en el tope |
|---|---|---|---|---|---|
| AR | MGSM es | 0,36 | 0,88 | 235 | 2 % |
| top-k 2 | MGSM es | 0,44 | 0,74 | 249 | 4 % |
| AR | MGSM en | 0,08 | **0,96** | 306 | 0 % |
| top-k 2 | MGSM en | 0,06 | 0,82 | 284 | 2 % |
| AR | MGSM sw | 0,12 | 0,12 | 428 | **66 %** |
| top-k 2 | MGSM sw | 0,10 | 0,18 | 367 | 38 % |
| AR | FLORES+ en→es (chrF++, 128 tokens) | 35,1 | — | 84 | 48 % |
| top-k 2 | FLORES+ en→es | 33,8 | — | 99 | 68 % |
| AR | FLORES+ es→en | 53,3 | — | 51 | 14 % |
| top-k 2 | FLORES+ es→en | 54,9 | — | 60 | 14 % |

- **Techo en inglés:** AR llega a 0,96 en MGSM en (n = 50) con el extractor leniente. Es el riesgo de techo que el diseño ya anotaba (Juan reportó 94).
- **Swahili:** el 66 % de las filas AR llega a 512 tokens, así que el tope corta mucho en el nivel 0 `[medido]`. Afecta a B: T4, cortes por largo, va a importar.
- **FLORES+ en→es** llega al tope de 128 tokens en el 48-68 % de las filas, contra 14 % en es→en. Revisar si 128 alcanza para el español: el experimento 1 usó 128 con Fast-dLLM v2. Que esto sea preámbulo («Claro, aquí tienes…») o repetición es `[hipótesis: no mirado]`.

## Propuesta (para que decida Ciro)

**Batching:** padded con B = 32, por la regla de decisión del diseño. El padding pasa en fp32 y su identidad es mayor o igual que la del control en los dos modos.
- PARD cuesta lo mismo a B = 16 (2,35 s por muestra) que a B = 32 (2,43).
- AR es mejor a B = 32 (1,67 contra 1,83).
- Calidad y acuerdo se midieron a B = 32. Un solo B para todas las celdas simplifica.

**Costo recalculado** `[hipótesis]`, desde los segundos por muestra medidos a B = 32 en MGSM (PARD 2,43, AR 1,67):
- **A:** unas 2-3 L4-horas. L2R, k = 2 y k = 4 no se midieron; FLORES+ cuesta menos por muestra con 128 tokens.
- **B:** unas 2,5-3,5 L4-horas, con los idiomas de más tokens y los cortes de swahili.
- Las dos caben en los topes propuestos (6 y 8 L4-horas).

**Antes de lanzar A**, decide Ciro:
1. El extractor de MGSM: flexible-extract no sirve tal cual para Nemotron, ver la sección 4.
2. Si 128 tokens alcanzan para FLORES+ en→es.
3. Aprobar o cambiar el batching y B, y escribir `HUMAN_APPROVED`.

**Decisiones de Ciro (2026-11-28, después de leer este smoke):**
- Batching padded con B = 32 en todas las celdas.
- Extractor de MGSM: `final_answer` como puntaje principal (flexible-extract como columna secundaria); falta validarlo con el etiquetado humano.
- FLORES+ queda en 128 tokens; si los cortes en→es importan, se vuelve a correr a 256.
- Topes: 5,5 L4-horas para A y 8,5 para B.
- `HUMAN_APPROVED` lo escribe Ciro.

## Interpretación

- **Medido:**
  - nuestro loop reproduce al código oficial en modo AR, de forma exacta;
  - en difusión, la reproducción es exacta en fp32 y casi exacta en bf16;
  - la máscara de padding funciona;
  - el batching en bf16 cambia tokens en la mitad de las filas, con o sin padding, como en el experimento 1 (chequeo d);
  - el batching no cambia la calidad dentro del ruido.
- **No dice:** nada sobre L2R, k = 2 o k = 4 en calidad (salvo k = 2 en saturación), ni sobre los 9 idiomas nuevos más allá del swahili.
- **Refutaría la propuesta:** una diferencia de calidad pareada entre padded y B = 1 que no incluya 0 en una muestra más grande, o identidad del padded menor que la del control.

## Siguientes pasos

- Ciro: elegir el extractor, revisar FLORES+ a 128 tokens, aprobar el smoke.
- Antes del checkpoint 2: chequear en CPU el puntaje y la agregación con los 9 idiomas.
- La paridad de GPU del refactor de `ARAdapter` (Qwen 1.5B, unos 3 GB de descarga) sigue sin correr.

## Costo de la VM

- La VM `fs-l4` estuvo prendida de 04:02 a 09:02Z (5,0 h, cortada por el tope de 5 h) y de 14:05 a 14:07Z para copiar los resultados.
- Desde que terminó el smoke (07:47Z) hasta el apagado quedó ociosa unas 1,25 h: el lead no copió los resultados a tiempo.
- El total, unas 5 L4-horas, supera la estimación de 1-2 h de la autorización.
