---
type: research
status: draft
created: 2026-12-01
updated: 2026-12-02
author: ciro
written_by: claude-code
tags: [research, training-data, tokens, multilingual, nemotron, fast-dllm-v2, ministral3, qwen2.5]
stage: 2
related: ["[[nemotron-labs-diffusion-paper]]", "[[fast-dllm-v2-paper]]", "[[nemotron-labs-diffusion-3b]]", "[[2026-11-26-nemotron-language-curve-design]]", "[[2026-11-25-nemotron-next-steps]]"]
---

# Datos de entrenamiento de Nemotron-Labs-Diffusion-3B y Fast-dLLM v2 7B, y cuánto español vio cada uno

> Investigación del 2026-12-01 a pedido de Ciro. Las etiquetas:
> - `[verificado]`: lo leyó Claude Code en la fuente (texto del PDF local, HTML de arXiv, figuras rasterizadas, API de HF);
> - `[fuente vía subagente]`: lo leyó un subagente `paper-researcher` en el HTML de arXiv o en una card de HF, a través de un extractor que resume; conviene recotejarlo antes de citarlo en el paper;
> - `[medido]`: lo medimos nosotros;
> - `[hipótesis]`.
>
> Sin revisión humana.

## Pregunta

1. ¿Cuántos tokens de entrenamiento declaran Nemotron-Labs-Diffusion-3B (NLD) y Fast-dLLM v2 7B (FDv2), sumando el modelo base, la adaptación a difusión y el post-training?
2. ¿Sobre qué datos se hizo la adaptación de NLD, y se puede calcular cuántos tokens de cada idioma usó?

## Respuesta corta

- **Tokens:** los dos papers declaran los de su propia etapa. FDv2 ~1,31 B de adaptación; NLD 1 T + 300 B + 45 B. Las bases solo dan cifras gruesas: Qwen2.5 18 T, y la familia Ministral 3 «entre 1 y 3 T». El post-training de las bases no está en tokens.
- **Datos de NLD:** el pretraining de Nemotron Nano 2 y el SFT de Nemotron 3 Super. Las figuras de mezcla de Nano 2 dan la parte multilingüe: 5,0 % en las fases 1 y 2 y 4,4 % en la fase 3, sobre 15 idiomas que incluyen el español y no incluyen bn, sw ni te.
- **Por idioma:** no se puede calcular con lo público.
  - NLD no dice qué mezcla usó; tampoco lo dice su receta liberada en Megatron-Bridge.
  - Ninguna fuente da conteos por idioma.
  - El dataset clave (`nvidia/Nemotron-CC-v2`) tiene gating manual; el acceso se concedió el 2026-12-02 y el conteo de su componente multilingüe está en «Conteo por idioma».
  - Bajo supuestos explícitos se puede dar un orden de magnitud: alrededor de 1 B de tokens en español en la etapa con pérdida de difusión de NLD `[hipótesis]`. Para FDv2 solo se sabe que no se detectó español en 1.600 registros muestreados `[medido]`; de eso no sale una cota en tokens (revisión de Codex del 2026-12-02).

## Tokens declarados por etapa

**Fast-dLLM v2 7B**

| Etapa | Tokens | Datos | Fuente |
|---|---|---|---|
| Pretraining de Qwen2.5 | 18 T | Web filtrada, math, code y sintéticos; sin porcentajes ni idiomas | Qwen2.5 tech report (arXiv 2412.15115), abstract y §3.1 `[fuente vía subagente]` |
| Post-training de Qwen2.5-7B-Instruct | No está en tokens: SFT con más de 1 M ejemplos, DPO con ~150 k pares, GRPO sin tamaño | §4.1 (7) menciona «cross-lingual transfer» por traducción, sin idiomas ni tamaño | §4.1-4.3 `[fuente vía subagente]` |
| Adaptación a difusión (block diffusion, solo pérdida de difusión) | ≈ 1,31 B (2.500 pasos × 524.288) | «a subset» de Llama-Nemotron-Post-Training-Dataset | FDv2 §4.1 y A.1 `[verificado 2026-11-25]` |

**Nemotron-Labs-Diffusion-3B**

| Etapa | Tokens | Datos | Fuente |
|---|---|---|---|
| Mistral Small 3.1 (el padre de Ministral 3) | No declarado | — | Ministral 3 (arXiv 2601.08584) §3.1 `[fuente vía subagente]` |
| Ministral 3 base (cascade distillation 14B → 8B → 3B desde Mistral Small 3.1) | «between 1 and 3 trillion tokens» para la familia; el 3B no está desglosado | Texto e imagen intercalados, sin fuentes ni idiomas | Ministral 3 §1 y §3.1 `[fuente vía subagente]` |
| NLD etapa 1 (solo AR) | 1 T | «the pretraining dataset in [22]» = Nemotron Nano 2 (arXiv 2508.14444) | NLD §5.1 y referencias `[verificado: PDF local]` |
| NLD etapa 2 (AR + difusión, α = 0,3) | 300 B | El mismo | NLD §5.1 `[verificado]` |
| NLD SFT (AR + difusión) | 45 B | «the SFT dataset of [24]» = Nemotron 3 Super (arXiv 2604.12374) | NLD §5.2 y referencias `[verificado]` |

Notas:
- **La etapa 1 no es difusión.** NLD usa L = L_AR + α · L_difusión. En la etapa 1, α = 0: es pretraining continuado autoregresivo común sobre los datos de Nano 2, «which anchors the representation to the language's inherent left-to-right inductive bias». La difusión se prende recién en la etapa 2 (α = 0,3) y sigue en el SFT, «so that diffusion gradients complement rather than overwrite the AR priors» `[verificado: §2.1, Ec. 3; §5.1]`. Las dos etapas suman +5,74 puntos en la ablación del 8B (Tabla 1, §2.3) `[verificado]`. La conversión a difusión propiamente dicha son 300 B + 45 B. FDv2 no tiene una etapa así: convierte Qwen2.5-7B-Instruct directamente.
- **Tamaños:** §5.1 describe un solo procedimiento para la familia de 3B, 8B y 14B. Que el 3B haya visto exactamente 1 T + 300 B + 45 B es lo más probable, pero no está dicho por tamaño `[hipótesis]`.
- **Base del 3B:** que haya partido de `Ministral-3-3B-Base-2512` no lo dice ninguna fuente leída `[hipótesis]`.
- **Pérdida de difusión:** FDv2 tuvo 1,31 B tokens con pérdida de difusión. NLD tuvo 345 B (etapa 2 más SFT), unas 260 veces más, siempre junto a la pérdida AR.

## Datos de la adaptación de NLD y su parte multilingüe

**Nemotron Nano 2 (pretraining)** `[verificado: HTML de arXiv v4, §2.2-2.3 y Figura 3]`:
- **Volumen:** 20 T tokens para el base de 12B, en tres fases: la 2 empieza al 60 % y la 3 al 90 %.
- **Idiomas:** «Our multilingual data has fifteen languages: Arabic, Danish, German, Spanish, French, Italian, Portuguese, Dutch, Polish, Swedish, Thai, Chinese, Japanese, Korean, and Russian.»
- **Fuentes multilingües:**
  - Common Crawl con pipeline propio, más Wikipedia y FineWeb-2 de esos 15 idiomas;
  - DiverseQA-wiki: QA sintético escrito en cada idioma a partir de Wikipedia;
  - DiverseQA-crawl: el Diverse QA en inglés traducido con Qwen3-30B-A3B;
  - un subconjunto de GSM8K aumentado y traducido, con la frase final «La respuesta es …» en español.
- **Pesos dentro de lo multilingüe:** «we assigned a much higher weight to the DiverseQA-crawl data than the other categories when deciding our multilingual data mixture» (§2.3.1). No hay porcentajes por idioma.
- **Share de «multilingual» en cada fase** (Figura 3, leída de los SVG rasterizados):

| Fase | Tramo del entrenamiento | Multilingual | Otras categorías (para orientarse) |
|---|---|---|---|
| 1 | 0-60 % | **5,0 %** | code 20,0; crawl-medium 18,3; syn-crawl-high 16,2; crawl-medium-high 14,8; crawl-high 11,1 |
| 2 | 60-90 % | **5,0 %** | syn-crawl-high 21,0; code 20,0; crawl-high 16,0; stem-sft 14,5; math 9,5 |
| 3 | 90-100 % | **4,4 %** | stem-sft 32,0; code 16,0; syn-crawl-high 12,7; math 11,0; code-sft 10,9 |

**Nemotron 3 Super (SFT)** `[verificado: HTML de arXiv v1, §3.1.1 y Figura 16]`:
- **Parte multilingüe:** traducciones de ejemplos SFT en inglés «into six languages (German, Spanish, French, Italian, Japanese, and Chinese)», más un corpus paralelo por oraciones.
- **Mezcla del SFT** (Figura 16): Agent 36 %, Reasoning 31 %, Chat 23 %, Long context 8 % y Misc 2 %. No hay una categoría multilingüe con porcentaje propio, así que la parte multilingüe del SFT no se puede cuantificar.

**Qué no dice NLD:** qué fase o mezcla de Nano 2 usó en cada etapa, si re-muestreó, y qué subconjunto del SFT de Super usó.
- **Receta liberada:** `NVIDIA-NeMo/Megatron-Bridge`, `examples/models/nemotron_labs_diffusion/`. Solo trae un placeholder (`--data-paths /path/to/dclm/merged_tokenized_text_document`), así que tampoco fija la mezcla `[verificado: README del repo]`.

## ¿Se puede contar por idioma? Lo que existe en Hugging Face

Estado de los datasets `[medido: API de HF, 2026-12-01, con el token del proyecto]`:

| Dataset | Gating | Nuestro acceso | Qué tiene |
|---|---|---|---|
| `nvidia/Nemotron-CC-v2` | manual | no | Carpetas por calidad y tipo, entre ellas **Translated-Diverse-QA** (543 parquet, 708 GB). Los archivos no están separados por idioma |
| `nvidia/Nemotron-Pretraining-SFT-v1` | manual | no | Nemotron-SFT-MATH, -General y -Code |
| `nvidia/Nemotron-Pretraining-Dataset-sample` | abierto | sí | Una muestra por componente, incluido Translated-Diverse-QA |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | abierto | sí | — |
| `nvidia/Nemotron-Post-Training-Dataset-v2` | automático | no (habría que aceptarlo) | Según una búsqueda, multilingüe (es, fr, de, it, ja); no leído |

- **Tokens por categoría en la card de Nemotron-CC-v2:** Translated Diverse QA 558,2 B, Diverse QA 692,9 B, English Common Crawl 3.359,8 B, y otras, sobre un total de 6.585,8 B `[fuente vía subagente: card de HF; también está en el README de la muestra, verificado]`. No hay conteos por idioma.
- **Muestra abierta de Translated-Diverse-QA** `[medido: parquet de 15.441 filas]`:
  - tiene una columna `language` con los 15 idiomas, de 1.021 a 1.031 filas cada uno (~6,7 %);
  - el español es el 6,7 % de las filas y el 8,3 % de los caracteres.

  Si el dataset completo está balanceado así, o si la muestra se estratificó a propósito, no se sabe `[hipótesis]`.
- **Web multilingüe curada** (Common Crawl propio, FineWeb-2, Wikipedia): no aparece como dataset liberado por idioma.

## Estimación de orden de magnitud `[hipótesis]`

Supuestos:
- (S1) NLD muestreó con las mezclas de Nano 2, con una parte multilingüe del 4,4-5,0 %;
- (S2) dentro de lo multilingüe, el español pesa 1/15 (o el 8,3 % de los caracteres de la muestra), lo que es razonable si domina DiverseQA-crawl traducido y balanceado;
- (S3) los tokens de NLD son los de §5.1 para el 3B.

| Etapa | Tokens totales | Multilingüe (4,4-5,0 %) | Español (1/15 a 8,3 %) |
|---|---|---|---|
| NLD etapa 1 (AR) | 1 T | 44-50 B | 2,9-4,2 B |
| NLD etapa 2 (AR + difusión) | 300 B | 13-15 B | **0,9-1,2 B** |
| NLD SFT | 45 B | no se puede (Figura 16 sin categoría multilingüe) | sí hay español (traducciones a 6 idiomas), sin cantidad |
| FDv2, adaptación a difusión | 1,31 B | — | no se detectó español en 1.600 registros muestreados `[medido]`. No se deriva una cota en tokens: la muestra toma registros vecinos por rangos de bytes, la misma cuota por archivo y solo los primeros 2.000 caracteres de cada campo (revisión de Codex) |

**Lectura `[hipótesis]`:** durante la etapa con pérdida de difusión, NLD vio del orden de 1 B tokens en español; en FDv2 no se detectó español en la muestra, pero no se puede acotar cuánto hubo. Los dos parten de bases que dicen soportar español (Qwen2.5 y Ministral 3), pero ninguna declara cuánto. Es consistente con lo medido (brecha del español de ~4 pp en Nemotron contra 18,5 en FDv2), pero no lo prueba: cambian a la vez el tamaño, la base, los datos y la receta.

## Exposición declarada por idioma (los 11 de MGSM)

| Idioma | Card de Ministral 3 Base (11 idiomas) | Pretraining de Nano 2 (15 idiomas) | SFT de Super (6 idiomas) | Nivel del diseño |
|---|---|---|---|---|
| en | sí | (inglés, principal) | (inglés, principal) | ref. |
| de, es, fr, ja, zh | sí | sí | sí | 2 |
| ru, th | no | sí | no | 1 |
| bn, sw, te | no | no | no | 0 |

- **Fuentes:** card de `mistralai/Ministral-3-3B-Base-2512` `[fuente vía subagente]`; Nano 2 §2.3 y Super §3.1.1 `[verificado]`.
- **Qué muestra:** los niveles del diseño coinciden exactamente con cuántas de estas fuentes declaran cada idioma. Sigue siendo exposición declarada, no un conteo de tokens.

## Qué haría falta para un conteo real

1. **Acceso a `nvidia/Nemotron-CC-v2`.** Tiene gating manual: Ciro lo pide desde su cuenta de HF y lo aprueba NVIDIA.
   - Con acceso, se puede contar la columna `language` de Translated-Diverse-QA leyendo solo esa columna de los parquet (proyección de columnas, sin bajar 708 GB).
   - Después se estiman los tokens por idioma con una muestra del texto y el tokenizer.
   - Eso daría el reparto del componente multilingüe más pesado, no el de NLD.
2. **La mezcla que usó NLD.** No está en el paper ni en la receta; habría que preguntarles a los autores.
3. **La web multilingüe curada.** FineWeb-2 publica tamaños por idioma, pero no sabemos cuánto tomó Nano 2.
4. **El SFT de Super.** Su parte multilingüe no está cuantificada; `Nemotron-Post-Training-Dataset-v2` (gating automático) podría tener conteos por idioma.

## Conteo por idioma de Translated-Diverse-QA (acceso concedido el 2026-12-02)

NVIDIA aprobó el acceso de Ciro a `nvidia/Nemotron-CC-v2` el 2026-12-02.

**Exploración** `[medido: API de HF y footers de parquet, revisión 2669787c]`:
- **El dataset:** 6 subconjuntos, 8.794 M filas y 10,3 TB de parquet. Solo Translated-Diverse-QA tiene campo de idioma (`metadata.spoken_language`).
- **Translated-Diverse-QA:** 536.055.242 filas en 543 archivos (708 GB comprimidos; 2,4 TB de texto), traducidas con Qwen3-30B-A3B.
- **Hay 16 códigos de idioma:** el chino aparece como `cn` y como `zh`. Se leyeron 3 filas de cada uno y los dos son chino simplificado.
- **El footer de cada parquet** guarda, por bloque de filas (~262 mil), el idioma (mínimo y máximo) y los bytes sin comprimir de la columna de texto.
  - El 95 % de las filas está en bloques de un solo idioma; 106 bloques (el 5 % de las filas) mezclan idiomas.
  - Los bytes del footer superan a los bytes UTF-8 reales en un 0,14 % (~6 bytes por fila de prefijo y encabezados), medido sobre la muestra abierta.

**Método** (script en `reports/experiment_2_nemotron/training_data/cc_v2_language_census.py`; no baja el texto completo):
1. **Footers:** idioma, filas y bytes de texto de los 2.169 bloques.
2. **Bloques mezclados:** se lee solo la columna `metadata` (filas exactas por idioma). Sus bytes se reparten con los bytes por fila de cada código en los bloques puros, una aproximación sobre el 5 % de las filas.
3. **Muestra de texto:** 1.500 documentos por código, leídos en streaming del comienzo de 6 bloques puros sorteados con semilla.
4. **Tokens por byte:** se cuentan en la muestra con dos tokenizers, sin tokens especiales:
   - el de Nemotron Nano 2, para validar: la suma debería dar los 558,2 B tokens que declara la card;
   - el de NLD-3B.

   Los tokens de cada idioma son sus bytes por sus tokens por byte. El IC 95 % sale de un bootstrap por conglomerados: remuestrea los 6 bloques sorteados de cada código, no los documentos sueltos (corrección de la revisión de Codex). Cubre qué bloques salieron sorteados, pero no el sesgo de leer solo el comienzo de cada bloque: es condicional a esa forma de muestrear.
   Los bytes son una estimación del texto UTF-8: los del footer menos 4 bytes por fila. Quedan los encabezados de página, ~1,7 bytes por fila (~0,04 %) en la muestra abierta, no medidos en estos archivos.
5. **Salidas:** CSV agregados por código y por idioma. No se guarda texto del dataset en el repo: la licencia (NVIDIA Data Agreement for Model Training) no permite redistribuirlo, y la muestra queda en `.cache/`.

**Resultado** `[medido: reports/experiment_2_nemotron/training_data/data/, corrida del 2026-12-02]`:

| Idioma | Documentos (M) | % de documentos | Tokens (B) [IC 95 %] | % de tokens |
|---|---|---|---|---|
| th | 30,8 | 5,7 | 52,5 [51,8; 53,9] | 9,3 |
| ja | 38,7 | 7,2 | 44,6 [44,1; 45,1] | 7,9 |
| **es** | **47,9** | **8,9** | **43,3 [42,1; 45,0]** | **7,7** |
| zh (`cn` + `zh`) | 40,7 | 7,6 | 41,0 [38,2; 48,5] | 7,3 |
| fr | 42,8 | 8,0 | 39,8 [39,5; 40,2] | 7,0 |
| de | 40,7 | 7,6 | 38,8 [38,4; 39,4] | 6,9 |
| it | 38,8 | 7,2 | 38,3 [38,1; 38,4] | 6,8 |
| pl | 30,7 | 5,7 | 36,4 [36,2; 36,7] | 6,5 |
| da | 30,7 | 5,7 | 35,2 [34,6; 35,9] | 6,2 |
| ru | 30,7 | 5,7 | 34,1 [34,0; 34,3] | 6,0 |
| nl | 30,7 | 5,7 | 33,7 [32,9; 34,5] | 6,0 |
| sv | 30,7 | 5,7 | 33,6 [33,2; 34,3] | 6,0 |
| pt | 35,8 | 6,7 | 33,2 [32,9; 33,5] | 5,9 |
| ar | 35,7 | 6,7 | 31,0 [30,7; 31,2] | 5,5 |
| ko | 30,7 | 5,7 | 28,6 [27,5; 29,7] | 5,1 |
| **Total** | **536,1** | 100 | **564,2 [559,7; 572,5]** | 100 |

- **Validación:** el total con el tokenizer de Nano 2 da 564,2 B [559,7; 572,5], un 1,1 % más que los 558,2 B de la card. El IC por conglomerados tampoco incluye el valor de la card, así que hay un sesgo chico de origen desconocido. Pueden ser la muestra (sale del comienzo de los bloques: los bytes por documento de la muestra difieren hasta un 12 % de los de la población en algunos códigos) o cómo contó NVIDIA (versión, tokens especiales). Para comparar idiomas alcanza.
- **El tokenizer de NLD-3B es el de Nano 2.** Los dos tienen 131.072 entradas, y solo cambian los nombres de 8 tokens especiales (ids 10-17: Nano 2 los llama `<SPECIAL_n>` y NLD `<|im_start|>`, `<think>`, etc.). Dan el mismo conteo en 23.999 de 24.000 documentos de la muestra. Por eso las dos columnas de tokens coinciden.
- **El español** es el idioma con más documentos (47,9 M, 8,9 %) y tiene 43,3 B tokens [42,1; 45,0], el 7,7 %. En tokens, solo el tailandés queda claramente arriba. Con estos intervalos, el español, el japonés y el chino no se pueden ordenar entre sí.
- **No está balanceado por idioma** como sugería la muestra abierta (~6,7 % de filas cada uno): por documentos va de 5,7 % a 8,9 %, y por tokens de 5,1 % a 9,3 %.
- **Estimación de español visto por NLD** `[hipótesis: asume que NLD usó las mezclas de Nano 2, con lo multilingüe al 4,4-5,0 %, y que el español pesa dentro de lo multilingüe lo mismo que en Translated-Diverse-QA, 7,7 %]`: ~3,4-3,8 B tokens en la etapa 1 (AR, 1 T) y ~1,0-1,2 B en la etapa 2 (AR + difusión, 300 B). Es casi lo mismo que la estimación con 1/15 de más arriba. Lo multilingüe también incluye web curada y DiverseQA-wiki, cuyo reparto por idioma no está publicado.

**Mezcla de post-training que declara NLD** `[verificado 2026-12-02]`:
- **No declara una mezcla por idioma.** El paper (§5.2) dice «45B tokens from the SFT dataset of [24]» (Nemotron 3 Super), sin proporciones. Las cards de `nvidia/Nemotron-Labs-Diffusion-3B` y `-3B-Base` no tienen sección de datos de entrenamiento.
- **El SFT multilingüe de Super está publicado** como `nvidia/Nemotron-SFT-Multilingual-v1` (abierto, revisión `22c86505`). Que sea ese conjunto es una `[hipótesis]` con buen apoyo: los archivos se llaman `super-v3_*`, y los 6 idiomas (de, es, fr, it, ja, zh) y el traductor (Qwen2.5-14B-Instruct) son los de Super §3.1.1.
  - Según su card: 3,07 M de muestras en total. Por idioma, entre 484.837 (ja) y 542.750 (it); español, 496.797 (code 131.578, math 102.866, stem 262.353).
  - **Solo el prompt y la respuesta final están en el idioma de destino; el razonamiento queda en inglés.**
  - Cuánto de esto entró en los 45 B tokens de NLD no se sabe.
- **Consecuencia para el gráfico:** el eje x usa el componente general medido (Translated-Diverse-QA). La pertenencia al SFT multilingüe de Super va como marca aparte: en la práctica es binaria, porque los 6 idiomas tienen cantidades parecidas.

**Gráfico de puntaje contra tokens** (`reports/experiment_2_nemotron/training_data/mgsm_vs_tokens.py`, `figures/fig-mgsm-vs-tokens.png`, datos en `data/mgsm_vs_tokens.csv`) `[medido; observacional]`:
- **Eje y:** MGSM de los checkpoints 1-2 (AR y PARD, IC 95 %).
- **Eje x:** tokens del idioma en Translated-Diverse-QA.
- **Inglés:** línea de referencia, porque no está en ese componente.
- **Qué muestra:**
  - bn, sw y te (cero documentos etiquetados con esos códigos en esta publicación; las otras fuentes no los incluyen en sus listas de idiomas publicadas; no quiere decir exposición cero) quedan en 2,5-42 pp;
  - los 7 idiomas con tokens quedan en 69,5-86 pp, en un rango angosto de x (34-53 B);
  - dentro de ese grupo no se ve una pendiente: el que más tokens tiene, th, da 73 / 76,5.
- **Qué no establece** (revisión de Codex): ni un umbral de dosis ni un efecto por token. Además, AR y PARD muestran el mismo patrón, así que no identifica un efecto específico de la difusión. Sirve como motivación para la intervención, no como evidencia.
- **Por qué no se puede leer causalmente:** varían a la vez la exposición de la base (la card de Ministral 3 lista 11 idiomas: en, fr, es, de, it, pt, nl, zh, ja, ko, ar, y no incluye ru, th, bn, sw ni te), el SFT, la escritura, el costo en tokens, la traducción de MGSM y la validez del extractor. Además, en te y sw el puntaje está dominado por problemas de generación.

**Segundo gráfico, en palabras, y PDF** (2026-12-02, a pedido de Ciro) `[medido]`:
- **PDF:** `reports/experiment_2_nemotron/training_data/puntaje-y-datos-por-idioma.pdf` lleva los dos gráficos sin anotaciones, el cuadro por idioma y todas las aclaraciones.
- **Unidad:** palabras equivalentes en inglés = tokens ÷ (tokens por palabra en inglés × costo en tokens respecto del inglés).
  - Tokens por palabra en inglés: 1,381 [1,372; 1,390], medido en 2.065 documentos en inglés de Diverse-QA de la muestra abierta.
  - Costo en tokens: preguntas paralelas de MGSM (T5).
  - Se eligió esta unidad porque en ja, zh y th no hay espacios entre palabras y la palabra del proyecto (`\p{L}+`) no sirve ahí.
- **Control:** en es, fr, de y ru, los tokens por palabra propia difieren entre 5 y 23 % de los usados, y el orden de esos cuatro idiomas por cantidad de palabras (es > fr > de > ru) es el mismo con las dos medidas.
- **Resultado:** en palabras, el español queda primero (27,1 mil millones [26,1; 28,1]) y el tailandés baja al anteúltimo lugar (19,3), porque su tokenizer gasta 2,72 tokens por palabra equivalente, contra 1,60 del español. El panorama general no cambia: dos grupos y sin pendiente dentro del grupo con datos.

**Preguntas para discutir antes de usarlo** (con Codex, 2026-12-02):
1. ¿Qué afirmaciones soporta este gráfico y cuáles no? En particular: 11 idiomas, 3 en x = 0, x angosto en el resto y n = 200 por idioma.
2. ¿Qué covariables o mediciones extra harían falta (exposición de la base, costo en tokens, validez del extractor por escritura, más idiomas o benchmarks) para que tenga peso?
3. ¿Cómo se conecta con la curva de dosis del fine-tuning en español que se está diseñando? La versión causal varía los tokens en español dentro del mismo modelo. Diseño en `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`, en el checkout principal, todavía sin commitear.
4. ¿Qué tiene que tener esa curva de dosis (checkpoints, controles, brazo AR, idioma de control, olvido) para que el experimento tenga peso?

**Lo que respondió Codex** (GPT-6.2-Astra, esfuerzo alto, 2026-12-02; veredicto `needs-attention`). Es una opinión de otro modelo: lo que toca al diseño del fine-tuning lo decide Ciro.

- **Sobre el gráfico** (preguntas 1-2):
  - es una partición descriptiva: 3 idiomas ausentes contra 7 presentes;
  - los 200 problemas por idioma dan precisión al puntaje, pero no agregan mediciones independientes de exposición;
  - antes de interpretar la brecha hace falta:
    - una auditoría ciega de respuestas correctas, incorrectas y no extraídas, por escritura (dígitos nativos, traducción);
    - re-correr con más presupuesto los ítems que llegan al tope (suajili);
    - comparar tokens contra documentos y contra el costo en tokens de texto paralelo (T5);
    - buscar los pesos de muestreo reales de cada etapa y una línea base de la base sin adaptar;
  - deseable: más idiomas con exposición intermedia y una segunda tarea con otro puntaje. Una regresión con 7 idiomas no separa todos estos factores.
- **Sobre la curva de dosis del fine-tuning** (preguntas 3-4):
  - **E7 (checkpoints al 25/50/75/100 %) mide progreso del entrenamiento, no dosis de español.** Entre checkpoints cambian a la vez los pasos de optimización, el learning rate y la repetición de ejemplos (3 épocas).
  - **Lo esencial para la curva tal como está:**
    - M0 en cero, y los dos brazos en 25/50/75/100 %;
    - registrar los tokens de respuesta acumulados (sin padding), los ejemplos únicos, los tokens repetidos y las posiciones supervisadas;
    - auditar el idioma de los razonamientos de matemática: el filtro solo mira el número final, así que un razonamiento en inglés para una pregunta en español contaría como «dosis de español».
  - **Lo esencial para una afirmación causal sobre la cantidad de español:** variar la fracción de español con los pasos y los tokens totales fijos, y reemplazar el resto con contenido de un idioma de control sacado de los mismos problemas.
  - **El conteo y E7 miden en escalas distintas**: ninguno puede calibrar al otro.
  - **Controles:**
    - el test de identidad del modo AR congelado solo comprueba el enrutamiento;
    - la evaluación en inglés mide transferencia u olvido en MGSM-en.

    Ninguno de los dos estima qué lograría un entrenamiento AR común con los mismos ejemplos en español.
  - **Para el contraste acordado M2 − M1:**
    - mismos pesos de partida, ejemplos, orden e ítems de evaluación;
    - el contraste pareado final, especificado de antemano, para tokens por forward y el margen de calidad de 5 puntos;
    - el inglés contra M0, por separado y con IC pareados;
    - los checkpoints intermedios como observaciones repetidas;
    - una sola semilla vale como evidencia sobre estos adaptadores, no sobre la receta.
  - **Para afirmaciones más fuertes:**
    - sobre el objetivo de difusión, un brazo con pérdida AR y camino causal entrenable, evaluado también con PARD;
    - sobre la especificidad del español, un brazo con otro idioma de entrenamiento;
    - sobre olvido o sobre la receta, otra tarea u otro idioma held-out y varias semillas.

**Límites:**
- Mide el componente publicado, no lo que muestreó NLD en cada etapa (esa mezcla no está publicada).
- No cubre la web multilingüe curada, que no está en este dataset.
- La muestra sale del comienzo de cada bloque, no de posiciones al azar dentro de él.

## Fuentes leídas

- NLD, arXiv 2607.05722: PDF local `literature/pdfs/2607.05722-nemotron-labs-diffusion.pdf` (texto extraído con pymupdf, §5.1-5.2 y referencias [21], [22] y [24]).
- Nemotron Nano 2, https://arxiv.org/html/2508.14444 (v4): §2.2-2.3 en el HTML; Figura 3 desde `pretraining-phase{1,2,3}-mix.svg`, rasterizada.
- Nemotron 3 Super, https://arxiv.org/html/2604.12374 (v1): §3.1.1; Figura 16 (`figures/super_sft_blend.jpg`).
- Megatron-Bridge, `examples/models/nemotron_labs_diffusion/README.md`, vía API de GitHub.
- API de Hugging Face: gating, acceso y árbol de archivos de los datasets de NVIDIA; muestra abierta `nvidia/Nemotron-Pretraining-Dataset-sample` (README y parquet de Translated-Diverse-QA).
- Leídos vía subagente: Ministral 3 (https://arxiv.org/abs/2601.08584), Qwen2.5 (https://arxiv.org/html/2412.15115), cards de `mistralai/Ministral-3-3B-Base-2512`, `Qwen/Qwen2.5-7B-Instruct`, `nvidia/Llama-Nemotron-Post-Training-Dataset`, `nvidia/Nemotron-CC-v2`, `-CC-Math-v1`, `-Pretraining-Code-v1`, `-Pretraining-SFT-v1` y `-CC-v2.1`.
- FDv2, arXiv 2509.26328: ver [[fast-dllm-v2-paper]] (verificado el 2026-11-25).

## Preguntas abiertas

- ¿Qué mezcla de Nano 2 usó NLD en cada etapa? Preguntar a los autores.
- ~~¿El dataset completo de Translated-Diverse-QA está balanceado por idioma como la muestra?~~ Respondido el 2026-12-02: no (ver «Conteo por idioma»).
- ¿De dónde sale el 1,1 % de diferencia con la card (564,2 B contra 558,2 B)?
- ¿Las cifras 1 T, 300 B y 45 B son las del 3B?
- ¿Cuánto español vieron las bases (Qwen2.5 y Ministral 3 / Mistral Small 3.1)? No está declarado.
