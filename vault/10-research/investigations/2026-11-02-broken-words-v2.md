---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, metrics, broken-words, h-001, hunspell, issue-14]
stage: both
related: ["[[H-001-co-reveal-broken-words]]", "[[2026-11-02-comparison-metrics]]", "[[2026-10-25-h001-test-design]]", "[[open-questions]]"]
---

# `broken_words@2`: palabras rotas en español e inglés (Hunspell + empalmes)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]), escrita ANTES del código y actualizada al final. **Ningún humano revisó esta nota ni las definiciones.** Las definiciones de la métrica son `[hipótesis]` hasta que pasen la puerta de validación (`specs/comparison_experiment/decisions/02-metrics.md` §5).

## Pregunta

Cómo implementar la métrica de palabras rotas decidida por Ciro el 2026-11-02 (`02-metrics.md` §1.2: non-word, splice, duplicate; por 100 palabras; sobre todas las palabras y sobre las multi-token; por idioma, es y en) como un scorer nuevo `broken_words@2`, al lado de `broken_words@1` y sin cambiar nada de v1 ni de `results/h001-*`.

## Notas del vault y código existente consultados

- `specs/comparison_experiment/decisions/02-metrics.md` §1.2 (definición), §3 (δ = 1 palabra rota cada 100), §5 (puerta: precisión ≥ 0,80 con cota de Wilson, recall estratificado ≥ 0,80, kappa ≥ 0,60). `01-experiments-and-questions.md` Q3a.2 (¿la tasa sube más con k en español que en inglés?) y E3b (tasa primaria).
- [[2026-11-02-comparison-metrics]] §4: auditoría de v1, mediciones de léxicos, diseño del empalme, aritmética de validación (todo vía subagente, sin revisar).
- [[H-001-co-reveal-broken-words]]: ejemplos de palabras rotas observadas ("partícul", "posesación", "embargo embargo", "carbono dioxide").
- Código: `metrics/broken_words.py` (v1), `metrics/words.py` (segmentación `\S+`, normalización, motivos de skip, piezas; el `Lexicon` fija "es"), `metrics/base.py` (`results/<exp>/metrics/<run_id>.jsonl`), `analysis/aggregate.py` (`cell_units` suma TODAS las filas que lee sin filtrar por `scorer`; `read_rows` sin `cells` lee `metrics/*.jsonl` no recursivo), `analysis/paired.py`, `scripts/bench.py score`, `bench/execute.py finalize`, `data/schema.py` (`DatasetItem.lang` existe), `tests/support/word_traces.py`.
- No había un test que fijara una fila completa de v1 (los tests revisan campos sueltos): se agrega uno.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Lee & Choi, Intent-Triggered Anchoring, arXiv 2610.16516v1, §4.6 "Why Headings Break" (párrafo "Cross-word contamination") y App. B.1 (Tabla 5) | https://arxiv.org/html/2610.16516v1 | Definición del empalme (ver abajo). Leído por mí del HTML (texto extraído con un script, no resumido). |
| LibreOffice/dictionaries, commit `4f1df64b2e8e14751aa7c2205d170ca016071315` (2026-10-27) | https://github.com/LibreOffice/dictionaries/tree/4f1df64b2e8e14751aa7c2205d170ca016071315 | Diccionarios Hunspell `es/es_*.{aff,dic}` (23 variantes) y `en/en_US`, `en/en_GB`; licencias. |
| `es/LICENSE.md`, `es/README_hunspell_es.txt` (mismo commit) | https://github.com/LibreOffice/dictionaries/blob/4f1df64b2e8e14751aa7c2205d170ca016071315/es/LICENSE.md | RLA-ES: triple licencia disjunta GPL ≥ 3, LGPL ≥ 3 o MPL ≥ 1.1. |
| `en/README_en_US.txt`, `en/README_en_GB.txt`, `en/license.txt` (mismo commit) | https://github.com/LibreOffice/dictionaries/tree/4f1df64b2e8e14751aa7c2205d170ca016071315/en | en_US: SCOWL (licencia permisiva de Kevin Atkinson) + `.aff` bajo la licencia BSD de Ispell. en_GB: LGPL (el changelog menciona LGPL v3). `en/license.txt` es la GPL v2; lo que leí no dice a qué archivos aplica. |
| spylls 0.1.7 (PyPI, 2022-01-23) | https://pypi.org/project/spylls/ , https://github.com/zverok/spylls | Hunspell en Python puro, sin dependencias. El archivo LICENSE de la wheel es MPL-2.0; el classifier de PyPI dice MIT (contradicción; cito el archivo). |
| wordfreq 3.1.1 (ya es dependencia) | https://github.com/rspeer/wordfreq | `zipf_frequency`, `iter_wordlist`. |
| juletxara/mgsm, revisión `b2f13d426afe3be8d69a7e739b36724db8b66bbc` | https://huggingface.co/datasets/juletxara/mgsm | Texto limpio paralelo es/en (250 preguntas test) para el piso de falsos positivos. |

### Qué dice ITA sobre el empalme (leído por mí)

- §4.6, "Cross-word contamination": "when two words are plausible at one place, each position takes its own argmax and the output splices both. Words absent from each development split's reference vocabulary are out-of-vocabulary error candidates, a proxy for broken words rather than a verified error label. Of these, 7.39–14.64% splice a vocabulary prefix with another word's continuation when the donor appears whole in that report." `[fuente: 2610.16516v1 §4.6]`
- App. B.1: "Cross-word contamination requires a donor word appearing whole elsewhere in the same generated report." La Tabla 5 da "OOV candidates (%)" 5,23 / 1,54 y "Cross-word among OOV (%)" 7,39 / 14,64. `[fuente: 2610.16516v1 App. B.1, Tabla 5]`
- ITA **no** da: longitudes mínimas, la condición de corte en un borde de token, ni un ejemplo de empalme, ni validación humana del detector. Su vocabulario de referencia sale de los reportes de cada split de desarrollo (inglés médico). `[fuente: idem; ausencia verificada en §4.6 y B.1]`
- Por lo tanto: la condición "corte en borde de token" viene de nuestra decisión (`02-metrics.md` §1.2), no de ITA; las longitudes mínimas y el vocabulario de prefijos son elecciones nuestras `[hipótesis]`.

## Mediciones previas al código (CPU, scratch, no son resultados del proyecto)

- spylls carga cada diccionario en 0,5-1,1 s; 2.000 búsquedas fallidas en es_ES tardan 0,05 s `[medido: CPU laptop de Ciro, 2026-11-02, scratch]`.
- Búsquedas: "fotosíntesis", "posiciones", "económico", "franco-argentino", "mitocondria" están en es_*; "económ" y "explícalo" no. "dioxide", "don't", "don’t", "children's", "well-known", "state-of-the-art" están en en_US y en_GB; "colour" solo en en_GB. "Casa" (mayúscula) está en en_GB (nombre propio), "casa" no `[medido: idem]`. Hunspell distingue mayúsculas: hay que buscar la forma original antes que la minúscula.
- Los 23 `.dic` de es son todos distintos (sha256), así que la unión necesita los 23; varios `.aff` son idénticos. Total es + en ≈ 22 MB `[medido: idem]`.
- wordfreq: 342.072 entradas es / 321.180 en; con Zipf ≥ 3: 35.388 es / 29.269 en `[medido: idem]`. Zipf("económ", es) = 1,62, por encima de 1,5: el rescate por frecuencia con τ = 1,5 deja pasar ese truncamiento (con τ = 2,0 no) `[medido: idem]`.
- `uv add --group scoring spylls==0.1.7`: `uv.lock` agrega solo `spylls` (sin dependencias); torch, transformers y tokenizers no se mueven `[medido: git diff uv.lock]`.

## Qué existe

- v1 (`broken_words@1`): solo español; pyspellchecker es + Zipf < 1,5; no ve empalmes; marca palabras inglesas como rotas (auditoría en [[2026-11-02-comparison-metrics]] §4).
- La segmentación `\S+`, la normalización, los motivos de skip, las piezas y el corte en el stop (`metrics/words.py`) no dependen del idioma: se reutilizan tal cual. Lo que fija "es" es el `Lexicon`.
- No encontré una implementación publicada del detector de empalmes (ITA no publicó código: "The code will be released upon publication") `[fuente: 2610.16516v1 App. A.2]`.

## Enfoque elegido

**Reutilizar vs construir.** Se reutilizan `sample_words`, `cut_at_stop`, `sentence_context`, `reveal_fwds`, `default_meta`, `reference_kind`, `decoding_fields`, `ensure_char_spans`, el bootstrap y el sheet de anotación de v1. Se construye un módulo nuevo; v1 no se toca.

**Dónde viven las filas.** `results/<exp>/metrics/broken_words@2/<run_id>.jsonl` (subcarpeta). Motivo: `aggregate` de v1 suma todas las filas que lee sin mirar `scorer`, y `read_rows` sin `cells` lee `metrics/*.jsonl` no recursivo; una subcarpeta no la ve nunca. Ya está gitignored (`results/*/metrics/`).

**Selección (opt-in).** `bench.py score|aggregate|export-annotation --metric broken_words@2`; el default sigue siendo `broken_words@1`, y `report`/`run`/`finalize` no cambian. Así `summary.csv`, `paired.csv` y `report.json` de los experimentos existentes no cambian.

**Idioma.** Por muestra, de `DatasetItem.lang` del spec (`sample_id` = id del ítem). Para corridas sueltas, argumento `lang` explícito; si no hay ninguno, error (nunca "es" por defecto). Idiomas soportados: es, en (el "otro idioma" del chequeo de extranjeras es el par).

**Definición implementada** (todo `[hipótesis]`, parámetros en el código):

- Palabras, normalización, skips y piezas: los de v1. Palabras excluidas (`special`, `cut_by_length`, `no_letters`) fuera de todo conteo. Denominador "palabras puntuadas" = palabras no excluidas.
- Cambios solo de v2 (v1 no cambia), agregados tras la revisión del 2026-11-02:
  - skips nuevos para palabras sin skip: `url` (http(s)://, www.), `email`, `latex` (barra invertida, $, ^, llaves o `_{`) y `glued` (minúscula + puntuación de fin de oración + mayúscula, "positivos.Sin": falta un espacio). Siguen contando como palabras, pero no se chequean contra el diccionario. Antes eran non_word con los dos τ.
  - una pieza con texto vacío o solo espacios (un fragmento de byte, por ejemplo el "¡" de LLaDA en "¡Ya!") no cuenta: `multi_token`, `co_revealed`, `reveal_fwds` y `min_conf` usan solo las piezas con texto; `n_empty_pieces` cuenta las otras.
- Léxico de L con τ: la palabra está en Hunspell(L) (unión de los diccionarios de L; se busca la forma sin puntuación con su mayúscula original, después en minúscula; en inglés también con ’ → '), o tiene Zipf_L ≥ τ, o tiene guion y cada parte está en el léxico.
- **Non-word** (solo multi-token, sin skip): fuera del léxico de L y fuera del léxico del otro idioma. Si está en el léxico del otro idioma es **foreign** (no rota). Sub-etiqueta **truncation**: la palabra es prefijo propio de una palabra del vocabulario de prefijos de L o de una palabra en léxico de la misma salida.
- **Splice** (solo multi-token; es un candidato non-word): existe un corte en un borde de token, w = P + S, con |P| ≥ 2 y |S| ≥ 2 caracteres, tal que: S es sufijo propio de una palabra donante D ≠ w que aparece entera en la misma salida (antes o después de w) y está en el léxico; P es prefijo de una palabra A ≠ D que no termina en S, del vocabulario de prefijos de L (wordfreq Zipf ≥ 3) o en léxico de la salida; y ninguna palabra en léxico de la salida empieza con P y termina con S. Esta última regla (revisión del 2026-11-02) reemplaza a "D no empieza con P" y la generaliza: si una sola palabra de la salida explica las dos puntas, es una deformación de esa palabra y no un empalme de dos. Ejemplo: "foto|sis" junto a "fotosíntesis" y "análisis" antes salía splice, ahora sale non_word `[hipótesis]`.
- **Duplicate:** igual a la palabra anterior tras normalizar (regla de v1), salvo una allowlist por idioma (es {no, sí, muy, ya, casi}, en {no, yes, very, that, had, bye}) (regla decidida, default). Propuesta **opt-in, no decidida** (`dup_skip_sentence_start=True`): tampoco es duplicado si la palabra empieza una oración ("each. Each school"). La agregué después de ver el piso en MGSM (abajo); baja el piso, pero esconde bucles de repetición entre oraciones ("Gracias. Gracias.") `[hipótesis]`. Cada fila trae `sentence_start` y `dup_sentence_start`, y el resumen cuenta `n_duplicate_sentence_start`, así que se pueden leer las dos versiones sin re-puntuar.
- Precedencia: cada palabra rota cuenta una vez; subtipo primario duplicate > splice > non_word. Non-word y splice son disjuntos. Las palabras de un solo token solo pueden ser duplicate.
- τ: parámetro. Cada fila trae la clasificación para cada τ puntuado (`by_tau`): los de `taus` (por defecto {1,5; 2,0}) más el τ primario, y la evidencia de la palabra entera (Hunspell y Zipf en los dos idiomas). Solo esos τ están disponibles sin re-puntuar. Cualquier otro τ exige correr `score` de nuevo (`bench.py score --metric broken_words@2 --tau T --taus T1,T2`): las filas no guardan la evidencia de las partes de palabras con guion, y los empalmes dependen del conjunto de donantes en ese τ. τ primario provisional = 1,5 hasta afinarlo en un split de desarrollo. (Antes esta nota decía que un τ nuevo nunca exigía re-puntuar: era falso. Además, un τ primario fuera de `taus` no quedaba en `by_tau`; está corregido.)
- Tasas por (modelo, setting, seed, idioma, τ): rotas por 100 palabras y por 100 palabras multi-token, con IC bootstrap por prompt (el de v1), y conteos por subtipo, en `results/<exp>/summary_broken_words_v2.csv`.

**Diccionarios: se bajan, no se commitean.** Se usan 22 de los 23 es_*: **es_UY queda afuera** porque su `.aff` no carga en spylls 0.1.7 (el bloque `SFX` de la línea 6053 anuncia 138 reglas y trae 137, así que el encabezado del bloque siguiente se lee como regla) `[medido: 2026-11-02]`; los archivos se usan como se publicaron, sin parches. ~21 MB; aunque las licencias (MPL/LGPL para es, SCOWL/BSD/LGPL para en) permitirían redistribuirlos con sus avisos, no vale la pena engordar el repo. `scripts/fetch_dictionaries.py` baja los 48 archivos del commit fijado a `.cache/hunspell/<commit>/` (gitignored) y verifica el sha256 de cada uno (lista en el código). El scorer verifica los hashes al cargar.

**Validación (funciones puras).** Precisión = b_f / n_f con intervalo de Wilson; recall estratificado = Σ_flagged N_h·b_h/n_h / Σ_todos N_h·b_h/n_h (estratos = pools por condición de `annotation_pools`). Alcance del recall: las palabras multi-token puntuadas (sin skip), que son las que cubren los estratos `flagged` y `random` del sheet v2; las marcadas fuera de esa población (duplicados de un token o de palabras con skip) van a un estrato `flagged_other` que cuenta solo para la precisión; kappa de Cohen en binario (broken/duplicated = positivo; ok/foreign = negativo; name_or_number/unclear = excluidos).
  - **Ponderación (revisión del 2026-11-02):** el sheet sobremuestrea los pools chicos, porque reparte cada estrato por igual entre condiciones. Por eso k/n plano no estima la población. `cells_from_sheet` (sheet etiquetado + key + pools) arma una celda por (estrato, condición) con su N_h, y `gate_estimates` calcula:
    - precisión P = Σ N_h p_h / Σ N_h sobre los estratos `flagged*`;
    - recall R = Σ_flagged N_h p_h / (Σ_flagged + Σ_random N_h p_h).
  - **Intervalos** `[hipótesis: elección nuestra; métodos citados de memoria, no releídos en esta sesión]`:
    - precisión: Wilson con el tamaño efectivo de Kish, n_eff = P(1−P)/Var(P), con la varianza estratificada Σ W_h² (1 − n_h/N_h) p_h(1−p_h)/n_h (Cochran 1977, cap. 5; Kish 1965; Korn y Graubard 1998). Es una aproximación, no exacta para una proporción ponderada;
    - recall (un cociente): bootstrap estratificado dentro de cada celda, 2.000 réplicas, semilla 0, percentiles. La precisión también lleva ese intervalo, para comparar.
  - **Celdas sin palabras juzgadas** (vacías, o todas `unclear`/`name_or_number`) pero con pool: toman la tasa agregada de su estrato y se listan en `borrowed`. Si un estrato entero no tiene ninguna juzgada, lo que lo necesita queda sin estimar (None) y se nombra en `unestimable`. Antes, `stratified_recall` daba un error. Sheet inglés: archivo aparte con las mismas columnas que el español; el texto de ayuda de `foreign` dice "(e.g. Spanish) where English is expected". El sheet español de v1 no cambia.

**Piso en texto limpio.** MGSM test es/en (250 + 250), tokenizado con Qwen2.5 y LLaDA (solo tokenizer), puntuado por el camino real del scorer. Es un smoke check de la métrica, no un resultado de experimento.

Alternativas descartadas: parametrizar el `Lexicon` de v1 (cambiaría v1); filas v2 en el mismo `.jsonl` (rompe `aggregate`); commitear los diccionarios (tamaño); un solo diccionario es_ES (la decisión pide la unión).

## Preguntas abiertas

- ¿Qué τ fija el split de desarrollo? ¿Con qué criterio (precisión del gate, o F1)?
- La allowlist de duplicados y las longitudes mínimas del empalme no tienen fuente: hay que mirarlas con datos etiquetados.
- Hunspell falla con enclíticos de imperativo ("explícalo") y préstamos; con τ = 1,5 Zipf los rescata solo si son frecuentes `[hipótesis]`.
- `en/license.txt` (GPL v2): no verifiqué a qué archivos aplica.
- El vocabulario de prefijos (wordfreq Zipf ≥ 3) no está chequeado contra Hunspell.
- Los nombres propios al inicio de oración son la principal fuente de falsos positivos en texto limpio; ¿conviene saltar una palabra con mayúscula inicial que no está en ningún léxico en minúscula? Cambiaría el recall de palabras rotas al inicio de oración.
- Empalmes con sufijos de 2 letras ("ar", "os", "an"): ¿subir `MIN_SPLICE_PART` del sufijo a 3, o pedir que el corte del donante también caiga en un borde de token?
- "volcanos" en salidas españolas cae como foreign (está en el léxico inglés): el criterio de extranjeras puede esconder errores de flexión reales.
- es_UY no carga en spylls: ¿reportarlo upstream o parsear con otra herramienta?
- El rescate por Zipf deja pasar la mitad de los truncamientos sintéticos en español con τ = 1,5 (198/397): ¿τ más alto, o un rescate que exija además que la palabra no sea prefijo de una palabra frecuente?
- Enclíticos ("Explícalo", "Pónganselo"): ¿agregar un análisis de clíticos para el español antes del diccionario?
- Los métodos de los intervalos ponderados (Kish, Cochran, Korn y Graubard) están citados de memoria: hay que leerlos antes de usarlos en la puerta.

## Resultados

### Implementación

- Código: `src/dllm_planners/metrics/broken_words_v2.py` (scorer), `metrics/hunspell.py` (fuente, hashes, carga), `analysis/broken_words_v2.py` (resumen y sheet), `analysis/validation.py` (estadísticas de la puerta), `scripts/fetch_dictionaries.py`, `scripts/broken_words_floor.py`; opt-in en `scripts/bench.py` con `--metric broken_words@2`. `metrics/base.py read_rows` ganó un parámetro `subdir` (default igual que antes).
- v1 no cambió `[medido]`: (1) `tests/unit/test_broken_words_v1_golden.py` fija todas las filas de una traza armada a mano, generadas con el código de v1 antes de este cambio; (2) `bench.py report` de `h001-smoke` (runs locales de Ciro, solo lectura) con el código nuevo da `summary.csv` y `paired.csv` idénticos byte a byte al commit y a una corrida previa al cambio; los 6 `metrics/*.jsonl` tienen el mismo sha256; `report.json` difiere solo en `generated_at` (y `git_sha` contra el commiteado); `git diff results/` vacío. `h001-pilot` no tiene runs locales: no se pudo regenerar, pero sus resultados no están commiteados en este worktree.
- Corrida real del CLI `[medido: bench.py score|aggregate --metric broken_words@2 sobre h001-smoke, runs de Ciro en solo lectura, resultados en scratch, 2026-11-02]`: 6 runs, 60 muestras, 44 s (incluye cargar los 24 diccionarios). Tasas v2 (τ = 1,5, regla decidida) por 100 palabras contra la combinada de v1: Fast-dLLM v2 1.5B 9,5 / 9,9 / 9,8 (τ_planner 0,7 / 0,9 / 1,0) contra 10,8 / 11,1 / 11,0; Qwen3-0.6B MDLM 8,5 / 4,2 / 48,2 (steps 128 / 256 / 64) contra 8,6 / 4,2 / 48,6. No hay palabra rota en v2 que v1 no marque; lo que v1 marcaba y v2 no: "volcanos" (24, foreign: en español es un error, falso negativo del criterio de extranjeras), "respiration" (6, foreign), "deberos", "levad", "cloroplasto", "orgánulo", "majestosas" (Hunspell las acepta), "estableados" (Hunspell la acepta: posible sobre-generación de afijos), "ggo" (foreign por Zipf en). De 176 empalmes, muchos tienen sufijos flexivos de 2 letras ("afectar|ar" con donante "transformar", "hor|os" con "manos"): la palabra sí está rota, pero la etiqueta splice vs non_word es dudosa con sufijos cortos `[hipótesis]`. Smoke check, n = 10 prompts, sin revisión humana.
- Tests: casos de cada subtipo, extranjeras, truncation, allowlist, corte en oración, multi vs single token, es y en, τ, y v1 congelado; un test con los diccionarios reales corre solo si están en el cache.

### Piso de falsos positivos en texto limpio (smoke check, no es un resultado de experimento)

`[medido: uv run python scripts/broken_words_floor.py, CPU laptop de Ciro, 2026-11-02; MGSM test es/en, juletxara/mgsm@b2f13d4, 250 preguntas por idioma; tokenizers Qwen/Qwen2.5-1.5B-Instruct@989aa79 y GSAI-ML/LLaDA-8B-Instruct@08b83a6; n = 1 corrida, sin revisar por un humano]`. Palabras rotas (marcadas) por 100 palabras puntuadas (entre paréntesis, por 100 multi-token):

| Scorer | es, Qwen2.5 | es, LLaDA | en, Qwen2.5 | en, LLaDA |
|---|---|---|---|---|
| v1 (léxico es) | 0,23 (0,65) | 0,23 (0,42) | 1,98 (37,95) | 1,73 (37,32) |
| v2, τ = 1,5 (regla decidida) | 0,13 (0,34) | 0,13 (0,22) | 0,10 (1,44) | 0,10 (1,62) |
| v2, τ = 2,0 (regla decidida) | 0,21 (0,60) | 0,21 (0,38) | 0,17 (2,70) | 0,17 (3,04) |
| v2, τ = 1,5 + excepción de inicio de oración (opt-in) | 0,11 (0,31) | 0,11 (0,20) | 0,06 (1,26) | 0,06 (1,42) |
| v2, τ = 2,0 + excepción (opt-in) | 0,19 (0,57) | 0,19 (0,36) | 0,13 (2,52) | 0,13 (2,84) |

- Palabras: 10.829 (es) y 10.785 (en). Multi-token: 3.520 / 5.505 (es, Qwen2.5 / LLaDA) y 556 / 493 (en). Las palabras marcadas coinciden con los dos tokenizers `[medido]`; que sea porque las palabras marcadas quedan multi-token en ambos es una inferencia `[hipótesis]`. Por 100 multi-token difiere porque el denominador difiere.
- v1 en inglés no tiene sentido (usa el léxico español); se muestra solo como contraste.
- Las cifras de [[2026-11-02-comparison-metrics]] §4 (Hunspell + Zipf < 1,5: 0,19 es / 0,13 en) son de otro texto ("prompts paralelos"); la comparación es solo orientativa. Acá, v2 con τ = 1,5 y la regla decidida da 0,13 / 0,10; 0,11 / 0,06 es con la excepción opt-in.
- Volví a correr el piso después de los arreglos de la revisión (skips nuevos, piezas vacías, regla de deformación): la tabla no cambió `[medido: 2026-11-02]`.
- Qué marca v2 (τ = 1,5, regla decidida) en texto limpio: nombres propios al inicio de oración (Kylar, Kelian, Morisette, Shawnda, Wertz's; v1 tampoco los salta), palabras raras ("caléndulas" Zipf 1,48, "gomón"), dos errores reales del texto de MGSM es ("pertenencen", "que que"), y repeticiones entre oraciones ("Aaron", "Marcia", "Charleston", "Each": "... Aaron. Aaron tiene"), que son las que saca la excepción opt-in. "Kylar" en español sale como splice (donante en la misma pregunta). Con τ = 2,0 se suman más nombres y palabras raras ("camalote", "guardaparque", "resma", "penpals").

### Hallazgos de la revisión (smoke checks, no son resultados de experimento)

Medidos por mí con `uv run python scripts/broken_words_probes.py --spec configs/experiments/h001-smoke.yaml --runs-dir <runs de Ciro>` el 2026-11-02. Ningún humano los revisó.

- **Truncamientos sintéticos** `[medido: cortes sintéticos de palabras de wordfreq de los rangos 2.000-20.000, alfabéticas y de ≥ 7 letras; 600 por idioma barajadas, con el corte en [3, len − 2]; se descartan los cortes que son palabra de algún Hunspell; una semilla (0)]`. Los números coinciden con los de la revisión. El rescate por Zipf esconde muchos truncamientos:

  | Idioma | Cortes evaluados | En léxico, τ = 1,5 | Foreign, τ = 1,5 | En léxico, τ = 2,0 | Foreign, τ = 2,0 |
  |---|---|---|---|---|---|
  | es | 397 | 198 | 7 | 124 | 3 |
  | en | 410 | 151 | 31 | 102 | 21 |

  - Ejemplos rescatados como palabra con τ = 1,5: "encontra" (Zipf 2,92), "perdi" (3,45), "summa" (2,82).
  - Ejemplos rescatados como foreign por el Zipf del otro idioma: "volun", "socie" y "defe" en inglés; "interac" en español. La revisión además encontró "positi" como foreign en inglés.
  - Es una cota del problema sobre cortes al azar, no sobre errores reales de modelos `[hipótesis]`. La regla (rescate por Zipf, clase foreign) la decide un humano.
- **Enclíticos** `[medido: tokenizers Qwen2.5 y LLaDA, frases armadas a mano]`:
  - "Explícalo" sale non_word: no está en Hunspell y su Zipf es 1,34.
  - "Pónganselo" sale splice, con donante "dámelo" y palabra prefijo "pónganse".
  - "Dámelo", "Cuéntamelo" y "dímelo" pasan por Zipf.
  - Son falsos positivos de una forma válida del español.
- **Piezas de texto vacío** `[medido]`:
  - en MGSM (es y en, los dos tokenizers) y en las 6 corridas de h001-smoke no hay ninguna palabra multi-token solo por una pieza vacía (0 de 10.829 / 10.785 palabras de MGSM; 0 de 1.483 a 2.013 por corrida de h001-smoke);
  - h001-smoke no tiene corridas de LLaDA;
  - el caso existe con el tokenizer de LLaDA en "¡Ya!" (piezas ['', 'Ya']): v1 la cuenta multi-token y v2 no.
- **h001-smoke después de los arreglos** (τ = 1,5): las tasas de palabras rotas no cambiaron. En Fast-dLLM v2 1.5B pasaron 1-3 empalmes a non_word por celda, por la regla de deformación. Ninguna palabra cayó en los skips nuevos.

### Qué falta (para la puerta)

- Etiquetas humanas: ~100 marcadas + 400-800 no marcadas multi-token + 100 doble etiquetadas por idioma (02-metrics §5). El sheet inglés existe (`bench.py export-annotation --metric broken_words@2 --lang en`), pero todavía no hay salidas inglesas de modelos.
- Afinar τ en un split de desarrollo y congelarlo.
- Contraste pareado (paired.csv) para v2: no implementado.
