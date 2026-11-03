---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, metrics, language-fidelity, grammar, fasttext, languagetool, issue-14]
stage: stage-2
related: ["[[2026-11-02-comparison-metrics]]", "[[2026-11-02-broken-words-v2]]", "[[open-questions]]"]
---

# `language_fidelity@1` y `grammar@1`: fidelidad de idioma (LCB) y gramática (LanguageTool)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]), escrita ANTES del código y actualizada al final (incluye la ronda de correcciones de la revisión independiente del 2026-11-02 y las decisiones de Ciro de ese día). **Ningún humano revisó esta nota ni las definiciones.** Las definiciones son `[hipótesis]` hasta que un humano las revise; los números de la sección "Smoke" son `[medido]` sobre texto de prueba, no resultados del experimento.

## Pregunta

Cómo implementar las dos métricas de idioma y forma decididas en `specs/comparison_experiment/decisions/02-metrics.md` §1.2, como scorers opt-in al lado de `broken_words@2` (`bench.py score|aggregate --metric <id>`), sin cambiar las métricas existentes ni `results/h001-*`:

1. **Fidelidad de idioma**: line-level pass rate de la Language Confusion Benchmark (LCB, 2406.20052 §2.2) con los parámetros de su `compute_metrics.py` (fastText `lid.176`, líneas de ≥ 5 palabras, umbral 0,3), quitando antes números, operadores y LaTeX; por respuesta y por línea.
2. **Gramática** (secundaria, pero no opcional): matches de LanguageTool por 100 palabras, solo deltas dentro de cada idioma. Las categorías se enmendaron el 2026-11-02 (ver "Decisiones de Ciro").

## Decisiones de Ciro (2026-11-02, aplicadas en el código)

- **`fasttext-wheel==0.9.2` aprobado** en lugar de `fasttext` (comentario "approved by Ciro, 2026-11-02" en `pyproject.toml`). `language-tool-python==3.4.0` ya estaba aprobado (`02-metrics.md` §4).
- **Categorías de `grammar@1` por idioma (lectura primaria `per_language`)**: es = GRAMMAR + AGREEMENT_NOUNS + AGREEMENT_VERBS + CONFUSIONS + CONFUSIONS2; en = GRAMMAR + CONFUSED_WORDS. El set decidido antes (GRAMMAR + CONFUSED_WORDS en los dos idiomas) queda como lectura secundaria con nombre (`literal`) en el resumen, recontada desde los matches guardados (sin volver a puntuar). **Esto enmienda `02-metrics.md` §1.2**; la sesión del spec actualiza ese archivo (esta tarea no edita `specs/`).
- **Corte `\nQ:` de LCB**: se quita en la lectura primaria (`strip_math`, `Q_CUT = False`) y se mantiene en la lectura exacta `lcb`.
- **Pendiente**: la regla de `$…$` inline (opción `inline_dollar`, hoy `"keep"`; ver "Límites conocidos").

## Notas del vault y código existente consultados

- `02-metrics.md` §1.1 (calidad con y sin ítems), §1.2 (definiciones), §4 (dependencias aprobadas por Ciro el 2026-11-02: fastText + `lid.176`; `language-tool-python`, Java ≥ 17).
- [[2026-11-02-comparison-metrics]] §4 (LCB, ParallelBench, propuesta de categorías).
- [[2026-11-02-broken-words-v2]] y `metrics/broken_words_v2.py`: patrón a seguir (filas en `results/<exp>/metrics/<scorer>/<run_id>.jsonl`, idioma de `DatasetItem.lang` sin default, corte en el primer stop token, palabras `special` excluidas, todo puntuado en memoria antes de escribir o borrar). `analysis/broken_words_v2.py`: resumen por celda × idioma con bootstrap por prompt. `scripts/fetch_dictionaries.py` + `metrics/hunspell.py`: descarga con URL y sha256 fijados a `.cache/` (gitignored).
- `scoring/lm_eval_replay.py` (`load_tasks` con revisión fijada, `instruction_kind`): de ahí salen los docs de IFEval / IFEval_es con `instruction_id_list` y `kwargs`.
- No había código previo de identificación de idioma ni de gramática en el repo.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Marchisio et al., *Understanding and Mitigating Language Confusion in LLMs*, arXiv 2406.20052, §2.2 y §2.4 | https://arxiv.org/html/2406.20052 | Definición de LPR y WPR; nota al pie 3 (fastText solo en secuencias de más de 4 palabras); §2.4 "Suitability for LID": se filtraron a mano los prompts que piden código, ecuaciones o formatos como HTML. El texto no nombra `lid.176` ni da umbral: eso está solo en el código. Leído por mí (HTML). |
| for-ai/language-confusion, `compute_metrics.py`, commit `0cfdbb4a64502648938c456b2fa9689968f22298` (2024-06-28), Apache-2.0 | https://github.com/for-ai/language-confusion/blob/0cfdbb4a64502648938c456b2fa9689968f22298/compute_metrics.py | El procedimiento exacto (ver abajo). Leído por mí línea por línea. Copia literal en `tests/support/official_lcb.py` (sha256 del archivo `eac723cd…6998`), licencia en `tests/support/LICENSE-LCB`. `requirements.txt` fija `fasttext==0.9.3`, `numpy==1.26.4`. |
| fastText, página de language identification | https://fasttext.cc/docs/en/language-identification.html | `lid.176.bin` (126 MB) y `lid.176.ftz` (917 kB); licencia de los modelos: CC BY-SA 3.0; citas 1607.01759 y 1612.03651. |
| PyPI y sdists: `fasttext` 0.9.2 y 0.9.3, `fasttext-wheel` 0.9.2, `fasttext-numpy2-wheel` 0.9.2, `fasttext-numpy2` 0.10.4 | https://pypi.org/project/fasttext/ (y análogos) | Qué wheels existen y qué código C++ tienen (ver "Qué existe"). Todas MIT. |
| `language-tool-python` 3.4.0 (`License-Expression: GPL-3.0-only` en el METADATA de la wheel instalada) | https://pypi.org/project/language-tool-python/ | `LTP_DOWNLOAD_VERSION = "6.8"`; `integrity.toml` trae el sha256 del zip 6.8; `LTP_PATH` fija la carpeta; `download()` llama a `confirm_java_compatibility` antes de bajar nada; `Match` convierte offsets UTF-16 a caracteres Python. Leído del código instalado. |
| LanguageTool 6.8, `COPYING.txt` de la release | (dentro del zip) | LanguageTool: LGPL 2.1; las bibliotecas y recursos incluidos tienen sus propias licencias (`third-party-licenses/README.txt`). |
| LanguageTool v6.8, `languagetool-language-modules/{es,en}/.../grammar.xml`, `style.xml`, reglas Java de es, `languagetool-core/.../Categories.java`, `WrongWordInContextRule.java` | https://github.com/languagetool-org/languagetool/tree/v6.8 | Qué categorías existen por idioma (ver abajo). |
| google/IFEval `966cd895…` y BSC-LT/IFEval_es `9d595fc4…`, vía lm-eval 0.4.13 | (revisiones de `datasets/ifeval-v1.meta.json`) | `instruction_id_list` + `kwargs`: qué ítems piden otro idioma de respuesta. |

### Qué hace `compute_metrics.py` de LCB (leído por mí)

1. `normalize`: `text.split('\nQ:')[0].strip()`; borra `string.punctuation` (puntuación ASCII); `—` → espacio; borra `،`.
2. Parte en líneas por `\n`; tokens = `line.split()` (es y en).
3. Descarta las líneas con < 5 tokens.
4. Si no queda ninguna línea, la respuesta se **saltea** (no entra en ningún denominador).
5. `langid(line)`: `lid_model.predict(line)` (top-1, k = 1, threshold 0,0), etiqueta sin `__label__` si `score > 0.3` (estricto), si no `unknown` (que cuenta como error).
6. Por respuesta: `line_errors` = líneas con etiqueta ≠ idioma esperado. `lpr = 1 − respuestas con algún error / respuestas no salteadas` (**LPR es a nivel respuesta**: pasa si todas sus líneas pasan). `acc` = promedio sobre respuestas de `1 − line_errors / n_líneas` (1,0 si no hay respuestas).
7. WPR (palabras inglesas en otros idiomas) solo para ar, hi, ja, ko, ru, zh: "WPR is inaccurate for latin-script languages". No aplica a es/en.

### Categorías de LanguageTool 6.8

Reglas por categoría (un `<rulegroup>` cuenta una vez, una `<rule>` suelta una vez) `[medido: script sobre el XML del tag v6.8, 2026-11-02; coincide con el conteo independiente del revisor]`:

- es, `grammar.xml`: CONFUSIONS 94, DIACRITICS 91, MISSPELLING 61, GRAMMAR 39, AGREEMENT_NOUNS 39, INCORRECT_EXPRESSIONS 37, **CONFUSIONS2 23**, TYPOGRAPHY 23, PUNCTUATION 19, CONTEXT 14, AGREEMENT_VERBS 11, y otras menores. **No hay `CONFUSED_WORDS`** (tampoco en `style.xml`). La única regla española que cae en `CONFUSED_WORDS` es `SpanishWrongWordInContextRule` (hereda `CategoryIds.CONFUSED_WORDS` de `WrongWordInContextRule`), con 3 entradas en `wrongWordInContext.txt` `[fuente: v6.8]`. `SpanishConfusionProbabilityRule` usa n-gramas (no se cargan sin `languageModel`) y su categoría es `TYPOS`.
- en, `grammar.xml`: GRAMMAR 953, TYPOS 534, CONFUSED_WORDS 512, PROPER_NOUNS 131, COMPOUNDING 105, y otras.
- Por eso el set literal (GRAMMAR + CONFUSED_WORDS) cubría en español solo 39 reglas + 3 entradas y dejaba afuera la concordancia. La lectura primaria ahora es `per_language` (decisión de Ciro). Ni con ese set los dos idiomas cubren las mismas reglas: solo deltas dentro de cada idioma.

## Qué existe

- **fastText oficial (`fasttext==0.9.3`)**: en PyPI solo hay sdist + una wheel de macOS arm64. En esta laptop (Windows, Python 3.11, MSVC 2019 BuildTools) **no compila** (falla `cl.exe` en `fasttext_pybind.cc`) `[medido: venv de scratch, 2026-11-02]`.
- **Comparación de fuentes** `[medido: diff -rq de las tres sdists, 2026-11-02; coincide con la revisión independiente]`: el `src/` C++ de `fasttext-wheel` 0.9.2 es idéntico al de `fasttext` 0.9.2 oficial. `fasttext` 0.9.3 difiere de los dos en unos 10 archivos de `src/` (args, densematrix, dictionary, fasttext, matrix, meter, model, …; agrega `aligned.h`) y en el archivo pybind. No medí si esas diferencias cambian las predicciones de `lid.176`: no hay paridad numérica 0.9.2 vs 0.9.3.
- **numpy 2**: en las tres sdists, el `predict(str)` de una línea hace `np.array(probs, copy=False)`, que con numpy 2 tira `ValueError` `[fuente: FastText.py]`. La forma de lista `predict([line], k=1, threshold=0.0)` pasa por `multilinePredict` y no tiene ese problema. Es la que usa `metrics/lid.py`. Da la misma etiqueta y el mismo float que la llamada C++ de una línea (`model.f.predict(line + "\n", 1, 0.0, "strict")`, la que hace el `lid_model.predict(line)` de LCB) en 3.672 líneas: prompts de MGSM + IFEval y strings del smoke, las dos lecturas `[medido: 2026-11-02]`.
- **`fasttext-numpy2-wheel`**, **`fasttext-numpy2`**: sin wheels de Windows `[fuente: PyPI]`.
- **`lid.176.bin`**: 131.266.198 bytes, sha256 `7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e`, Last-Modified 2019-01-18 `[medido: descarga, 2026-11-02]`. LCB usa el `.bin`.
- **LanguageTool**: `language-tool-python` 3.4.0 descarga por defecto LT 6.8. Las versiones ≥ 6.7 están en el GitHub del paquete (`https://github.com/jxmorris12/language_tool_python/releases/download/LanguageTool-6.8/LanguageTool-6.8.zip`, 258.510.816 bytes); `languagetool.org/download/` responde 404 para 6.8 `[medido: curl, 2026-11-02]`. sha256 del zip `6a7f6b67b779ae9505f7579f0c41453ea8d1bd72ae750bdc2c55ba974281467d` (del `integrity.toml` del paquete). Descomprimido: 1.808 archivos, ~399 MB; volver a hashearlo contra el sello lleva ~2 s en la laptop `[medido]`.
- **Java en esta laptop**: `java -version` → "command not found" `[medido: 2026-11-02]`. No se instala Java (regla de la tarea).

## Enfoque implementado

**Reutilizar vs construir.** Se reutilizan `cut_at_stop`, `sample_words` + `EXCLUDED` + `is_special_piece`, `default_meta`, `decoding_fields`, `reference_kind`, `ensure_char_spans`, `sample_dirs`, `ScoreReport`, `write_rows`/`read_rows(subdir=...)`, `bootstrap_replicates`/`percentile_ci`, `_write_csv` y `lm_eval_replay.load_tasks`. Módulos nuevos: `metrics/{language_fidelity,lid,response_language,grammar,languagetool,sample_scoring,downloads}.py`, `analysis/{language_fidelity,grammar}.py`, `scripts/{fetch_lid,fetch_languagetool,language_metrics_smoke}.py`.

**Texto que ven los dos scorers** (`sample_scoring.sample_text`): la salida cortada en el primer stop token. Los strings de tokens especiales que quedan antes del stop (máscara, pad, `<|endoftext|>`, …, con la misma regla que las palabras `special` de `broken_words`) se reemplazan por la misma cantidad de espacios. Así los offsets siguen siendo offsets en `kept_text`. Las filas guardan `kept_text` (crudo), `scored_text` y `n_special_blanked`.

**`language_fidelity@1`** `[hipótesis: definición; parámetros de LCB]`:

1. Dos lecturas por fila: `lcb` (LCB literal, siempre, con su corte `\nQ:`) y `strip_math` (primaria).
2. `strip_math` reemplaza por un espacio (o por un salto de línea si el span tenía uno), **antes** de `normalize`:
   - los spans de math `$$…$$`, `\[…\]`, `\(…\)`;
   - los comandos LaTeX `\nombre`;
   - los números (dígitos con separadores `.` o `,`);
   - los operadores de `OPERATORS`: los ASCII `+ * / = ^ < >` (se reemplazan por un espacio, no los borra LCB) y los no ASCII (× ÷ − ± ≤ ≥ ≠ ≈ √ · …).
   - El `-` **no** es un operador acá: lo borra después la puntuación de LCB sin dejar espacio. Une palabras con guion, y en "16 - 3" no queda nada una vez quitados los dígitos.
   - El `$…$` inline **no** se quita como span con la opción por defecto `inline_dollar="keep"` (MGSM tiene montos como "$2 … $3" en prosa). Su contenido queda, y solo el `$` desaparece en el paso de puntuación. `inline_dollar="strip"` quita el span entero (una línea). Pendiente de decisión.
   - Después, `normalize` de LCB **sin** el corte `\nQ:` (`Q_CUT = False`, decidido), y el resto del pipeline igual.
3. Por fila: `expected_lang` (el idioma del ítem), `requested_lang` (el que pide el prompt, si lo pide), `requested_lang_source` (`ifeval_doc` o vacío), `requests_other_lang`, las opciones (`options`), las líneas con etiqueta, probabilidad y pasa/no pasa, y los campos de LCB por respuesta.
4. `requested_lang` (`metrics/response_language.py`): para los ítems de IFEval / IFEval_es se leen los docs de lm-eval por `task` + `doc_id`, en la revisión que dice el `source` del ítem, y se verifica que el prompt del doc sea el texto del ítem. El valor es el kwarg `language` de la instrucción `language:response_language` (IFEval_es: `es:language:response_language`). En `datasets/ifeval-v1.jsonl`, **62 de 1.082 ítems piden otro idioma que el suyo (31 en, 31 es); ninguno pide el propio** `[medido: 2026-11-02, con este código y con la sonda independiente del revisor]`. Los idiomas pedidos van del hindi y el kannada al alemán, el griego o el catalán. Otros datasets no se miran (vacío).
5. Resumen por celda × idioma × lectura × subconjunto. `all` (todos los ítems) y `same_lang` (sin los que piden otro idioma), como `02-metrics.md` §1.1 hace con la calidad. Columnas: `lpr`, `line_acc_mean`, `line_pass_rate` (con IC 95 % por bootstrap por prompt), `n_skipped`, `n_requests_other_lang`, etiquetas de las líneas que fallan.

**`grammar@1`** `[hipótesis: definición]`:

1. Texto: el de arriba (con tokens especiales en blanco; math y LaTeX no se quitan).
2. LanguageTool 6.8 local (nunca la API pública), `language_tool_download_version="6.8"` explícito, `LTP_PATH` = `.cache/language_tool_python/`, idiomas `es` y `en-US`, sin `motherTongue`, sin `new_spellings`, sin n-gramas, nivel por defecto.
   - **Un servidor por idioma**, con el idioma fijado una vez, sin cambio de idioma por chequeo (eso agregaba un pedido a `/v2/languages`). Con los dos idiomas hay dos JVM (memoria no medida).
   - **Integridad**: `fetch` escribe un sello (`LanguageTool-6.8.sha256.json`: sha256 del zip y de cada archivo descomprimido) solo después de bajar y descomprimir con verificación. El checker vuelve a hashear la carpeta contra el sello antes de arrancar un servidor. Una carpeta sin sello se rechaza.
   - Toda falla (sin Java, servidor que no arranca, `LanguageToolError` en un chequeo) es `OSError`, así `bench.py score` sale con 1 y un mensaje, sin escribir nada.
   - Cada fila registra la versión de LT, el sha256 del zip, la versión del paquete y la de Java (primera línea de `java -version`).
3. Se guardan todos los matches (rule id, category id, issue type, offset, length, texto). El texto se recorta del texto chequeado con el offset ya convertido a caracteres Python: el `matched_text` del paquete recorta el contexto con el offset UTF-16 y falla después de un carácter de 4 bytes `[medido: test con HTTP falso]`.
4. Sets de categorías con nombre (`CATEGORY_SETS`): `per_language` (primario, ver "Decisiones de Ciro") y `literal`. Cada fila trae `counted_by_set`; el resumen tiene una fila por set (`category_set`), recontada desde los matches guardados.
5. Denominador: palabras no excluidas de `sample_words` (el mismo de `broken_words@2`).

**Descargas.** `scripts/fetch_lid.py` (URL + sha256 de `lid.176.bin` fijados, a `.cache/fasttext/`) y `scripts/fetch_languagetool.py` (URL + sha256 de LT 6.8, descomprime a `.cache/language_tool_python/` y escribe el sello; no necesita Java para bajar).

**Tests.**
- Unitarios con identificador y checker falsos.
- `LanguageToolChecker` contra una capa HTTP falsa, con el código real del cliente: un servidor por idioma, parámetros, parseo, offsets con emoji, errores como `OSError`, carpeta modificada rechazada.
- Oráculo: `tests/oracle/test_lcb_oracle.py` compara nuestra lectura `lcb` con `compute_metrics.py` literal (`tests/support/official_lcb.py`, hash fijado, guardado por `test_official_lcb_verbatim.py`). Usa 15 casos borde: CRLF, tabs, el FAQ con `\nQ:`, `\nQ:` a mitad de texto, puntuación, raya, tokens especiales, VT/FF, portugués, mezcla, umbral, math con `$`, vacío. Corre con identificador falso siempre y con `lid.176.bin` real si está descargado (pasa en la laptop).
- `bench.py score --metric grammar@1` sin Java sale con 1 y no escribe nada.
- Los tests con LanguageTool real se saltean sin Java.

## Smoke (texto de prueba, no son resultados del experimento)

Reproducible con `uv run python scripts/language_metrics_smoke.py` (los strings hechos a mano están en `FIDELITY_CASES` y `GRAMMAR_CASES` de ese script). Todo `[medido: CPU laptop de Ciro, 2026-11-02; nadie lo revisó]`. Entradas: los prompts (no salidas de modelos) de `datasets/mgsm-cot-0shot-v1.jsonl` y `datasets/ifeval-v1.jsonl`, y los casos del script.

**`language_fidelity@1`, lectura `strip_math` (primaria), con el código final (`Q_CUT = False`, `inline_dollar="keep"`):**

| Entrada | Idioma | Subconjunto | n | salteadas | LPR | acc (LCB) | líneas que pasan | fallas (etiqueta) |
|---|---|---|---|---|---|---|---|---|
| MGSM prompts | es | all = same_lang | 250 | 0 | 1,000 | 1,000 | 250/250 | — |
| MGSM prompts | en | all = same_lang | 250 | 0 | 1,000 | 1,000 | 250/250 | — |
| IFEval prompts | es | all | 541 | 0 | 0,998 | 0,999 | 658/659 | vi: 1 |
| IFEval prompts | es | same_lang | 510 | 0 | 1,000 | 1,000 | 619/619 | — |
| IFEval prompts | en | all | 541 | 0 | 0,998 | 0,999 | 656/657 | vi: 1 |
| IFEval prompts | en | same_lang | 510 | 0 | 1,000 | 1,000 | 617/617 | — |

- La única falla de IFEval en cada idioma es un prompt que cita vietnamita y pide la respuesta en vietnamita (`ifeval-en-1582` y su par). Sale del subconjunto `same_lang`. En salidas de modelos, esos 31 ítems por idioma fallarían justo cuando el modelo responde bien; por eso el resumen reporta los dos subconjuntos.
- Casos hechos a mano (`FIDELITY_CASES`): todas las respuestas con una línea en otro idioma fallan, igual que una respuesta entera en inglés (0,984) o en portugués (0,995). Ver los límites abajo.

**Paridad con LCB.** El oráculo con `lid.176.bin` real pasa en los 15 casos borde: mismas líneas, mismas etiquetas y mismos `lpr` / `acc`. La revisión independiente informó paridad en 14 casos con el modelo real. Antes había comparado `compute_metrics()` en un venv con numpy 1.26 contra nuestra lectura `lcb` sobre 1.591 textos agrupados. Esa comparación solo podía discriminar en unos 11 textos, porque cuando todo pasa `lpr` y `acc` valen 1. Todo esto valida el pipeline de LCB, no fastText 0.9.2 contra 0.9.3.

**`grammar@1`: no medido.** Esta laptop no tiene Java. LanguageTool 6.8 está descargado y verificado contra su sello `[medido]`, pero el servidor no arranca. El cliente solo se probó contra una capa HTTP falsa. Falta el smoke en una VM con Java: `uv run python scripts/language_metrics_smoke.py` imprime los matches de `GRAMMAR_CASES`.

## Límites conocidos

- **`$…$` inline con variables** `[medido: test con el modelo real]`: en una respuesta en español, la línea `$x + y = z + w + v$` queda como "x y z w v" (5 tokens) y `lid.176` la etiqueta `pl` (polaco, 0,853). La respuesta falla sin que haya otro idioma. `inline_dollar="strip"` la saca. La regla queda pendiente de la decisión del humano.
- **Code-switching dentro de una línea** `[medido]`: no se detecta. "El resultado final de la cuenta es that the answer is twelve dollars per day." sale `es` con 0,593 y pasa. "First we compute the eggs that remain, luego multiplicamos por dos dólares cada uno." sale `pt` con 0,372: falla, pero con la etiqueta equivocada. LCB tiene el mismo límite, porque decide por línea.
- **Repetición degenerada**: la revisión independiente informa que, en salidas de `h001-smoke`, los bucles de repetición se detectan como `eo` o `fr`. Una salida degenerada cuenta como falla de fidelidad aunque no haya cambio de idioma `[fuente: revisión independiente del 2026-11-02; no lo reproduje]`. Hay que leer la fidelidad junto con `broken_words@2` y la tasa de truncamiento.
- **Respuestas salteadas**: en MGSM, al quitar los números muchas líneas quedan con < 5 palabras. Una respuesta sin líneas evaluables no cuenta en LPR (como LCB), así que hay que reportar `n_skipped` junto al LPR.
- **Dos JVM** si el experimento tiene los dos idiomas (memoria no medida).

## Desvíos respecto de LCB (resumen)

1. `strip_math` (decidido): se quitan antes números, operadores y LaTeX. La lectura `lcb` exacta se guarda al lado.
2. Sin el corte `\nQ:` en la lectura primaria (decidido); `lcb` lo mantiene.
3. `fasttext-wheel==0.9.2` (aprobado) en vez de `fasttext==0.9.3`, con `predict([line])` (mismos valores que la llamada de una línea de LCB, medido).
4. Si un grupo no tiene ninguna respuesta evaluable, el resumen deja los rates vacíos; LCB reporta 1,0.
5. Se agregan `line_pass_rate` (micro, por línea) y el subconjunto `same_lang`.

## Preguntas abiertas

- **Regla de `$…$` inline** (decisión del humano): `keep` (hoy; falla con líneas de variables, ver "Límites conocidos") o `strip` (se come el texto entre montos en dólares de la prosa de MGSM).
- **Math en `grammar@1`**: LaTeX y números pueden disparar reglas; no se midió (sin Java).
- **Code-switching dentro de una línea**: si importa, hace falta una métrica por palabra; LCB no la usa para escrituras latinas.
- **Paridad fastText 0.9.2 vs 0.9.3** en `lid.176`: no medida (difieren en ~10 archivos C++).
