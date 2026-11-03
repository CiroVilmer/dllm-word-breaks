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

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]), escrita ANTES del código y actualizada al final. **Ningún humano revisó esta nota ni las definiciones.** Las definiciones son `[hipótesis]` hasta que un humano las revise; los números de la sección "Smoke" son `[medido]` sobre texto de prueba, no resultados del experimento.

## Pregunta

Cómo implementar las dos métricas de idioma y forma decididas en `specs/comparison_experiment/decisions/02-metrics.md` §1.2, como scorers opt-in al lado de `broken_words@2` (`bench.py score|aggregate --metric <id>`), sin cambiar las métricas existentes ni `results/h001-*`:

1. **Fidelidad de idioma**: line-level pass rate de la Language Confusion Benchmark (LCB, 2406.20052 §2.2) con los parámetros de su `compute_metrics.py` (fastText `lid.176`, líneas de ≥ 5 palabras, umbral 0,3), quitando antes números, operadores y LaTeX; por respuesta y por línea.
2. **Gramática** (secundaria, pero no opcional según la última decisión): matches de LanguageTool de las categorías GRAMMAR + CONFUSED_WORDS cada 100 palabras, solo deltas dentro de cada idioma.

## Notas del vault y código existente consultados

- `02-metrics.md` §1.2 (definiciones), §4 (dependencias aprobadas por Ciro el 2026-11-02: fastText + `lid.176`; `language-tool-python`, Java ≥ 17).
- [[2026-11-02-comparison-metrics]] §4 (LCB, ParallelBench, propuesta de categorías).
- [[2026-11-02-broken-words-v2]] y `metrics/broken_words_v2.py`: patrón a seguir (filas en `results/<exp>/metrics/<scorer>/<run_id>.jsonl`, idioma de `DatasetItem.lang` sin default, corte en el primer stop token, todo puntuado en memoria antes de escribir o borrar). `analysis/broken_words_v2.py`: resumen por celda × idioma con bootstrap por prompt (`bootstrap_replicates`, `percentile_ci`). `scripts/fetch_dictionaries.py` + `metrics/hunspell.py`: patrón de descarga con URL y sha256 fijados a `.cache/` (gitignored).
- No hay código previo de identificación de idioma ni de gramática en el repo (búsqueda de `fasttext`, `langid`, `language_tool` en `src/`, `scripts/`, `tests/`).

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Marchisio et al., *Understanding and Mitigating Language Confusion in LLMs*, arXiv 2406.20052, §2.2 y §2.4 | https://arxiv.org/html/2406.20052 | Definición de LPR y WPR; nota al pie 3 (fastText solo en secuencias de más de 4 palabras); §2.4 "Suitability for LID": se filtraron a mano los prompts que piden código, ecuaciones o formatos como HTML. El texto no nombra `lid.176` ni da umbral: eso está solo en el código. Leído por mí (HTML, vía fetch). |
| for-ai/language-confusion, `compute_metrics.py`, commit `0cfdbb4a64502648938c456b2fa9689968f22298` (2024-06-28), Apache-2.0 | https://github.com/for-ai/language-confusion/blob/0cfdbb4a64502648938c456b2fa9689968f22298/compute_metrics.py | El procedimiento exacto (ver abajo). Leído por mí línea por línea. `requirements.txt` fija `fasttext==0.9.3`, `numpy==1.26.4`. |
| fastText, página de language identification | https://fasttext.cc/docs/en/language-identification.html | `lid.176.bin` (126 MB) y `lid.176.ftz` (917 kB); licencia de los modelos: CC BY-SA 3.0; citas 1607.01759 y 1612.03651. |
| PyPI: `fasttext` 0.9.3, `fasttext-wheel` 0.9.2, `fasttext-numpy2-wheel` 0.9.2, `fasttext-numpy2` 0.10.4 | https://pypi.org/project/fasttext/ (y análogos) | Qué wheels existen (ver "Qué existe"). Todas MIT. |
| `language-tool-python` 3.4.0 (PyPI; `License-Expression: GPL-3.0-only` en el METADATA de la wheel instalada) | https://pypi.org/project/language-tool-python/ | `LTP_DOWNLOAD_VERSION = "6.8"`; `integrity.toml` trae el sha256 del zip 6.8; `LTP_PATH` fija la carpeta; `download()` llama a `confirm_java_compatibility` antes de bajar nada. Leído del código instalado en un venv de scratch. |
| LanguageTool 6.8, `COPYING.txt` de la release descargada | (dentro del zip) | LanguageTool: LGPL 2.1; las bibliotecas y recursos incluidos tienen sus propias licencias (`third-party-licenses/README.txt`). |
| LanguageTool v6.8, `languagetool-language-modules/{es,en}/.../grammar.xml`, `style.xml`, reglas Java de es, `languagetool-core/.../Categories.java`, `WrongWordInContextRule.java` | https://github.com/languagetool-org/languagetool/tree/v6.8 | Qué categorías existen por idioma (ver abajo). |

### Qué hace `compute_metrics.py` de LCB (leído por mí)

1. `normalize`: `text.split('\nQ:')[0].strip()`; borra `string.punctuation` (puntuación ASCII); `—` → espacio; borra `،`.
2. Parte en líneas por `\n`; tokens = `line.split()` (es y en).
3. Descarta las líneas con < 5 tokens.
4. Si no queda ninguna línea, la respuesta se **saltea** (no entra en ningún denominador).
5. `langid(line)`: `lid_model.predict(line)` (top-1, k = 1, threshold 0,0), etiqueta sin `__label__` si `score > 0.3` (estricto), si no `unknown` (que cuenta como error).
6. Por respuesta: `line_errors` = líneas con etiqueta ≠ idioma esperado. `lpr = 1 − respuestas con algún error / respuestas no salteadas` (**LPR es a nivel respuesta**: pasa si todas sus líneas pasan). `acc` = promedio sobre respuestas de `1 − line_errors / n_líneas` (1,0 si no hay respuestas).
7. WPR (palabras inglesas en otros idiomas) solo para ar, hi, ja, ko, ru, zh: "WPR is inaccurate for latin-script languages". No aplica a es/en.

### Categorías de LanguageTool 6.8 (leído por mí del código fuente en el tag v6.8)

- Inglés, `grammar.xml`: hay `GRAMMAR` (~953 reglas o grupos) y `CONFUSED_WORDS` (~512) `[fuente: en/grammar.xml v6.8; conteo aproximado con awk, medido]`.
- **Español: no hay categoría `CONFUSED_WORDS` en `grammar.xml` ni en `style.xml`.** Las categorías equivalentes son `CONFUSIONS` (~94), `AGREEMENT_NOUNS` (~39), `AGREEMENT_VERBS` (~11), `DIACRITICS` (~91), `PREPOSITIONS` (~5), entre otras; `GRAMMAR` tiene solo ~39 `[fuente: es/grammar.xml v6.8; conteo aproximado, medido]`. La única regla española que cae en `CONFUSED_WORDS` es `SpanishWrongWordInContextRule` (hereda `CategoryIds.CONFUSED_WORDS` de `WrongWordInContextRule`), con 3 entradas en `wrongWordInContext.txt` `[fuente: v6.8]`. `SpanishConfusionProbabilityRule` usa n-gramas (no se cargan sin `languageModel`) y su categoría es `TYPOS`.
- Consecuencia: el filtro decidido "GRAMMAR + CONFUSED_WORDS" mide cosas muy distintas en es y en; en español deja afuera los errores de concordancia (`AGREEMENT_*`), que son los más esperables en dLLMs `[hipótesis]`. La decisión ya dice "solo deltas dentro de cada idioma", lo que evita comparar niveles entre idiomas, pero la cobertura en español sería baja. **Decisión para el humano** (ver "Preguntas abiertas"). Implementación: el filtro decidido, literal, es el primario; las filas guardan todos los matches con su categoría, así otro mapeo para es se puede agregar sin volver a puntuar.

## Qué existe

- **fastText oficial (`fasttext==0.9.3`)**: en PyPI solo hay sdist + una wheel de macOS arm64. En esta laptop (Windows, Python 3.11, MSVC 2019 BuildTools) **no compila** (falla `cl.exe` en `fasttext_pybind.cc`) `[medido: uv pip install en venv de scratch, 2026-11-02]`. Además, su `predict` de una línea hace `np.array(probs, copy=False)`, que con numpy 2 tira `ValueError` (el código está igual en 0.9.3) `[fuente: FastText.py de la sdist 0.9.3, línea 239]`.
- **`fasttext-wheel==0.9.2`** (MIT): wheels para win_amd64 y manylinux x86_64 de cp311 y cp312. Requiere `pybind11>=2.2`, `setuptools>=0.7.0`, `numpy` (sin cota superior). Con numpy 2.4.6: `predict(str)` tira el mismo `ValueError`; `model.f.predict(line + "\n", 1, 0.0, "strict")` (la llamada C++ que hace `predict` por dentro) funciona y da `(0.99947, '__label__es')` para una frase española `[medido: venv de scratch]`.
- **`fasttext-numpy2-wheel`**, **`fasttext-numpy2`**: sin wheels de Windows (solo Linux/macOS) `[fuente: PyPI]`. No sirven para la laptop.
- **`lid.176.bin`**: 131.266.198 bytes, sha256 `7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e`, Last-Modified 2019-01-18 `[medido: descarga, 2026-11-02]`. `lid.176.ftz`: 938.013 bytes, sha256 `8f3472cf…3e83`. LCB usa el `.bin`.
- **LanguageTool**: `language-tool-python` 3.4.0 descarga por defecto LT 6.8. Las versiones ≥ 6.7 se bajan del GitHub del paquete: `https://github.com/jxmorris12/language_tool_python/releases/download/LanguageTool-6.8/LanguageTool-6.8.zip`, 258.510.816 bytes. `languagetool.org/download/` responde 404 para 6.8 `[medido: curl, 2026-11-02]`. El paquete verifica el sha256 `6a7f6b67b779ae9505f7579f0c41453ea8d1bd72ae750bdc2c55ba974281467d` de su `integrity.toml`. El servidor local arranca con `java -cp languagetool-server.jar org.languagetool.server.HTTPServer`. `download()` exige Java antes de bajar.
- **Java en esta laptop**: `java -version` → "command not found" `[medido: 2026-11-02]`. No se instala Java (regla de la tarea).

## Enfoque elegido

**Reutilizar vs construir.** Se reutiliza: `cut_at_stop`, `sample_words` + `EXCLUDED` (denominador de palabras igual al de `broken_words@2`), `default_meta`, `decoding_fields`, `reference_kind`, `ensure_char_spans`, `sample_dirs`, `ScoreReport`, `write_rows`/`read_rows(subdir=...)`, `bootstrap_replicates`/`percentile_ci`, `_write_csv`. Se construyen dos módulos nuevos (`metrics/language_fidelity.py`, `metrics/grammar.py`), dos de análisis (`analysis/language_fidelity.py`, `analysis/grammar.py`) y dos scripts de descarga.

**Dependencias** (grupo `scoring`): `fasttext-wheel==0.9.2` (en vez del oficial: no compila en Windows y rompe con numpy 2; **necesita confirmación del humano**) y `language-tool-python==3.4.0`. Se llama a fastText solo a través de un wrapper que usa `model.f.predict(line + "\n", 1, 0.0, "strict")`: son exactamente los defaults de `lid_model.predict(line)` de LCB.

**`language_fidelity@1`** `[hipótesis: definición; parámetros de LCB]`:

1. Texto: la salida cortada en el primer stop token.
2. Desvío decidido (no está en LCB): antes de `normalize`, se quitan los spans de math LaTeX (`$…$`, `$$…$$`, `\(…\)`, `\[…\]`), los comandos `\nombre`, los números (dígitos con separadores) y los operadores no ASCII (× ÷ − ± ≤ ≥ ≠ ≈ √ · ∑ …). Los operadores ASCII (+ - * / = ^ < >) y `$ \ { }` ya los borra `string.punctuation` de LCB. El orden importa: sin este paso `\frac{1}{2}` queda como el token `frac12`.
3. Después, el pipeline de LCB tal cual (pasos 1-6 de arriba), incluido el corte en `\nQ:` (un resabio del formato few-shot de LCB; se hereda para ser fiel y se lista como tal).
4. Se guardan las dos lecturas por fila: `strip_math` (primaria, la decidida) y `lcb` (sin el paso 2, exacta a LCB), para medir cuánto cambia el desvío sin volver a puntuar.
5. Por respuesta: `n_lines` (líneas evaluadas), `n_line_errors`, `skipped` (sin líneas evaluadas), `response_pass` (LPR de la respuesta), `line_acc`; por línea: texto normalizado, etiqueta detectada, score, pasa o no.
6. Resumen por celda × idioma × lectura: `lpr` (respuestas que pasan / no salteadas, = LPR de LCB), `line_acc_mean` (= `acc` de LCB, macro sobre respuestas), `line_pass_rate` (líneas que pasan / líneas, micro; nuestro), `n_skipped`, IC 95 % por bootstrap por prompt (el de `analysis/aggregate.py`), y conteo de idiomas detectados en las líneas que fallan.

**`grammar@1`** `[hipótesis: definición]`:

1. Texto: la salida cortada en el primer stop token, sin otro preprocesamiento (la decisión no pide quitar math; ver preguntas abiertas).
2. LanguageTool 6.8 local (nunca la API pública), `language_tool_download_version="6.8"` explícito, `LTP_PATH` = `.cache/language_tool_python/` (solo esa versión adentro), idiomas `es` y `en-US`, sin `motherTongue`, sin `new_spellings`, sin modelo de n-gramas, nivel por defecto (no picky). Se verifica que la carpeta sea `LanguageTool-6.8` y se registra en cada fila la versión de LT, la de `language-tool-python` y el sha256 del zip.
3. Se guardan todos los matches (rule id, category id, issue type, offset, length, texto marcado). Se cuentan los de `COUNTED_CATEGORIES[lang]` = {GRAMMAR, CONFUSED_WORDS} en ambos idiomas (literal a la decisión).
4. Denominador: palabras no excluidas de `sample_words` (el mismo de `broken_words@2`).
5. Resumen por celda × idioma: matches contados cada 100 palabras (razón de sumas) con IC por bootstrap por prompt, y conteo por categoría de todos los matches (JSON en una columna).
6. Determinismo `[hipótesis]`: misma versión de LT, misma configuración y mismo texto → mismos matches. Se verifica en el test de integración (dos chequeos iguales) cuando hay Java.

**Descargas.** `scripts/fetch_lid.py` (URL + sha256 de `lid.176.bin` fijados, a `.cache/fasttext/`) y `scripts/fetch_languagetool.py` (URL + sha256 de LT 6.8, descomprime a `.cache/language_tool_python/`; no necesita Java para bajar).

**Tests.** Unitarios con un identificador falso y un checker falso (sin modelo, sin Java). Integración con el modelo real (skip si no está descargado) y con LanguageTool real (skip si no hay Java ≥ 17 o no está descargado, con el motivo).

## Mediciones previas al código (CPU, scratch, no son resultados del proyecto)

Ver "Qué existe" (compilación, `predict` con numpy 2, tamaños y hashes).

## Smoke (al final; texto de prueba, no son resultados del experimento)

Todo `[medido: CPU laptop de Ciro, 2026-11-02, script de scratch fuera del repo; nadie lo revisó]`. Para reproducir: `language_fidelity.score_text(texto, idioma, FastTextIdentifier(), reading=...)` sobre el campo `text` de cada ítem y sobre las strings de abajo, literales (`
` = salto de línea).

Strings mezcladas, idioma esperado es:
1. `El perro corre muy rápido por el parque cada mañana.
The dog runs very fast in the park every morning.`
2. `Janet has ducks that lay sixteen eggs every single day of the week.`
3. `El resultado final de la cuenta es that the answer is twelve dollars per day.`
4. `O cachorro corre muito rápido pelo parque todas as manhãs.`
5. `Primero calculamos los huevos que quedan cada día en la granja.
Then we multiply the remaining eggs by two dollars each.
Entonces Janet gana dieciocho dólares por día en el mercado.`

Strings mezcladas, idioma esperado en:
1. `The dog runs very fast in the park every morning.
El perro corre muy rápido por el parque cada mañana.`
2. `Primero calculamos los huevos que quedan cada día en la granja.`
3. `First we compute the eggs that remain, luego multiplicamos por dos dólares cada uno.`

Math, es: `Janet tiene 16 - 3 - 4 = 9 huevos
Gana 9 * 2 = 18 dólares
$$rac{18}{2} = 9$$ es la respuesta final del problema`. Entradas: los prompts (no salidas de modelos) de `datasets/mgsm-cot-0shot-v1.jsonl` (250 es + 250 en) y `datasets/ifeval-v1.jsonl` (541 + 541), más 8 strings mezcladas hechas a mano y 1 string de math en español.

**Paridad con LCB.** Comparé `compute_metrics()` del propio repo de LCB (commit `0cfdbb4a`) contra nuestra lectura `lcb`, sobre los mismos 1.591 textos en 7 grupos. LCB corrió en un venv con `numpy==1.26.4` + `fasttext-wheel==0.9.2`, donde el `predict` original funciona. `lpr` y `acc` dan idénticos en los 7 grupos (diferencia < 1e-12). Alcance: cuando todas las respuestas pasan, `lpr` y `acc` valen 1 sin importar cuántas líneas se conserven. Por eso solo unos 11 textos podían mostrar una diferencia: las 8 mezcladas, los 2 ítems de IFEval con vietnamita y el de math. La comparación agrupada tampoco revisa línea por línea. Además, los dos lados usan el mismo binario de `fasttext-wheel`. Esto valida el pipeline de LCB, no fastText 0.9.2 contra 0.9.3.

**`language_fidelity@1`, lectura `strip_math` (primaria):**

| Entrada | Idioma esperado | n | salteadas | LPR | acc (LCB) | líneas que pasan | fallas (etiqueta detectada) |
|---|---|---|---|---|---|---|---|
| MGSM prompts | es | 250 | 0 | 1,000 | 1,000 | 250/250 | — |
| MGSM prompts | en | 250 | 0 | 1,000 | 1,000 | 250/250 | — |
| IFEval prompts | es | 541 | 0 | 0,998 | 0,999 | 658/659 | vi: 1 |
| IFEval prompts | en | 541 | 0 | 0,998 | 0,999 | 656/657 | vi: 1 |
| mezcladas a mano | es | 5 | 0 | 0,200 | 0,433 | 4/8 | en: 3, pt: 1 |
| mezcladas a mano | en | 3 | 0 | 0,000 | 0,167 | 1/4 | es: 2, pt: 1 |

- La falla de IFEval (en ambos idiomas) es un prompt que cita una frase en vietnamita y pide la respuesta "entirely in Vietnamese" (`ifeval-en-1582` y su par): es una propiedad del prompt, no un error del detector.
- Mezcladas: las respuestas con una línea en otro idioma fallan (acc 0,5 o 0,67); una respuesta entera en inglés o en portugués con idioma esperado es falla (inglés 0,984; portugués 0,995).
- **Límite medido**: el code-switching dentro de una línea no se detecta. "El resultado final de la cuenta es that the answer is twelve dollars per day." sale `es` con 0,593 y pasa. "First we compute the eggs that remain, luego multiplicamos por dos dólares cada uno." sale `pt` con 0,372: falla, pero con la etiqueta equivocada. LCB tiene el mismo límite, porque decide por línea.
- Math, 1 string: "Janet tiene 16 - 3 - 4 = 9 huevos / Gana 9 * 2 = 18 dólares / $$\frac{18}{2} = 9$$ es la respuesta…". La lectura `lcb` evalúa 3 líneas y `strip_math` evalúa 1 (las otras dos quedan con < 5 palabras al quitar los números). En este caso las dos lecturas pasan.
- En los prompts limpios, `strip_math` y `lcb` dan el mismo LPR. IFEval tiene 2 líneas menos (en) y 10 menos (es) con `strip_math`.

**`grammar@1`: no medido.** Esta laptop no tiene Java, y la regla de la tarea no deja instalarlo. LanguageTool 6.8 ya está descargado y verificado (sha256 del zip = el del manifiesto del paquete; ~399 MB descomprimido en `.cache/language_tool_python/`) `[medido]`, pero el servidor no puede arrancar. Los 4 tests de integración con LanguageTool real se saltean. Ver el runbook de la VM en el reporte del PR.

## Desvíos respecto de LCB (resumen)

1. `strip_math` (decidido): se quitan antes números, operadores y LaTeX. La lectura `lcb` exacta se guarda al lado.
2. Paquete `fasttext-wheel==0.9.2` en vez de `fasttext==0.9.3`, con la llamada C++ directa (la única forma de usarlo con numpy 2). La paridad del pipeline está medida; la paridad entre las versiones 0.9.2 y 0.9.3 no.
3. Si un grupo no tiene ninguna respuesta evaluable, el resumen deja los rates vacíos; LCB reporta 1,0.
4. Se agrega `line_pass_rate` (micro, por línea). LCB solo tiene `lpr` (por respuesta) y `acc` (macro).

## Preguntas abiertas

- **Categorías de español para `grammar@1`** (decisión del humano): ¿se queda el filtro literal (GRAMMAR + CONFUSED_WORDS, que en es son ~39 reglas + 3 entradas), o se usa un mapeo por idioma, por ejemplo es = {GRAMMAR, AGREEMENT_NOUNS, AGREEMENT_VERBS, CONFUSIONS, PREPOSITIONS}? Las filas guardan todo, así que cambiarlo no exige volver a puntuar.
- **`fasttext-wheel` en vez de `fasttext`** (decisión del humano): misma base C++ 0.9.2 (LCB fija 0.9.3); no se midió paridad numérica 0.9.2 vs 0.9.3.
- **Math en `grammar@1`**: LaTeX y números pueden disparar reglas; GRAMMAR filtra la mayoría `[hipótesis]`; no se midió.
- **IFEval con otro idioma de respuesta** (decisión del humano): algunos prompts piden la respuesta en otro idioma (instrucción `language:response_language` de IFEval). Una regex encuentra al menos 15 en `ifeval-v1.jsonl` (5 en, 10 es; por ejemplo `ifeval-en-1582`, "entirely in Vietnamese") `[medido: regex, no exhaustiva]`. En esos ítems, la fidelidad marcaría como falla una respuesta correcta. Las filas del dataset no traen los `instruction_id_list`, así que hoy no se pueden excluir con exactitud. Propuesta: agregarlos al dataset (desde google/IFEval) y excluir esos ítems de `language_fidelity@1`.
- **Code-switching dentro de una línea**: no se detecta (ver Smoke). Si importa, hay que agregar una métrica por palabra; LCB no la usa para escrituras latinas.
- **Respuestas salteadas**: en MGSM, después de quitar números muchas líneas quedan con < 5 palabras; una respuesta sin líneas evaluables no cuenta en LPR (como LCB). Hay que reportar `n_skipped` junto al LPR.
