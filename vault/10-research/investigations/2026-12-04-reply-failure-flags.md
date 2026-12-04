---
type: research
status: draft
created: 2026-12-04
updated: 2026-12-04
author: franco
written_by: claude-code
tags: [engineering, personas, demo, metrics, failures]
related: ["[[2026-12-04-s004-demo-replay]]", "[[2026-12-04-s004-demo-run]]", "[[2026-11-02-broken-words-v2]]", "[[2026-11-02-language-fidelity-grammar]]"]
---

# Marcas automáticas de fallas en las respuestas de las personas

> **Sin revisión humana.** Diseño: `specs/engineering_project/2026-12-04-reply-failures-design.md` (aprobado por Franco el 2026-12-04, opción A: detectores automáticos).

## Pregunta

Franco quiere contar y anotar de forma sistemática las fallas de todas las respuestas grabadas en s004 (282 en 4 sesiones) para la demo del 12/12.

## Qué existe (repo)

- `metrics/broken_words_v2.py` (`broken_words@2`, detector det2): `score_sample(result, manifest, lang=...)` marca por palabra `duplicate`, `splice`, `non_word`. Trabaja sobre un `result.json` de traza, así que sirve igual para las trazas del chat store. Sin validar contra anotación humana [fuente: docstring del módulo].
- `metrics/language_fidelity.py` (`language_fidelity@1`, chequeo de líneas de LCB con fastText lid.176) [fuente: docstring del módulo, Marchisio et al. 2406.20052 §2.2 según el módulo; no lo releí].
- Recursos: `scripts/fetch_dictionaries.py` y `scripts/fetch_lid.py`, con sha256.
- `grammar@1` (LanguageTool) existe pero pide Java >= 17: lo dejé afuera.

## Reusar vs construir

- Reusar, solo importando (sin editar código de investigación): `broken_words@2` y `language_fidelity@1`.
- Construir en `agents/failures.py` (ingeniería): `limit` (stopped_by), `empty`, `loop` (6 palabras 3 veces) y `persona_echo` (40 caracteres en común con la respuesta anterior). Umbrales provisorios, decisión de Claude.

## Resultado en s004 [medido: failures.json de cada sesión en runs/s004/persona-sessions/]

| Sesión | marcadas | limit | broken_word | loop | wrong_language | persona_echo |
|---|---|---|---|---|---|---|
| smoke (τ 0,9, 128) | 7 / 8 | 7 | 2 | 0 | 0 | 0 de 8 |
| τ 0,9, 256 | 63 / 93 | 44 | 33 | 6 | 8 | 15 de 95 |
| τ 0,7, 256 | 71 / 90 | 53 | 54 | 10 | 7 | 14 de 91 |
| τ 0,9, 512 | 56 / 91 | 10 | 38 | 18 | 7 | 10 de 93 |

## Limitaciones vistas al leer las marcas (sin conteo)

- Falsos positivos de `broken_word`: términos técnicos fuera del diccionario («tupla» en es-programacion).
- `loop` marca repeticiones legítimas (el problema de Monty Hall repite «probability of the car being behind»).
- `wrong_language` marca la persona en-language, que pide frases en español a propósito.
- `persona_echo` no ve la persona que continúa el texto del modelo sin copiarlo (el caso de la smoke, es-estudiante).
- Ningún detector ve errores de contenido.

## Resaltado en el texto (2026-12-04)

`failures.json` guarda, por respuesta, el texto revisado (`text`: el de la traza antes del token de fin) y las posiciones de cada marca: `start`/`end` de cada palabra rota (las de `broken_words@2`), `spans` de cada aparición del bucle, de cada línea en otro idioma (cada línea se vuelve a pasar sola por `language_fidelity.score_text`; una fórmula matemática que cruza líneas puede hacer que no coincida con el veredicto de la respuesta entera) y del tramo copiado por la persona. En las 4 sesiones, las 170 posiciones de palabras y tramos de la de tope 512 caen sobre el texto esperado `[medido: 0 desalineadas]`. La web solo corta el texto en esos tramos y los pinta (`web/src/lib/personas/failures.ts`, `HighlightedText`); `?vista=completa` muestra la conversación entera sin animación.

## Preguntas abiertas

- ¿Validar con una planilla humana (opción C) antes de citar porcentajes en la presentación?
