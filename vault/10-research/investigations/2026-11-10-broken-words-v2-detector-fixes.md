---
type: research
status: draft
created: 2026-11-10
updated: 2026-11-10
author: ciro
written_by: claude-code
tags: [research, metrics, broken-words, detector, audit]
stage: 1
related: ["[[2026-11-02-broken-words-v2]]"]
---

# Arreglos del detector de `broken_words@2` tras la auditoria del piloto

> Nota de "research before doing" (ADR-0004). **Ningun humano la reviso.** Fuentes: el codigo de `src/dllm_planners/metrics/broken_words_v2.py` (leido el 2026-11-10) y la auditoria de las salidas reales del piloto del 2026-11-09 (juicio de un agente, **no** etiquetas humanas). Los ejemplos de abajo vienen de esa auditoria. No se busco literatura: son reglas del detector, no un metodo nuevo.

## Problemas encontrados `[fuente: auditoria 2026-11-09, juicio de agente]`

1. **Duplicados a traves de huecos.** `dup_raw = w.norm == prev.norm` compara palabras consecutivas del `\p{L}+` sin mirar lo que hay entre ambas: "minutos + 20 minutos", "x = 110 - 10\n2x", `\frac{...} = \frac` cuentan como duplicado.
2. **Terceros idiomas y escrituras.** `classify` solo prueba el otro idioma de es/en como `foreign`. Palabras persas, cirilicas, coreanas, CJK, etc. caen en `non_word` o `splice`.
3. **Markup.** `chunk_skip` no conoce HTML: `<li>...<li>` produce "li li" duplicado.

## Decisiones (todas `[hipótesis]` hasta que un humano las revise)

- **Duplicado = adyacente.** El hueco entre las dos palabras solo puede tener espacios/saltos de linea y puntuacion de oracion o clausula (`. , ; : ! ? … ¿ ¡ - — –`) y comillas/parentesis (`« » " ' ( ) [ ] “ ” ‘ ’ „`). La regla de v2 ya cuenta "each. Each" como duplicado (`dup_sentence_start`), asi que el punto no puede romper el par. Digitos, operadores (`= + * / < >`), llaves, backslash, `_`, `*`, backticks: rompen el par. Costo: un "**de** de" con markdown deja de contar (perdida de recall, rara).
- **Escritura no latina.** Una palabra con alguna letra que no es latina (nombre Unicode sin `LATIN`, salvo ª º y U+FFFD) recibe `skip = "other_script"` y entra en `EXCLUDED`: no cuenta en `n_words` ni como rota, y no forma pares de duplicado. Se informa `n_other_script` en la fila de muestra. Efecto colateral aceptado: letras griegas de matematicas (π, θ) tambien se excluyen.
- **Tercer idioma en escritura latina** (p. ej. suajili "kwa"): **no** se detecta. Haria falta un lexicon por palabra de un tercer idioma (wordfreq/Hunspell) y decidir cuales; adivinar da falsos positivos. Limitacion conocida, documentada en el docstring.
- **Markup.** Palabras dentro de una etiqueta HTML/XML (`</?[A-Za-z]...>`), comentario HTML, bloque de codigo con ``` o codigo en linea con backticks: `skip = "markup"` (siguen en el denominador, no se chequean, como los digitos). Limitacion: "x<y and z>w" se lee como etiqueta.
- **Version.** `WORDS_STAMP` pasa de `letters+nlcut` a `letters+nlcut+det2`; todos los lectores comparan contra la constante y rechazan filas viejas o sin sello. Hay que re-scorear (`bench.py score --metric broken_words@2`).

## Preguntas abiertas

- Si el guion y el punto deben permitirse en el hueco del duplicado (hoy si). Se revisa con anotacion humana (tabla 36).
