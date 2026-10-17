---
type: concept
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [tokenizer, fertility]
stage: both
related: ["[[grouping-rule]]", "[[planner]]", "[[ref-main-idea]]"]
---

# Fertility

## Definición

Cantidad media de tokens (piezas) que el tokenizador gasta por palabra. Un idioma de alta fertility parte más palabras en varias piezas, y por eso aparecen más grupos intra-palabra, que [[ref-main-idea]] asume correlacionados (no medido). `[fuente]` ([[ref-main-idea]], §2.2, p. 2)

## Mediciones citadas

[[ref-main-idea]] reporta haberlas medido sobre FLORES-200 devtest (1012 oraciones paralelas, unas 22.000 palabras alfabéticas por idioma; tokens mapeados a palabras con offsets de caracteres). `[fuente]` ([[ref-main-idea]], §2.2, Tabla 1, p. 2). Es un dato interno reportado por ese documento; este repo todavía no tiene pipeline de tokenización ni las re-midió: **hay que re-medirlas por nuestra cuenta** con el pipeline propio.

| Tokenizador | Idioma | Fertility | Palabras con 2 o más piezas | Tokens que pertenecen a ellas |
|-------------|--------|-----------|-----------------------------|-------------------------------|
| LLaDA-8B | inglés | 1,073 | 5,4 % | 11,9 % |
| LLaDA-8B | español | 1,771 | 49,1 % | 71,2 % |
| Dream-7B | inglés | 1,080 | 5,9 % | 12,9 % |
| Dream-7B | español | 1,461 | 33,4 % | 54,4 % |

(Valores verificados visualmente en la Tabla 1 del PDF; la extracción de texto del PDF desordena las columnas.)

## Para qué sirve

- Reportado por [[ref-extension-fastdllm]] (§1, p. 1), con las cifras de [[ref-main-idea]] sin re-medir: con el tokenizador de LLaDA, el 49,1 % de las palabras del español se parte en más de una pieza, contra el 5,4 % del inglés. Ese borrador agrega que el inglés es donde se validaron las políticas publicadas; es afirmación del grupo, no verificada por nosotros. `[fuente]`
- Según las cifras reportadas, LLaDA y Dream difieren en fertility sobre el mismo texto en español (1,771 vs 1,461): permitiría variar la variable de interés con el idioma fijo. `[fuente]` ([[ref-main-idea]], §2.2, p. 2)
- La fertility mide la oportunidad de agrupar mal, no el costo: no dice cuántas veces agrupar mal cambia el texto. `[fuente]` ([[ref-main-idea]], Limitaciones, p. 3)
- El borrador propone que, bajo umbral, la métrica justa entre idiomas sea palabras por forward pass y no tokens por forward pass. `[fuente]` ([[ref-extension-fastdllm]], §5, p. 3)
