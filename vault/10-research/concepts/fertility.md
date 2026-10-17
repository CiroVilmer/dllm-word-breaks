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

Cantidad media de tokens (piezas) que el tokenizador gasta por palabra. Un idioma de alta fertility parte más palabras en varias piezas, y por eso aparecen más grupos intra-palabra correlacionados. `[source]` ([[ref-main-idea]], §2.2, p. 2)

## Mediciones citadas

Medidas por el grupo sobre FLORES-200 devtest (1012 oraciones paralelas, unas 22.000 palabras alfabéticas por idioma; tokens mapeados a palabras con offsets de caracteres). `[source]` ([[ref-main-idea]], §2.2, Tabla 1, p. 2). Es un dato interno: **hay que re-medirlo por nuestra cuenta** con el pipeline propio.

| Tokenizador | Idioma | Fertility | Palabras con 2 o más piezas | Tokens que pertenecen a ellas |
|-------------|--------|-----------|-----------------------------|-------------------------------|
| LLaDA-8B | inglés | 1,073 | 5,4 % | 11,9 % |
| LLaDA-8B | español | 1,771 | 49,1 % | 71,2 % |
| Dream-7B | inglés | 1,080 | 5,9 % | 12,9 % |
| Dream-7B | español | 1,461 | 33,4 % | 54,4 % |

(Valores verificados visualmente en la Tabla 1 del PDF; la extracción de texto del PDF desordena las columnas.)

## Para qué sirve

- Con el tokenizador de LLaDA, el 49,1 % de las palabras del español se parte en más de una pieza, contra el 5,4 % del inglés, que es donde se validaron las políticas publicadas. `[source]` ([[ref-extension-fastdllm]], §1, p. 1)
- LLaDA y Dream difieren en fertility sobre el mismo texto en español (1,771 vs 1,461): permite variar la variable de interés con el idioma fijo. `[source]` ([[ref-main-idea]], §2.2, p. 2)
- La fertility mide la oportunidad de agrupar mal, no el costo: no dice cuántas veces agrupar mal cambia el texto. `[source]` ([[ref-main-idea]], Limitaciones, p. 3)
- Bajo umbral, la métrica justa entre idiomas es palabras por forward pass, no tokens por forward pass. `[source]` ([[ref-extension-fastdllm]], §5, p. 3)
