---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [meta, glossary]
stage: both
related: ["[[ref-dllm-resumen]]", "[[ref-extension-fastdllm]]", "[[conventions]]"]
---

# Glosario

Definiciones basadas en [[ref-dllm-resumen]] (notas de lectura sobre LLaDA y Fast-dLLM, no cotejadas con los papers originales) y [[ref-extension-fastdllm]] (marco actual). Entre paréntesis, la ubicación en el documento fuente. Los nombres de las reglas de agrupamiento siguen [[ADR-0001-planner-naming]] (provisional).

## Modelo y generación

**dLLM (masked diffusion language model).** Modelo que parte de una secuencia de L posiciones todas en `[MASK]` y la completa en varios pasos, en lugar de generar un token por vez de izquierda a derecha. Orden libre y varias posiciones por paso. ([[ref-dllm-resumen]], §1.2, p. 2)

**Masked diffusion.** El proceso de ruido enmascara cada token de forma independiente con probabilidad t; el modelo se entrena a predecir los tokens enmascarados. La pérdida contiene un término por posición, así que el modelo nunca aprende una probabilidad conjunta sobre varias posiciones. ([[ref-dllm-resumen]], §2.2, p. 4)

**Denoising step (paso de denoising).** Un ciclo de forward pass, selección y commit. Un paso puede costar uno o varios forward passes según el método. ([[ref-dllm-resumen]], Glosario, p. 12)

**Forward pass.** Una pasada completa del modelo sobre la entrada. Es la unidad honesta de cómputo. ([[ref-dllm-resumen]], Glosario, p. 12)

**NFE (number of function evaluations).** Cantidad de forward passes del modelo para generar una respuesta. Ver [[nfe]]. Hay que distinguir el NFE nominal (pasos configurados) del NFE real (forwards efectivamente ejecutados), y con cache, forwards completos de parciales. (reportado por [[ref-main-idea]] citando a Shah et al. 2026, sin cotejar: "256 pasos" nominales ocultan entre 128 y 513 forward passes reales)

**Commit.** Fijar la predicción de una posición en el texto. En LLaDA, Fast-dLLM y Dream es irreversible. ([[ref-dllm-resumen]], §2.4, p. 6)

**Confianza.** Probabilidad que el modelo asigna a su token más probable en una posición. ([[ref-dllm-resumen]], Glosario, p. 13)

## Planner y sus reglas

**Planner.** La regla que decide qué posiciones revelar en cada paso. No tiene parámetros, no se entrena y es código de inferencia. Ver [[planner]]. ([[ref-dllm-resumen]], §1.2, p. 2)

**Count rule.** Parte del planner que decide cuántas posiciones revelar en un paso: `top-k`, `threshold` o `factor`. Ver [[count-rule]].

**Grouping rule.** Parte del planner que decide cómo se tratan las piezas de una misma palabra: `co-reveal`, `one-per-word`, `word-serial`, `word-gated`, `random-paced`. Ver [[grouping-rule]].

**Top-k.** Count rule de LLaDA: se revelan las k posiciones de mayor confianza, con k = L/N fijo. ([[ref-dllm-resumen]], §2.4, p. 5)

**Umbral τ (threshold).** Count rule de Fast-dLLM: se revelan todas las posiciones del bloque cuya confianza supera τ (0,9 por defecto); si ninguna lo supera, se revela solo la más confiable. ([[ref-dllm-resumen]], §3.4, p. 8)

**Factor.** Variante de Fast-dLLM que elige cuántas posiciones revelar a partir de la condición del teorema del umbral, en lugar de un τ fijo. Los experimentos principales de Fast-dLLM usan el umbral. ([[ref-dllm-resumen]], §3.4, p. 8) Los detalles de la variante no están en nuestros documentos: `[hipótesis]` hasta leer el paper (Wu et al., 2025a, arXiv:2505.22618).

**Bloque.** Segmento de posiciones que se completa entero antes de pasar al siguiente. Fast-dLLM usa 32 por defecto. ([[ref-dllm-resumen]], §3.2, p. 7)

**Semi-autoregresivo.** Decodificación por bloques: difusión con orden libre dentro del bloque y orden estricto de izquierda a derecha entre bloques. Las posiciones fuera del bloque actual reciben confianza -inf y no pueden elegirse. ([[ref-dllm-resumen]], §2.4, p. 5)

## Cache

**KV cache.** Keys y values de posiciones ya procesadas, guardados para no recalcularlos. En un modelo autoregresivo es exacto por la atención causal; LLaDA no lo tiene por su atención bidireccional. ([[ref-dllm-resumen]], §3.1, p. 6)

**KV cache aproximado.** Técnica de Fast-dLLM: tratar los keys y values del prompt, de los bloques terminados (y del sufijo enmascarado) como si no cambiaran mientras dura un bloque. Es aproximado porque con atención bidireccional sí cambian; según [[ref-dllm-resumen]] (§3.2, p. 7) los autores de Fast-dLLM midieron similitud coseno cercana a 1 (no cotejado con el paper). Se renueva con un forward completo al pasar de bloque. ([[ref-dllm-resumen]], §3.3, p. 7)

**PrefixCache.** Guarda keys y values del prompt y de los bloques terminados; en cada paso el forward se calcula sobre el bloque actual y todo lo que sigue. ([[ref-dllm-resumen]], §3.3, p. 7)

**DualCache.** Guarda además los del sufijo enmascarado; en cada paso el forward se calcula solo sobre el bloque actual. ([[ref-dllm-resumen]], §3.3, p. 7)

## Tokenización

**Fertility.** Cantidad media de tokens (piezas) que el tokenizador gasta por palabra. Un idioma de alta fertility parte más palabras en varias piezas. Ver [[fertility]]. ([[ref-main-idea]], §2.2, Tabla 1, p. 2)

## Error de paralelismo

**Marginal vs conjunta.** En un paso, el modelo produce una distribución marginal p(x_i | c) por posición. Revelar varias posiciones en el mismo paso equivale a muestrear (o tomar el argmax) del producto de marginales, no de la conjunta p(x_i, x_j | c). Coinciden solo si las posiciones son condicionalmente independientes dado el contexto. ([[ref-dllm-resumen]], §1.3, p. 3)

**Co-revelar.** Revelar en el mismo paso posiciones correlacionadas, por ejemplo varias piezas de una palabra. Según [[ref-dllm-resumen]] (§1.3, p. 3) es donde puede aparecer el error marginal-vs-conjunta; cuánto ocurre en la práctica no está medido. Ejemplo ilustrativo: in|creí|blemente vs in|medi|atamente, donde elegir cada pieza por separado podría mezclar raíz y sufijo de palabras distintas.

**Contrafactual.** Protocolo diagnóstico: cada vez que la política está por co-revelar k posiciones correlacionadas, se registra qué texto resulta al revelarlas juntas y cuál al serializarlas desde el mismo estado. La diferencia sería el costo de co-revelar en ese contexto; según el protocolo propuesto cuesta k-1 forward passes adicionales por grupo. Es un diagnóstico, no el objetivo del proyecto, y todavía no está implementado ni corrido. ([[ref-main-idea]], §2.1, p. 2; [[ref-extension-fastdllm]], §1, p. 1)

## Reglas de agrupamiento (grouping rules)

Nombres según [[ADR-0001-planner-naming]]. Descripciones tomadas de [[ref-extension-fastdllm]], §3, p. 2.

**`co-reveal`.** Las piezas de una palabra pueden revelarse en el mismo paso. Con top-k: las k de mayor confianza, agrupando piezas contiguas. Con threshold: umbral por posición tal como lo define Fast-dLLM; es el baseline.

**`one-per-word`.** A lo sumo una pieza por palabra en cada paso, en cualquier orden. Con threshold: de las piezas de una palabra que superan τ, solo la más confiable.

**`word-serial`.** Las piezas de una palabra se revelan de a una y de izquierda a derecha: una pieza es elegible solo si la anterior de su palabra ya está revelada.

**`word-gated`.** (Candidata propia.) Decide por grupo: si todas las piezas del grupo superan un umbral de grupo τ_g, se revelan juntas; si no, se serializan. Para pares de palabras contiguas, el criterio es la información mutua precomputada.

**`random-paced`.** Placebo / control: mismo ritmo de tokens por paso que `word-serial` pero con agrupamiento aleatorio. Separa el efecto de respetar las palabras del de ir más despacio. La definición bajo régimen de umbral está abierta (ver [[open-questions]]).

## Evaluación

**Frontera de Pareto.** Curva calidad contra forward passes reales, una por planner, obtenida barriendo τ (o k). Se compara sobre una vertical, a igual cómputo; un planner gana si su curva queda por encima de las demás en todo el rango, y es robusto si su forma se mantiene entre condiciones. ([[ref-extension-fastdllm]], §5, p. 3)
