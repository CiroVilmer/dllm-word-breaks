---
type: decision
status: provisional
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, naming, planner]
stage: both
supersedes: ""
related: ["[[planner]]", "[[count-rule]]", "[[grouping-rule]]", "[[ref-extension-fastdllm]]", "[[ref-main-idea]]", "[[ref-factibilidad]]"]
---

# ADR-0001: Nombres de los planners (count rule x grouping rule)

> Estado `provisional`: "vale por ahora". El equipo tiene que confirmarlo; hasta entonces es la convención vigente. Al confirmarlo, se crea un ADR nuevo con `supersedes`, o se pasa a `accepted` con un comentario explícito de las cuatro personas.

## Contexto

Los documentos previos del proyecto ([[ref-main-idea]], [[ref-factibilidad]]) llamaban a las políticas con letras (A, B, C, D) y a las preguntas con C1-C3. Las letras tienen dos problemas: no dicen qué hace cada política, y no son consistentes entre documentos (en `factibilidad`, D es un placebo; en `extension_fastdllm`, D es la política adaptativa propia). Además, el marco actual ([[ref-extension-fastdllm]]) separa dos decisiones distintas: cuántas posiciones se revelan por paso y cómo se tratan las piezas de una palabra.

## Opciones consideradas

1. **Mantener las letras A/B/C/D.** Compacto y ya conocido por el grupo, pero ambiguo y con colisión de significados entre documentos.
2. **Un nombre por política combinada** (por ejemplo "LLaDA-WordSerial"). Explícito, pero mezcla las dos decisiones y multiplica nombres.
3. **Planner = count rule x grouping rule**, con nombres descriptivos en inglés. Separa las dos decisiones, se mapea directo a código (`TopK`, `Threshold`, `CoReveal`, `WordSerial`) y deja la grilla de comparación explícita.

## Decisión

Opción 3. Un planner es un par (count rule, grouping rule). No se usan las letras A/B/C/D ni los rótulos C1-C3 en ninguna nota nueva ni en el código.

**Count rule** (cuántas posiciones por paso):

| Nombre | Descripción |
|--------|-------------|
| `top-k` | LLaDA: k = L/N fijo. |
| `threshold` | Fast-dLLM: se revelan todas las posiciones con confianza > τ, al menos una. |
| `factor` | Variante de Fast-dLLM (detalle por verificar en el paper). |

**Grouping rule** (cómo se tratan las piezas de una palabra):

| Nombre | Descripción |
|--------|-------------|
| `co-reveal` | Las piezas de una palabra pueden revelarse juntas. |
| `one-per-word` | A lo sumo una pieza por palabra y por paso, en cualquier orden. |
| `word-serial` | Piezas de izquierda a derecha; una pieza es elegible solo si la anterior de su palabra ya está revelada. |
| `word-gated` | (Propia, candidata.) Si todas las piezas del grupo superan τ_g, se revelan juntas; si no, se serializan. |
| `random-paced` | Placebo: mismo ritmo de tokens por paso que `word-serial`, agrupamiento aleatorio. |

Identificadores en código: snake_case / PascalCase en inglés (`TopK`, `Threshold`, `CoReveal`, `WordSerial`).

### Tabla de traducción (letra vieja a nombre nuevo)

Fuente: [[ref-main-idea]] (§2.3, p. 2-3) y [[ref-extension-fastdllm]] (§3, p. 2). Esta tabla es para leer los documentos viejos, no para propagar las letras.

| Letra vieja | Descripción en el documento viejo | Nombre nuevo |
|-------------|-----------------------------------|--------------|
| A | co-revela | `co-reveal` |
| B | separa sin imponer orden (a lo sumo una pieza por palabra y paso) | `one-per-word` |
| C | serializa en orden | `word-serial` |
| D (extension_fastdllm) | adaptativa, decide por grupo | `word-gated` |
| D (factibilidad) | placebo: agrupado aleatorio al mismo ritmo | `random-paced` |

### Inconsistencias señaladas

- En [[ref-main-idea]] y [[ref-extension-fastdllm]], la política B hace además de control ("revela al mismo ritmo que C pero sin respetar el orden interno"). En [[ref-factibilidad]] el control es un placebo aparte (D). En ADR-0001 los dos roles quedan separados: `one-per-word` es una política más y `random-paced` es el placebo. `[hipótesis]`: es la lectura más razonable, pero el equipo debe confirmarla.
- La definición exacta de `random-paced` bajo régimen de umbral está abierta (ver [[open-questions]]).

### Mapeo de planners publicados a familias: NO VERIFICADO

[[ref-main-idea]] agrupa los planners publicados así: PARD, LSP y CLAD revelan juntas las posiciones adyacentes; CoDiLA y DC-Leap las serializan; DUS, DAWN y DAPD las separan. Ese mapeo fue armado por el grupo y **no está verificado contra los papers originales**. No se afirma como hecho en ninguna nota hasta que cada paper se haya revisado (ver [[open-questions]]). Tampoco está dicho cómo se relaciona esa clasificación con las `grouping rules` de esta tabla: según [[ref-main-idea]] (§2.3, p. 3), DAWN, DAPD y CLAD estiman la dependencia entre posiciones cualesquiera a partir de la atención, no sobre piezas de palabra; no verificado contra los papers.

## Consecuencias

- Toda nota, issue, PR y config usa estos nombres.
- Las grillas de experimentos se describen como count rule x grouping rule.
- Los documentos viejos quedan como `superseded` en lo que respecta a nombres; se leen con la tabla de arriba.
- Si el equipo cambia algún nombre, se renombra con un ADR nuevo y se actualizan glosario y conceptos.

## Estado

`provisional`, 2026-10-17.
