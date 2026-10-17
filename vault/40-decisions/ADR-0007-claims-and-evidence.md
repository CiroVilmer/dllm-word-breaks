---
type: decision
status: accepted
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, epistemics, process]
stage: both
supersedes: ""
related: ["[[conventions]]", "[[open-questions]]", "[[ADR-0004-research-before-doing]]", "[[ADR-0005-agent-instruction-files]]", "[[ref-main-idea]]", "[[fertility]]"]
---

# ADR-0007: Afirmaciones y evidencia

## Contexto

El proyecto existe para medir cosas que hoy solo se plantean como hipótesis (cuánto cuesta co-revelar piezas de una palabra, si el español es más caro de paralelizar, cómo se comportan los planners publicados). Cuatro personas y varios agentes de código escriben notas, docs, PRs y logs en paralelo, y los humanos no alcanzan a revisar todo con detalle. En ese contexto, una expectativa teórica escrita como hecho se copia de nota en nota y termina tratándose como resultado.

La auditoría que acompaña este ADR (2026-10-17) recorrió todos los `.md` del repo y los docstrings de `src/`. Encontró, entre otros, estos patrones (todos corregidos de forma mínima, sin cambiar el significado):

- Una identidad teórica atribuida a Wen et al. (2026) y la tesis de que las piezas de una palabra son "el caso más correlacionado" aparecían como hechos, citadas a una nota de lectura (`ref-dllm-resumen` §1.3) que no dice eso; la formulación fuerte está en [[ref-main-idea]] (p. 1), que a su vez cita el paper sin que lo hayamos cotejado.
- Cifras de fertility (49,1 %, 5,4 %, 1,771, 1,461) descritas como "medidas por el grupo" cuando este repo todavía no tiene pipeline de tokenización: son reportadas por [[ref-main-idea]] y [[fertility]] ya pedía re-medirlas.
- Lecturas o conjeturas de los borradores (el umbral "traslada" el costo a forward passes; el ranking "puede cambiar" de régimen; el marcador BPE detecta la frontera de palabra sin costo) etiquetadas como `[fuente]` cuando los propios documentos las plantean como supuestos a medir.
- Cifras de papers de segunda mano (Shah et al., Gloaguen et al.) redactadas como resultados establecidos.

Las notas ya usaban etiquetas `[source]` / `[observed]` / `[hypothesis]`, pero `[source]` se aplicaba también a lo que un documento solo conjetura, casi todo lo marcado así era de segunda mano (documentos internos, no los papers) y ninguna regla pedía marcar qué había revisado un humano.

## Opciones consideradas

1. **Sin regla nueva**; confiar en el criterio de cada persona y agente. No evita el patrón descrito arriba.
2. **Regla larga con taxonomía fina de niveles de evidencia.** Más precisa, pero cara de aplicar y de leer en cada sesión ([[ADR-0005-agent-instruction-files]] pide mantener `AGENTS.md` corto).
3. **Tres categorías y pocas reglas operativas**, en `AGENTS.md` y `conventions.md`, con un vocabulario único.

## Decisión

Opción 3. Toda afirmación factual en docs de código, notas del vault, PRs, logs y respuestas es exactamente una de:

| Canónico | Marca en las notas (español) | Significa |
|----------|------------------------------|-----------|
| measured | `[medido: experimento o run]` | Lo medimos nosotros; se enlaza el experimento o run. |
| sourced | `[fuente: paper §x p.y]` | Lo dice un paper o documento que leyó quien escribe, con sección o página; nunca de memoria ni de segunda mano. |
| hypothesis | `[hipótesis]` | Expectativa, teoría o inferencia no verificada, redactada como tal. |

Reglas operativas (texto completo en `AGENTS.md`, sección "Claims and evidence", y en [[conventions]]):

- Una hipótesis o expectativa sin probar nunca se presenta como hecho.
- Los números de papers o de documentos viejos son "reportados por X", no resultados nuestros, hasta reproducirlos. Un dato leído en un documento interno es fuente de ese documento, no del paper que este cita.
- Ante la duda, se dice y se agrega a [[open-questions]]; "no sé" es una respuesta aceptable.
- Los agentes señalan en su respuesta, PR o log qué conclusiones ningún humano revisó; los humanos las revisan antes de que pasen a decisiones o al paper.
- Los resultados propios se reportan con n, condiciones y qué los refutaría.
- Equivalencia con el vocabulario anterior: `[source]` pasa a `[fuente]`, `[observed]` a `[medido]`, `[hypothesis]` a `[hipótesis]`.
- La plantilla de PR incluye un checkbox para esto, y las skills `research-first` y `session-wrapup` lo citan.

## Consecuencias

- Las notas distinguen lo que dice un documento de lo que sabemos; es más verboso, a propósito.
- Mover una afirmación de `[hipótesis]` a `[medido]` exige un experimento enlazado; eso empuja a escribir las notas de `30-experiments/`.
- Los ADR `accepted` siguen sin editarse. Excepción única: en la auditoría que acompaña este ADR, el responsable del proyecto autorizó correcciones de redacción (que bajan una afirmación a su estatus real, sin cambiar ninguna decisión) sobre ADR-0002, 0003, 0004 y 0005. No es una excepción permanente.
- No hay forma automática de verificar el cumplimiento (no es algo que un linter pueda hacer cumplir); depende de la revisión en el PR.
- Queda pendiente verificar contra los papers originales lo que sigue marcado como reportado o hipótesis (ver [[open-questions]]).

## Estado

`accepted`, 2026-10-17. `[hipótesis]` Que esta regla reduzca las afirmaciones sin sustento no está medido.
