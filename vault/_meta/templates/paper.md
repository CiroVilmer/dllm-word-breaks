---
type: paper
status: draft
created: {{date}}
updated: {{date}}
author: # ciro | baltasar | lorenzo | franco
written_by: # human | claude-code | codex | cursor | other
tags: [paper]
stage: # 1 | 2 | both
source: ""        # URL o referencia completa (entre comillas si contiene ":")
arxiv_id: ""
verified_against_pdf: false   # true solo si cotejaste cada dato de la sección "Verificación"
related: []
---

# {{title}}

## Referencia

Autores, año, venue. arXiv / URL. PDF local (si lo hay): `[[nombre.pdf]]`.

## Mecanismo

Qué hace el método, en pocas líneas. Cómo decide qué revelar (count rule) y cómo trata las piezas de una palabra (grouping rule). Citar sección: (§X).

## Cómputo (nominal vs real)

- Pasos/NFE nominales que reporta:
- Forward passes reales (¿los cuenta? ¿cómo?):
- Cache usado (ninguno / PrefixCache / DualCache / otro):
- Métrica de velocidad (NFE, tokens/s de reloj, FLOPs) y hardware:

## Modelos y benchmarks (¿idioma?)

| Modelo | Benchmark | Idioma | Tabla / sección |
|--------|-----------|--------|-----------------|
|        |           |        |                 |

## Resultados clave

Cada afirmación con su etiqueta `[source]` y ubicación (Tabla X, §Y, p. Z).

## Relevancia para nuestro proyecto

Qué familia de grouping rule representa (marcar `[hypothesis]` si no está verificado), qué baseline aporta, qué podemos reutilizar. Enlazar conceptos: [[planner]], [[count-rule]], [[grouping-rule]].

## Verificación (qué se cotejó contra el PDF)

- [ ] Mecanismo descrito
- [ ] Números de resultados
- [ ] Benchmarks e idiomas
- [ ] Qué mide la velocidad reportada

Fecha de verificación y quién verificó:
