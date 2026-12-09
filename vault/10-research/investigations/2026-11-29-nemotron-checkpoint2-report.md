---
type: research
status: draft
created: 2026-11-29
updated: 2026-11-29
author: ciro
written_by: claude-code
tags: [research, nemotron, report, checkpoint-2, language-curve]
stage: 2
related: ["[[2026-11-28-nemotron-checkpoint1-report]]", "[[2026-11-26-nemotron-language-curve-design]]", "[[2026-11-28-ciro-nemotron-worker-launch]]"]
---

# Reporte en PDF del experimento B de Nemotron (checkpoint 2)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribe ANTES de tocar código.

## Pregunta

Cómo armar el PDF en español del experimento B (curva de MGSM en 9 idiomas más es/en, Nemotron AR y PARD, `l2r: skip`), con el mismo esquema que el del checkpoint 1.

## Notas del vault y código existente consultados

- [[2026-11-28-nemotron-checkpoint1-report]]: el reporte del checkpoint 1 (`reports/experiment_2_nemotron/checkpoint_1/`): pdfkit, ayudantes de la historia, cuadros con los dos idiomas lado a lado.
- [[2026-11-26-nemotron-language-curve-design]] §5 y §7: los niveles de datos (2: de, es, fr, ja, zh; 1: ru, th; 0: bn, sw, te), las figuras B1-B3 y las predicciones P4-P5 (las leen los humanos).
- `results/nemotron/checkpoint-2/RESULT.md` (worker, sin revisión humana). Dos observaciones del worker:
  - las salidas en te son muy cortas (NFE medio 54 contra 232-424);
  - en sw el 61,5 % de las salidas AR llega al tope de 512 tokens.
- `scripts/nemotron_report.py`: con los tres `items.csv` (A y B) y las referencias re-puntuadas (`.cache/nemo-cp1-ref/selected/`) escribe T1-T6 y B1-B3 con matplotlib.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Ninguna nueva | - | Reporte sobre salidas ya medidas, con la misma maquinaria que el checkpoint 1. |

## Qué existe

- **Reusar:** `nemotron_report.py` (T1-T6, B1-B3) y `pdfkit.py`.
- **Construir** (`reports/experiment_2_nemotron/checkpoint_2/`):
  - `extras.py`: ítems discordantes de PARD contra AR por idioma, y largo de las salidas por idioma (`n_content`, parada por stop o por tope, salidas sin respuesta extraída) desde `items.csv`;
  - `figures.py`: figura de los largos por idioma;
  - `build_pdf.py` y `README.md`.

## Enfoque elegido

- Los idiomas van ordenados por nivel de datos, como en B1, y es/en salen del checkpoint 1. Se verifica que las filas de Nemotron del reporte con referencias coincidan con el reporte de registro del worker.
- Los cuadros ponen AR, PARD y PARD − AR lado a lado por idioma. La velocidad y las palabras rotas van en un cuadro cada una.
- Las observaciones de te y sw se cuantifican con los largos de las salidas `[medido]`. La causa queda abierta `[hipótesis]`: no se investiga en este reporte.
- Las predicciones P4 y P5 no se leen: se dan los números que las alimentan.

## Preguntas abiertas

- ¿Por qué Nemotron corta tan pronto en te? Puede ser el modelo, el prompt nativo o cómo se arma el prompt. Sin medir.
- La métrica de palabras rotas en te usa solo Hunspell: el 44-47 por 100 palabras puede ser un artefacto del léxico `[hipótesis]`.
- El extractor `final_answer` no está validado en ningún idioma, tampoco con números en otras escrituras.
