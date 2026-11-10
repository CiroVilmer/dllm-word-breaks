---
type: research
status: draft
created: 2026-11-10
updated: 2026-11-10
author: ciro
written_by: claude-code
tags: [research, metric, table37, broken-words, word-break, decision]
stage: both
related: ["[[2026-11-08-launch-readiness]]", "[[2026-11-02-broken-words-v2]]"]
---

# Métrica primaria de la tabla 37: word breaks (non_word + splice)

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). Sin revisión humana.

## Decisión (Ciro, 2026-11-10)

Tras el piloto del checkpoint 0 (`results/comparison-final/checkpoint-0/RESULT.md`, `results/cp0-pilot-*/`), la métrica primaria de decisión pasa de "todos los subtipos de `broken_words@2`" a **word breaks = non_word + splice** por 100 palabras puntuadas, con el mismo pooling (MGSM + FLORES+ + IFEval), bootstrap (10.000, seed 0, pares es/en juntos, estratos por benchmark), regla de etiqueta y margen 1. Los duplicados se reportan aparte (repetition y loop-sample rate). Los items de IFEval que piden responder en otro idioma se excluyen de la métrica.

Motivo `[hipótesis: juicio del agente auditor, sin revisión humana]`: non_word + splice dio es − en ≈ +7 a +8 por 100 palabras en los tres benchmarks; los duplicados los empujan pocas muestras en loop y oscilan entre −10,8 y +11,3.

## Qué existe (repo)

- `analysis/table37.py` calcula el contraste sobre `bw_broken` (`CONTRAST_STATS["broken_per_100"]`). Las filas de `items.csv` ya traen `bw_non_word`, `bw_splice`, `bw_duplicate`, `bw_words` [fuente: `analysis/items.py`, leído].
- Subtipos exclusivos con precedencia duplicate > splice > non_word [fuente: `metrics/broken_words_v2.py`, `subtype`, leído], así que non_word + splice nunca incluye un duplicado.
- `ifeval_has_language_instr` ya se guarda por fila, desde los instruction ids del doc de lm-eval (`language:response_language`, `es:language:response_language`) [fuente: `scoring/quality.py`]. Los jsonl de `datasets/` no guardan instruction ids (solo `doc_id` y `source`). `metrics/response_language.py` documenta que 62 de 1.082 items de IFEval piden otro idioma y ninguno pide el propio `[medido: 2026-11-02, por ese código]`, así que el flag equivale a "pide otro idioma".
- `summary.csv` de `bench.py` no tiene score de tarea; el score por celda sale de `items.csv` `quality_primary`.
- `git_info()` usaba `git status --porcelain`, que cuenta archivos sin trackear; `scripts/fetch_literature.py` no tenía argparse.

## Qué se construye (reuso)

Todo sobre el código existente: columna derivada `bw_word_break` en `table37._prepare`, stat nuevo `word_break_per_100` en `CONTRAST_STATS`, `--metric word_break|all` (default `word_break`), exclusión por par usando el flag, salidas descriptivas (repetition, loop-sample rate) y un subcomando `scores`. Sin dependencias nuevas.

- **Loop-sample rate**: share de muestras con duplicados >= 15% de sus palabras puntuadas, calculado solo desde las filas. Una "corrida de >= 4 palabras idénticas" necesitaría el texto, que las filas no tienen. `[hipótesis]`: el 15% es una convención, no está calibrado.
- **Sello del detector**: `table37.ACCEPTED_BW_SCORER` (hoy `broken_words@2`) se compara con `bw_scorer` de las filas.

## Preguntas abiertas

- Calibrar el corte del 15% con las muestras del piloto (no hecho).
- Si el nuevo detector cambia el sello solo en las filas del scorer (`words` stamp) y no en `bw_scorer`, `items.csv` necesita una columna con ese sello para que table37 lo verifique.
