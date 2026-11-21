---
type: log
status: active
created: 2026-11-20
updated: 2026-11-20
author: ciro
written_by: claude-code
tags: [log, issue-27, checkpoint-4, planner-vs-model, audit, preregistration]
stage: 2
branch: "cv/docs-audit-checkpoint4"
prompt: "[[2026-11-20-ciro-checkpoint4-prelaunch]]"
related: ["[[2026-11-20-audit-checkpoint4]]", "[[2026-11-18-planner-vs-model-test]]", "[[2026-11-17-professor-audio-planner-vs-model]]", "[[open-questions]]", "[[ADR-0007-claims-and-evidence]]"]
---

# 2026-11-20 Auditoría independiente de checkpoint 4 y revisión de la preregistración

> Archivo: `60-logs/YYYY-MM-DD-<author>-<topic>.md`. Un log por sesión; no se edita el de otra persona.

## Objetivo de la sesión

Auditar checkpoint 4 (issue #27, planner vs modelo) antes de lanzarlo, con una sesión que no participó del diseño: si responde la pregunta, si la potencia alcanza, si está bien planteado, si el código calcula lo preregistrado, y qué dice la literatura. La sesión arrancó de un prompt que pegó Ciro (no está en `70-prompts/`). Después de leer los hallazgos, Ciro pidió aplicar los cambios.

## Qué se hizo

- **Auditoría.** Nota [[2026-11-20-audit-checkpoint4]]: once hallazgos (H1 a H11), veredicto por pregunta, literatura y preguntas abiertas.
- **Recomputación.** `results/planner-vs-model/audit_recompute.py` y `.txt`: un segundo bootstrap que reproduce los números de `existing_data.txt` que se controlaron, más tokens por forward por celda, potencia a 2, 3 y 5 pp, e interacción en log-odds.
- **Literatura.** Texto de 14 PDFs con número de página. Paper nuevo agregado a `literature/`: arXiv 2611.20693.
- **Preregistración.** Revisada antes de cualquier dato; la ronda está en su §13. La §6 ya no asigna una dirección: fija cuatro lecturas y la dirección la decide el equipo.
- **Análisis.** `analysis/checkpoint4.py` y `scripts/checkpoint4.py`: tabla de lectura de FLORES+ (sin dirección), lectura de cada IC contra su umbral, tabla de dosis, Q2 en log-odds y sensibilidad sin pares truncados.
- **Spec del worker.** Dos párrafos en la sección "Checkpoint 4": qué no puede decir RESULT.md, y listar los directorios de corrida.

## Decisiones

- **H1, H2, H3 adoptados (Ciro).** Son los severos: la decisión ignoraba el umbral de relevancia, decidía el benchmark donde PARD menos paraleliza, y el criterio de 2 a 3 pp no es testeable en accuracy.
- **No se suma ningún dataset (Ciro).** Los experimentos están avanzados; la preregistración dice explícito que no puede confirmar ni descartar 2 a 3 pp.
- **H4 adoptado (Ciro).** Que L2R sea el techo es una hipótesis.
- **H5, H9, H10, H11 adoptados.** Ciro dijo que los únicos que no lo convencían eran H6, H7 y H8.
- **La §8 (mecanismo) es exploratoria (Ciro).** No es condición de lanzamiento; lo que encuentre sobre fertilidad se reporta como exploratorio.
- **H6, H7, H8 no adoptados (Ciro).** Suman cómputo o son demasiado puntuales. Quedan como límites en la §11. Nota del agente: H6 no suma cómputo, porque la réplica ya corre.
- **Qué decide.** La dirección no sale sola de un resultado: la decide el equipo con el profesor sobre cuatro lecturas fijadas antes de correr. Es la propuesta del agente a la pregunta de Ciro. Ciro descartó un paso de confirmación aparte.
- **Un solo PR.** Se trabajó en `cv/docs-audit-checkpoint4`, apilada sobre `cv/feat-checkpoint4-worker`, y al final los commits se subieron a `cv/feat-checkpoint4-worker` por fast-forward, para que entren al PR #28 (Ciro dejó la elección al agente). No se mergeó a `main`: el PR toca un contrato compartido (el spec del worker).
- **El script de recomputación va en `results/planner-vs-model/`**, junto al exploratorio, para que los `[medido]` de la nota tengan fuente. Ciro no lo pidió explícito: lo puede sacar.

## Hallazgos

Detalle y evidencia en [[2026-11-20-audit-checkpoint4]]. Ninguno fue revisado por un humano.

- Con τ = 0,9, FLORES+ revela 1,18 (es) y 1,32 (en) tokens por forward contra 1,71 y 2,44 en MGSM, y 61,4% (es) y 79,0% (en) de sus salidas tienen las mismas estadísticas de chrF++ que a k = 1 `[medido: audit_recompute.txt, secciones 1 y 3]`.
- La potencia para detectar 2 pp es 8 a 10% en MGSM y 18 a 30% en IFEval `[medido: audit_recompute.txt, sección 5]`.
- El paper de PARD dice que AR es el mejor en promedio, no en cada benchmark `[fuente: 2607.24306 §5.2, p. 8; Tabla 1, p. 7]`.
- arXiv 2611.20693 mide el cuadrado orden × paralelismo en Fast-dLLM v2, en inglés y con ventana de 128 `[fuente: 2611.20693 Tabla 2, p. 6]`.
- El código de checkpoint 4 calculaba lo preregistrado, con dos huecos (H6 y H9) `[medido: lectura del código y 41 tests en bae136d]`.

## Archivos y ramas tocados

- Rama: `cv/docs-audit-checkpoint4`, creada desde `cv/feat-checkpoint4-worker` en `bae136d`; sus commits se subieron a `cv/feat-checkpoint4-worker` (PR #28).
- Commits:
  - `95a87c0` exp(results): recomputación de la auditoría.
  - `a400b8c` docs(vault): nota de auditoría, mapas y preguntas abiertas.
  - `711daa1` docs(literature): arXiv 2611.20693.
  - `d4a1b7e` docs(spec): preregistración revisada (§13), predicciones y sección del worker.
  - `0cf125a` feat(analysis): cuatro lecturas en vez de una fila de decisión.
  - Este log y el prompt de relevo van en un commit posterior.
- PR: #28.
- Tests: `pytest` completo, 3139 pasan, 35 salteados, 3 xfail `[medido: 2026-11-20, con el venv de la carpeta principal y el código del worktree]`. `ruff check .` pasa.
- Fuera del repo: el PDF de 2611.20693 se copió a `literature/pdfs/` de la carpeta principal (ignorado por git).

## Problemas / bloqueos

- **PDFs.** La herramienta de lectura no abre PDFs en esta laptop (falta `pdftoppm`). Los subagentes citaron por resumen web, sin páginas. Se resolvió extrayendo el texto con `pymupdf`; solo cuenta como `[fuente]` lo verificado así.
- **Anti-anclaje parcial.** El agente leyó el comentario de Ciro en #27 antes de escribir su propio diseño.
- **`ruff format --check .`** marca cuatro archivos Markdown de `specs/comparison_experiment/reviews/`, que esta sesión no tocó.
- **Comentario en #27.** Sus enlaces apuntan a `bae136d` y su sección "What the result decides" quedó superada. No se tocó.

## Próximos pasos

Ciro aprobó el lanzamiento y pidió mergear el PR #28 a `main` (2026-11-20). El lanzamiento y el seguimiento cada 30 minutos están en [[2026-11-20-ciro-checkpoint4-launch]]. Lo que no bloquea está en [[2026-11-20-ciro-checkpoint4-prelaunch]]:

- Actualizar el comentario de #27, con el visto bueno de Ciro.
- Avisar a los autores del draft del paper: citar 2611.20693 y no llamar techo a L2R.

## Sin revisión humana

La auditoría completa, la recomputación, la lectura de los papers, la §6 revisada y el código nuevo del análisis.
