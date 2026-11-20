---
type: research
status: draft
created: 2026-11-20
updated: 2026-11-20
author: franco
written_by: claude-code
tags: [research, paper, acl, deliverable]
stage: both
related: ["[[project-overview]]", "[[H-001-co-reveal-broken-words]]", "[[ADR-0007-claims-and-evidence]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# Esqueleto del paper ACL del TP

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribe ANTES de tocar código y se enlaza desde el commit.

## Pregunta

Cómo armar en `paper/` el esqueleto del paper final del TP (formato ACL, máximo 8 páginas) para que cada sección diga qué claim lleva, de qué archivo sale la evidencia y qué ítem de la rúbrica cubre, antes de redactar prosa.

## Notas del vault y código existente consultados

- Notas leídas: [[project-overview]], prompts `2026-11-18-ciro-issue27-planner-vs-model` y `2026-11-20-ciro-tp-walkthrough`, `results/comparison-final/checkpoint-{1,2,3}/RESULT.md`, `reports/experiment_1/numbers.md`, la preregistración del checkpoint 4 en la rama `cv/feat-checkpoint4-worker` (`specs/comparison_experiment/checkpoint-4/preregistration.md`, sin mergear).
- Búsqueda en el repo: `paper/` solo tiene un `README.md`; no hay `.tex` ni `.bib`. `.gitignore` ya ignora los artefactos de LaTeX. No hay LaTeX instalado en la laptop de Franco (`which pdflatex latexmk tectonic`: nada) `[medido, 2026-11-20]`. No hay survey escrita en el repo; `literature/README.md` es el índice de 84 papers (resúmenes de abstracts, sin lectura humana).

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| acl-org/acl-style-files, commit `d5adc82` (2026-06-29) | https://github.com/acl-org/acl-style-files | `acl.sty`, `acl_natbib.bst`, `acl_latex.tex` oficiales; opciones `review` / `final` / `preprint`. |
| `formatting.md` del mismo commit | https://github.com/acl-org/acl-style-files/blob/d5adc823ff0f80f98c80405ca0ab66c68e684409/formatting.md | Long paper: 8 páginas de contenido en review, referencias ilimitadas; apéndices después de las referencias, no cuentan `[fuente: formatting.md, "Page Limits", "Appendices"]`. |
| ARR Call for Papers | https://aclrollingreview.org/cfp | Sección "Limitations" obligatoria, al final antes de referencias, no cuenta para el límite, sin resultados nuevos; "Ethical considerations" opcional y fuera del límite; uso de IA generativa se declara en el Responsible NLP checklist `[fuente: CFP, leído por un subagente web-fetch con citas textuales, 2026-11-20; no lo leyó un humano]`. |
| arXiv API | https://export.arxiv.org/api/query | Título, autores y año de los 19 papers del `.bib` inicial (metadatos, no contenido). |

## Qué existe

- Reutilizar: la plantilla oficial (vendorizada en `paper/`, fijada al commit de arriba), las figuras ya generadas en `results/comparison-final/checkpoint-*/plots/` y `reports/experiment_1/figures/`, y el mapa de números → archivos de `reports/experiment_1/numbers.md`.
- Construir: `main.tex` con una sección por archivo, un `outline.md` (sección → claim → evidencia → estado → rúbrica → presupuesto de páginas), macros visibles para claims sin redactar, y un `.bib` inicial.

## Enfoque elegido

- Inglés (idioma de ACL y de los docs del repo según AGENTS.md).
- Long paper, `\usepackage[preprint]{acl}` (con nombres y números de página) mientras es borrador; `final` para la entrega.
- Una sección por archivo en `paper/sections/` para que cuatro personas editen sin conflictos.
- Macros `\todo{}`, `\evidence{archivo}` y `\pending{}` (resultados del checkpoint 4, que todavía no corrió) que se apagan con un flag para la versión final.
- Estructura: Introducción, Background y trabajo relacionado (versión condensada de la survey), Marco (planner = count × grouping, métrica de word breaks), Setup, Resultados (CP1 → CP2/3 → frontera/PARD → CP4), Análisis, Conclusión, Limitations, Ethical considerations, apéndices (métrica, PARD, estadística, tablas completas, reproducibilidad, uso de IA).
- `.bib`: solo metadatos de arXiv. Que un paper diga X hay que leerlo antes de citarlo para eso.
- Descartado: escribir prosa ahora (los claims dependen del CP4 y de la revisión humana); compilar en CI (no hay LaTeX instalado; ver preguntas).

## Preguntas abiertas

- Compilación: LaTeX local (TeX Live / MiKTeX), sin Overleaf: nadie tiene plan con Git (Franco, 2026-11-20). Franco todavía no instaló LaTeX; el resto del equipo sí.
- ¿El paper incluye el checkpoint 4 como resultado principal o como sección final? Depende del resultado de hoy a la noche.
- La survey ya se entregó (Franco, 2026-11-20); no es parte de este trabajo.
- Falta citar: chrF++ (Popović 2017), FLORES+ (OLDI), IFEval_es; conseguir el BibTeX de ACL Anthology con DOI (la plantilla pide DOIs cuando hay).
- La métrica de word breaks no tiene validación humana (tabla 36): mientras no la tenga, el paper no puede decir "rompe palabras" sin esa salvedad.

## Figuras del paper (agregado 2026-11-20)

Pregunta: cómo pasar de las figuras de reporte (4-6 paneles, 10+ series, en `results/comparison-final/checkpoint-*/plots/`) a figuras legibles al ancho de columna ACL (3,03 in; doble columna 6,3 in `[fuente: acl-style-files formatting.md, "Layout"]`).

- **Qué existe:** `results/comparison-final/checkpoint-3/plots/data/cells.csv` ya tiene, por benchmark × celda × idioma, puntaje con IC95, word breaks por 100 palabras con IC95 (ratio de sumas, exclusión IFEval) y forwards por token generado `[medido: generado por checkpoint-3/plots/make_plots.py, sin revisión humana]`. `checkpoint-1/plots/data/word_breaks_per_cell.csv` tiene el pooled por k. Los renderers existentes usan matplotlib como dependencia efímera (`uv run --with matplotlib`), sin tocar `pyproject.toml`.
- **Reutilizar:** esos CSV tal cual (no se recalcula nada; los IC vienen de ahí). La convención de `uv run --with matplotlib`.
- **Construir:** `paper/figures/make_figures.py`, que lee solo CSV commiteados y escribe PDF vectoriales y tablas `.tex`. Un diagrama TikZ del bloque (ilustrativo, sin afirmar la tokenización real).
- **Set elegido por Franco (2026-11-20):** Fig. 1 diagrama de planners; Fig. 2 word breaks vs k pooled, es vs en; Fig. 3 frontera puntaje vs forwards por token (co-reveal, one-per-word, threshold, PARD, Qwen); Fig. 4 checkpoint 4 (pendiente); Tabla de brazos de grouping a k = 2 y 4.
- **Cuidado:** los word breaks pooled del brazo se calculan como ratio de sumas sobre MGSM + IFEval a partir de `cells.csv`; el script compara contra los valores de `checkpoint-2/RESULT.md` y `checkpoint-3/RESULT.md` y falla si no coinciden.
