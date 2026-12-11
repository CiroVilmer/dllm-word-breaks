---
type: log
status: active
created: 2026-12-09
updated: 2026-12-10
author: ciro
written_by: claude-code
tags: [log, paper, acl, writing, latex, figures, review]
stage: both
branch: "cv/docs-paper-acl"
prompt: "[[2026-12-10-ciro-paper-third-iteration]]"
related: ["[[2026-12-09-ciro-paper-full-pass]]", "[[2026-12-09-paper-outline]]", "[[2026-12-09-paper-contribution-plan]]", "[[ADR-0007-claims-and-evidence]]"]
---

# 2026-12-09 Paper ACL: pasada completa con jueces

> Archivo: `60-logs/2026-12-09-ciro-paper-acl-draft-and-judges.md`. Sesión de Claude Code que consumió el prompt [[2026-12-09-ciro-paper-full-pass]]. **Nada de lo que sigue tiene revisión humana**: ni el texto del paper, ni los números, ni los análisis, ni los informes de los jueces.

## Objetivo de la sesión

Producir una pasada completa del paper ACL en `paper-acl/` (worktree `docs-paper-acl`, rama `cv/docs-paper-acl`): todas las secciones, figuras y tablas desde los datos, cada sección revisada por tres jueces Opus y corregida, y después el paper entero revisado y corregido.

## Qué se hizo

- Plantilla oficial de ACL (`acl.sty`, `acl_natbib.bst` sin modificar, commit d5adc82 de acl-org/acl-style-files); `latexmk -pdf main.tex` compila con MiKTeX sin instalar paquetes `[medido]`.
- Bibliografía: 64 entradas con BibTeX servido por ACL Anthology o arXiv (solo se cambió la clave) y registro de qué pasaje se leyó de cada paper (`paper-acl/bib/group{1,2,3}-reading.md`, `round1-additions.md`). Sin BibTeX de esas fuentes: `ifeval_es` (no tiene paper) y wordfreq.
- Pipeline de números: cada número del paper es una entrada de un registro con su archivo fuente y se imprime con `\N{clave}`. `python paper-acl/analysis/build.py --check` reconstruye 4.021 entradas, 7 tablas y 4 figuras y termina con 0 problemas y los 106 tests pasan `[medido: corridas finales de esta sesión, sobre el estado que queda en disco]`. Los análisis exploratorios C1 a C3 del outline quedaron portados a código con tests (`numbers_exp1.py`), y C5 (fertilidad del tokenizer de NLD-3B) quedó calculado.
- Texto: abstract, ocho secciones, Limitations y apéndice (A a H) en inglés.
- Jueces por sección: dos rondas de 24 revisores Opus (revisor ARR, verificador de evidencia, lector nuevo, por cada una de 8 secciones). Reviews, síntesis, guías de revisión y respuestas en `paper-acl/reviews/round1/` y `round2/`.
- Jueces del paper completo: dos rondas de 3 revisores Opus nuevos en formato ARR (`paper-acl/reviews/paper-round1/`, `paper-round2/`), con una revisión entre ambas.
- Consolidado para Ciro: `paper-acl/reviews/OPEN_ISSUES.md` (objeciones abiertas, afirmaciones sin verificar, decisiones pendientes, propuesta de páginas).

- Después del cierre, primera iteración con Ciro sobre las páginas 1 a 5 (22 cambios pedidos por él): abstract e introducción reescritos (los planners se explican antes de usarse; sin el párrafo de «no human validation»), tabla de planners eliminada, tabla de modelos reducida a fertilidad (`tab:fertility`), related work recortado, Setup sin las salvedades duplicadas en Limitations y con el registro explicado en un párrafo corto. Todas las tablas y figuras del cuerpo quedan a lo sumo a una página de su primera mención (`analysis/layout_report.py` lo mide). Contenido: de 13,9 a 13,1 páginas; RQ1 empieza en la página 5 `[medido: PDF]`. Respaldo de la versión anterior en `paper-acl/_backup/2026-12-09-v1-before-cuts/`.
- Dos subagentes evaluaron qué recortar del apéndice (`paper-acl/reviews/appendix-cuts/A-B.md`, `C-H.md`): proponen pasar de 22 a unas 5 o 6 páginas `[hipótesis: estimación de los evaluadores, sin revisar]`. No se recortó nada del apéndice.
- Segunda iteración (2026-12-10), por pedido de Ciro: recorte a 8 páginas de contenido y apéndice compacto. El PDF pasa de 38 a 18 páginas: contenido en las páginas 1 a 8 (la conclusión termina en la 8), apéndice en las 12 a 18 `[medido: PDF compilado y `analysis/layout_report.py`]`. Bajaron al apéndice la tabla de brechas de RQ3, la tabla del fine-tune y el bloque de diferencias del cuadrado; la tabla de RQ1 pasó a una columna. El apéndice se reescribió en dos archivos (`10a-appendix-ab.tex`, `10b-appendix-ch.tex`) según las propuestas de los evaluadores. Tres revisores leyeron el resultado (`paper-acl/reviews/cut8/loss-audit.md`, `evidence.md`, `final-check.md`) y se aplicaron sus correcciones obligatorias: 4 pérdidas esenciales restauradas, 2 frases incorrectas y 4 inconsistencias corregidas, 4 defectos del apéndice corregidos. `build.py --check`: 4.023 entradas, 0 problemas; 106 tests pasan `[medido]`. Respaldo previo en `paper-acl/_backup/2026-12-09-v2-before-8-pages/`. Sin revisión humana.
- Tercera iteración (2026-12-10), pedidos de Ciro sobre RQ1 a RQ4: RQ1 abre con el resultado a k = 1 y pone la exposición en primer plano; RQ2 explica las reglas con tasas y no con listas de diferencias; RQ3 presenta a NLD-3B como chequeo en un modelo más nuevo y RQ4 lo dice al abrir. Se quitó «default» para la regla de umbral de Fast-dLLM v2: el registro de lectura dice que 0,9 es su configuración rápida `[fuente: bib/group1-reading.md, nota 3]`. Un revisor verificó la tanda (`paper-acl/reviews/cut8/iteration2-check.md`): 5 correcciones obligatorias aplicadas. Contenido en 8 páginas, 4.023 entradas con 0 problemas, 106 tests `[medido]`. Relevamiento de 47 papers del área (`paper-acl/reviews/front-matter-survey.md`): nuestra introducción y el background están dentro del rango y sobre la mediana; el setup, bajo la mediana; los resultados empiezan en la página 3,8 contra una mediana de 4,2 en el grupo de dos columnas (n = 13) `[medido por un subagente, sin revisar]`. Respaldo: `paper-acl/_backup/2026-12-10-v3-8-pages-before-second-iteration/`.

## Decisiones

- Los números entran al texto solo por el registro; el checker falla ante un literal que no esté en la lista blanca. Motivo: el prompt pedía que todo número se pueda regenerar y verificar contra su fuente.
- No se cambió el título ni la estructura, y no se recortó para llegar a 8 páginas (decisiones de Ciro en el prompt). El texto se llevó a lo que la evidencia sostiene; lo que los jueces piden cambiar de un claim decidido quedó como objeción abierta.
- El «segundo mecanismo» (piezas fuera de orden) se presenta en la sección 5 como mediciones más una lectura marcada como hipótesis. Motivo: ADR-0007; la medición directa no controla por confianza.
- Se quitó del texto la correlación de 8 idiomas del outline: los revisores mostraron que ese subconjunto se había elegido para reproducir el valor `[medido: búsqueda sobre los 165 subconjuntos]`.
- Tokens por forward: el paper define las dos versiones (cociente de sumas en el experimento 1; media de cocientes por ítem en Nemotron y ft-es, como fijaron sus protocolos).

## Hallazgos

Todos salen de archivos ya existentes; ninguno usó GPU. Sin revisión humana.

- El contraste central se reproduce exacto desde los `items.csv` (+7,75 [+6,50; +9,04], 1625 pares) `[medido]`. Pero las dos lenguas suben por un factor parecido de k = 1 a k = 4 (4,48 y 4,28; razón 1,05 [0,64; 1,67]) `[medido, exploratorio]`: la diferencia absoluta viene de que el español ya parte de 2,36 contra 0,14 con un token por paso.
- Con Threshold (el decodificador por defecto) el mismo contraste respecto de k = 1 es +0,16 [−0,20; +0,49], dentro del margen `[medido, exploratorio]`.
- Con el denominador de palabras multi-token que el detector revisa, la razón español/inglés baja de 2,2 a 1,3-1,7 con orden por confianza y a 0,32 [0,19; 0,63] con L2R `[medido, exploratorio]`. El detector revisa el 88 % de las palabras multi-token en español y el 55 % en inglés, y sobre texto de Qwen marca 0,48 contra 3,91 cada 100 palabras multi-token `[medido]`.
- Makarov et al. (arXiv 2611.20693) ya corrieron los mismos cuatro planners en Fast-dLLM v2 y NLD-3B en inglés; con el sub-bloque por defecto reportan 84,8 (Threshold) y 86,7 (PARD) en GSM8K `[fuente: tabla por ventana del apéndice, leída en el PDF]`. Nuestra celda Threshold en MGSM inglés da 73,0 y PARD 83,5 `[medido]`. No sabemos explicar la diferencia `[hipótesis: máquina, batch 16 o revisión de código]`.
- Los contrastes de agrupamiento estaban registrados a k = 4 y corrieron a k = 2; el contraste de accuracy k = 1 contra k = 4 también estaba registrado (Q3a.1). El apéndice A lista 18 desvíos `[medido: lectura de los archivos de registro]`.
- ft-es: los dos chequeos del protocolo no pasan con δ = 5 pp (`more_tpf_quality_loss_not_ruled_out` para M2 contra M1; `forgetting_not_ruled_out` en inglés) `[medido: CSV del reporte]`. Los 6,1 M de tokens son tokens procesados en tres épocas; los datos tienen 2,0 M de tokens únicos.
- NLD-3B en FLORES+ hacia español: PARD menos AR da −16,0 chrF++ [−17,7; −14,4] con el recorte de primera línea, contra +1,7 en inglés `[medido: T6 del checkpoint 1]`; no se re-puntuó.
- NLD-3B se compara con sus propios pesos en modo AR, no con el modelo del que partió: «joint training protege al español» no está medido `[hipótesis]`.

## Archivos y ramas tocados

- Rama: `cv/docs-paper-acl` (worktree `.claude/worktrees/docs-paper-acl`), sin commits de esta sesión. `paper-acl/`, este log y el prompt de relevo están sin trackear, a la espera de que Ciro autorice el commit (el prompt de arranque pide preguntar antes de commitear).
- En `main` (checkout principal) solo se editó el prompt consumido (`status`, `consumed_by`).
- Commits: ninguno. PR: ninguno.
- En la raíz del worktree quedó un `.venv/` vacío creado por error por un subagente (está en `.gitignore`; se puede borrar).

## Problemas / bloqueos

- El contenido ocupa unas 13,8 páginas contra el límite de 8 `[medido: PDF compilado]`. No se recortó; `OPEN_ISSUES.md` propone dos variantes (A: RQ1 y RQ2 centrales, unas 7,7 páginas; B: las cuatro RQ, unas 6,5) `[hipótesis: estimaciones]`.
- Los seis informes ARR del paper completo dan overall 2,5 y soundness 2,5 a 3 (ronda 1: 3 / 2,5 / 3; ronda 2: 2,5 / 2,5 / 2,5). Después de la ronda 2 no hubo revisión: sus objeciones son las abiertas. Las objeciones que quedan no se arreglan redactando: detector sin validar y asimétrico entre idiomas (H1), título contra los datos, efecto del orden entre dos máquinas con la celda Threshold baja (H2 no la cubre), mecanismo de orden sin intervención.
- Dos subagentes se colgaron por un fallo de streaming y hubo que relanzarlos; los heredocs del shell en esta laptop colapsan las barras invertidas, lo que rompió filas de tablas LaTeX una vez (corregido).
- No se pudo abrir `paper/` ni el esqueleto viejo (por decisión); tampoco hay trazas locales de Fast-dLLM v2 con orden por confianza, así que la Figura 1 usa un ejemplo real de NLD-3B (flores-es-0265, «sancionada» / «sancada»).

## Próximos pasos

- Ciro decide: commit de `paper-acl/`; título y encuadre (los jueces piden centrar el paper en el orden por confianza); qué variante de recorte; si el fine-tune sigue en el texto principal; la declaración de uso de asistentes de IA para el checklist de ARR.
- Etiquetado humano del detector (H1) y auditoría de extractores (H5): es lo que los seis revisores del paper completo señalan como el cambio más útil.
- Re-correr Top-k k = 1 y Threshold en la máquina de las celdas de frontera (hoy H2 solo cubre k = 2).
- Cuando cierren H2 a H4: `python paper-acl/analysis/build.py --check` regenera todo; `generated/check_report.md` lista los párrafos que dependen de cada corrida.
- Prompt de relevo: [[2026-12-09-ciro-paper-revision-after-judges]].
