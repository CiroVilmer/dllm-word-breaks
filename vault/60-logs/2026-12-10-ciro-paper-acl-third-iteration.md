---
type: log
status: active
created: 2026-12-10
updated: 2026-12-10
author: ciro
written_by: claude-code
tags: [log, paper, acl, writing, review, ft-es, nemotron]
stage: both
branch: "cv/docs-paper-acl"
prompt: "[[2026-12-10-ciro-paper-fourth-iteration]]"
related: ["[[2026-12-10-ciro-paper-third-iteration]]", "[[2026-12-09-ciro-paper-acl-draft-and-judges]]", "[[2026-12-10-paper-iteration3-nld-languages-and-tau-sweep]]", "[[ADR-0007-claims-and-evidence]]"]
---

# 2026-12-10 Paper ACL: tercera iteración (RQ1 a RQ4, fine-tune, jueces)

> Archivo: `60-logs/2026-12-10-ciro-paper-acl-third-iteration.md`. Sesión de Claude Code que consumió el prompt [[2026-12-10-ciro-paper-third-iteration]]. **Nada de esto tiene revisión humana**: ni el texto, ni los números nuevos, ni los informes de revisores y jueces.

## Objetivo de la sesión

Aplicar la tercera tanda de pedidos de Ciro al paper de 8 páginas (`paper-acl/reviews/iteration3/REQUESTS.md`), revisarla y hacerla puntuar por tres jueces del paper completo, sin pasar de 8 páginas.

## Qué se hizo

- Respaldo previo `paper-acl/_backup/2026-12-10-v5-before-third-iteration/` (igual a v4) y posterior `.../2026-12-10-v6-after-third-iteration/`.
- Investigación antes de escribir: [[2026-12-10-paper-iteration3-nld-languages-and-tau-sweep]]. Citas verificadas en el HTML de arXiv (Nano 2 §2.3, Super §3.1.1) y en el PDF local de fayyaz2026diffusion; quedaron en `paper-acl/bib/iteration3-reading.md`. Entrada BibTeX nueva `nvidia2025nano2` (tal como la sirve arXiv, solo cambia la clave).
- Registro de números: 183 entradas nuevas (4.206 en total, 0 problemas) `[medido: build.py --check]`. Barrido de umbral H3 (`ft.sweep.*`, celdas del reporte de checkpoint 3 más diferencias pareadas calculadas acá, marcadas exploratorias), censo de español de Nemotron-CC-v2 (`nld.train.*`), brechas de NLD-3B con k fijo (`gap.nldk*`), ganancia relativa del fine-tune (`ft.rtpf.m2.es`). Tests nuevos: 109 pasan `[medido]`.
- Decisiones 1 a 7 y pedidos de RQ2, RQ3, RQ4 y Conclusión aplicados: «exploratory» dicho una vez en la Sección 3 y solo lo registrado marcado; RQ2 «What remains» reescrito; RQ3 con la brecha en tres partes y el párrafo de NLD-3B en el orden pedido, con la evidencia de idiomas; RQ4 con M1/M2 presentados como dos modelos para separar el efecto, pasadas explicadas, k fijo en dos oraciones más tabla, fine-tune con el titular de la decisión 2 y el resultado del barrido; FLORES+ con la cita de fayyaz. Espacio sacado del segundo párrafo de trabajo relacionado y de la Sección 6 (la traducción quedó en una oración).
- Apéndice: datos de entrenamiento de NLD-3B (C), tabla de k fijo (E), barrido de umbral con tabla (G), fila nueva del plan del 9 de diciembre en la tabla de planes (A).
- Una sola pasada de tres revisores (pérdidas, evidencia, texto contra apéndice) y triage filtrado por pedido de Ciro: `paper-acl/reviews/iteration3/TRIAGE.md` lista lo aplicado y lo rechazado.
- Tres jueces ARR nuevos (`paper-acl/reviews/iteration3/judges/`), solo para puntuar.

## Decisiones

- Revisores en una sola pasada y filtrados: se rechaza lo que reabre una decisión cerrada o agrega volumen. Motivo: pedido de Ciro en esta sesión (la versión completa llegó a 39 páginas por feedback sin filtro). Guardado en la memoria del agente.
- El barrido se cuenta tal como salió: un umbral más bajo en M0 casi iguala a M2 en tokens por pasada sin diferencia de exactitud detectable. Motivo: decisión 2 («si M0 con umbral más bajo iguala a M2, decirlo sin rodeos»).
- Solo se cita Nano 2 para los idiomas de NLD-3B (no Nemotron 3 Super), para no sumar otra referencia de cientos de autores; el pasaje de Super queda en el registro de lectura.
- Las corridas H2 y H4 del plan del 9 de diciembre no entran al paper en esta iteración (no estaban pedidas); quedan como propuesta.

## Hallazgos

- NLD-3B adopta el dataset de pretraining de Nano 2, cuya parte multilingüe tiene 15 idiomas con español `[fuente: fu2026nemotron §5.1; nvidia2025nano2 §2.3]`; en la parte pública Translated-Diverse-QA hay 43,3 B tokens en español [42,1; 45,0] `[medido: census_by_language.csv, 2026-12-02]`. Cuánto muestreó NLD-3B no está dicho.
- Barrido H3: M0 con τ = 0,7 da 2,99 tokens por pasada contra 3,08 de M2 (τ = 0,9); M2 − M0 en exactitud +2,5 [−2,0; +6,5]; M0 rompe más palabras, 0,66 contra 0,17 cada 100 (diferencia +0,49 [+0,33; +0,66]) `[medido, exploratorio; detector sin validar]`. Interpolado a igual velocidad (registrado, sin intervalo): M0 81,0 %, M1 83,6 %, M2 84,0 %.
- Unos pocos prompts de entrenamiento del fine-tune piden traducir (al menos 5 de Bactrian-X) `[medido por un subagente, sin revisar]`: el texto dice «nearly absent».
- La celda FLORES+ de M0 usa tope de 256 tokens y la de NLD-3B de 128 `[medido: configs]`; el −16,0 chrF++ de NLD-3B puede deberse también al tope, no solo a las líneas de anuncio `[hipótesis]`.
- Jueces (sin revisión humana): decodificación S 3 / E 3 / O 3; multilingüe S 3 / E 3 / O 3; rigor S 2,5 / E 3 / O 2,5 (confianza 4 los tres). Los tres coinciden en: detector sin validar y asimétrico entre idiomas; el título culpa al paralelismo cuando el exceso ya está con un token por paso; la celda de orden por confianza en otra máquina. Dos de tres cortarían primero el fine-tune.

## Archivos y ramas tocados

- Rama: `cv/docs-paper-acl` (worktree `.claude/worktrees/docs-paper-acl`), sin upstream.
- Commits: ninguno (el prompt pedía preguntar antes de commitear). Sin trackear: `paper-acl/`, esta nota, la investigación, el log y los prompts del 9 y 10 de diciembre.
- PR: ninguno.
- El checkout principal (`cv/exp-paper-gap-results`, de otra sesión) avanzó durante la sesión de `89eed16` a `af1602e` (solo `results/paper-gaps/RESULT.md` y `reports/`); no se tocó.

## Problemas / bloqueos

- La Conclusión termina en la última línea de la página 8: no queda margen para agregar texto sin cortar otro `[medido: layout_report.py y PDF]`.
- El build del paper depende de `results/ft-es/checkpoint-3/` y `results/ft-es-c3-tau/`, que están en `cv/exp-paper-gap-results` y no en `main`.

## Próximos pasos

- Ciro decide lo que quedó abierto en `TRIAGE.md` (la palabra «unvalidated» en el abstract, el confusor del tokenizer en k fijo).
- Ciro decide si entra H4 (cinco idiomas): responde la pregunta de los jueces «¿español o fertilidad?».
- Lo que más subiría los puntajes según los tres jueces no se arregla redactando: etiquetar las planillas del detector y correr Top-k k = 1 y Threshold en la máquina de las celdas de frontera.
- Commit de `paper-acl/` y de las notas cuando Ciro lo autorice. Al integrar con `main`, enlazar [[2026-12-10-paper-iteration3-nld-languages-and-tau-sweep]] desde el mapa `stage-2-efficient-planners` (no se editó acá: la rama está 51 commits atrás y el mapa es compartido). Prompt de relevo: [[2026-12-10-ciro-paper-fourth-iteration]].
