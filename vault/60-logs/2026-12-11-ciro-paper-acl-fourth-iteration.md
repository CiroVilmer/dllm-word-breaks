---
type: log
status: active
created: 2026-12-11
updated: 2026-12-11
author: ciro
written_by: claude-code
tags: [log, paper, acl, writing]
stage: both
branch: "cv/docs-paper-acl"
prompt: ""
related: ["[[2026-12-10-ciro-paper-fourth-iteration]]", "[[2026-12-10-ciro-paper-acl-third-iteration]]", "[[ADR-0007-claims-and-evidence]]"]
---

# 2026-12-11 Paper ACL: cuarta iteración y cierre

> Archivo: `60-logs/2026-12-11-ciro-paper-acl-fourth-iteration.md`. Continuación de la sesión de [[2026-12-10-ciro-paper-acl-third-iteration]] (misma conversación); consumió el prompt [[2026-12-10-ciro-paper-fourth-iteration]]. Nada de esto tiene revisión humana salvo las decisiones de Ciro anotadas abajo.

## Objetivo de la sesión

Cerrar el paper con los últimos pedidos de Ciro y dejar la versión compilada en `main`.

## Qué se hizo

- Primer push del paper a `main` (`293f267`, 2026-12-11): `paper-acl/` sin `_backup/` ni páginas PNG.
- Autores en bloques (Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door, Franco Sandri; Universidad de San Andrés; mails `@udesa.edu.ar`), modo `preprint` de `acl.sty` (sin números de renglón; `[review]` vuelve a anonimizar) y agradecimientos a Juan Wisznia (supervisión), Luciano Manuel Del Corro y Andres Arpi, ocultos en modo review.
- Abstract reescrito para el paper actual (las cuatro preguntas, NLD-3B y el fine-tune); intro con la brecha de NLD-3B y el fine-tune como ítems propios; sin «placebo» en abstract, intro y conclusión (niveles lado a lado con la regla de límites corridos).
- RQ4: tokens por pasada en vez de cocientes de pasadas; autodestilación; ganancia en inglés como trabajo futuro; hipótesis de confianza por exposición al idioma con Nano 2 y Fayyaz; el barrido de umbral quedó solo en el Apéndice G, con sus dos lecturas.
- Setup: Qwen2.5-7B-Instruct como control AR elegido, porque el modelo AR entrenado con los datos de conversión no se publicó `[medido: API de Hugging Face, 2026-12-11]`.
- Limitations: el detector pasa a «imperfecto», con tres errores sin medir (falsas alarmas, roturas que forman otra palabra, cobertura distinta por idioma); cita a Peng et al. y Kim et al. sobre batching `[fuente: abstracts leídos en los PDFs locales]`.
- Apéndice: sin las predicciones de NLD-3B ni el párrafo de validación; registros de lectura en `paper-acl/bib/iteration3-reading.md`.

## Decisiones

- El detector no se describe como «no validado» sino como basado en diccionarios públicos e imperfecto, con los tres errores pendientes (Ciro). Se mantiene, como hecho, que el plan registrado pedía etiquetas humanas: es la razón por la que el contraste principal se lee como exploratorio.
- El barrido de umbral no resta mérito al fine-tune (Ciro): al mismo umbral M2 comete más tokens por pasada en todos los τ. Pero a τ = 0,7 M2 pierde exactitud contra M2 a 0,9 (−9,0 [−14,0; −4,0]) y contra M0 al mismo umbral (−6,5 [−11,5; −1,5]) `[medido, exploratorio]`; por eso el apéndice da las dos lecturas.
- Juan Wisznia queda en agradecimientos por ahora (Ciro); sin mención de asistentes de IA en ellos.
- Figura 3 sin cambios (Ciro), aunque no le gusta comparar «uno menos el otro».
- Para cambios solo del paper no se corre la suite completa del repo (Ciro); guardado en la memoria del agente.

## Archivos y ramas tocados

- Rama: `cv/docs-paper-acl`, pusheada a `main` como fast-forward.
- Commits: `293f267` (primera versión del paper en `main`) y el de cierre de esta sesión.

## Problemas / bloqueos

- La Conclusión termina en el último renglón de la página 8: cualquier agregado necesita un recorte.
- El detector sigue sin etiquetas humanas; el plan de etiquetado (planilla ciega, unas 80 palabras inglesas más) quedó descrito en la conversación y no se hizo.

## Próximos pasos

- Para enviar a ARR: volver a `[review]`, completar el checklist (incluye la pregunta sobre asistentes de IA) y decidir si Juan Wisznia va como autor.
- Si hay tiempo: etiquetar una muestra del detector por idioma y reemplazar el ítem 1 de Limitations por precisión medida.
