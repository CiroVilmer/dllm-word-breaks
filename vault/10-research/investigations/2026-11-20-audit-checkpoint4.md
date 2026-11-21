---
type: research
status: draft
created: 2026-11-20
updated: 2026-11-20
author: ciro
written_by: claude-code
tags: [research, audit, issue-27, planner-vs-model, checkpoint-4, experiment-design, power, pard]
stage: 2
related: ["[[2026-11-18-planner-vs-model-test]]", "[[2026-11-17-professor-audio-planner-vs-model]]", "[[2026-11-18-ciro-issue27-planner-vs-model]]", "[[ADR-0007-claims-and-evidence]]", "[[ADR-0004-research-before-doing]]", "[[open-questions]]"]
---

# Auditoría independiente de checkpoint 4 (issue #27, planner vs modelo)

> **Ningún humano revisó esta nota.** La escribió una sesión de Claude Code (Fable 5.2) que no participó del diseño, a pedido de Ciro, antes de lanzar checkpoint 4. Audita la rama `cv/feat-checkpoint4-worker` en `bae136d`. Checkpoint 4 no había corrido: no existía `results/comparison-final/checkpoint-4/` en ninguna rama `[medido: git ls-tree sobre todas las ramas, 2026-11-20]`.
>
> También es la nota de "research before doing" ([[ADR-0004-research-before-doing]]) de los cambios que salieron de la auditoría: la revisión de la preregistración (§13) y del script de análisis.

## Qué se auditó y cómo

- **Pregunta de origen:** issue #27, issue #26 y el audio del profesor ([[2026-11-17-professor-audio-planner-vs-model]]).
- **Diseño:** `specs/comparison_experiment/checkpoint-4/preregistration.md`, `predictions.md`, la sección "Checkpoint 4" de `worker/prompt-final.md`, `analysis/checkpoint4.py`, `analysis/contrasts.py` (bootstrap y etiquetas), `decoding/planners/count.py` (`threshold-prefix`).
- **Números:** recomputados con un script propio que no importa el código de análisis del proyecto: `results/planner-vs-model/audit_recompute.py`, salida en `audit_recompute.txt`. Reproduce los números de `existing_data.txt` que controlé (sección 2 de la salida).
- **Tests:** `tests/unit/test_checkpoint4.py` y `test_threshold_prefix.py`, 41 pasan en `bae136d` `[medido]`.
- **Literatura:** los PDFs de `literature/pdfs/` leídos como texto con número de página, más una búsqueda de papers nuevos.

Límites de método:
- **Anti-anclaje parcial.** Leí el comentario de Ciro en #27, que resume el diseño, antes de escribir mi propio diseño.
- **Papers.** Los subagentes no pudieron abrir los PDFs y citaron por resumen web, sin páginas. Solo cuento como `[fuente]` lo que verifiqué yo en el texto del PDF. Lo demás va marcado como relevado por agente.
- **No revisé:** `scripts/checkpoint4.py` y sus tests línea por línea antes de la auditoría (los leí después, al modificarlos), `run.sh` y `job.sh`, los `RESULT.md` de checkpoints 0 a 3, el PDF del experimento 1.

## Veredicto

| # | Pregunta | Veredicto |
|---|---|---|
| 1 | ¿El diseño responde lo que dice? ¿Es la pregunta correcta? | Parcial. Q1 aísla bien el costo de los commits paralelos con orden y pesos fijos. No responde "¿hay 2 a 3 puntos de planner?", y la "parte del modelo" queda definida contra una referencia que no es un techo probado |
| 2 | ¿Datos, n, tests y potencia alcanzan? | No para accuracy. Sí para "existe un efecto en traducción" |
| 3 | ¿Está bien planteado? | No del todo. La regla de decisión ignoraba su propio umbral de relevancia, y decidía el benchmark donde el planner casi no actúa |
| 4 | ¿El código calcula lo preregistrado? | Sí, con dos huecos (H6, H9) |

## Hallazgos

Cada uno lleva su estado después de la revisión de Ciro del 2026-11-20.

### H1. La decisión no usaba el umbral de relevancia (alta, adoptado)

- La fila 1 de §6 se activaba con "relevant or present". "Present" solo pide que el IC excluya 0.
- Con SE de 0,125 y 0,141 chrF++ `[medido: existing_data.txt, sección "Same-run proxy"]`, un efecto mayor a unos 0,25 chrF++ mandaba a "planner orientado al español".
- El proxy de la misma corrida ya da +0,62 y +0,46 `[medido: existing_data.txt]`.
- Con las probabilidades de `predictions.md` (Q1 below δ 13%, Q2 below δ 23%), la fila 3, única que redirigía, tenía entre 3% (independientes) y 13% (cota superior) `[hipótesis: derivado por el auditor]`.
- El profesor pidió un efecto "mayor que, no sé, dos, tres puntos" ([[2026-11-17-professor-audio-planner-vs-model]], 83 a 86 s).
- **Arreglo adoptado:** "present pero no relevant" es una lectura propia: hay efecto, no se mostró que llegue al umbral.

### H2. FLORES+ decidía, y es donde el tratamiento es más débil (alta, adoptado)

`[medido: audit_recompute.txt, secciones 1 y 3]`

| | Tokens por forward, τ = 0,9 (es / en) | Salidas iguales entre k = 1 y τ = 0,9 (es / en) |
|---|---|---|
| FLORES+ | 1,18 / 1,32 | 61,4% / 79,0% |
| MGSM | 1,71 / 2,44 (PARD: 1,76 / 2,25) | sin dato |

- "Iguales" es por estadísticas de chrF++ y largo iguales: es una cota superior de la identidad de tokens.
- Las salidas de FLORES+ miden unos 47 (es) y 36 (en) tokens. PARD nunca corrió en FLORES+.
- El SE chico sale de que los dos decoders casi no difieren ahí. Un "below δ" en FLORES+ no autoriza "el déficit está en el modelo" para MGSM (exceso de 16,5 pp) ni IFEval (5,7 pp) `[medido: existing_data.txt, ar-pard DiD]`.
- δ = 1 chrF++ es cerca de la mitad del exceso en FLORES+ (2,1 a k = 1), así que "below δ" en Q2 significa "el planner explica menos de la mitad".
- **Arreglo adoptado:** FLORES+ prueba una sola cosa, la existencia del costo en traducción. La dirección la decide el equipo (sección "Qué decide").

### H3. El criterio del profesor no es testeable con MGSM e IFEval (alta, adoptado)

`[medido: audit_recompute.txt, sección 5; SD de los contrastes guardados]`

| | Potencia a 2 pp | Potencia a 3 pp | Pares para 80% a 2 pp |
|---|---|---|---|
| MGSM, Q1 | 8 a 10% | 13 a 15% | 4.063 a 5.306 |
| IFEval, Q1 | 18 a 30% | 34 a 57% | 1.886 a 3.629 |

- La "cota superior" de IFEval será el estimado más 2,7 a 3,8 pp: no acota por debajo de 2 pp.
- **Arreglo adoptado:** la preregistración dice explícito que checkpoint 4 no confirma ni descarta 2 a 3 pp en accuracy. No se suman datasets (Ciro: los experimentos están avanzados).

### H4. "L2R es el techo" es una hipótesis escrita como hecho (media, adoptado)

- §2 decía "the ceiling any left-to-right rule can reach". El comentario de #27 dice "lo que ningún planner puede arreglar". [[2026-11-18-planner-vs-model-test]] dice "en inglés lo es según 2607.24306 §5.2".
- El paper dice que AR gana en promedio, no en cada benchmark `[fuente: 2607.24306 §5.2, p. 8]`. PARD le gana en MBPP Base con Fast-dLLM v2 (69,6 contra 69,3) y en HumanEval con SDAR (81,1 contra 79,3) `[fuente: 2607.24306 Tabla 1, p. 7]`. Son corridas greedy únicas, sin intervalos `[fuente: 2607.24306 App. C.3, p. 13]`.
- Los planners que revisan commits quedan fuera de la familia `[fuente: 2611.20693, Limitations, p. 8]`.
- **Arreglo adoptado:** la preregistración lo etiqueta `[hypothesis]` y redacta la parte del modelo como "relativa a L2R".

### H5. Q2 identifica idioma, no fertilidad, y depende de la escala (media, adoptado)

- En MGSM la interacción de PARD menos τ es +1,0 pp aditiva y −0,15 en log-odds: cambia de signo, ninguna significativa `[medido: audit_recompute.txt, sección 4]`. Las bases son 63,5 contra 83,5.
- El idioma está confundido con la cantidad de datos de entrenamiento, la traducción del benchmark y la escala de la métrica.
- El análisis de mecanismo (§8) seguía "under discussion" y sin código.
- **Arreglo adoptado:** sensibilidad en log-odds para Q2 en accuracy; la preregistración dice "idioma". La §8 queda declarada exploratoria (Ciro, 2026-11-20): checkpoint 4 no testea ninguna afirmación sobre tokens por palabra.

### H6. MGSM usa siempre el PARD de checkpoint 3 (media, no adoptado)

- `cell_sources` fija `cp3-dllm-mgsm` aunque la réplica de la misma corrida exista. Si la réplica difiere, IFEval pasa a misma corrida y MGSM y el pooled quedan mezclados.
- El arreglo no suma cómputo: la réplica ya corre.
- **Ciro, 2026-11-20:** no adoptado, demasiado puntual.

### H7. El control negativo no mide el ruido que importa (media, no adoptado)

- Una réplica con el mismo batch y los mismos ítems, si el stack es determinista, da cero.
- El ruido documentado es de composición de batch: 24,5% de flips en español entre batch 1 y 16, n = 49 `[medido: existing_data.txt, "Noise floor"]`. k = 1 y τ = 0,9 discrepan en 21,5% de los ítems de MGSM en español `[medido: audit_recompute.txt, sección 3]`.
- Sin esa tasa base, la "primera divergencia" de §8 es difícil de leer.
- **Ciro, 2026-11-20:** no adoptado, suma cómputo y es puntual. Queda como límite en §11.

### H8. Las celdas por confianza quedan 7 a 10 pp debajo de lo publicado (media, no adoptado)

| | Proyecto, MGSM inglés `[medido]` | Paper de PARD, GSM8K `[fuente: 2607.24306 Tabla 1, p. 7]` |
|---|---|---|
| Confianza, un token | 76,5 | 83,6 |
| Confianza, paralelo | 73,0 | 82,5 |
| PARD | 83,5 | 83,8 |

- PARD menos τ da +10,5 [5,0; 16,5] acá `[medido: existing_data.txt]` contra +1,3 reportado.
- No es una contradicción probada: son 200 ítems contra GSM8K completo, con otro cap y otros prompts.
- El código de decoding es idéntico entre checkpoints 1 y 3 `[medido: git diff b5d9364 c1f400e -- src/dllm_planners/decoding src/dllm_planners/models, vacío]`.
- Ya figuraba como pregunta abierta en [[2026-11-18-planner-vs-model-test]] ("Discrepancia con el paper de PARD").
- **Ciro, 2026-11-20:** no adoptado. Queda como pregunta abierta.

### Hallazgos de severidad baja (adoptados)

- **H9. Identidad de tokens sin herramienta.** §3 prometía la identidad de tokens entre L2R y PARD, pero `batch_agreement.py --replicate` rechaza settings distintos `[medido: lectura del docstring, no ejecutado]`. Pasa a §8, cuyo código se escribe después de la corrida.
- **H10. δ de accuracy mayor que la relevancia.** Con δ = 5 pp y relevancia de 2 pp, un +2,5 pp en IFEval saldría "below δ". Se agrega una columna que lee el intervalo contra el umbral.
- **H11. Truncamiento desigual.** En FLORES+ llegan al cap 5,8 a 6,1% de las salidas en español contra 1,7 a 1,9% en inglés; en IFEval, k = 1 trunca 17,1% y PARD 10,6% en español `[medido: audit_recompute.txt, sección 1]`. Se agrega una sensibilidad sin pares truncados.

## Qué decide (respuesta a la pregunta de Ciro sobre H2)

Propuesta del auditor; quedó en la §6 de la preregistración. Ciro descartó un paso de confirmación aparte (2026-11-20). Ningún resultado de checkpoint 4 decide solo la dirección. La decide el equipo con el profesor, mirando cuatro lecturas fijadas antes de correr:

1. **Existencia en traducción (FLORES+, lo único que se testea).** ¿Los commits paralelos de PARD cuestan chrF++ en español, llegan a 1 chrF++, y cuestan más que en inglés?
2. **Tamaño en accuracy (MGSM + IFEval, se estima).** El intervalo del margen español leído contra 2 pp: "al menos 2 pp", "mayor que 0, tamaño sin resolver", "menos de 2 pp" o "no distingue 0 de 2 pp". El último es el resultado esperado.
3. **Dosis.** Tokens por forward de PARD en cada benchmark y cuántas salidas coinciden entre L2R y PARD. Dice cuánto pesa la lectura 1.
4. **Parte del exceso.** La interacción sobre G(PARD), por benchmark, con su intervalo. La parte restante es "relativa a L2R".

Dos compromisos escritos de antemano:
- Un efecto "present" que no llega a "relevant" no se reporta como evidencia de 2 a 3 puntos.
- Un "below δ" en FLORES+ no se reporta como "el déficit de MGSM o IFEval está en el modelo".

## Literatura

Verificado por el auditor en el texto del PDF:

- **PARD (2607.24306).**
  - "AR" elige siempre la posición enmascarada más a la izquierda `[fuente: §3.1, p. 3]`.
  - La regla usa ">" estricto y cae en la posición más a la izquierda `[fuente: §4, p. 5]`.
  - Usa τ = 0,9, bloque 32 y sub-bloque 8 con Fast-dLLM v2 `[fuente: §5, p. 6; §5.2, p. 8]`.
  - En LLaDA, que no es de bloques, AR es el peor sampler `[fuente: §3.1, p. 3]`.
  - El paper no corre τ = 1. Que L2R sea PARD con τ = 1 es una equivalencia nuestra, correcta por la regla de §4.
- **Fast-dLLM v2 (2509.26328).**
  - Decodifica por defecto con umbral 1, sin paralelismo `[fuente: §4.1, p. 6]`.
  - Con los mismos datos y pasos, el control AR le gana 69,5 contra 61,4 en IFEval y 72,0 contra 61,6 en MATH; en GSM8K quedan 84,1 contra 83,7 `[fuente: Tabla 1, p. 7]`. Son números reportados, en inglés.
  - Dentro del bloque la atención es bidireccional `[fuente: §3.3, p. 5]`.
  - Se entrenó con un subconjunto del dataset LLaMA-Nemotron; no menciona idiomas `[fuente: App. A.1, p. 13]`.
- **Nemotron-Labs-Diffusion (2607.05722).** Sumar la pérdida de difusión baja IFEval de 71,66 a 68,65 en el modelo instruct `[fuente: Tabla 3, p. 6]`.
- **Fayyaz et al. (2610.25835).** Fertilidad y costo por token correlacionan r = +0,65 en 20 idiomas, y fertilidad y chrF++ r = −0,81 `[fuente: §5, p. 7]`. Es un modelo (DiffusionGemma), correlacional, sin variar el planner. El español cuesta 15,7 forwards por 100 tokens `[fuente: Tabla D.1, p. 16]`.
- **Makarov, Xu y Kang (2611.20693), nuevo.**
  - Mide el cuadrado orden × paralelismo en cuatro modelos, incluido Fast-dLLM v2 7B `[fuente: Tabla 1, p. 4]`.
  - En GSM8K con Fast-dLLM v2 y ventana de 128: confianza varios 79,4; confianza uno 82,0; L2R 86,6; solo frontera (PARD) 85,4. Efecto de orden +5,3 y de paralelismo −1,9 `[fuente: Tabla 2, p. 6]`.
  - Los efectos son grandes sobre todo con ventanas más anchas que el bloque de entrenamiento `[fuente: Limitations, p. 8]`. Nuestro setting es sub-bloque 8.
  - Evalúa inglés y WMT16 alemán a inglés. No evalúa español.

Qué implica para el diseño:
- **Apoya** usar L2R como referencia fuerte en modelos de bloque, y esperar un Q1 chico en inglés (+0,5 a +1,2 pp reportados).
- **Apoya** que hay una parte de modelo en inglés sin paralelismo (Fast-dLLM v2, Tabla 1).
- **Contradice** llamar "techo" a L2R (H4) y el tamaño de nuestro PARD menos τ (H8).
- **Falta:** no encontramos ningún paper que varíe el planner entre idiomas, ni que mida calidad multilingüe de un dLLM contra un AR pareado `[hipótesis: búsqueda limitada, 2026-11-20]`.

Relevado por agentes, sin verificar en el PDF (no usar como fuente): ParallelBench (2510.04767), 2610.16516, 2609.36452, 2608.05687, 2610.31576, 2603.05454, y la Tabla 5 de Nemotron (modo AR 63,61 contra difusión 63,18 con los mismos pesos).

## Enfoque elegido

- **Preregistración:** se revisa en el lugar, antes de cualquier dato, y la ronda queda escrita en su §13.
- **Análisis:** `analysis/checkpoint4.py` pasa a dar lecturas en vez de una dirección, y suma tres tablas: lectura contra el umbral, dosis, y dos sensibilidades (log-odds, sin truncados).
- **Worker:** el spec cambia solo donde el worker necesita saberlo.
- **No se suma cómputo:** las celdas son las mismas.

## Preguntas abiertas

Van también a [[open-questions]].

1. ¿Por qué las celdas por confianza en inglés quedan 7 a 10 pp debajo de lo publicado y PARD no?
2. ¿Cuánto paraleliza PARD en FLORES+? No hay dato hasta que corra checkpoint 4.
3. ¿L2R es el techo de las reglas de prefijo en español? Ningún paper lo mide.
4. ¿El efecto del tamaño de batch es sistemático? Batch 16 supera a batch 1 en las cuatro celdas del piloto, con n de 47 a 49 `[medido: existing_data.txt, "Noise floor"]`.

## Pendiente de revisión humana

Todo. En particular: los veredictos, las severidades, la propuesta de "qué decide" y la lectura de los papers.
