---
type: research
status: draft
created: 2026-12-10
updated: 2026-12-10
author: ciro
written_by: claude-code
tags: [research, paper, acl, nemotron, training-data, multilingual, ft-es, threshold]
stage: 2
related: ["[[2026-12-01-training-data-nemotron-fastdllm]]", "[[2026-12-10-ciro-paper-third-iteration]]", "[[ADR-0007-claims-and-evidence]]"]
---

# Paper ACL, iteración 3: idiomas de entrenamiento de NLD-3B y barrido de umbral (H3)

> Investigación previa a la tercera iteración del paper (`paper-acl/reviews/iteration3/REQUESTS.md`, decisiones 2, 3 y 4). Sin revisión humana. No se usó GPU ni se corrió nada nuevo: todo sale de archivos del checkout principal y de las fuentes citadas.

## Preguntas

1. ¿Vio NLD-3B datos en otros idiomas durante su entrenamiento? Ciro cree que sí; el registro de lectura del paper (`paper-acl/bib/group1-reading.md`, sorpresa 6) dice que el paper de NLD no describe idiomas.
2. ¿Qué dice el barrido de umbral de ft-es (checkpoint 3, corrida de huecos H3) sobre M0 con un umbral más bajo frente a M2?
3. ¿Qué cita respalda que la velocidad de un dLLM depende de la tarea?

## Lo que existe

- **Nota previa:** [[2026-12-01-training-data-nemotron-fastdllm]] ya respondió la pregunta 1 con fuentes y un conteo medido. Esta nota la re-verifica para el paper y no repite su detalle.
- **Barrido H3:** `results/ft-es/checkpoint-3/RESULT.md` y `tables/report-20261210T001403Z/` (rama `cv/exp-paper-gap-results`, todavía no en `main`); por ítem, `results/ft-es-c3-tau/items.csv` y `results/ft-es-c1-mgsm-es/items.csv`. El réplica a τ = 0,9 en la VM nueva fue idéntico 200/200 en M0, M1 y M2 `[medido: results/paper-gaps/RESULT.md]`.
- **Plan:** `specs/ft_es_experiment/preregistration.md` §3 (E2) y Q6 («a igual tokens por pasada, interpolando, ¿quién tiene más puntaje?»), y `specs/paper_gaps/preregistration.md` §4 (M0 también a τ 0,6 y 0,55, desvío declarado antes de correr).

## Respuestas

### 1. NLD-3B y el español

- NLD adopta el dataset de pretraining de Nemotron Nano 2 `[fuente: fu2026nemotron §5.1, «we adopt the pretraining dataset in [22]»; registro group1-reading.md]`.
- Nano 2: «Our multilingual data has fifteen languages: Arabic, Danish, German, Spanish, French, Italian, Portuguese, Dutch, Polish, Swedish, Thai, Chinese, Japanese, Korean, and Russian.» `[fuente: arXiv 2508.14444v4, §2.3, leído hoy en el HTML]`. Libera la mayor parte de ese pretraining como Nemotron-Pre-Training-Dataset-v1, que incluye Nemotron-CC-v2 con «synthetic Q&A data translated into 15 languages» `[fuente: §1, misma lectura]`.
- En el componente Translated-Diverse-QA de `nvidia/Nemotron-CC-v2` (revisión `2669787c`) hay 47,9 M documentos en español y 43,3 B tokens [42,1; 45,0] con el tokenizer de NLD-3B, el 7,7 % del componente `[medido: reports/experiment_2_nemotron/training_data/data/census_by_language.csv, corrida del 2026-12-02]`.
- El SFT que usa NLD (Nemotron 3 Super) traduce ejemplos a seis idiomas, español incluido `[fuente: arXiv 2604.12374v1, §3.1.1 «Multilingual», leído hoy]`. No se cita en el paper para no sumar otra referencia: alcanza con el pretraining.
- **Lo que no se sabe:** qué parte de ese dataset muestreó NLD en cada etapa; el paper no lo dice y la receta liberada tampoco `[fuente: nota previa]`. La frase del paper tiene que decir «sus datos incluyen español», no «vio X tokens de español».
- **Contraste con Fast-dLLM v2:** 0 de 1.600 registros muestreados de su fuente pública están en español `[medido: convdata.*]`, y su paper no nombra idiomas `[fuente: group1-reading.md, nota 4]`.

### 2. Barrido de umbral

Puntos registrados (Q6), MGSM-es, n = 200 `[medido: mgsm-es_e2_points.csv]`:

| Modelo | τ | tokens por pasada | exactitud (%) |
|---|---|---|---|
| M0 | 0,9 | 2,27 | 83,5 |
| M0 | 0,7 | 2,99 | 81,5 |
| M0 | 0,6 | 3,32 | 79,5 |
| M0 | 0,55 | 3,56 | 74,5 |
| M2 | 0,9 | 3,08 | 84,0 |

- Interpolación registrada a igual tokens por pasada (3,08): M0 81,0 %, M1 83,6 %, M2 84,0 %; M2 − M0 = +3,0 puntos, sin intervalo `[medido: mgsm-es_e2_overlap.csv]`.
- Pareado por ítem (calculado hoy, exploratorio): M2 a τ 0,9 menos M0 a τ 0,7 = +2,5 puntos [−2,0; +6,5]; tokens por pasada +0,09 [+0,02; +0,16]. Contra M0 a τ 0,6: +4,5 [−1,0; +9,5] con −0,24 tokens por pasada. Contra M0 a τ 0,55: +9,5 [+4,0; +15,0].
- Roturas de palabra (exploratorio, detector sin validar): M0 a τ 0,7 rompe 0,66 cada 100 palabras contra 0,17 de M2 a τ 0,9; diferencia pareada +0,49 [+0,33; +0,66].
- **Lectura:** bajar el umbral del modelo sin adaptar casi iguala la velocidad de M2 (2,99 contra 3,08) con una diferencia de exactitud que 200 ítems no detectan. Con estos datos no se puede separar el fine-tune de un umbral más bajo en exactitud; sí en roturas de palabra, donde el umbral bajo rompe más `[hipótesis sobre la causa: el umbral bajo fuerza commits de baja confianza dentro de palabras]`.

### 3. La velocidad depende de la tarea

- fayyaz2026diffusion, abstract: «We find that the number of forward passes per token depends heavily on the task.» `[fuente: PDF local literature/pdfs/2610.25835-dlm-speed-tasks-languages.pdf, leído hoy]`.

## Enfoque elegido

- Registrar los números nuevos en `paper-acl/analysis/` (celdas de los CSV publicados; los pareados como `exploratory`).
- Sección 6 del paper: la evidencia de idiomas de NLD con la cita a Nano 2 y el conteo; Apéndice C: el detalle.
- Sección 7: decir sin rodeos que un umbral más bajo en M0 casi iguala la velocidad de M2 sin diferencia de exactitud detectable, con el dato de roturas; Apéndice G: la tabla del barrido.

## Preguntas abiertas

- ¿Cuánto del español de Nemotron-CC-v2 muestreó NLD? Solo lo pueden responder los autores.
- El barrido tiene una sola semilla y 200 ítems; la diferencia de +3 puntos a igual velocidad necesitaría unos 4 veces más ítems para detectarse `[hipótesis: cuenta aproximada con el ancho de los intervalos]`.
