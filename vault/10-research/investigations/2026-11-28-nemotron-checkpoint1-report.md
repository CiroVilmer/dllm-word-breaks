---
type: research
status: draft
created: 2026-11-28
updated: 2026-11-28
author: ciro
written_by: claude-code
tags: [research, nemotron, report, flores, preamble, checkpoint-1]
stage: 2
related: ["[[2026-11-26-nemotron-language-curve-design]]", "[[2026-11-21-checkpoint4-analysis]]", "[[2026-11-28-nemotron-smoke]]", "[[2026-11-28-ciro-nemotron-worker-launch]]"]
---

# Reporte en PDF del experimento A de Nemotron (checkpoint 1)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribe ANTES de tocar código y se enlaza desde el commit.

## Pregunta

Cómo armar el PDF en español del experimento A (checkpoint 1 del worker de Nemotron, corrida del 2026-11-28 en `fs-l4`) con los gráficos del diseño, las referencias del experimento 1 puntuadas con el mismo extractor de MGSM y una medición exploratoria del preámbulo de FLORES+ en español.

## Notas del vault y código existente consultados

- Notas: [[2026-11-26-nemotron-language-curve-design]] (§7: tablas T1-T6 y gráficos A1-A3, B1-B3); `specs/nemotron_experiment/preregistration.md` §5 (condición de L2R); [[2026-11-21-checkpoint4-analysis]] (preámbulos de FLORES+ y re-puntuación con la línea de la traducción); `results/nemotron/checkpoint-1/RESULT.md` y `COST.md` (salida del worker, sin revisión humana).
- Código que ya existe:
  - `scripts/nemotron_report.py` y `src/dllm_planners/analysis/nemotron.py`: T1-T6 y las figuras A1-A3 y B1-B3 con matplotlib (`uv run --with matplotlib`). Con `--ref-items` suma las celdas de referencia: Fast-dLLM v2 L2R y PARD (`cp4-dllm-*`), k = 2 y k = 4 (`cp1-main-*`) y Qwen2.5-7B AR (`cp3-ar-*`). Pide la columna `mgsm_final_correct`, así que las filas de referencia se regeneran con `bench.py rows`.
  - `scripts/bench.py rows|score --results-dir --runs-dir`: regenera las filas en otro directorio sin pisar los `items.csv` originales. Los run dirs de `cp1-main` están en el checkout hermano `dllm-planners-analysis/runs/` `[medido: ls, 2026-11-28]`.
  - `results/comparison-final/checkpoint-4/analysis/flores_preamble.py` y `flores_rescore.py` (cp4): la regla del preámbulo (la primera línea puntuada termina en ":" y hay texto después) y la regla de la línea de la traducción (puntuar la primera línea no vacía que sigue).
  - `reports/experiment_1/pdfkit.py` (maquetado con reportlab) y el patrón de `reports/checkpoint_4/` (`figures.py` + `build_*.py` + `README.md`).

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Ninguna nueva | - | El trabajo es de reporte sobre salidas ya medidas. Usa reportlab y matplotlib como en los reportes anteriores, por `uv run --with` y sin agregarlos al proyecto. Ninguna pregunta de esta nota se responde afuera del repo. |

## Qué existe

- **Reusar:**
  - `nemotron_report.py` para T1-T6 y A1-A3 con referencias (ningún número se calcula a mano);
  - `bench.py score/rows` para re-puntuar las referencias con `final_answer` y `broken_words@2` (decisión de Ciro del 2026-11-28: "las celdas de referencia de Fast-dLLM v2 y Qwen re-puntuadas igual", diseño §6);
  - `pdfkit.py` para el maquetado;
  - `scoring.flores` (`flores_text`, `score_hypotheses`) y `analysis.contrasts.chrf_f_score` para el chrF++.
- **Construir:**
  - `reports/experiment_2_nemotron/checkpoint_1/flores_preamble.py`, la versión del análisis del cp4 adaptada al formato de Nemotron;
  - `figures.py`, con las figuras extra (FLORES+ oficial contra línea de la traducción, costo en tokens);
  - `build_pdf.py` y `README.md`.

## Enfoque elegido

1. **Referencias** (CPU). Para `cp3-ar-{mgsm,flores}`, `cp4-dllm-{mgsm,flores}` y `cp1-main-{mgsm,flores}`, en `.cache/nemo-cp1-ref/` (gitignored): primero `bench.py score --metric broken_words@2 --taus 1.5,2.0` y después `bench.py rows`. Los `items.csv` del experimento 1 no se tocan.
2. **Tablas y figuras de registro.** Correr `uv run --with matplotlib python scripts/nemotron_report.py` con los `items.csv` de A, `--ref-items` y `--token-cost` hacia `results/nemotron/checkpoint-1/analysis/report-refs/`. Son las A1-A3 del diseño. B1 y B2 no existen sin el experimento B.
3. **Preámbulo de FLORES+** (exploratorio, no preregistrado). Lectura de las salidas `[medido, lectura de result.json del 2026-11-28]`:
   - en L2R y PARD en español, 500 de 962 salidas abren con `**Spanish sentence:**` y 163 con `Spanish sentence:`; después viene la traducción entre comillas y un bloque `**Explanation:**`;
   - en AR, 213 abren con `**Spanish sentence:**`.

   La regla del cp4 no detecta `**Spanish sentence:**` porque la línea termina en `**`. Regla adaptada:
   - una salida tiene preámbulo si su primera línea, sin `*`, `_`, `#` ni espacios a los costados, termina en ":" y hay una línea no vacía después;
   - en ese caso la línea de la traducción es la primera línea no vacía que sigue, sin marcas de markdown (`**`, `*`, `>`) ni comillas a los costados.

   La regla se aplica igual a las 10 celdas de Nemotron y a las de referencia. Por celda e idioma se informa: n, cuántas tienen preámbulo, cuántas cambian, el chrF++ de corpus oficial (comparado contra `chrf_stats` de `items.csv`) y el de la línea de la traducción, con IC95 por bootstrap sobre pares (10.000 remuestreos, semilla 0). Los puntajes oficiales siguen siendo el registro. Es una heurística revisada a ojo, no validada.
4. **Gate de L2R.** El PDF muestra las dos filas de T6 tal cual, más los ítems discordantes (PARD bien y L2R mal, y al revés), contados desde `items.csv`. No aplica la regla. La fila del español da [−2,5; 0,0]: el extremo superior es exactamente 0 `[medido: T6_paired_differences.csv]`, y la regla dice "excludes 0". Decide Ciro.
5. **PDF** en español con estas secciones: resumen, qué se corrió y costo, MGSM, velocidad, palabras rotas, FLORES+ (oficial, cortes y preámbulo), costo en tokens, decisiones pendientes y limitaciones. Cada número sale de un CSV, y cada tabla y figura lleva su fuente.

**Alternativas descartadas:**
- Sobrescribir los `items.csv` de referencia: `--results-dir` evita tocar lo que usan los análisis del cp4.
- Re-puntuar FLORES+ en la VM o volver a correr a 256 tokens: lo decide Ciro.

## Actualización (2026-11-28, pedido de Ciro): re-puntuación de FLORES+ sobre la traducción

Ciro pidió re-puntuar FLORES+ teniendo en cuenta cómo empieza Nemotron sus respuestas, con una medición validada. La regla del punto 3 se reemplazó.

**Causa** `[medido: campo text de datasets/gated/flores-plus-devtest-v1-main.jsonl]`:
- el prompt es una plantilla de completado que termina con la etiqueta del idioma de destino («English sentence: …» y, en la línea siguiente, «Spanish sentence:»);
- se manda como chat (`chat: true`);
- Nemotron responde repitiendo la etiqueta, casi siempre en negrita.

Que otro prompt la evite no se probó `[hipótesis]`.

**Relevamiento** de cómo empiezan las salidas `[medido, recuento sobre todas las salidas]`:
- etiqueta sola en la primera línea, con la traducción en la línea siguiente entre comillas, negrita, itálica o plana: 789 de 962 en L2R es;
- etiqueta y traducción en la misma línea: frecuente en k = 2 y k = 4, y en las referencias («La frase en español sería: "…"»);
- etiquetas sin dos puntos («The Spanish sentence is "…"»);
- oraciones reales con dos puntos («Danius dijo: …»), que la regla no debe tocar.

**Extractor** (`reports/experiment_2_nemotron/checkpoint_1/flores_extract.py`, 16 auto-tests):
1. saltea las líneas de etiqueta (terminan en «:» sin markdown y hay texto después), hasta 3, y una línea que repite la fuente después de una etiqueta;
2. saltea una etiqueta en la misma línea: corta (hasta 12 palabras), sin comillas y con una palabra como sentence, translation, traducción, oración o frase, seguida de «:» o de is / would be / translates to / sería y una comilla;
3. puntúa una sola línea, sin asteriscos y sin un par de comillas que la envuelva.

Se aplica igual a Nemotron y a las referencias.

**Validación** `[medido sobre la muestra]`:
- muestra estratificada al azar de 115 salidas (semilla 0): 14 es + 4 en por celda de Nemotron y 3 + 2 por referencia;
- la etiquetó un agente revisor que no escribió el extractor, viendo la oración fuente, la salida y el texto extraído; Claude Code controló 6 filas al azar (coincidieron) y releyó las que cambiaron entre versiones;
- extractor correcto en 110 de 115 (95,7 %): 68 de 70 en Nemotron es, 20 de 20 en Nemotron en, 22 de 25 en las referencias;
- corte oficial correcto en 65 de 115 (56,5 %).

Los 5 errores son casos raros que se dejan así: comentario en la misma línea (2), un preámbulo complejo, una traducción partida en dos líneas y una copia de la fuente en la primera línea.

**Chequeos sobre las 19.240 salidas** `[medido]`:
- con el corte oficial, `flores_rescore.py` reproduce exactamente el chrF++ de items.csv;
- también reproduce las palabras rotas (palabras y non_word + splice) y `out_words` en las 5 celdas de Nemotron; en Fast-dLLM v2 k = 2 y k = 4 difieren 6 salidas;
- el subtipo (non_word o splice) cambia en algunas salidas porque los «donantes» de un splice salen de toda la salida; el total no cambia;
- LID del texto puntuado en Nemotron L2R es: 25 % en español con el corte oficial y 99 % con el extractor.

**Resultado** `[medido, exploratorio, no preregistrado]`:
- chrF++ en→es con el extractor (oficial entre paréntesis): Nemotron L2R 48,9 (13,0), AR 47,4 (29,0), PARD 48,8 (12,9), k = 2 43,5 (27,1), k = 4 39,8 (30,9);
- referencias: Fast-dLLM v2 L2R 49,2 (43,5) y Qwen2.5-7B AR 50,9 (50,2);
- datos: `reports/experiment_2_nemotron/checkpoint_1/data/flores_rescore.csv`.

**Decisión pendiente (Ciro):** si el extractor pasa a ser el puntaje de FLORES+ del proyecto, lo que cambia OD-74, va a `scoring/flores.py` con tests y obliga a re-puntuar los checkpoints anteriores, o si se cambia el prompt.

## Preguntas abiertas

- ¿Cuenta la fila del gate de L2R en español ([−2,5; 0,0]) como "excluye 0"? Decide Ciro.
- ¿Se cambia el corte de FLORES+ (OD-74) para Nemotron, o se vuelve a correr con otro prompt o a 256 tokens? Decide Ciro, con la medición de esta nota.
- Que el preámbulo sea un rasgo del modelo y no del prompt es una `[hipótesis]`: no se probó otro prompt.
