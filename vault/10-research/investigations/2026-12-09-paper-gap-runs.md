---
type: research
status: draft
created: 2026-12-09
updated: 2026-12-09
author: ciro
written_by: claude-code
tags: [research, paper, gpu, cpu, l4, runs, validation, annotation, preregistration]
stage: both
related: ["[[2026-12-09-paper-contribution-plan]]", "[[2026-12-09-paper-gap-runs-plan]]", "[[runbook-gcp-l4]]", "[[open-questions]]", "[[2026-12-05-ft-es-eval]]", "[[2026-11-21-checkpoint4-analysis]]"]
---

# Corridas que cierran los huecos H1-H7 del paper: qué existe y qué se arma

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]) para preparar las corridas de la sección 7 de [[2026-12-09-paper-contribution-plan]]. **Nada de esta nota tiene revisión humana.** No se corrió nada en GPU. Las decisiones de Ciro tomadas en la sesión están marcadas «(Ciro, 2026-12-09)».

## Pregunta

¿Qué hace falta correr (GPU y CPU) para cerrar H1-H7, reusando planners, engines y scripts que ya existen, sin tocar código de decodificación y con el análisis de cada celda nueva fijado antes de lanzar?

## Notas del vault y código existente consultados

- Notas: [[2026-12-09-paper-contribution-plan]] (§1, §6, §7), [[runbook-gcp-l4]], [[open-questions]] (secciones Nemotron y ft-es), [[2026-12-05-ft-es-eval]].
- Preregistros: `specs/comparison_experiment/checkpoint-4/preregistration.md`, `specs/ft_es_experiment/preregistration.md`; `results/comparison-final/checkpoint-4/RESULT.md` («Failures»).
- Código: `scripts/bench.py` (`plan`, `run --max-hours`, `rows --runs-dir`), `scripts/batch_agreement.py --replicate`, `scripts/annotation_sheet.py` y `analysis/annotation.py`, `analysis/table36.py`, `analysis/table37.py`, `scripts/extractor_eval.py`, `scoring/flores_extract.py`, `results/comparison-final/checkpoint-4/analysis/flores_rescore.py`, `bench/execute.py` (semillas), `specs/ft_es_experiment/worker/prompt.md` (checkpoint 3), `results/ft-es/launch/`.

## Fuentes externas

Ninguna nueva: todo lo que decide esta nota es del repo. Las lecturas de literatura del plan siguen en [[2026-12-09-paper-contribution-plan]].

## Qué existe

**Dónde están las corridas** `[medido: launch-env.txt de cada checkpoint y listado de runs/, 2026-12-09]`:

| Experimento | VM | Directorios de corrida en la laptop |
|---|---|---|
| Comparación, checkpoints 0 y 1 | `dllm-research-l4` (Ciro) | checkpoint 1 main en la copia hermana `../dllm-planners-analysis/runs/` (15 celdas); LLaDA y checkpoint 0, no |
| Comparación, checkpoints 2 a 4 | `fs-l4` (Franco) | `runs/` (todas) |
| Nemotron, checkpoints 1 y 2 | `fs-l4` | `runs/` (`nemo-a-*`, `nemo-b-mgsm11`) |
| ft-es, checkpoints 1 y 2 | `fs-l4`, worktree `~/dllm-ft-es` | `runs/` (`ft-es-c1-*`, `ft-es-c2-*`) |

No pude confirmar que las VMs sigan existiendo: `gcloud` pide `gcloud auth login` de nuevo.

**Por hueco:**

- **H1.** Las hojas ciegas con det2 **ya existen**: `results/comparison-final/checkpoint-0/annotation-det2/` (2026-11-11, commit `ec412ce`), sorteadas con `annotation_sheet.py` (semilla 0, Zipf τ 1,5) de las filas del piloto del checkpoint 0 re-puntuadas con det2. El diseño es el de la tabla 36 (decisión de Ciro del 2026-11-08): por idioma 100 palabras marcadas y 50 de varios tokens sin marcar, repartidas por igual entre celdas; hoja de segunda persona con 50 marcadas + las 50 sin marcar. Las celdas del piloto son las de la tabla 37 (`top-k` k = 1, k = 4 y threshold τ 0,9, Fast-dLLM v2 7B, B = 16, los tres benchmarks) `[medido: cp0-pilot-*.yaml]`. Las claves están gitignoreadas, pero viven en la laptop. El README de esa carpeta dice «Label these». El prompt de arranque daba por hecho que las hojas eran las de det1: no sabía de esta carpeta. Para puntuar las etiquetas ya existe `analysis/table36.py` (precisión con Wilson y kappa; lo usa `table37.py --validation`).
- **H2.** `batch_agreement.py --replicate` acepta «una corrida repetida en otra VM» y lee los manifests viejos del checkpoint 1: el auto-chequeo de `cp1-main-mgsm…-k2-b16` contra sí misma da 400/400 `[medido, 2026-12-09]`. Entre el commit del checkpoint 1 (`6276f06`) y `HEAD` no cambió el camino de Fast-dLLM v2: `decoding/`, `tokenization/` y el registro cambian solo para Nemotron y los adapters, y `uv.lock` solo **agrega** paquetes (accelerate, peft, mcp, …), sin cambiar torch ni transformers `[medido: git diff]`. El titular de R3 (−4,92) junta MGSM (200 ítems) con IFEval (463); solo MGSM da −2,37 `[medido: checkpoint-2/plots/data/contrasts.csv]`.
- **H3.** El checkpoint 3 de ft-es está listo: spec, sección del worker (`bench.py run` de `ft-es-c3-tau.yaml` + `ft_report.py`, sin timing) y `bench.py plan --check-prompts` sin problemas en la laptop `[medido, 2026-12-09]`. Falta `results/ft-es/checkpoint-2/HUMAN_APPROVED`. El checkpoint 3 no mide reloj, así que la pregunta de pesos fusionados y compactación no lo afecta. Las celdas a τ 0,9 de M1 y M2 se decodificaron con el adapter PEFT; para que el barrido sea comparable conviene seguir igual `[hipótesis: los pesos fusionados pueden cambiar tokens en bf16]`.
- **H4.** Las filas es/en de `mgsm11-cot-0shot-v1-main` son idénticas a las de `mgsm-cot-0shot-v1-main` (400 de 400) `[medido]`. `broken_words@2` ya puntúa de, fr y ru (`nemo-b-mgsm11`). Las tres specs de borrador (H2; H4 en Nemotron; H4 en Fast-dLLM v2) pasan `plan --check-prompts` sin problemas, incluido `mgsm11` en Fast-dLLM v2 `[medido, 2026-12-09]`. `analysis/table37.py` tiene es/en fijos: hace falta generalizarlo a un par (L, en). Proporción de palabras de varios tokens en las salidas `[medido: summary_broken_words_v2.csv, τ 1,5]`: Nemotron en 7 %, fr 20 %, es 24 %, de 31 %, ru 58 %; Fast-dLLM v2 en 3 %, es 28 %. Piso del detector sin co-reveal (Nemotron AR, non_word + splice cada 100 palabras): en 0,01, fr 0,05, es 0,08, ru 0,40, de 0,48.
- **H5.** `extractor_eval.py export` existe. Hay una exportación sin etiquetar del 2026-11-27 en `runs/extractor-eval/` (120 filas: Qwen AR del checkpoint 3 y PARD del checkpoint 4). Nemotron no está cubierto. El script sortea al azar por celda, no por idioma.
- **H6.** Hay dos reglas de traducción. `scoring/flores_extract.py` (etiqueta en su propia línea, etiqueta en la misma línea y limpieza de markdown) es la que usan Nemotron y ft-es. La «regla de la línea de traducción» de `checkpoint-4/analysis/flores_rescore.py` es descriptiva, cubre solo la etiqueta en su propia línea y ya re-puntúa los checkpoints 1, 3 y 4. Para el experimento 1, los `items.csv` no guardan el texto: hace falta leer los directorios de corrida.
- **H7.** Con decodificación greedy, la semilla no cambia nada en top-k, threshold ni PARD. La semilla de cada muestra solo alimenta el RNG (`bench/execute.py`, `sample_seed`), que usan los brazos `random-paced` y el muestreo. Los batches se arman ordenando por largo del prompt, sin semilla. Una «segunda semilla» daría, en la misma máquina, los mismos tokens `[hipótesis: por construcción; el checkpoint 4 midió 400/400 idénticos al repetir PARD]`. Lo que de verdad varía entre corridas es la composición del batch y la máquina: en el piloto, pasar de B = 1 a B = 16 cambió el acierto en el 24,5 % de los ítems en español `[medido: checkpoint 0]`.
- **Paso 7 (rows).** Los `items.csv` del experimento 1 (cp0 a cp4) no tienen `mgsm_final_answer` ni `mgsm_final_correct`: son anteriores a ese extractor. Los de Nemotron y ft-es, sí `[medido: encabezados]`. `bench.py rows` acepta `--runs-dir`, así que el checkpoint 1 se puede regenerar en la laptop desde la copia hermana. Las filas puntuadas de `broken_words@2` (`results/*/metrics/`, gitignoreadas) faltan en esta copia para cp1, pero están en la hermana.

## Enfoque elegido

Detalle por celda, costos y orden: [[2026-12-09-paper-gap-runs-plan]]. Análisis fijado antes de correr: `specs/paper_gaps/preregistration.md`.

- **H2: una sola celda.** Ciro descartó IFEval y no quiere repetir planners sin un motivo claro (Ciro, 2026-12-09). Se corre `co-reveal` `top-k` k = 2 en MGSM en `fs-l4`, con los ajustes del checkpoint 1, y se compara token a token con la celda original. Así se mide si las dos VMs dan lo mismo, que es la duda que mezcla R3 y R4. No se repite nada más: si difieren, se reporta el tamaño y se decide aparte.
- **H4 en Nemotron: una spec con es, en, de, fr y ru**, k = 1 y k = 4 en la misma corrida. El análisis generaliza la tabla 37 a (L, en) y se valida reproduciendo la fila MGSM de la tabla 37 antes de leer datos nuevos.
- **Fast-dLLM v2 en H4** (Ciro pidió evaluarlo con un subagente). Scripts en `specs/paper_gaps/evidence/h4_word_mix/`. Resultados `[medido, exploratorio, sin revisión humana]`:
  - Las palabras rotas caen solo en palabras de varios tokens.
  - A igual cantidad de tokens por palabra, el español rompe más que el inglés: 1,8-2,3× en v2 y 1,4-1,7× en Nemotron.
  - La mezcla de palabras explica entre el 39 y el 94 % de la suba extra del español en v2, según la referencia, y entre el 59 y el 88 % en Nemotron, con IC solapados.
  - El subagente recomienda correr los dos modelos, con evidencia débil. Decide Ciro.
  - De ahí sale una métrica nueva para el preregistro: la descomposición por mezcla de palabras (Kitagawa-Oaxaca por cantidad de tokens por palabra).
- **τ extra de M0 en H3** (Ciro pidió evaluarlo y le pareció bajo 0,5). Un contrafáctico de un paso sobre las trazas (`specs/paper_gaps/evidence/h3_tau/`) estima que, con la grilla preregistrada, M0 llega a ~3,03 tokens por forward. Eso queda en el borde del punto de M2 a τ 0,9 (3,08). La estimación reproduce exacto τ 0,9 y las corridas reales con `conf_scale` de M1 `[medido]`. Más abajo de τ 0,7 es extrapolación. Propuesta: M0 a τ 0,6 y 0,55.
- **H1: etiquetar las hojas det2 que ya existen.** Es lo que menos trabajo agrega (Ciro pidió eso): no hay que sortear nada y siguen el diseño preregistrado de la tabla 36. Su límite es que validan det2 sobre las celdas de la tabla 37 de Fast-dLLM v2, no sobre los brazos, PARD ni Nemotron.
- **H3:** se corre como está preregistrado, con el adapter PEFT como en el checkpoint 1. Qué τ agregar para M0 lo evalúa un subagente con las trazas (Ciro, 2026-12-09).
- **Decisiones de Ciro (2026-12-09)** sobre las evaluaciones:
  - H4 corre en los dos modelos.
  - M0 suma τ 0,6 y 0,55 (desvío declarado en el preregistro de ft-es).
  - H6: `flores_extract` como columna secundaria; el corte oficial sigue siendo el primario.
  - H5 y H7 quedan fuera de este lanzamiento, para conversar. La propuesta de H5 era una hoja que reusa la exportación del 2026-11-27 y suma Nemotron. La de H7, ninguna celda nueva: la réplica sale de H2 (otra VM) y de las celdas es/en de H4 (otra composición de batch).

Descartado: correr k = 1 y threshold otra vez (Ciro no quiere repetir planners sin motivo, y la réplica de una celda alcanza para la pregunta de las VMs); re-sortear H1 desde las celdas main (mismo trabajo humano, se aparta del diseño preregistrado); una segunda semilla greedy (no cambia los tokens).

## Preguntas abiertas

- ¿Siguen existiendo `dllm-research-l4` y `fs-l4`? Hace falta `gcloud auth login`.
- Las claves de las hojas det2 y de la exportación del extractor están en la laptop: quien etiquete no puede abrirlas. Si etiqueta Ciro, conviene sacarlas de la laptop antes.
- det2 en de, fr y ru no tiene validación humana, y su piso sin co-reveal es 5 a 50 veces el del inglés: el contraste entre idiomas resta el piso dentro de cada idioma, pero no corrige diferencias de sensibilidad del detector `[hipótesis]`.
- La corrida en `fs-l4` gasta los créditos del proyecto de Franco.
