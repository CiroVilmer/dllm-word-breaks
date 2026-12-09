---
type: experiment
status: draft
created: 2026-12-09
updated: 2026-12-09
author: ciro
written_by: claude-code
tags: [experiment, plan, paper, gpu, cpu, l4, vm, runs]
stage: both
hypothesis: "huecos H1-H7 de [[2026-12-09-paper-contribution-plan]] §7; análisis fijado en specs/paper_gaps/preregistration.md"
model: "fast-dllm-v2-7b (0661abf5), nemotron-labs-diffusion-3b (0d51902d) y sus adapters ft-es"
planner: "co-reveal top-k k = 1, 2, 4; PARD (threshold-prefix) τ 0,55-0,95"
dataset: "MGSM main (es, en) y mgsm11 main (es, en, de, fr, ru), 200 problemas por idioma"
commit: ""
result: ""
related: ["[[2026-12-09-paper-gap-runs]]", "[[2026-12-09-paper-contribution-plan]]", "[[runbook-gcp-l4]]", "[[2026-12-05-ft-es-eval]]", "[[open-questions]]"]
---

# Plan de corridas para cerrar los huecos del paper (H1-H7)

> **Plan, no resultados. Nada corrió todavía y nada tiene revisión humana.** Investigación: [[2026-12-09-paper-gap-runs]]. Análisis de cada celda nueva, fijado antes de lanzar: `specs/paper_gaps/preregistration.md`. Evidencia de las dos evaluaciones de subagente: `specs/paper_gaps/evidence/`. Los costos son proyecciones desde tiempos medidos `[hipótesis]`. Lanzar necesita el OK explícito de Ciro.

## Resumen

| # | Hueco | Qué | Dónde | Costo | Estado |
|---|---|---|---|---|---|
| G1 | H2 | `co-reveal` top-k k = 2, Fast-dLLM v2 7B, MGSM es+en, B = 16: réplica de una celda del checkpoint 1 en la otra VM | `fs-l4` | ~0,35 L4-h | aprobado (Ciro, 2026-12-09); falta el OK de lanzamiento |
| G2 | H4 | `co-reveal` top-k k = 1 y k = 4, Nemotron 3B, mgsm11 es, en, de, fr, ru, B = 32 | `fs-l4` | ~1,6 L4-h | aprobado; falta el OK de lanzamiento |
| G3 | H4 | Lo mismo en Fast-dLLM v2 7B, B = 16 | `fs-l4` | ~1,9 L4-h | aprobado (Ciro, 2026-12-09); falta el OK de lanzamiento |
| G4 | H3 | ft-es checkpoint 3: {M0, M1, M2} × PARD τ {0,7; 0,8; 0,95} y M0 a τ 0,6 y 0,55, MGSM-es (worker) | `fs-l4` | ~1,4-1,6 L4-h, tope 2,5 | aprobado; falta `HUMAN_APPROVED` del checkpoint 2 y el OK de lanzamiento |
| C1 | H1 | Etiquetar las hojas det2 que ya existen (tabla 36) | personas | 0 cómputo | propuesto (Ciro: lo que menos trabajo pida) |
| C3 | H6 | `flores_extract` como puntaje secundario de FLORES+ en el experimento 1 | laptop | minutos | aprobado (Ciro, 2026-12-09) |
| C4 | paso 7 | `bench.py rows` de las specs del paper con el código actual | laptop | ~30-60 min de CPU | propuesto |
| C5 | H2, H4 | Comparaciones y análisis después de traer las corridas | laptop | minutos | después de G1-G3 |
| — | H5 | Hoja ciega del extractor `final_answer` | — | — | **a conversar** (Ciro, 2026-12-09) |
| — | H7 | Sin celda nueva en este lanzamiento; la lectura posible sale de G1 (otra VM) y de G2/G3 (otra composición de batch) | — | 0 | **a conversar** (Ciro, 2026-12-09) |

Total de GPU: **~5,3-5,5 L4-h** (G1 + G2 + G3 + G4), unos 4,5-5 USD a ~0,85 USD/h en `g2-standard-8` `[hipótesis: precio de terceros, runbook]`. Todo corre en `fs-l4`, el proyecto de Franco, y gasta sus créditos.

## Orden y reglas de corte

1. **G1 (H2)**, lo más barato: `bench.py run --max-hours 0.6`.
2. **G2 (H4, Nemotron)**: `--max-hours 2.5`.
3. **G3 (H4, Fast-dLLM v2)**: `--max-hours 3.0`.
4. **G4 (H3)** con el worker de ft-es: su tope de 2,5 L4-h y su regla de admisión (corta celdas enteras desde el final, nunca ítems). Las dos celdas nuevas de M0 van últimas, así que son las primeras en caer.

- G1 a G3 los corre `specs/paper_gaps/run_gpu.sh`, en orden y de a una spec. Cada spec pasa por `plan --check-prompts`, `run --max-hours --no-report`, `report`, `broken_words@2` (score y aggregate) y `rows`. Ante cualquier paso que falle, el script se detiene y lo anota; no reintenta nada. Log: `results/paper-gaps/RUNLOG.md`; al terminar escribe `results/paper-gaps/GPU_DONE`.
- G4 arranca después de `GPU_DONE`: usa la misma GPU.
- Tope de la VM: `--max-run-duration=10h`, fijado con la VM detenida (runbook E2). Es la suma de los topes (0,6 + 2,5 + 3,0 + 2,5 = 8,6 h) más ~10 % y unos minutos de preparación.
- Al final, el auto-stop del worker de ft-es (`autostop-ftes.sh`, `AUTOSTOP_CHECKPOINT=3`) apaga la VM cuando no queda nada corriendo.

## Antes de lanzar

1. Ciro: `! gcloud auth login` (las credenciales de `gcloud` vencieron; no pude ver el estado de las VMs).
2. Ciro aprueba el lanzamiento. La rama `cv/exp-paper-gap-runs` se mergea a `main`.
3. Ciro crea `results/ft-es/checkpoint-2/HUMAN_APPROVED` en `fs-l4`. Lo crea solo una persona, después de leer `results/ft-es/checkpoint-2/RESULT.md` y antes del paso 9. El lanzador lo acepta solo si es posterior al último `LAUNCH END` del checkpoint 2 (runbook E4).
4. `fs-l4`: detener, `gcloud compute instances set-scheduling fs-l4 --zone us-central1-a --max-run-duration=10h --instance-termination-action=STOP`, y `start` (runbook E2; si hay falta de stock, reintentar). Si `nvidia-smi` falla, ver «Si algo falla» del runbook (kernel sin módulo de NVIDIA).
5. Código: `git bundle create main.bundle main` en la laptop, `gcloud compute scp` a `/tmp/main.bundle` y `results/ft-es/launch/s4-update.sh` como `franco`. Eso deja el worktree `~/dllm-ft-es` en `cv/ftes-eval` = `main` nuevo. El checkout de Franco (`~/dllm-planners`) solo recibe una referencia remota, y todo corre en `~/dllm-ft-es`.
6. En `~/dllm-ft-es`: `uv sync --locked`; `uv run python scripts/fetch_dictionaries.py --lang de --lang fr --lang ru` (para `broken_words@2`; chequea sha256); `df -h .` (≥ 40 GB libres).
7. **G1-G3**, en tmux, como `franco`, desde `~/dllm-ft-es`:
   `GAPS_SPECS="gap-h2-mgsm:0.6 gap-h4-nemo-mgsm5:2.5 gap-h4-v2-mgsm5:3.0" bash specs/paper_gaps/run_gpu.sh`
8. Al aparecer `results/paper-gaps/GPU_DONE`, mirar `RUNLOG.md`.
9. **G4**: `AUTOSTOP_CHECKPOINT=3 WORKER_MAX_BUDGET_USD=<monto> WORKER_MIN_DISK_GB=40 bash results/ft-es/launch/s4-launch.sh` (worker y auto-stop). El lanzador del worker exige el `HUMAN_APPROVED` del paso 3.

## G1: H2, réplica de una celda en la otra VM

- **Planner:** count rule top-k (k = 2) × grouping `co-reveal`, sin brazo. Modelo Fast-dLLM v2 7B, engine `batched`, B = 16, filas terminadas `keep`, greedy, semilla 0, tope 512. Datos: MGSM main, es y en (400 ítems). Spec `configs/experiments/gap-h2-mgsm.yaml`.
- **Misma configuración que el checkpoint 1:** su `cell_id` es `7b62fe0222d0`, igual al de la celda `k2-b16` de `cp1-main-mgsm` `[medido: plan e items.csv, 2026-12-09]`.
- **Por qué esta y ninguna otra:** la pregunta es si las dos VMs calculan los mismos tokens. Todos los planners usan los mismos forwards, así que alcanza con una celda. k = 2 es la referencia de los brazos (R3), y más barata que las otras celdas que mezclan VMs: 1.079 s contra 1.863 de k = 1 y 1.369 de threshold, en MGSM `[medido: checkpoint-1/COST.md]`. No se repiten k = 1, threshold ni IFEval (Ciro, 2026-12-09).
- **Comparación** (laptop): `batch_agreement.py --replicate` contra `../dllm-planners-analysis/runs/cp1-main-mgsm-fast-dllm-v2-7b-k2-b16-s0`. Lecturas fijadas en el preregistro §2: 400/400 idénticos significa que la mezcla de VMs no cambia los tokens de esa celda. Con menos, se reporta el tamaño y Ciro decide si se repite algo más.

## G2 y G3: H4 en Nemotron 3B y en Fast-dLLM v2 7B

- **Planners:** top-k × `co-reveal` con k = 1 y k = 4. Datos: mgsm11 main en es, en, de, fr, ru, 1.000 ítems por celda; las filas es/en son idénticas a MGSM main `[medido]`. Specs:
  - `configs/experiments/gap-h4-nemo-mgsm5.yaml`: B = 32 con padding, como `nemo-a` y `nemo-b`.
  - `configs/experiments/gap-h4-v2-mgsm5.yaml`: B = 16, como el checkpoint 1.
- **Por qué estos idiomas:** son los de MGSM con espacios entre palabras, diccionario Hunspell y salidas usables (sw y te dieron salidas topadas o truncas; bn no tiene diccionario; ja, zh y th no separan palabras). Proporción de palabras de varios tokens en las preguntas de MGSM, Qwen2.5 / Nemotron: en 4 / 6 %, fr 28 / 16 %, es 33 / 23 %, de 36 / 26 %, ru 53 / 50 % `[medido: specs/paper_gaps/evidence/h4_word_mix/]`.
- **Por qué es/en otra vez:** deja los cinco idiomas en una corrida y una máquina. Además da una réplica con otra composición de batch: en Nemotron, de la celda k = 4 de `nemo-a-mgsm`; en v2, de las k = 1 y k = 4 del checkpoint 1, que también estaban en otra VM. Esa réplica es lo que H7 quería medir.
- **Costo:**
  - Nemotron ~1,6 L4-h: k = 1 = 1.000 × ~4,0-4,2 s, tomando el costo de L2R, que también revela un token por forward; k = 4 = 1.000 × ~1,3-1,6 s `[medido: Nemotron COST.md; el costo de k = 1 es hipótesis por analogía]`.
  - v2 ~1,9 L4-h: 1.000 × 4,66 s y 1.000 × 1,80 s `[medido: checkpoint-1/COST.md, es/en; de/fr/ru supuestos iguales]`.
- **Análisis** (preregistro §3):
  - por idioma, la suba de palabras rotas de k = 1 a k = 4, Δ_L;
  - contra inglés, C_L = Δ_L − Δ_en, con bootstrap pareado por problema, Holm sobre 4 idiomas por modelo y la regla de la tabla 37;
  - Δ_L contra la proporción de palabras de varios tokens, y la descomposición por mezcla de palabras (Kitagawa-Oaxaca por tokens por palabra), descriptivas.
  - Antes de leer números, un test reproduce la fila MGSM de la tabla 37 con el código generalizado.

## G4: H3, checkpoint 3 de ft-es

- `ft-es-c3-tau.yaml`, 11 celdas: las 9 preregistradas ({M0, M1, M2} × PARD τ {0,7; 0,8; 0,95}) y M0 a τ 0,6 y 0,55, al final. MGSM-es, B = 32. El punto τ 0,9 sale del checkpoint 1.
- **Las dos celdas nuevas de M0** son un desvío declarado antes de correr (Ciro, 2026-12-09), registrado en `specs/ft_es_experiment/preregistration.md` §3 y en el prompt del worker.
  - Motivo: con la grilla preregistrada, M0 llega a ~3,03 tokens por forward, el borde del punto de M2 a τ 0,9 (3,08).
  - Estimación para τ 0,6 y 0,55: ~3,45 y ~3,74 `[hipótesis: contrafáctico sobre las trazas, calibrado a τ 0,9 y con conf_scale]`.
  - Con eso, el tramo que cubren los tres modelos (lo que compara `e2_curves`) pasa de ~2,55-3,03 a ~2,55-3,64 `[hipótesis]`.
- **Mismo adapter que el checkpoint 1** (PEFT, sin pesos fusionados ni compactación): el checkpoint 3 no mide reloj, y así los puntos τ 0,9 son comparables.
- **Costo:** 2.200 × ~2,56 s ≈ 1,6 L4-h con cargas `[medido: s/muestra del checkpoint 1 de ft-es]`. Con la reserva de 0,4 h entra en el tope de 2,5.

## Trabajo de CPU

- **C1 (H1).** Etiquetar `results/comparison-final/checkpoint-0/annotation-det2/annotation-{es,en}.csv` (150 filas por idioma) y, una segunda persona, `annotation-{es,en}-second.csv` (100 por idioma).
  - Siguen el diseño preregistrado de la tabla 36 y se sortearon de las celdas de la tabla 37 (k = 1, k = 4 y τ 0,9 del piloto).
  - Las etiquetas (`row_id,label`, `broken`/`ok`) van a `results/comparison-final/human_labels/` como `annotation-<lang>-labels.csv` y `annotation-<lang>-second-labels.csv`. La tabla 36 la calcula `analysis/table36.py`.
  - Las claves están en la laptop: quien etiquete no las abre.
  - Alcance: validan det2 sobre Fast-dLLM v2 es/en, no sobre los brazos, PARD, Nemotron ni de/fr/ru.
- **C3 (H6).** Agregar `scoring/flores_extract.py` como tercera columna al re-puntaje que ya existe (`results/comparison-final/checkpoint-4/analysis/flores_rescore.py`: checkpoints 1, 3 y 4, con la regla de la línea de traducción).
  - Salida: chrF++ con el corte oficial (sigue siendo el primario) y con el extractor, lado a lado, y los contrastes de FLORES+ recalculados.
  - Es una sensibilidad declarada, con el mismo extractor de Nemotron y ft-es.
  - Se corre en la laptop y no necesita la VM.
- **C4 (paso 7).** Regenerar `items.csv` con el código actual, para que el experimento 1 tenga `mgsm_final_answer`. Antes, copia de seguridad de cada `items.csv`.
  - cp2-cp4, Nemotron y ft-es: `bench.py rows <spec>` en la laptop, donde están las corridas y las filas puntuadas.
  - cp1-main: copiar las filas puntuadas con det2 de la copia hermana (`../dllm-planners-analysis/results/cp1-main-*/metrics/broken_words@2/`), que son las que usó la tabla 37, y correr `bench.py rows <spec> --runs-dir ../dllm-planners-analysis/runs`.
  - cp1-llada y cp0: sin corridas locales, quedan como están (sin `final_answer`).
  - Chequeo: los totales de palabras rotas y los puntajes de cada `items.csv` nuevo igualan a los del viejo.
- **C5.** Traer de la VM, con `tar` y `gcloud compute scp` (runbook, Parte D):
  - `runs/gap-*`, `results/gap-*`, `results/paper-gaps`;
  - `runs/ft-es-c3-tau-*`, `results/ft-es-c3-tau`, `results/ft-es/checkpoint-3`.

  Después, en la laptop:
  - la comparación de G1;
  - la réplica de batch de G2 y G3 (preregistro §3.5);
  - el análisis de H4, con antes el test que reproduce la fila MGSM de la tabla 37 (preregistro §3.9).

## A conversar (Ciro, 2026-12-09)

- **H5.** La propuesta era reusar `runs/extractor-eval/2026-11-27/`: 120 filas sin etiquetar, de Qwen AR (checkpoint 3) y PARD de Fast-dLLM v2 (checkpoint 4), es y en. Se le sumaban 160 filas de Nemotron: PARD y AR, es/en y los 9 idiomas de mgsm11. Eran unas 2-2,5 h de una persona.
- **H7.** Si alcanza con leerlo desde G1 y desde las réplicas de batch de G2/G3, o si hace falta una corrida dedicada. Una segunda semilla greedy no cambia los tokens (preregistro §5).
- Presupuesto de API del worker de ft-es (`WORKER_MAX_BUDGET_USD`).

## No revisado por una persona

Todo: los costos, el argumento de una sola celda para H2, la elección de idiomas, las estimaciones de los subagentes y el diseño de C1-C5.
