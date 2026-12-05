---
type: log
status: active
created: 2026-12-01
updated: 2026-12-01
author: ciro
written_by: claude-code
tags: [log, nemotron, worker, vm, l4, checkpoint-1, checkpoint-2, report, flores, training-data, stage-2]
stage: 2
branch: "cv/exp-nemotron-cp1 (mergeada a main), cv/docs-nemotron-runs-wrapup"
prompt: "[[2026-12-01-ciro-nemotron-language-finetune-design]]"
related: ["[[2026-11-28-ciro-nemotron-worker-launch]]", "[[2026-11-28-ciro-nemotron-smoke-run]]", "[[2026-11-28-nemotron-checkpoint1-report]]", "[[2026-11-29-nemotron-checkpoint2-report]]", "[[2026-12-01-training-data-nemotron-fastdllm]]", "[[2026-11-26-nemotron-language-curve-design]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# 2026-12-01 Nemotron: corridas de los checkpoints 1 y 2, reportes, merge a main y datos de entrenamiento

> Sesión de Claude Code con Ciro, del 2026-11-28 al 2026-12-01. Consumió el prompt [[2026-11-28-ciro-nemotron-worker-launch]]. **Nada de lo que sigue tiene revisión humana**, salvo las decisiones marcadas como de Ciro.

## Objetivo de la sesión

Lanzar el worker de los checkpoints 1 (experimento A) y 2 (experimento B) de Nemotron en `fs-l4`, seguirlo hasta el final y traer los resultados. A pedido de Ciro, además:
- armar los PDFs de los dos checkpoints;
- re-puntuar FLORES+ teniendo en cuenta cómo empieza Nemotron sus respuestas;
- mergear todo a `main`;
- proponer una estructura de paper;
- investigar los tokens de entrenamiento de Nemotron y de Fast-dLLM v2.

## Qué se hizo

**PR #37 y preparación de la VM**
- PR #37 mergeado a pedido de Ciro: `main` = `9f8992b`. Corté la suite completa local porque Ciro dijo que ya se había corrido en la sesión anterior.
- La VM `fs-l4` tuvo tope de 8 h y arrancó a las 19:42Z.
- Antes de cambiar de rama:
  - los 54 archivos sin trackear del cp4 resultaron idénticos a `main` `[medido: hash-object]` y quedaron respaldados en `~/cp4-untracked-backup.tgz`;
  - los worktrees del smoke se borraron después de verificar que no se perdía nada.
- `main` llegó por bundle, y después corrieron `uv sync`, los diccionarios y el build de `mgsm11`.
- El preflight dio `plan --check-prompts` sin problemas y `test_worker_scripts` 82 passed con `flock` real.
- `autostop-nemo.sh` (`~/` en la VM, fuera del repo) es la copia del auto-stop con las rutas de Nemotron; se probó en dry-run en 5 casos.

**Checkpoint 1 (experimento A)**
- Lanzado a las 19:55:05Z. Monitoreo cada 30 minutos con un cron de la sesión y un detector de `DONE`/`LAUNCH END`.
- La ventana del auto-stop se extendió a 40 min, para poder copiar antes del apagado.
- Terminó con `DONE` y `LAUNCH END exit=0` a las 23:21:02Z `[medido]`.
- Bajada con sha256 verificados; la VM se detuvo a las 23:30Z.

**Reporte del checkpoint 1** (`reports/experiment_2_nemotron/checkpoint_1/`, nota [[2026-11-28-nemotron-checkpoint1-report]])
- **Referencias re-puntuadas.** Las referencias del experimento 1 se re-puntuaron con `final_answer` y `broken_words@2` mediante `bench.py score/rows --results-dir .cache/nemo-cp1-ref`. Las filas quedaron idénticas a las originales en todas las columnas que comparten `[medido]`.
- **FLORES+.**
  - Hallazgo: el prompt es una plantilla que termina en «Spanish sentence:» y Nemotron la repite antes de traducir, así que el corte oficial puntúa la etiqueta.
  - Extractor `flores_extract.py`, con 16 auto-tests.
  - Validación sobre 115 salidas etiquetadas por un agente revisor: el extractor acierta en 110 y el corte oficial en 65 `[medido]`.
  - Re-puntuación con chequeos de reproducción contra `items.csv`.
- **Tablas conjuntas.** Puntaje, velocidad y palabras rotas de los dos benchmarks lado a lado. El cuadro 10 (puntajes) quedó debajo del 9, como pidió Ciro.

**Archivos humanos**
- `HUMAN_APPROVED` del checkpoint 1: lo escribió Ciro.
- `L2R_DECISION.md` (`l2r: skip`): la decisión es de Ciro; lo escribió Claude Code a su pedido explícito, y el archivo lo dice.

**Checkpoint 2 (experimento B)**
- Hubo ~2 h de stockout de L4. La VM arrancó a las 02:49Z y el worker a las 02:53:33Z.
- Terminó con `DONE` y `LAUNCH END exit=0` a las 05:41:36Z `[medido]`. La VM se detuvo a las 05:46:51Z.

**Reporte del checkpoint 2** (`reports/experiment_2_nemotron/checkpoint_2/`, nota [[2026-11-29-nemotron-checkpoint2-report]])
- B1-B3, más cuadros por idioma con AR, PARD y su diferencia pareada.
- Largo de las salidas para cuantificar lo de telugu y suajili.

**Merge y discusión**
- `cv/exp-nemotron-cp1` pusheada y mergeada a `main` (`f58bd61`). Codex se salteó por decisión de Ciro; `ruff check` limpio; 127 tests que leen contenido del repo, en verde.
- Lectura general y propuesta de estructura del paper (en el chat): el eje pasa a ser «planner, paralelismo o modelo». Como cierre propuse Fast-dLLM v2 en los 9 idiomas más el análisis del costo por palabra.
- Investigación de datos de entrenamiento: [[2026-12-01-training-data-nemotron-fastdllm]].

## Decisiones

- Mergear el PR #37 antes de lanzar (Ciro).
- Max-run-duration de 8 h para el checkpoint 1 y de 10 h para el 2, con un tope de API de 80 USD (Ciro). Auto-stop con 40 min de ventana (Claude), para que alcance a bajar los resultados antes de que se apague la VM.
- FLORES+ re-puntuado sobre la traducción extraída, como lectura exploratoria. Los puntajes oficiales siguen siendo el registro (Ciro pidió el re-puntaje; el marco es de Claude).
- `l2r: skip` en el checkpoint 2 (Ciro: «siento que es redundante»).
- Mergear a `main` sin Codex (Ciro).
- Las referencias se re-puntúan en `.cache/` y no sobre los `items.csv` originales (Claude), para no tocar los datos del cp4.

## Hallazgos

Detalle y números en las notas enlazadas. Lo principal `[medido; extractores sin validar]`:
- **MGSM en Nemotron 3B, es / en:** AR 86,0 / 90,5, L2R 86,5 / 89,5, PARD 85,5 / 89,5. Fast-dLLM v2 L2R da 67,0 / 85,5 y Qwen2.5-7B 81,0 / 89,5, con el mismo extractor.
- **Paralelismo:** k = 4 conserva el 82 % (es) y el 89 % (en) del puntaje de L2R; en Fast-dLLM v2, 19 % y 50 %.
- **Palabras rotas con k = 4 en es:** 2,8 contra 7,2 de Fast-dLLM v2 (métrica sin validar).
- **FLORES+ en→es** con la traducción extraída: Nemotron L2R 48,9 (oficial 13,0), contra Fast-dLLM v2 L2R 49,2 y Qwen 50,9.
- **Curva B** (AR / PARD): nivel 2 entre 69,5 y 86; nivel 1 entre 73 y 82; bengalí 42 / 39, suajili 10,5 / 11,5 y telugu 2,5 / 3,0.
  - En telugu las salidas se cortan solas, con mediana de ~20 tokens.
  - En suajili el 55-62 % llega al tope.
  - PARD − AR va de −3 a +6 pp; solo el japonés excluye el 0.
- **Datos de entrenamiento:**
  - Nemotron: 1 T de AR puro, 300 B de AR más difusión y 45 B de SFT, sobre datos de Nano 2 y de Super `[fuente: 2607.05722 §5]`.
  - Lo multilingüe pesa 4,4-5,0 % en las mezclas de Nano 2 `[fuente: Figura 3]`.
  - Estimación de español en la etapa con difusión: ~1 B en Nemotron `[hipótesis]`. En Fast-dLLM v2 no se detectó español en 1.600 registros muestreados `[medido]`. La cota de ≲ 2,5 M que figuraba acá se retiró el 2026-12-02 (revisión de Codex: la muestra no permite acotar tokens).
- **Sin revisión humana:** todo lo anterior, la heurística y las etiquetas del extractor de FLORES+ (de un agente), y los scripts de los reportes.

## Archivos y ramas tocados

- **Ramas:** `cv/exp-nemotron-cp1` (pusheada, mergeada a `main` en `f58bd61`). `cv/docs-nemotron-runs-wrapup` (este cierre, sin pushear).
- **Commits principales:**
  - `93b0e22`: resultados cp1;
  - `e6387ad`, `b9ac1f6` y `c01ff28`: reporte cp1;
  - `2a3d2b7`: `HUMAN_APPROVED`;
  - `6d1c13c`: `L2R_DECISION.md`;
  - `709cf38`: resultados cp2;
  - `6dfe87c`: reporte cp2;
  - `f58bd61`: merge.
- **PR:** #37 (mergeado).
- **VM `fs-l4`:** `TERMINATED` desde las 05:46:51Z del 2026-11-29. Quedan en `~`:
  - los scripts `nemo-*.sh` y `autostop-nemo.sh`;
  - `cp4-untracked-backup.tgz`;
  - los logs del launcher.
- **Laptop (gitignored):**
  - run dirs `runs/nemo-a-*` y `runs/nemo-b-*`;
  - `items.csv` y `metrics/`;
  - `.cache/nemo-cp1-ref/`, `.cache/fasttext/lid.176.bin`.

## Problemas / bloqueos

- El token de `gcloud` venció dos veces; Ciro hizo `gcloud auth login`.
- Stockout de L4: 6 intentos en el checkpoint 1 y unas 2 h en el 2.
- Del lado de git y los hooks:
  - los hooks no pueden abrir los `boot_id` de solo lectura (se resolvió con `chmod u+w`);
  - `trailing-whitespace` modificó la planilla de validación;
  - las ediciones hechas con Python dejaron CRLF.
- `launch-env.txt` del checkpoint 2 dice `dirty: true` solo por los resultados sin trackear del cp1 en la VM; los manifests de las celdas dicen `false` `[medido]`.
- El campo `source` del dataset de FLORES+ es metadata, no la oración fuente. Se corrigió leyendo la primera línea de `text`.
- `nvidia/Nemotron-CC-v2` tiene gating manual y el pedido sigue pendiente de NVIDIA.

## Próximos pasos

- **Sesión nueva** [[2026-12-01-ciro-nemotron-language-finetune-design]]: investigar a fondo y diseñar con Ciro el experimento de cierre, un fine-tuning de Nemotron-Labs-Diffusion-3B para mejorar la difusión en un idioma. Primero se evalúa la propuesta del profesor que trae Ciro.
- **Humanos:**
  - validar los extractores de MGSM y FLORES+;
  - decidir el puntaje de FLORES+;
  - investigar telugu;
  - leer P1-P5 con los reportes;
  - decidir la estructura del paper.
- Cuando NVIDIA apruebe el acceso: contar Translated-Diverse-QA por idioma.
- Pushear `cv/docs-nemotron-runs-wrapup` y mergearla si Ciro lo pide.
