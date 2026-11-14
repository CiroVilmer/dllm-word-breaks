---
type: log
status: active
created: 2026-11-14
updated: 2026-11-14
author: franco
written_by: claude-code
tags: [log, comparison-experiment, checkpoint-2, e3b, l4, gcp, plots]
stage: 2
branch: "fs/exp-checkpoint2-results"
prompt: ""
related: ["[[2026-11-13-franco-vm-setup]]", "[[2026-11-13-franco-checkpoint2-review]]", "[[2026-11-14-checkpoint2-arm-plots]]", "[[ADR-0014-e3b-arms-and-pard]]", "[[runbook-gcp-l4]]"]
---

# 2026-11-14 Checkpoint 2: seguimiento, resultados al repo y gráficos de los brazos

> Consumió el prompt [[2026-11-13-franco-checkpoint2-review]]. Es la continuación de la sesión de [[2026-11-13-franco-vm-setup]], en la misma conversación de Claude Code. A partir de la descarga siguió un plan pegado por Franco (del lado de Ciro): traer el checkpoint 2 en el mismo formato que el checkpoint 1 y renderizar el gráfico 32, la tabla 38, el gráfico 34 por brazo y la tabla 41. **Ningún humano revisó los resultados, los gráficos ni este log.** Ciro aprueba el checkpoint 2 (`HUMAN_APPROVED`) después de revisarlo; no se creó.

## Objetivo de la sesión

Seguir el worker del checkpoint 2 en la VM `fs-l4` hasta `DONE`, traer los resultados al repo a nombre de Franco y renderizar las piezas tier B de los brazos E3b.

## Qué se hizo

- **Seguimiento** (2026-11-13, consultas de Franco):
  - `cp2-arms-mgsm`: exit 0 en 4767 s.
  - `cp2-arms-ifeval`: 62 batches por brazo, entre ~130 y ~148 s por batch.
  - GPU hasta 20,6 GB, sin OOM.
  - Siempre las mismas 3 denegaciones de permisos [medido].
- **Fin de la corrida** [medido: `RUNLOG.md`, `~/autostop.log`, Cloud Logging]:
  - `cp2-arms-ifeval` terminó con exit 0 en 34.501 s, a las 2026-11-14T01:43:31Z.
  - `LAUNCH END exit=0` a las 02:00:28Z y después `DONE`.
  - El auto-stop apagó la VM a las 02:04:47Z (3/3 chequeos idle). Es el primer apagado real probado; el runbook E6 quedó actualizado.
- **Ciro** prendió la VM (02:25–02:32Z), armó `cp2.bundle` y `cp2-results.tgz`, subió los resultados a `main` (`3860db3`, `8863644`) y los revirtió 8 min después (`119d261`, `378a953`). Según Franco, lo hizo para que los commiteara él.
- **Primer intento:** cherry-pick con `--reset-author` en una rama local. Se descartó sin push, porque Franco pegó el plan de Ciro, que pide el bundle.
- **Descarga** (con OK de Franco, "hace tal cual el plan"):
  - Venció el token de `gcloud`; Franco hizo el login con `--no-launch-browser`.
  - VM prendida a las 14:35:26Z, al primer intento, con el tope de 2 h STOP que dejó Ciro.
  - Un `gcloud compute scp` por archivo; los dos sha256 coinciden con el plan (`f2d8690f…`, `7e9c82c0…`).
  - VM apagada a las 14:38:18Z.
- **Rama `fs/exp-checkpoint2-results`:**
  - Merge del commit del worker `bebc986` (los specs) desde el bundle.
  - Tarball extraído en la raíz del repo y `chmod -R u+w` sobre `checkpoint-2/`.
  - `4f39a69`: los 36 archivos que trackea el checkpoint 1. Es la misma lista que el commit de Ciro, con contenido idéntico (verificado con `git diff`). Con `git add --dry-run` y `git check-ignore` se verificó que `items.csv`, `metrics/`, `runs/` y `notes.log` quedan afuera.
- **Research-first:** la nota [[2026-11-14-checkpoint2-arm-plots]] se escribió antes del código.
- **Renderer** `results/comparison-final/checkpoint-2/plots/make_plots.py`, en dos etapas, como el del checkpoint 1:
  - Reutiliza `analysis/items` (`read_items_csv`, `rows_at_tau`, `contrast_rows`), `analysis/table37` (`_prepare`, `exclude_response_language`, `descriptive`, `quality_scores`) y `analysis/contrasts` (`bootstrap_contrast`).
  - Se probó primero con una referencia falsa (el placebo con nombre de co-reveal), mientras faltaba el archivo de Ciro. Esas salidas se borraron.
  - La corrida real usó `cp1-k2-reference-rows.tgz` (sha256 `58b55cf7…`, del escritorio de Franco) extraído en la raíz.
  - Salidas: `plot32-arms-forest.png`, `plot34-mechanism-arms.png`, `tables/table38.*`, `tables/table41.*`, `plots/data/*`, `plots/README.md`.
  - `32ba3c6`.
- **Tests y merge:**
  - `uv run pytest -q`: 3051 passed, 0 failed.
  - `ruff check .` limpio.
  - Fast-forward de `main` a `32ba3c6` y push (`378a953..32ba3c6`).

## Decisiones

- **Commits a nombre de Franco y specs con el commit original del worker** (merge del bundle, no cherry-pick). Es lo que pide el plan de Ciro.
- **Traza del worker (`worker-session/session.jsonl`) fuera del commit.** El checkpoint 1 la commiteó revisada, pero el plan del checkpoint 2 no la lista. Queda en `runs/worker/` local; se puede agregar después con `redact_trace.py`.
- **Celdas de experimentos distintos en un mismo contraste.** `contrast_rows` no deja mezclar `cp1-main-*` (co-reveal) con `cp2-arms-*` (brazos). En copias de las filas se usa una etiqueta común por benchmark, después de chequear que el sha256 del dataset y la `prompt_condition` coinciden y que los ids de ítem son los mismos.
- **`steps_total` de T3b.1 = `nfe_decode`** en la tabla 38 `[hipótesis: es la misma cantidad]`. Queda abierto en [[open-questions]].
- **Sin Holm ni etiquetas** en el gráfico 32. El checkpoint 2 es descriptivo [fuente: `prompt-final.md`, Checkpoint 2]. La banda de ±1 se dibuja solo como escala.
- **Repetición y loops de la tabla 38 con la exclusión de IFEval**, como la tabla 37. El resto de las columnas usa todos los ítems.

## Hallazgos

- `plots/data/checks.md`: todos los chequeos dan 0 diferencias [medido]:
  - 40 conteos contra el `RESULT.md` del worker;
  - 32 celdas contra `summary_broken_words_v2.csv`;
  - co-reveal contra la `ksweep-k2` del checkpoint 1 (IFEval es 9,57);
  - 20 puntajes con IC;
  - 8 valores de tokens por forward;
  - las filas por palabra contra `items.csv`;
  - los mismos ids de ítem.
- Palabras rotas en español, MGSM + IFEval, brazo − co-reveal, IC95 [medido: `checkpoint-2/plots/data/contrasts.csv`, n = 200 + 491 pares menos 28 excluidos]:

  | Comparación | Diferencia | IC95 |
  |---|---|---|
  | `one-per-word` − co-reveal | −4,92 | [−5,97; −3,92] |
  | `no-adjacent-pair` − co-reveal | −3,50 | [−4,59; −2,44] |
  | `random-paced` − co-reveal | −1,34 | [−2,41; −0,24] |
  | `shifted-boundary` − co-reveal | −0,18 | [−1,53; +1,18] |
  | `one-per-word` − `random-paced` | −3,58 | [−4,56; −2,60] |
  | `one-per-word` − `shifted-boundary` | −4,73 | [−5,98; −3,55] |

  En inglés, todos los brazos quedan a ±0,3 de co-reveal.
- **Puntajes:** ningún IC95 de diferencia excluye 0 [medido]. MGSM tiene intervalos anchos (n = 200).
- **Costo:** ningún IC95 de forwards extra por ítem excluye 0. La razón geométrica excluye 1 solo en `no-adjacent-pair` en inglés (1,061 [1,002; 1,126]). Los pasos con faltante son entre 3,0 y 6,8 % de los pasos de decodificación (pooled) [medido: `tables/table38.md`].
- **`one-per-word`** tiene 115 de 40.806 palabras multi-token (es) y 5 de 3.654 (en) con dos piezas reveladas en el mismo forward [medido]. Por qué pasa no se verificó.
- **Auto-stop:** apagado real verificado [medido, n = 1]. El bundle con base explícita funcionó de punta a punta [medido, n = 1]. Los dos van al runbook ([[runbook-gcp-l4]] E5 y E6).
- **Horas de VM de `fs-l4`** [medido: timestamps de GCP]:
  - corrida: 14:37Z del 13/11 a 02:05Z del 14/11, unas 11,5 h (el worker reporta 10,91 L4-horas de jobs);
  - Ciro: unos 7 min;
  - esta sesión: unos 3 min.
- **Conclusiones sin revisión humana:** todo lo de arriba, el renderer y las observaciones de `plots/README.md`. La métrica de palabras rotas no está validada (no hay etiquetas humanas).

## Archivos y ramas tocados

- **Rama:** `fs/exp-checkpoint2-results`, fast-forward a `main` y borrada. El wrap-up va en `fs/docs-checkpoint2-results-log`.
- **Commits:**
  - `26a966d`: merge de `cv/exp-comparison-cp2` (`bebc986`).
  - `4f39a69`: resultados.
  - `32ba3c6`: renderer, gráficos, tablas 38 y 41, nota de investigación.
  - El commit de este wrap-up.
- **PR:** ninguno. No es un contrato compartido; el merge lo hizo Franco según AGENTS.md.
- **Vault:**
  - esta nota;
  - [[2026-11-14-checkpoint2-arm-plots]];
  - [[runbook-gcp-l4]] (E5, E6);
  - [[2026-11-13-franco-checkpoint2-review]] (consumido);
  - [[stage-2-efficient-planners]] y [[open-questions]].
- **Fuera del repo:**
  - `/home/franco/cp2-download/`: bundle, tarballs y lista de archivos;
  - `items.csv` y `metrics/` de `cp1-main-*` y `cp2-arms-*` en el repo (gitignored);
  - `runs/` (gitignored).

## Problemas / bloqueos

- **Token de `gcloud` vencido:** el loop de arranque falló en el primer intento con "Reauthentication failed" y se cortó. Se resolvió con el login en segundo plano con `--no-launch-browser`.
- **Smoke test:** `rm -rf` dentro de un comando largo fue denegado por permisos. Se rehízo con un script en el scratchpad, sin borrar.
- **Batches:** el `batch_size` de `items.csv` es el batch realizado (el último batch de IFEval es más chico), así que el script chequea el tag `b16`.

## Próximos pasos

- Ciro revisa el checkpoint 2 (`RESULT.md`, `plots/README.md`, gráficos y tablas) y decide si crea `HUMAN_APPROVED`.
- Decidir si se commitea la traza del worker revisada (`runs/worker/20261113T144705Z-ckpt-2/session.jsonl`).
- Preguntas abiertas: identidad de tokens entre VMs, `steps_total`, `one-per-word` con dos piezas juntas (ver [[open-questions]]).
- La VM `fs-l4` está `TERMINATED` con el tope de 2 h STOP. Antes del checkpoint 3, usar el runbook E2 para fijar un tope nuevo.
