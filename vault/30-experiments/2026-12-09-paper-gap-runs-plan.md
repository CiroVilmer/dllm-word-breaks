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
model: "fast-dllm-v2-7b (0661abf5), nemotron-labs-diffusion-3b (0d51902d) y sus adapters ft-es M1, M2"
planner: "co-reveal top-k k = 1, 2, 4; PARD (threshold-prefix) τ 0,55-0,95"
dataset: "MGSM main (es, en) y mgsm11 main (es, en, de, fr, ru), 200 problemas por idioma"
commit: "f881851 (corrida en cv-l4); resultados en 98e6cbd, rama cv/exp-paper-gap-results"
result: "Corrió todo (5,80 L4-h de GPU, VM 6,29 h). 5 de 5 réplicas entre VMs idénticas token a token. H4: C_L «yes» en es, de, fr y ru en los dos modelos (métrica sin validar). ft-es: a igual tpf, M1 y M2 ~2-6 pp sobre M0 (interpolado, sin IC). Sin revisión humana."
related: ["[[2026-12-09-paper-gap-runs]]", "[[2026-12-09-paper-contribution-plan]]", "[[runbook-gcp-l4]]", "[[2026-12-05-ft-es-eval]]", "[[open-questions]]"]
---

# Plan de corridas para cerrar los huecos del paper (H1-H7)

> **Corrido el 2026-12-09/10; resultados en `results/paper-gaps/RESULT.md` y `results/ft-es/checkpoint-3/RESULT.md` (resumen abajo, en «Resultados»). Nada tiene revisión humana.** Investigación: [[2026-12-09-paper-gap-runs]]. Análisis de cada celda nueva, fijado antes de lanzar: `specs/paper_gaps/preregistration.md`. Evidencia de las dos evaluaciones de subagente: `specs/paper_gaps/evidence/`. Revisión de Codex: 10 hallazgos y 4 de la revisión de control, todos arreglados (commits `d82d534`, `b445842`). Los costos son proyecciones desde tiempos medidos `[hipótesis]`. Lanzamiento aprobado por Ciro el 2026-12-09.

## La máquina

El 2026-12-09 la facturación estaba desactivada en `dllm-planners` (la de Ciro: `dllm-research-l4`, checkpoints 0-1) y en `dllms-planners-franco` (`fs-l4`: checkpoints 2-4, Nemotron, ft-es). La cuenta de educación de Ciro figura cerrada `[medido: gcloud billing]`. Ciro eligió el proyecto `dllm-planners-baltasar`, con el acuerdo de Baltasar: facturación activa, cuota de 1 GPU y 1 L4 en us-central1, sin VMs.

VM nueva: `cv-l4`, `g2-standard-8` (1 L4, 32 GB de RAM), Estándar, Deep Learning VM cu129 (Ubuntu 24.04, driver 580, imagen `common-cu129-ubuntu-2404-nvidia-580-v20261208`), 150 GB pd-balanced, `--max-run-duration=12h` con STOP.
- Creada el 2026-12-09 a las 18:52:35Z en **us-central1-c**, al quinto intento de un reintento cada 3 minutos `[medido]`.
- Antes, las 14 zonas con L4 probadas en us-central1, us-east1, us-east4, us-west1, us-west4, europe-west1 y europe-west4 daban sin stock (`STOCKOUT` o `ZONE_RESOURCE_POOL_EXHAUSTED`). Todas las celdas nuevas corren ahí, así que cada comparación con una celda vieja cruza máquinas. Las réplicas de G1 y G2 lo miden.

## Resumen

| # | Hueco | Qué | Costo | Tope |
|---|---|---|---|---|
| G1 | H2 | Fast-dLLM v2, MGSM es+en, B = 16: `co-reveal` top-k k = 2 (réplica del checkpoint 1, `dllm-research-l4`) y PARD τ 0,9 (réplica del checkpoint 4, `fs-l4`) | ~0,7 L4-h | 1,0 h |
| G2 | H3 | Réplica de M0, M1 y M2 a PARD τ 0,9, MGSM-es, B = 32 (ft-es checkpoint 1, `fs-l4`) | ~0,45 L4-h | 0,8 h |
| G3 | H3 | ft-es checkpoint 3: {M0, M1, M2} × τ {0,7; 0,8; 0,95} y M0 a τ 0,6 y 0,55 | ~1,6 L4-h | 3,0 h |
| G4 | H4 | Nemotron 3B, mgsm11 es, en, de, fr, ru, top-k k = 1 y k = 4, B = 32 | ~1,6 L4-h | 2,5 h |
| G5 | H4 | Fast-dLLM v2 7B, lo mismo, B = 16 | ~1,9 L4-h | 3,0 h |
| C1 | H1 | Etiquetar las hojas det2 que ya existen (tabla 36) | personas | — |
| C3 | H6 | `flores_extract` como puntaje secundario de FLORES+ en el experimento 1 | laptop, minutos | — |
| C4 | paso 7 | `bench.py rows` de las specs del paper con el código actual | laptop, ~30-60 min | — |
| C5 | H2, H3, H4 | Comparaciones y análisis después de traer las corridas | laptop | — |
| — | H5, H7 | Fuera de este lanzamiento, a conversar (Ciro, 2026-12-09) | — | — |

GPU: ~6,3 L4-h; con preparación y reportes, ~7,5-8 h de VM, unos 7 USD de los créditos de Baltasar `[hipótesis: ~0,85 USD/h, precio de terceros]`. Topes: 10,3 h de corridas + ~1 h de preparación < 12 h de la VM.

## Orden y reglas de corte

- Todas las corridas en una sola sesión de `specs/paper_gaps/run_gpu.sh`, en este orden:
  `GAPS_SPECS="gap-h2-mgsm:1.0 gap-h3-ftes-rep:0.8 ft-es-c3-tau:3.0 gap-h4-nemo-mgsm5:2.5 gap-h4-v2-mgsm5:3.0" GAPS_SHUTDOWN=1`.
- Por spec: `plan --check-prompts` («no problems» o se detiene); `run --max-hours <tope> --no-report`; `status` con todas las muestras hechas (si no, se detiene sin reportar); `report`, `broken_words@2` con τ 1,5 y 2,0, `rows`.
- Ante cualquier falla, el script se detiene y lo anota en `results/paper-gaps/RUNLOG.md`; no reintenta nada.
- Al terminar todo escribe `results/paper-gaps/GPU_DONE` y apaga la VM si la GPU responde y está libre. La VM además se detiene sola a las 12 h.
- H3 corre sin el worker (Ciro, 2026-12-09): el worker necesitaba una clave de API tipeada en la VM. `ft_report.py` y el RESULT.md del checkpoint 3 se hacen en la laptop.

## Preparación de la VM (Claude Code, por `gcloud compute ssh`, con el OK de Ciro)

1. `gcloud compute instances create cv-l4 --project dllm-planners-baltasar --zone us-central1-a` con L4, `g2-standard-8`, Estándar, la imagen cu129 de Deep Learning VM, 150 GB, `--max-run-duration=12h --instance-termination-action=STOP`. Si la zona no tiene stock, probar b o c.
2. Por SSH: `nvidia-smi`; instalar uv; `git bundle create` de `main` completo en la laptop, `scp` y `git clone`; `uv sync --locked`; `scripts/check_env.py`.
3. `scripts/fetch_dictionaries.py` (es, en, de, fr, ru, con sha256) y `scripts/download_models.py fast-dllm-v2-7b nemotron-labs-diffusion-3b` (~22 GB, aprobado).
4. Subir los adapters finales `artifacts/ft-es/{m1,m2}/ckpt-p100/` (~200 MB cada uno) desde la laptop. `bench.py plan` vuelve a calcular las huellas y rechaza cualquier diferencia.
5. `plan --check-prompts` de las cinco specs y lanzar `run_gpu.sh` en tmux.

## Las celdas

- **G1 (H2).** Dos celdas de Fast-dLLM v2 con los mismos `cell_id` que sus originales: `7b62fe0222d0` (k = 2 del checkpoint 1) y `0d793a8c7ca8` (PARD del checkpoint 4) `[medido]`. Si la VM nueva reproduce las dos token a token, las dos VMs viejas coinciden entre sí a través de ella `[hipótesis para otros planners]`. Lecturas en el preregistro §2.
- **G2 (H3).** M0, M1 y M2 a τ 0,9, con los `cell_id` de ft-es checkpoint 1. Regla fijada antes de correr: si las tres son idénticas (200/200), la curva de τ usa las filas del checkpoint 1; si no, usa las de esta réplica (toda la curva desde una máquina) y reporta las dos.
- **G3 (H3).** `ft-es-c3-tau.yaml`, 11 celdas.
  - Las dos de M0 (τ 0,6 y 0,55) son un desvío declarado; con ellas el tramo común de los tres modelos pasa de ~2,55-3,03 a ~2,55-3,64 tokens por forward `[hipótesis: contrafáctico sobre las trazas]`.
  - Adapter PEFT como en el checkpoint 1.
- **G4 y G5 (H4).**
  - Por idioma, la suba de palabras rotas de k = 1 a k = 4 (Δ_L). Contra inglés, C_L = Δ_L − Δ_en: bootstrap pareado por problema, Holm sobre 4 idiomas por modelo.
  - Descriptivo: Δ_L contra la proporción de palabras de varios tokens, y la descomposición por mezcla de palabras.
  - Antes de leer números, un test reproduce la fila MGSM de la tabla 37 con el código generalizado.
  - Las celdas es/en también son réplicas (otra máquina, otro batch, otro commit) de `nemo-a-mgsm` k = 4 y de las k = 1 y k = 4 del checkpoint 1.

## Trabajo de CPU (laptop)

- **C1 (H1).** Etiquetar `results/comparison-final/checkpoint-0/annotation-det2/annotation-{es,en}.csv` (150 filas por idioma) y, una segunda persona, `annotation-{es,en}-second.csv` (100 por idioma).
  - Las etiquetas (`row_id,label`, `broken`/`ok`) van a `results/comparison-final/human_labels/`. La tabla 36 la calcula `analysis/table36.py`.
  - Las claves están en la laptop: quien etiquete no las abre.
  - Valida det2 sobre Fast-dLLM v2 es/en, no sobre los brazos, PARD, Nemotron ni de/fr/ru.
- **C3 (H6).** Tercera columna con `scoring/flores_extract.py` en `results/comparison-final/checkpoint-4/analysis/flores_rescore.py` (checkpoints 1, 3 y 4). El corte oficial sigue siendo el primario.
- **C4 (paso 7).** Regenerar los `items.csv` con el código actual, para tener `mgsm_final_answer` en el experimento 1. Antes, copia de seguridad.
  - cp2-cp4, Nemotron y ft-es: con las corridas locales.
  - cp1: con las filas det2 y las corridas de la copia hermana `../dllm-planners-analysis/`.
  - cp1-llada y cp0 quedan como están.
  - Chequeo: totales iguales a los del archivo viejo.
- **C5.** Traer `runs/gap-*`, `runs/ft-es-c3-tau-*`, `results/gap-*`, `results/ft-es-c3-tau`, `results/paper-gaps` (tar + `gcloud compute scp`). Después:
  - las réplicas (G1, G2 y las es/en de G4/G5);
  - `ft_report.py` y el RESULT.md del checkpoint 3 de ft-es;
  - el análisis de H4.

## A conversar (Ciro, 2026-12-09)

- **H5.** Hoja ciega del extractor `final_answer`. Propuesta: reusar `runs/extractor-eval/2026-11-27/` (120 filas) y sumar 160 de Nemotron.
- **H7.** Si alcanza con leerlo desde las réplicas, o si hace falta una corrida dedicada. Una segunda semilla greedy no cambia los tokens (preregistro §5).

## No revisado por una persona

Todo: los costos, los argumentos de las réplicas, la elección de idiomas, las estimaciones de los subagentes y el diseño de C1-C5.

## Resultados (2026-12-10, sin revisión humana)

Detalle en `results/paper-gaps/RESULT.md` y `results/ft-es/checkpoint-3/RESULT.md`. Todo `[medido]` en la VM `cv-l4`.

- **Corrida:** las 5 specs completas, cada paso con salida 0. GPU 20.885 s (5,80 L4-h); la VM estuvo prendida 6,29 h (creada 18:52Z, detenida 01:10Z).
- **H2 y H3, réplicas entre VMs: 5 de 5 idénticas token a token.** k = 2 400/400 contra `dllm-research-l4`; PARD 400/400 contra `fs-l4`; M0, M1 y M2 a τ 0,9 200/200 contra `fs-l4`. Lectura del preregistro: mezclar máquinas no cambió los tokens de esas celdas, y la curva de τ de ft-es usa los τ 0,9 del checkpoint 1.
- **H3, ft-es checkpoint 3.** A igual tokens por forward (interpolado, sin IC), M1 y M2 sacan ~2-6 pp más que M0. M2 ≈ M1. M0 a τ 0,6 y 0,55 llegó a 3,32 y 3,56 tpf (se estimaban 3,45 y 3,74), con 79,5 % y 74,5 % de aciertos.
- **H4.** C_L «yes» (Holm sobre 4 idiomas) en es, de, fr y ru, en los dos modelos.
  - Nemotron: +2,06 / +3,36 / +1,68 / +8,38. Fast-dLLM v2: +7,20 / +6,78 / +6,05 / +19,00 palabras rotas cada 100.
  - ρ(Δ_L, proporción de palabras de varios tokens) = 1,00 y 0,90 (descriptivo).
  - La parte «dentro del grupo» de la descomposición es > 0 en todos los casos, y cuánto explica la mezcla de palabras depende mucho de la referencia.
  - La métrica no tiene validación humana.
  - No previsto: en v2, 36 de 200 respuestas en ruso a k = 1 no tienen ninguna palabra puntuada; según el subagente están en inglés.
- **Pendiente:** C3 (H6), C4 (`rows`), C1 (etiquetado), H5 y H7 a conversar, y decidir si se borra `cv-l4` (el disco cobra).
