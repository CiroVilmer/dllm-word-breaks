# Experimento 3: fine-tuning en español de Nemotron-Labs-Diffusion-3B (ft-es)

Reportes del experimento 3: dos adapters LoRA sobre Nemotron-Labs-Diffusion-3B, M1 (pérdida estándar) y M2 (pérdida alineada a PARD), evaluados contra M0 (sin adapter) por el worker `WORKER_EXPERIMENT=ft-es`.

- Diseño: `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`; preregistro: `specs/ft_es_experiment/preregistration.md`.
- Datos y entrenamiento: `vault/30-experiments/2026-12-04-ft-es-data.md` y `2026-12-04-ft-es-training.md`.
- Resultados del worker: `results/ft-es/checkpoint-<N>/` (`RESULT.md`, `COST.md`, tablas).

| Carpeta | Qué tiene |
|---|---|
| `checkpoint_1/` | Reporte del checkpoint 1 (MGSM-es y MGSM-en, E7, D1, D2, D2b, timing). |
| `checkpoint_2/` | Reporte del checkpoint 2 (E5, FLORES+ en→es): `ft-es-checkpoint-2.pdf`, figuras y scripts. |
| `speed_options/` | Opciones para que el modelo con adapter sea más rápido: análisis sin GPU (trazas del checkpoint 1, fusión en bf16 en CPU) y el reporte `ft-es-velocidad.pdf` de la fase 1 (microbenchmark) y la fase 2 (punta a punta en la L4, B = 32 y B = 1). Sin revisión humana. |

El checkpoint 3 (E2, barrido de τ) no tiene carpeta acá. Su resultado está en `results/ft-es/checkpoint-3/` (`RESULT.md` y `tables/`). Ese `RESULT.md` lo escribió Claude Code, no el worker, y la carpeta no tiene `DONE` ni `HUMAN_APPROVED`.
