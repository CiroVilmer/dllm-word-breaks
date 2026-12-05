# Experimento 3: fine-tuning en español de Nemotron-Labs-Diffusion-3B (ft-es)

Reportes del experimento 3: dos adapters LoRA sobre Nemotron-Labs-Diffusion-3B, M1 (pérdida estándar) y M2 (pérdida alineada a PARD), evaluados contra M0 (sin adapter) por el worker `WORKER_EXPERIMENT=ft-es`.

- Diseño: `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`; preregistro: `specs/ft_es_experiment/preregistration.md`.
- Datos y entrenamiento: `vault/30-experiments/2026-12-04-ft-es-data.md` y `2026-12-04-ft-es-training.md`.
- Resultados del worker: `results/ft-es/checkpoint-<N>/` (`RESULT.md`, `COST.md`, tablas).

| Carpeta | Qué tiene |
|---|---|
| `checkpoint_1/` | Reporte del checkpoint 1 (MGSM-es y MGSM-en, E7, D1, D2, D2b, timing). |
| `speed_options/` | Análisis sin GPU de las opciones para que el modelo con adapter sea más rápido (trazas del checkpoint 1, fusión en bf16 en CPU). |

Los checkpoints 2 (E5, FLORES+ en→es) y 3 (E2, barrido de τ) van en `checkpoint_2/` y `checkpoint_3/` cuando existan.
