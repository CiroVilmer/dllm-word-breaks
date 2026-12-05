# Experimento 3 (ft-es): opciones de velocidad del modelo con adapter

Análisis sin GPU que respalda el plan `vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md`. **Sin revisión humana.**

- `analyze_traces.py`: de las trazas del bench del checkpoint 1 (`runs/ft-es-c1-mgsm-es-*`, gitignored; `t_forward_ms` por forward con sincronización de CUDA) y del job de timing (`results/ft-es/checkpoint-1/tables/timing/timing.csv`) saca el tiempo de modelo por rol, el costo por forward según filas y caché, el uso de las filas del batch y proyecciones (hipótesis) por política de batch y camino del adapter.
- `merge_precision.py`: en CPU, cuánto del delta de M2 sobrevive al fusionarlo en bf16 y qué tan lejos queda cada camino (PEFT fp32, PEFT bf16, `addmm_` en el lugar, pesos fusionados) del exacto y de la salida actual. Lee por rango solo las matrices de las capas 0, 13 y 25 del safetensors de la revisión fijada (~700 MB, no el archivo entero) y el adapter `artifacts/ft-es/m2/ckpt-p100/` (gitignored).
- `data/`: las tablas que escriben los dos scripts.

## Regenerar (desde la raíz del repo, sin GPU)

```
uv run python reports/experiment_3_ft_es/speed_options/analyze_traces.py
uv run python reports/experiment_3_ft_es/speed_options/merge_precision.py
```
