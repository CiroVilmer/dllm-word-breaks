# Experimento 2 (Nemotron), checkpoint 1: reporte

- `nemotron-checkpoint-1.pdf`: el reporte en español del experimento A (control en español e inglés), corrida del worker del 2026-11-28 en `fs-l4`. Incluye los dos benchmarks juntos, las figuras A1-A3 del diseño con las referencias del experimento 1, el gate de L2R para el experimento B y FLORES+ re-puntuado sobre la traducción extraída (exploratorio, validado sobre una muestra).
- **Sin revisión humana.** Los números de T1-T6 son los del worker (`results/nemotron/checkpoint-1/tables/report-20261128T231418Z/`, reporte de registro) y los del mismo script corrido con las referencias (`report-refs/`); `build_pdf.py` verifica que las filas de Nemotron de los dos coincidan.
- Nota de investigación: `vault/10-research/investigations/2026-11-28-nemotron-checkpoint1-report.md`.

## Regenerar (desde la raíz del repo, sin GPU)

Necesita los run dirs y los `items.csv` locales (gitignored): los de Nemotron (`runs/nemo-a-*`, bajados de la VM), los del cp3 y el cp4 en `runs/` y los del cp1 en el checkout hermano `../dllm-planners-analysis/runs/`.

```
# 1. Referencias del experimento 1 re-puntuadas con final_answer y broken_words@2, en un directorio aparte
for s in cp3-ar-mgsm cp3-ar-flores cp4-dllm-mgsm cp4-dllm-flores; do
  uv run python scripts/bench.py score configs/experiments/$s.yaml --metric broken_words@2 --taus 1.5,2.0 --results-dir .cache/nemo-cp1-ref --runs-dir runs
  uv run python scripts/bench.py rows configs/experiments/$s.yaml --results-dir .cache/nemo-cp1-ref --runs-dir runs
done
for s in cp1-main-mgsm cp1-main-flores; do
  uv run python scripts/bench.py score configs/experiments/$s.yaml --metric broken_words@2 --taus 1.5,2.0 --results-dir .cache/nemo-cp1-ref --runs-dir ../dllm-planners-analysis/runs
  uv run python scripts/bench.py rows configs/experiments/$s.yaml --results-dir .cache/nemo-cp1-ref --runs-dir ../dllm-planners-analysis/runs
done
uv run python reports/experiment_2_nemotron/checkpoint_1/select_refs.py

# 2. T1-T6 y A1-A3 con referencias (mismo script que el worker, con matplotlib)
uv run --with matplotlib python scripts/nemotron_report.py --out-dir reports/experiment_2_nemotron/checkpoint_1/report-refs \
  --items results/nemo-a-mgsm/items.csv results/nemo-a-flores/items.csv \
  --ref-items .cache/nemo-cp1-ref/selected/cp4-dllm-mgsm/items.csv .cache/nemo-cp1-ref/selected/cp4-dllm-flores/items.csv \
              .cache/nemo-cp1-ref/selected/cp1-main-mgsm/items.csv .cache/nemo-cp1-ref/selected/cp1-main-flores/items.csv \
              .cache/nemo-cp1-ref/selected/cp3-ar-mgsm/items.csv .cache/nemo-cp1-ref/selected/cp3-ar-flores/items.csv \
  --token-cost results/nemotron/checkpoint-1/tables/token_cost/token_cost.csv

# 3. FLORES+ re-puntuado sobre la traducción extraída (unos 15 min), validación, extras, figuras y PDF
uv run python reports/experiment_2_nemotron/checkpoint_1/flores_extract.py      # auto-tests del extractor
uv run python reports/experiment_2_nemotron/checkpoint_1/flores_rescore.py      # escribe también la planilla de validación
#    etiquetar data/validation/flores_sheet.csv -> data/validation/flores_labels.csv (ver validation.py)
uv run python reports/experiment_2_nemotron/checkpoint_1/validation.py
uv run python reports/experiment_2_nemotron/checkpoint_1/extras.py
uv run --with matplotlib python reports/experiment_2_nemotron/checkpoint_1/figures.py
uv run --no-project --with reportlab --with pillow python reports/experiment_2_nemotron/checkpoint_1/build_pdf.py
```

## Qué hay en cada archivo

- `select_refs.py`: deja solo las celdas de referencia del diseño (§3): Fast-dLLM v2 L2R y PARD (cp4), k = 2 y k = 4 (cp1) y Qwen2.5-7B AR (cp3).
- `flores_extract.py`: el extractor de la traducción de FLORES+ (salta la etiqueta que Nemotron repite del prompt, en su propia línea o en la misma línea) y sus auto-tests.
- `flores_rescore.py`: FLORES+ con el corte oficial y con la traducción extraída, para Nemotron y las referencias: chrF++, palabras rotas, forwards por palabra, identificación de idioma, chequeos de reproducción contra items.csv, diferencias pareadas y la planilla de validación → `data/flores_*.csv`, `data/validation/flores_sheet.csv`. Exploratorio, no preregistrado.
- `validation.py`: exactitud del extractor y del corte oficial sobre la muestra etiquetada (`data/validation/flores_labels.csv`, etiquetada por un agente revisor que no escribió el extractor; no son etiquetas humanas) → `data/validation/flores_validation.csv`.
- `extras.py`: ítems discordantes de MGSM detrás de cada diferencia de T6 de Nemotron → `data/mgsm_discordant.csv`.
- `figures.py`: figuras extra (preámbulo, costo en tokens, cortes) → `figures/`.
- `report-refs/`: salida de `nemotron_report.py` con referencias (CSV de T1-T6 y PNG + CSV de las figuras). B1-B3 salen solo con español e inglés hasta que corra el experimento B; no van al PDF.
- `build_pdf.py`: arma el PDF con `reports/experiment_1/pdfkit.py`.
