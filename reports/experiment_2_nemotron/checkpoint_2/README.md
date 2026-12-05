# Experimento 2 (Nemotron), checkpoint 2: reporte

- `nemotron-checkpoint-2.pdf`: el reporte en español del experimento B. Es la curva de MGSM en 11 idiomas con Nemotron-Labs-Diffusion-3B (modo AR y PARD τ = 0,9), de la corrida del worker del 2026-11-29 en `fs-l4`. L2R no corrió (`l2r: skip`).
- El reporte incluye:
  - la curva por idioma (B1) con AR, PARD y su diferencia pareada;
  - la velocidad contra el costo en tokens (B3);
  - las palabras rotas (B2);
  - el largo de las salidas, para cuantificar lo de telugu y suajili.
- **Sin revisión humana.** Los números son los del worker (`results/nemotron/checkpoint-2/tables/report-20261129T053620Z/`, reporte de registro) y los del mismo script corrido con figuras y referencias (`report-refs/`). `build_pdf.py` verifica que las filas de Nemotron coincidan.
- Nota de investigación: `vault/10-research/investigations/2026-11-29-nemotron-checkpoint2-report.md`.

## Regenerar (desde la raíz del repo, sin GPU)

Necesita los `items.csv` locales (gitignored): `results/nemo-a-mgsm`, `nemo-a-flores` y `nemo-b-mgsm11`, y las referencias re-puntuadas en `.cache/nemo-cp1-ref/selected/` (paso 1 de `reports/experiment_2_nemotron/checkpoint_1/README.md`).

```
S=.cache/nemo-cp1-ref/selected
uv run --with matplotlib python scripts/nemotron_report.py --out-dir reports/experiment_2_nemotron/checkpoint_2/report-refs \
  --items results/nemo-a-mgsm/items.csv results/nemo-a-flores/items.csv results/nemo-b-mgsm11/items.csv \
  --ref-items $S/cp4-dllm-mgsm/items.csv $S/cp4-dllm-flores/items.csv $S/cp1-main-mgsm/items.csv \
              $S/cp1-main-flores/items.csv $S/cp3-ar-mgsm/items.csv $S/cp3-ar-flores/items.csv \
  --token-cost results/nemotron/checkpoint-2/tables/token_cost/token_cost.csv
uv run python reports/experiment_2_nemotron/checkpoint_2/extras.py
uv run --with matplotlib python reports/experiment_2_nemotron/checkpoint_2/figures.py
uv run --no-project --with reportlab --with pillow python reports/experiment_2_nemotron/checkpoint_2/build_pdf.py
```

## Qué hay en cada archivo

- `extras.py`: ítems discordantes de PARD contra AR por idioma (`data/mgsm_discordant.csv`) y largo de las salidas por idioma (`data/lengths.csv`).
- `figures.py`: la figura de largos (`figures/fig-largos.png`).
- `report-refs/`: salida de `nemotron_report.py` (CSV de T1-T6 y PNG + CSV de A1-A3 y B1-B3).
- `build_pdf.py`: arma el PDF con `reports/experiment_1/pdfkit.py`.
