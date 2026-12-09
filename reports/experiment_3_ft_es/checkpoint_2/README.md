# Experimento 3 (ft-es), checkpoint 2: reporte

- `ft-es-checkpoint-2.pdf`: reporte corto en español (4 páginas) del checkpoint 2 (E5: FLORES+ inglés a español, PARD τ 0,9, 256 tokens, M0, M1 y M2; n = 962 por modelo), corrida del 2026-12-05 en la L4. Incluye resultados lado a lado con columnas de diferencia, por qué el chrF++ del corte oficial no sirve como lectura principal, hipótesis con su prueba, lo que no hay (tiempo), costo y limitaciones.
- **Sin revisión humana.** Los números salen del reporte de registro del worker (`results/ft-es/checkpoint-2/tables/report-20261205T213740Z/`), de `results/ft-es-c2-flores/items.csv` (recálculo de las medias en `check_numbers.py`) y de `results/ft-es/checkpoint-2/COST.md`. El texto lo redactó un agente (Claude Code).
- Figuras: `figures/fig-chrf-tpf.png` (chrF++ extraído frente a tokens por forward) y `figures/fig-corte.png` (corte oficial frente a extraído). Mismos colores por modelo que el checkpoint 1.
- `data/ckpt1_timing_models.csv`: copia de `reports/experiment_3_ft_es/checkpoint_1/data/timing_models.csv` (las razones de segundos por forward del checkpoint 1), para no leer de la carpeta del checkpoint 1 mientras se edita.

## Regenerar (desde la raíz del repo)

Necesita `results/ft-es-c2-flores/items.csv` y `runs/ft-es-c2-flores-*` (locales, gitignored).

```
uv run --with matplotlib python reports/experiment_3_ft_es/checkpoint_2/figures.py
uv run --no-project --with reportlab --with pillow python reports/experiment_3_ft_es/checkpoint_2/build_pdf.py
uv run --no-project --with reportlab --with pillow --with pypdf python reports/experiment_3_ft_es/checkpoint_2/check_numbers.py
uv run ruff check reports/experiment_3_ft_es/checkpoint_2/ && uv run ruff format --check reports/experiment_3_ft_es/checkpoint_2/
```

Los `--with` son efímeros (la práctica de los reportes anteriores): no agregan dependencias al proyecto. `check_numbers.py` vuelve a generar el PDF (llama a `build_pdf.main()`) y luego verifica cada número impreso: los reproduce desde los CSV, el COST.md, el RESULT.md y las salidas de los ejemplos, recalcula las medias y tasas desde `items.csv` y comprueba que el PDF no tenga números sin registrar. Debe terminar con `OK`.

## Qué hay en cada archivo

- `figures.py`: las dos figuras, leyendo solo los CSV del reporte de registro.
- `build_pdf.py`: arma el PDF con `reports/experiment_1/pdfkit.py` (import de solo lectura). Cada número pasa por un registro con cinco tipos: celda de CSV, cálculo (`calc`), literal de un archivo de texto (`lit`), constante de precio (`konst`) y frase de una salida (`raw`).
- `check_numbers.py`: reproduce el registro con su propio lector y formateador, sin compartir funciones con el builder, y deja fallar si algo no coincide.
