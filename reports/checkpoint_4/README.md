# Checkpoint 4: reportes

- `checkpoint-4-lectura-critica.pdf`: documento corto, de 8 páginas, para el equipo y el profesor. Tiene la lectura crítica de los resultados principales y una propuesta para seguir.
- `completo/checkpoint-4-analisis.pdf`: el análisis completo, pregunta por pregunta, con todas las tablas. Incluye el mecanismo exploratorio y, en el anexo B, la segunda ronda de medición del 2026-11-22.

Cada número sale de un CSV de `results/comparison-final/checkpoint-4/analysis/`, `results/comparison-final/checkpoint-4/plots/` o `results/comparison-final/checkpoint-3/tables/`. Las pocas excepciones dicen en el texto de dónde se citan. Ciro revisó el documento corto el 2026-11-22; el análisis completo y los scripts no tuvieron una revisión humana tabla por tabla.

Regenerar, desde la raíz del repo:

```
uv run --with matplotlib python reports/checkpoint_4/figures.py
uv run --no-project --with reportlab --with pillow python reports/checkpoint_4/build_lectura.py
uv run --no-project --with reportlab --with pillow python reports/checkpoint_4/completo/build_pdf.py
```

Los scripts de análisis que producen los CSV y sus comandos están en el apéndice A del documento completo y en la nota `vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md`.
