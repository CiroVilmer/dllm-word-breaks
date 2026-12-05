# Datos de entrenamiento: conteo por idioma de Nemotron-CC-v2

- `cc_v2_language_census.py` cuenta documentos, bytes de texto y tokens por idioma en el subconjunto **Translated-Diverse-QA** de `nvidia/Nemotron-CC-v2`, sin bajar el texto completo.
  - Ese subconjunto es el componente multilingüe principal del pretraining de Nemotron Nano 2, cuyos datos usó Nemotron-Labs-Diffusion.
  - El script lee los footers de los parquet, la columna de idioma de los bloques que mezclan idiomas y una muestra de texto en streaming.
- **Sin revisión humana.** Nota de investigación: `vault/10-research/investigations/2026-12-01-training-data-nemotron-fastdllm.md`.
- **Qué no mide:**
  - lo que muestreó Nemotron-Labs-Diffusion en cada etapa: esa mezcla no está publicada;
  - la web multilingüe curada de Nano 2 (Common Crawl propio, FineWeb-2, Wikipedia), que no está en este dataset.

## Correr (sin GPU, unos minutos)

Necesita `HF_TOKEN` de una cuenta con acceso al dataset, que tiene gating manual (la de Ciro lo tiene desde el 2026-12-02):

```
uv run python reports/experiment_2_nemotron/training_data/cc_v2_language_census.py all
```

Las etapas también se pueden correr por separado: `footers`, `mixed`, `sample`, `tokens` y `aggregate`.

La muestra de texto queda en `.cache/cc_v2_census/`, que es gitignored. **No se commitea texto del dataset**, porque su licencia (NVIDIA Data Agreement for Model Training) no permite redistribuirlo. En `data/` solo hay conteos.

## Gráficos de puntaje contra datos y el PDF

- `puntaje-y-datos-por-idioma.pdf`: los dos gráficos sin anotaciones (MGSM contra tokens y contra palabras equivalentes en inglés), el cuadro por idioma y todas las aclaraciones.
- `fertility.py`: tokens por palabra equivalente en inglés de cada idioma = tokens por palabra en inglés (Diverse-QA de la muestra abierta) × costo en tokens respecto del inglés (preguntas paralelas de MGSM, T5). Como control, en los idiomas con espacios calcula también los tokens por palabra propia. Escribe `data/fertility.csv`.
- `mgsm_vs_tokens.py`: el MGSM de Nemotron-Labs-Diffusion-3B (checkpoints 1-2, AR y PARD) contra tokens y contra palabras. Escribe `data/mgsm_vs_tokens.csv`, `figures/fig-mgsm-vs-tokens.png` y `figures/fig-mgsm-vs-words.png`.
- `build_pdf.py`: arma el PDF.

```
uv run python reports/experiment_2_nemotron/training_data/fertility.py
uv run --with matplotlib python reports/experiment_2_nemotron/training_data/mgsm_vs_tokens.py
uv run --no-project --with reportlab --with pillow python reports/experiment_2_nemotron/training_data/build_pdf.py
```

Es una lectura observacional: no permite leer causas (ver la nota de investigación).

NLD no declara una mezcla de post-training por idioma: el SFT sale de Nemotron 3 Super, sin proporciones. Por eso el eje x usa el componente general (Translated-Diverse-QA), y la pertenencia al SFT multilingüe de Super (`nvidia/Nemotron-SFT-Multilingual-v1`, 6 idiomas) va en el cuadro del PDF.

## Salidas (`data/`)

- `footers.csv`: por bloque de filas, el idioma (mínimo y máximo), las filas y los bytes de texto.
- `mixed_counts.csv`: filas por idioma en los bloques que mezclan idiomas.
- `census_by_code.csv`: por código de idioma, los documentos, los bytes y los tokens por byte de la muestra, y los tokens con IC 95 %, con los tokenizers de Nano 2 y de NLD-3B.
- `census_by_language.csv`: lo mismo por idioma, con `cn` y `zh` sumados (los dos son chino simplificado), y la proporción de cada uno.
- `manifest.json`: revisiones del dataset y de los tokenizers, semilla, tamaños de muestra, totales y la validación contra los 558,2 B tokens que declara la card.
