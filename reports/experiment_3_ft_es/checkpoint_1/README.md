# Experimento 3 (ft-es), checkpoint 1: reporte

- `ft-es-checkpoint-1.pdf` (10 páginas): el reporte en español del checkpoint 1 de ft-es (M0, M1 y M2 en MGSM-es y MGSM-en con PARD τ = 0,9), corrida del worker del 2026-12-05 en la L4. Cuerpo: resumen, Q1-Q4 (E7), tiempo real con la sección «Por qué cada forward cuesta más con el adapter», D2 y D2b, predicciones Pr1-Pr7, costo y limitaciones. Anexo (una tabla cada uno): E7 por checkpoint, tiempo por batch, D1, D2b, entrenamiento y M0 contra el experimento 2.
- **Sin revisión humana.** Los números salen del reporte de registro del worker (`results/ft-es/checkpoint-1/tables/report-20261205T183436Z/`), de sus salidas de D1, D2b y timing, y de las tablas de `data/` que deriva `derive.py` de los mismos datos. El texto lo redactó Claude Code.
- Diseño: `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`; preregistro: `specs/ft_es_experiment/preregistration.md`.

## Regenerar (desde la raíz del repo, sin GPU)

Necesita los `items.csv` locales (gitignored) de `results/ft-es-c1-mgsm-es/` y `results/ft-es-c1-mgsm-en/`, los run dirs `runs/ft-es-c1-mgsm-es-*` (de ellos solo se leen los forwards de cada batch), el adapter `artifacts/ft-es/m2/ckpt-p100/` (gitignored; solo se lee el encabezado del safetensors y `adapter_config.json`) y peft 0.22.0 en `.venv` (`uv sync`; `check_numbers.py` verifica las líneas de su código fuente que cita el PDF).

```
uv run python reports/experiment_3_ft_es/checkpoint_1/derive.py
uv run --with matplotlib python reports/experiment_3_ft_es/checkpoint_1/figures.py
uv run --no-project --with reportlab --with pillow python reports/experiment_3_ft_es/checkpoint_1/build_pdf.py
uv run --no-project --with reportlab --with pillow --with pypdf python reports/experiment_3_ft_es/checkpoint_1/check_numbers.py
```

Los `--with` son efímeros (la práctica de los reportes anteriores): no agregan dependencias al proyecto.

## Qué hay en cada archivo

- `derive.py`: antes de escribir nada, recalcula con `analysis/ft_es.py` (el código de `scripts/ft_report.py`) las tablas lado a lado de M0, M1 y M2 desde `items.csv` y frena si algún valor o intervalo difiere del reporte de registro. Después escribe `data/`:
  - `e7_marginal.csv`: aciertos y tokens por forward de cada checkpoint de E7 con su propio IC 95 % (la herramienta escribe solo las diferencias con M0) y los tokens de train vistos, recalculados del log de cada rama;
  - `e7_share.csv` (Pr5) y `cross_lang.csv` (Pr3, Pr4): cocientes exploratorios, bootstrap pareado sobre los 200 ítems (los mismos pares de MGSM en es y en), 10.000 remuestreos, semilla 0;
  - `q2_discordant.csv`: los 28 ítems de MGSM-es que acierta solo uno de M1 y M2;
  - `timing_batches.csv`, `timing_models.csv`: segundos del job de timing junto a los forwards de cada batch en la corrida del bench (que el timing repitió esos forwards es un supuesto: la herramienta de timing no los registra);
  - `d1_boot.csv`, `d2b_boot.csv`: intervalos de D1 y D2b (la herramienta no da IC), con el bootstrap del proyecto (`analysis/contrasts.py`) sobre ítems o ejemplos;
  - `m0_fpw_item.csv`: forwards por palabra de M0 como media por ítem, la agregación de T2 del experimento 2;
  - `training_val.csv`, `training_epochs.csv`: validación cada 100 actualizaciones y pérdida de train por época;
  - `lora_cost.csv`, `lora_cost_summary.csv`: el encabezado del adapter de M2 (tensores, dtype, formas) y la cuenta aritmética del tráfico de memoria extra de las capas LoRA sin fusionar en float32 por forward del batch (hipótesis, no perfilada; el modelo de bytes está en `lora_bytes`);
  - `time_decomposition.csv`: la relación de tiempo con M0 separada en segundos por forward del batch × forwards del batch, y las alternativas con la media por fila y con el NFE.
- `figures.py`: las 4 figuras de `figures/` (puntaje contra tokens por forward, diferencias de aciertos, E7 y costo por forward). Colores fijos por modelo en todas: M0 `#257de0`, M1 `#f47230`, M2 `#00b894` (paleta de referencia de la skill dataviz, validada con su script); cada punto lleva además forma y etiqueta, porque naranja y verde agua quedan bajo 3:1 de contraste sobre blanco.
- `build_pdf.py`: arma el PDF con `reports/experiment_1/pdfkit.py`. Cada número pasa por un registro: una celda de CSV (`V`, `CI`), una cuenta sobre los archivos (`CALC`), un literal de un archivo con nombre (`LIT`) o un rango de líneas de código citado (`LINE`, p. ej. «layer.py L1177-1218», que tiene que contener los fragmentos citados).
- `check_numbers.py`: rehace la historia del PDF en memoria y, para cada número impreso, vuelve a leer su fuente (o recalcula la cuenta desde los datos crudos con su propio código) y compara el texto. Además:
  - cada número registrado tiene que aparecer en el texto del PDF, y todo número del PDF tiene que estar registrado o ser una constante de diseño de la lista blanca (n = 200, B = 32, 512 tokens, etc., chequeadas contra el spec);
  - recalcula con la biblioteca estándar los valores puntuales del reporte de registro desde `items.csv` y las tablas de `data/` desde las entradas crudas;
  - verifica las 33 afirmaciones cualitativas del texto («el IC incluye 0», «de lados opuestos», …);
  - audita `RESULT.md` del worker: regenera sus tablas desde los CSV y compara celda por celda. Hoy: 0 diferencias; 12 filas con el último dígito distinto en valores que caen en una mitad (el worker redondeó hacia arriba el valor decimal exacto, p. ej. 84,595 → 84,60, y Python redondea el float 84,59499… → 84,59).
