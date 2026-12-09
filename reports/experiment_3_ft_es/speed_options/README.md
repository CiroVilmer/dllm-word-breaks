# Experimento 3 (ft-es): opciones de velocidad del modelo con adapter

Análisis y reporte de las opciones para que el modelo con adapter (M2) sea más rápido que el base (M0). El plan y las decisiones están en `vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md`.

- **`ft-es-velocidad.pdf`** (18 páginas): el reporte de la fase 1 (microbenchmark de forwards en la L4) y de la fase 2 (decodificación de punta a punta, B = 32 y B = 1). Explica las alternativas antes de los resultados. Cada número impreso sale de una celda de `data/` o de un archivo de `results/`, y `check_numbers.py` lo vuelve a leer.
- **Sin revisión humana.** Lo corrió y lo redactó Claude Code; ningún número ni lectura lo revisó una persona.

## Regenerar (desde la raíz del repo)

Los pasos 1 y 2 son los análisis del checkpoint 1 (necesitan `runs/ft-es-c1-mgsm-es-*`, gitignored); el resto necesita `results/ft-es/speed/` y `runs/speed/ft-es-phase2/*.csv` (gitignored, medición por lote). Ninguno usa GPU.

```
uv run python reports/experiment_3_ft_es/speed_options/analyze_traces.py
uv run python reports/experiment_3_ft_es/speed_options/merge_precision.py
uv run python reports/experiment_3_ft_es/speed_options/phase1_projection.py
uv run python reports/experiment_3_ft_es/speed_options/derive.py
uv run --with matplotlib python reports/experiment_3_ft_es/speed_options/figures.py
uv run --no-project --with reportlab --with pillow python reports/experiment_3_ft_es/speed_options/build_pdf.py
uv run --no-project --with reportlab --with pillow --with pypdf python reports/experiment_3_ft_es/speed_options/check_numbers.py
```

Los `--with` son efímeros: no agregan dependencias al proyecto. `check_numbers.py` sale con código 1 si algún número impreso no coincide con su fuente, si una tabla de `data/` no coincide con su recálculo desde los datos crudos, o si aparece un número en el PDF que no está registrado (las cifras estructurales, como números de sección, figura, cuadro, tamaños de batch y el 95 % del IC, están en su lista blanca).

## Qué hay en cada archivo

- `analyze_traces.py`: de las trazas del bench del checkpoint 1 saca el tiempo de modelo por rol, el costo por forward según filas y caché, el uso de las filas del batch y las proyecciones del checkpoint 1 (`data/time_split.csv`, `forward_times.csv`, `decode_by_ctx.csv`, `decode_fit.csv`, `row_slots.csv`, `projections.csv`).
- `merge_precision.py`: en CPU, cuánto del delta de M2 sobrevive al fusionarlo en bf16, y qué tan lejos queda cada camino del exacto y de la salida actual (`data/merge_precision.csv`).
- `phase1_projection.py`: proyección de punta a punta con los tiempos medidos de la fase 1 (`data/phase1_projection.csv`; hipótesis).
- `derive.py`: recalcula desde `results/ft-es/speed/` (fase 1 y fase 2) y desde `runs/speed/ft-es-phase2/` las tablas del reporte de la fase 1 y la fase 2:
  - `fwd_timing.csv`: ms por forward de decode según variante, política, B y caché, con el extra y la razón a M0 de la misma política y B;
  - `fwd_profile.csv`, `fwd_profile_total.csv`: tiempo CUDA propio por grupo de operación (perfil de un forward a B = 32), con su cobertura;
  - `fwd_memory.csv`: pico de memoria de la corrida de la fase 1 por variante;
  - `phase2_speed.csv`: segundos por muestra de cada configuración (B = 32 y B = 1), las dos pasadas y la razón a M0 de la misma política (`ratio_same_*`) y a M0 con keep de hoy (`ratio_today_mean`);
  - `phase2_batches.csv`: tiempo y forwards de cada lote (de `runs/`, gitignored);
  - `phase2_decomposition.csv`: tiempo total = forwards del batch × segundos por forward, con la descomposición de la razón;
  - `headline.csv`: la tabla de «¿cuánto más rápido?» (medido, y la proyección de PEFT bf16 marcada como hipótesis);
  - `projection_vs_measured.csv`: proyección de la fase 1 frente a lo medido en la fase 2;
  - `row_slots_policy.csv`: filas que entran al forward según keep, drop y compactación, con las trazas del checkpoint 1;
  - `merge_precision_summary.csv`: mínimo, mediana y máximo sobre las 21 matrices de `merge_precision.csv`;
  - `validation.csv`: tiempo de la fase 2 frente al job de timing del checkpoint 1;
  - `design.csv`: conteos del diseño (ítems, lotes, configuraciones, pasadas, remuestreos, calentamiento, repeticiones, estados de fidelidad), leídos de los archivos crudos.
- `figures.py`: las figuras de `figures/`:
  - `fig-cp1-costo.png`: costo de un forward en el checkpoint 1 (M0 contra M2);
  - `fig-filas.png`: lugares fila × forward por política (M0 y M2);
  - `fig-forward-b.png`: ms por forward según B, y el extra sobre M0;
  - `fig-perfil.png`: tiempo CUDA por grupo de operación;
  - `fig-extremo.png`: tiempo por muestra a B = 32 y B = 1;
  - `fig-relacion.png`: razón de tiempo M2 / M0 por régimen (la figura del resumen);
  - `fig-escalon.png`: escalón de M2 de hoy a pesos fusionados y compactación;
  - `fig-descomposicion.png`: razón total, de forwards y de segundos por forward;
  - `fig-calidad.png`: aciertos y tokens por forward con IC 95 %;
  - `fig-proyeccion.png`: proyección de la fase 1 frente a lo medido.
- `build_pdf.py`: arma `ft-es-velocidad.pdf` con `reports/experiment_1/pdfkit.py`. Cada número pasa por un registro: una celda de CSV (`V`, `CI`), la razón o la diferencia de dos celdas (`RAT`, `DIF`), un literal de un archivo con nombre (`LIT`), o un dato de la sesión de la VM que ningún archivo tiene (`SES`, que `check_numbers.py` lista como no verificable).
- `check_numbers.py`: rehace el relato en memoria y vuelve a leer cada número desde su fuente con su propio lector; recalcula las tablas de `data/` desde los crudos y compara celda por celda; revisa que cada número del PDF esté registrado; y verifica seis afirmaciones cualitativas del texto sobre los CSV.

## Colores y marcas por alternativa

Los mismos en todas las figuras y tablas del PDF:

| Alternativa | Color | Marca |
|---|---|---|
| M0 (base, sin adapter) | azul `#257de0` | círculo |
| PEFT fp32 (hoy) | aqua `#00b894` | triángulo |
| PEFT bf16 (solo proyección, hipótesis) | amarillo `#f2a600` | rombo hueco |
| fusionado en el lugar | magenta `#ee7fac` | cuadrado |
| pesos fusionados | violeta `#6a4ce2` | cruz |

Las políticas (keep, drop, compactación) no tienen color propio: van como ejes o como etiquetas. Los estados de las filas y los grupos del perfil usan una escala gris-azul. La paleta de cinco colores se validó con `scripts/validate_palette.js` del skill dataviz en modo claro: CVD con el peor par adyacente ΔE 11,8 (protan, pasa el objetivo de 8), visión normal ΔE 20,5; el aqua, el amarillo y el magenta quedan bajo 3:1 sobre blanco, así que cada punto lleva marca, etiqueta directa y su valor en una tabla. La tritanopía da ΔE 5,6, por debajo del piso de 6 del validador; por eso la identidad nunca depende solo del color. El PDF no tiene modo oscuro.

## Qué no está en archivos

Las horas de la sesión de la VM y el precio por hora (`SES`) no están en ningún archivo: se citan como operaciones de la VM, log de la sesión. El precio de 0,74-0,85 USD/h viene de `vault/30-experiments/2026-12-05-ft-es-eval.md` y es una hipótesis.

## Bitácora de cambios

- 2026-12-06: primera versión del reporte de la fase 1 y la fase 2 (`derive.py`, `figures.py`, `build_pdf.py`, `check_numbers.py`).

## Análisis anterior (checkpoint 1, sin GPU)

El análisis original de este folder (`analyze_traces.py`, `merge_precision.py`) sigue igual; sus tablas están en `data/` y las usan el reporte del checkpoint 1 y las secciones 2 y 3 de este reporte.
