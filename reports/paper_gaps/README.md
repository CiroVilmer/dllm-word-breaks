# Huecos del paper (H2, H3, H4): reporte de resultados

- `huecos-paper-resultados.pdf`: reporte en español (12 páginas) de las corridas de los huecos del paper, hechas el 2026-12-09 y 2026-12-10 en el VM `cv-l4` (L4). Incluye: resultados crudos sin restas (palabras rotas con IC 95 %, tokens por forward realizados y exactitud por decodificador y lengua, y su figura); setup y costo (5 specs, 7.600 muestras, 5,80 L4-horas); H2 y H3 (réplicas cruzadas entre VM, token por token); la curva de τ de ft-es checkpoint 3 (exactitud frente a tokens por forward, con la tabla de puntos lado a lado, la interpolada con diferencias, y la tabla por celda); H4 en cinco lenguas (C_L, subida por lengua, descomposición de la mezcla, predicciones P1-P5, réplicas de lote); no previsto y limitaciones; procedencia del driver y correcciones de las fuentes.
- **Sin revisión humana.** Nadie revisó estos números ni el texto. Los números salen de `results/paper-gaps/` (RESULT, RUNLOG, setup, H2/H3/H4), de `results/ft-es/checkpoint-3/` y de sus reportes de registro, y cada número impreso se registra con su fuente. El texto lo redactó un agente (Claude Code). La métrica de palabras rotas (`broken_words@2`) no está validada.
- Las etiquetas del texto siguen `AGENTS.md`: `[medido]`, `[fuente: ...]`, `[hipótesis]`, `[exploratorio]` y `[no previsto]`.
- Figuras (`figures/`, PNG, generadas por `figures.py`; colores: M0 `#257de0`, M1 `#f47230`, M2 `#00b894` como en checkpoint 1 y 2; en H4 Nemotron usa el azul de M0 y Fast-dLLM v2 `#d6336c`):
  - `fig-tau-frontera.png`: exactitud (`final_answer`) frente a tokens por forward, M0, M1 y M2, con IC 95 % en ambos ejes y el rango común sombreado.
  - `fig-h4-cl.png`: C_L con IC 95 % por lengua y modelo, líneas en 0 y en el margen 1.
  - `fig-h4-delta-share.png`: Δ_L (IC 95 %) frente a la parte multi-token de k = 1, un panel por modelo.
  - `fig-h4-mezcla.png`: composición y dentro de grupo de la descomposición, con las dos referencias.
  - `fig-crudos-rotas-paralelismo.png`: palabras rotas por 100 palabras frente a tokens por forward realizados, un panel por modelo; la forma marca la familia de decodificador (top-k, prefijo, barrido de M0, AR, umbral) y el color la lengua; las líneas unen solo puntos de la misma familia.

## Regenerar (desde la raíz del repo)

Necesita los CSV y JSON de `results/` (locales; las carpetas `results/paper-gaps/`, `results/ft-es/checkpoint-3/`, `results/ft-es-c3-tau/`, `results/ft-es-c1-mgsm-es/` y `results/gap-*/items.csv`). No necesita GPU ni pesos.

```
uv run python reports/paper_gaps/raw_results.py   # data/raw_results.csv (sección 2): usa el paquete del repo, sin GPU
uv run --with matplotlib python reports/paper_gaps/figures.py
uv run --no-project --with reportlab --with pillow python reports/paper_gaps/build_pdf.py
uv run --no-project --with reportlab --with pillow --with pypdf python reports/paper_gaps/check_numbers.py
uv run ruff check reports/paper_gaps/ && uv run ruff format --check reports/paper_gaps/
```

Los `--with` son efímeros: no agregan dependencias al proyecto. `check_numbers.py` vuelve a generar el PDF (llama a `build_pdf.main()`), reproduce cada número del registro desde su fuente con su propio lector y formateador, extrae el texto del PDF y comprueba que todo número impreso esté registrado o sea un dígito suelto (sección, diseño o número de celda). Debe terminar con `OK`.

## Qué hay en cada archivo

- `figures.py`: las cinco figuras, leyendo solo los CSV de las herramientas (`results/`).
- `raw_results.py`: calcula las celdas de la sección 2 (palabras rotas con `gap_h4.cell_rate` y `table37._prepare`, tokens por forward realizados, exactitud) desde los `items.csv` y las salidas de las corridas; escribe `data/raw_results.csv`.
- `build_pdf.py`: arma el PDF con `reports/experiment_1/pdfkit.py` (import de solo lectura). Cada número pasa por un registro con estos tipos: celda de CSV (`csv`, `csvrow`), etiqueta (`label`), literal de un archivo de texto (`lit`), valor de JSON o conteo de idénticos (`json`, `jcount`), conteo de filas (`count`), cálculo (`calc`: suma, horas, diferencia porcentual, costo) y constante de este reporte (`konst`).
- `check_numbers.py`: reproduce el registro con su propio lector, sin compartir funciones con el builder. (1) Cada valor numérico se extrae del archivo fuente en el lugar del pasaje que dio el builder (prefijo, número, sufijo): el número impreso no se copia del builder. (2) Cada celda de cada tabla se comprueba en su fila: las filas aparecen en orden y completas en el texto extraído del PDF (la lista de celdas la escribe el builder en `data/pdf_tables.json`). (3) Los números del texto se comparan con su signo: un +0,030 no cumple con un −0,030. Las etiquetas de identificadores (p. ej. `ptau0.9-b32`) se comprueban como texto que existe en su archivo, no como números. Para la sección 2 recalcula desde los `items.csv` los conteos, las palabras y roturas totales, el cociente, el tpf medio y la exactitud (cuando la columna existe); el IC del bootstrap no se recalcula aquí (lo produce `gap_h4.cell_rate`).
- Figuras: las anotaciones de las figuras (valores, etiquetas, límites de ejes) se dibujan desde los CSV que indica `figures.py`; no se leen de los PNG. Las cifras de una figura se controlan así por su CSV de origen, que sí está en el registro.
- `data/pdf_tables.json`: las celdas de cada tabla tal como se imprimen (lo escribe `build_pdf.py`). `data/raw_results.csv`: las celdas de la sección 2 (lo escribe `raw_results.py`).
- `huecos-paper-resultados.pdf`: el reporte.

## Límites del verificador

- **Números de la prosa:** se comprueban por pertenencia al documento. Cada número con signo del PDF debe estar registrado y aparecer en el texto, pero un valor que también aparece en otra frase o tabla puede ocultar un valor equivocado en una oración. Las celdas de las tablas sí se comprueban por fila y en orden (`data/pdf_tables.json`), no la prosa.
- **Figuras:** las anotaciones (valores, etiquetas y límites de ejes) las dibuja `figures.py` desde los mismos CSV que el registro, pero el verificador no las vuelve a leer ni compara el PNG con su CSV.
- **Bootstrap de la sección 2:** los IC los produce `gap_h4.cell_rate`; el verificador comprueba que la estimación esté dentro de su IC, no recalcula el intervalo.
- **Dígitos sueltos sin signo** (sección, `k = 4`, número de celda) están exentos, como en los reportes de ft-es.
- **Pie de página:** cada página tiene el texto «Página N»; el verificador lo quita por ese texto, exactamente una vez por página. Si el texto del pie cambia, el verificador falla.
- **Identificadores de decodificador** (p. ej. `ptau0.9-b32`) se comprueban como texto que existe en su archivo, no como valores numéricos.
- **Versión de pypdf:** el verificador pasa con pypdf 6.9.1 y con la versión que resuelve `uv run --with pypdf` (7.3.1 al cierre de esta versión).
