# Póster A0 en LaTeX

Versión en LaTeX del póster *¿Increíblemente rápido o sorprendíblemente roto? El español en dLLMs*
(Procesamiento de Lenguaje Natural, UdeSA, 2026).

## Compilar

Requiere **XeLaTeX** (usa `fontspec` con las fuentes de `fonts/`).

```bash
latexmk -xelatex poster.tex
```

En Overleaf: subir la carpeta completa y elegir *Menu → Compiler → XeLaTeX*.

El resultado es una página A0 (841 × 1189 mm) lista para imprimir al 100 %, sin escalar.

## Estructura

```
poster.tex      fuente del póster
figuras/        gráficos en PDF vectorial, figura 1, logo y QR
fonts/          Inter y Source Serif 4 (licencia SIL Open Font License 1.1)
```

El PDF compilado que se versiona es `poster/poster_dllm.pdf`, una carpeta más arriba. Esta carpeta no tiene `poster.pdf`.

## Cómo editar

- La diagramación usa coordenadas absolutas sobre un lienzo de 1682 × 2378 "px"
  (1 px = 0,5 mm). Cada bloque se ubica con `\bloque{x}{y}{ancho}{texto}`, así que para mover algo
  alcanza con cambiar sus coordenadas.
- Los colores están definidos al principio del archivo (paleta: azul tinta para la estructura,
  naranja para el español, gris para el inglés).
- Las tablas de los paneles 2 y 4 se arman con los macros `\fila` y `\filaF`; cada llamada es una fila.
- Los gráficos son vectoriales: si se regeneran, basta con reemplazar el PDF en `figuras/` con el
  mismo nombre y tamaño.

## Fuentes

Inter (Rasmus Andersson) y Source Serif 4 (Adobe) se distribuyen bajo la
[SIL Open Font License 1.1](https://openfontlicense.org), que permite incluirlas en el repositorio.
