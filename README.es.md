# dllm-word-breaks

[English](README.md) · **Español**

Investigación en la Universidad de San Andrés (UDESA) sobre **planners** para modelos de lenguaje de difusión enmascarada (dLLMs). Un dLLM escribe una secuencia en pasos de desenmascarado, y en cada paso confirma algunos de los tokens que predice. Un planner decide qué posiciones confirmar en cada paso. Este repositorio contiene el harness de decodificación, las especificaciones de los experimentos y sus resultados, el paper que reporta el estudio y las notas que lo respaldan.

También hay una aplicación web para navegar las trazas de decodificación y los resultados: [`web/`](web/)

## La pregunta

Los tokens confirmados en el mismo paso se predicen sin verse entre sí. Cuando dos de ellos son fragmentos de una misma palabra, pueden no encajar, y la salida contiene entonces una cadena que no es una palabra: una **ruptura de palabra** (*word break*). Las palabras en español se dividen en más tokens que las del inglés (el paper lo mide sobre las referencias de FLORES+), así que el estudio pregunta si la decodificación en paralelo rompe más palabras en español que en inglés, qué decisiones del planner lo causan y si un cambio de planner lo reduce.

## El estudio

El paper compara los mismos ítems en español y en inglés en tres benchmarks: MGSM (matemática), FLORES+ (traducción) e IFEval (seguimiento de instrucciones).

- **Modelos.** Fast-dLLM v2 7B, un dLLM convertido desde Qwen2.5-7B-Instruct, es el modelo principal. Qwen2.5-7B-Instruct, el modelo autorregresivo (AR) del que se convirtió, es el control. Nemotron-Labs-Diffusion-3B, que decodifica en modo AR o en modo difusión, y LLaDA-8B agregan comparaciones.
- **Planners.** Cuatro planners en dos familias. Orden por confianza: top-k, que confirma las k posiciones más seguras en cada paso (k = 1, 2 y 4 en los resultados principales), y una regla de umbral con tau = 0.9. Orden del texto: L2R, que confirma una posición por paso de izquierda a derecha, y PARD, que confirma desde la izquierda, varios tokens a la vez cuando el modelo está seguro.
- **Medidas.** Rupturas de palabra por cada 100 palabras, con un detector basado en reglas que verifica las palabras de varios tokens contra diccionarios ortográficos y una lista de frecuencias de palabras; exactitud en los benchmarks; y tokens por pasada hacia adelante, contando las pasadas dentro del bucle de decodificación.

## Resultados

Los resultados que siguen son del paper. El paper da los intervalos, las condiciones y los análisis en [`paper-acl/sections/`](paper-acl/sections/).

- **El español rompe más palabras con un token por paso.** Con orden por confianza, Fast-dLLM v2 escribe 2.36 rupturas de palabra por cada 100 palabras en español, contra 0.14 por cada 100 en inglés, con un token por paso.
- **Un k = 4 fijo amplía la diferencia.** Cuando k pasa de 1 a 4, la tasa en español sube 7.75 más por cada 100 palabras que la tasa en inglés. Ambas tasas crecen por un factor parecido (4.48 y 4.28), así que la mayor subida en español sale de su tasa más alta con k = 1. El paper fijó este contraste antes de las corridas principales y lo trata como exploratorio. Con la regla de umbral del ajuste de velocidad del modelo, el paper no detecta esa diferencia (+0.16 por cada 100 palabras).
- **Dos cambios en la decodificación bajan la tasa en español.** Con dos tokens por paso, una regla que nunca confirma juntos dos fragmentos de una misma palabra predicha deja 3.91 rupturas en español por cada 100 palabras, contra 8.65 cuando la misma regla sigue fronteras de palabra desplazadas un token. Confirmar de izquierda a derecha acerca las rupturas en español al nivel del control AR. El paper plantea como hipótesis que el orden de confirmación es una segunda causa de las rupturas.
- **La mayor parte de la brecha de MGSM en español ya está con un token por pasada.** Con un token por pasada y confirmaciones de izquierda a derecha, Fast-dLLM v2 saca 18.5 puntos menos en MGSM en español que en inglés (extractor estándar). Esa brecha es de 10.0 a 15.0 puntos mayor que la del control AR, según el extractor de respuestas; el paper lee el signo de este ensanchamiento, no su tamaño.
- **Nemotron tiene una brecha pequeña en modo difusión.** Nemotron-Labs-Diffusion-3B, entrenado para difusión con muchos más datos, tiene una brecha pequeña y no se detecta pérdida de exactitud en modo difusión en diez idiomas.
- **Un fine-tune pequeño en español confirma más tokens por pasada.** Adaptadores de bajo rango entrenados en español suben los tokens por pasada de Nemotron en MGSM un 36 % en español, y casi lo mismo en inglés, sin cambio de exactitud detectable. Es un piloto (una semilla, una tarea, un protocolo que nunca se congeló), y sus controles no descartan una pérdida de calidad.

El paper cierra con tres prácticas: evaluar en más de un idioma, reportar un control de forma de palabra junto a la exactitud, y variar por separado el orden de las confirmaciones y el número de tokens por paso al comparar planners.

## Límites

La sección de limitaciones del paper ([`paper-acl/sections/09-limitations.tex`](paper-acl/sections/09-limitations.tex)) enumera más. Los principales:

- El detector de rupturas es basado en reglas y no se verificó contra etiquetas humanas. Por eso el paper trata el contraste principal como exploratorio.
- Con k = 4, la segunda pasada de cada subbloque de 8 posiciones confirma toda posición que quede enmascarada. Es una sonda de paralelismo forzado, no un decodificador en uso. El paper usó un solo umbral y una sola ventana para Fast-dLLM v2.
- El estudio de rupturas cubre dos idiomas, así que no separa el español de su tokenización. La definición de palabra falla para chino, japonés y tailandés.
- Los intervalos cubren solo el muestreo de ítems. Las corridas son greedy, con una semilla.
- Los modelos comparados difieren en tamaño, modelo de origen, datos y tokenizador, así que cada contraste mezcla varias diferencias.
- Las pasadas hacia adelante no son tiempo. En la única comparación de tiempo de reloj con un modelo AR (una corrida, 48 ítems, tamaño de lote 16), Fast-dLLM v2 con la regla de umbral corrió 1.00 veces tan rápido como Qwen2.5-7B-Instruct en inglés y 0.69 veces en español.

## Repositorio

- **`src/dllm_planners/`**: el harness, un bucle de decodificación con adaptadores de modelo, planners y trazas por paso. El diseño, los invariantes y el estado están en [`ARCHITECTURE.md`](ARCHITECTURE.md).
- **`scripts/`**: puntos de entrada de línea de comandos para decodificar, puntuar, generar tablas y figuras. Ver [`scripts/README.md`](scripts/README.md).
- **`configs/`**: el registro de modelos, con revisiones de Hugging Face fijadas ([`configs/models.yaml`](configs/models.yaml)), y las especificaciones de experimentos ([`configs/experiments/`](configs/experiments/)). El registro incluye también las baselines AR (`paradigm: autoregressive`), que corren en el mismo bucle de decodificación; [`scripts/speed_ar.py`](scripts/speed_ar.py) mide su tiempo de reloj.
- **`specs/`**: especificaciones escritas de los experimentos, incluido el preregistro del fine-tune ([`specs/ft_es_experiment/preregistration.md`](specs/ft_es_experiment/preregistration.md)).
- **`results/`**: agregados versionados (CSV y JSON) y los registros de las corridas (logs, comandos, transcripciones de agentes), unos 60 MB.
- **`paper-acl/`**: el paper en formato ACL (LaTeX). Los números del texto salen de un registro generado por `analysis/`. Ver [`paper-acl/README.md`](paper-acl/README.md).
- **`reports/`**: reportes en español, una carpeta por experimento o análisis (`experiment_1`, `experiment_2_nemotron`, `experiment_3_ft_es`, `checkpoint_4`, `paper_gaps`).
- **`poster/`**: un póster del proyecto ([`poster/poster_dllm.pdf`](poster/poster_dllm.pdf)), con su código LaTeX en `poster/poster-latex/`.
- **`datasets/`**: los archivos de prompts y de benchmarks, con sus licencias en [`datasets/README.md`](datasets/README.md). FLORES+ es de acceso restringido y no está en el repositorio; el README explica cómo reconstruirlo con acceso.
- **Datos crudos.** Las generaciones, las trazas por paso y los archivos por ítem del primer experimento son demasiado grandes para git. Están en el dataset de Hugging Face [CiroVil/dllm-planners-experiment-1](https://huggingface.co/datasets/CiroVil/dllm-planners-experiment-1). La página es pública; los archivos requieren solicitar acceso.
- **`vault/`**: un vault de Obsidian en español con literatura, hipótesis, decisiones y registros. Abrir la carpeta `vault/` como vault y empezar por [`vault/README.md`](vault/README.md).
- **`literature/`**: el índice de los papers que lee el estudio, en [`literature/README.md`](literature/README.md). Los PDF no están en git.

## Inicio rápido

Requisitos:

- [`git`](https://git-scm.com/) y [`uv`](https://docs.astral.sh/uv/). uv instala la versión de Python fijada en [`.python-version`](.python-version) (3.11).
- Una GPU NVIDIA con un driver compatible con la compilación CUDA de PyTorch, para decodificar. `scripts/run.py` requiere CUDA. Los tests y la regeneración de tablas corren en CPU, pero en Linux y Windows `uv sync` igual instala la compilación CUDA de PyTorch, una descarga grande.

```bash
git clone https://github.com/CiroVilmer/dllm-word-breaks.git
cd dllm-word-breaks
uv sync
uv run pytest                      # solo CPU
```

Descargar los pesos de un modelo chico (unos 3 GB en 16 bits, estimación a partir del número de parámetros) y decodificar un prompt:

```bash
uv run python scripts/download_models.py fast-dllm-v2-1.5b
uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat --planner threshold --tau 0.9 --max-new-tokens 64
```

La corrida escribe en `runs/<run_id>/`, que git ignora. Para las demás opciones, ver [`scripts/README.md`](scripts/README.md).

Para regenerar el PDF del paper (requiere una distribución de LaTeX):

```bash
cd paper-acl
latexmk -pdf main.tex
```

El PDF compilado ya está en el repositorio: [`paper-acl/main.pdf`](paper-acl/main.pdf). Los números que imprime están versionados en `paper-acl/generated/`. `analysis/build.py` los regenera a partir de archivos por ítem que no son todos públicos: el dataset de Hugging Face tiene solo el primer experimento.

## Paper

El paper, *Parallel Decoding in Diffusion Language Models Breaks More Words in Spanish than in English: Causes and Remedies*, en formato ACL, es un preprint. No está revisado por pares ni publicado. Lo escribimos con Claude Code como asistente de redacción y análisis, en cuatro iteraciones, y en cada una revisamos su texto, sus números y sus análisis. Jueces LLM revisaron los borradores en el camino; sus revisiones simuladas están en [`paper-acl/reviews/`](paper-acl/reviews/). Fuente: [`paper-acl/main.tex`](paper-acl/main.tex).

Para citar el paper o este repositorio, usar [`CITATION.cff`](CITATION.cff); GitHub lo convierte en el botón "Cite this repository".

## Equipo

Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door y Franco Sandri, Universidad de San Andrés (UDESA).

Agradecemos al Prof. Juan Wisznia, que supervisó el proyecto, por su guía y su apoyo durante todo el trabajo.

## Licencia

El código está bajo la Apache License 2.0 ([`LICENSE`](LICENSE)). El paper, los reportes, el póster, las figuras y las notas están bajo CC BY 4.0 ([`LICENSE-docs`](LICENSE-docs)). Los datasets y los archivos de terceros mantienen su propia licencia: ver [`NOTICE`](NOTICE) y [`datasets/NOTICE`](datasets/NOTICE).
