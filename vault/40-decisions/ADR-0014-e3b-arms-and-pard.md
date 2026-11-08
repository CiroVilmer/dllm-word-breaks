---
type: decision
status: proposed
created: 2026-11-08
updated: 2026-11-08
author: ciro
written_by: claude-code
tags: [adr, planner, grouping, e3b, pard, od-51]
stage: 2
supersedes: "[[ADR-0001-planner-naming]]"
related: ["[[ADR-0001-planner-naming]]", "[[2026-11-08-e3b-arms-pard-word-rule]]", "[[2026-11-07-harness-gaps-final-spec]]", "[[grouping-rule]]", "[[count-rule]]"]
---

# ADR-0014: Definiciones de los brazos de E3b y de PARD

> Un ADR `accepted` no se edita. Si cambia la decisión, se crea un ADR nuevo con `supersedes` y el viejo pasa a `superseded`.
>
> Estado `proposed`. Ciro aprobó el contenido el 2026-11-08 (ver "Decisiones de Ciro" en [[2026-11-08-e3b-arms-pard-word-rule]]); falta que una persona lo pase a `accepted`. Sin revisión humana de la redacción final.

## Contexto

[[ADR-0001-planner-naming]] (`provisional`) nombra las grouping rules pero define `one-per-word` como "a lo sumo una pieza por palabra y por paso, en cualquier orden" y `random-paced` como placebo con "mismo ritmo de tokens por paso que `word-serial`". Para los brazos de E3b (spec final §6.0) esas dos definiciones no alcanzan: falta el orden de elección y falta cómo se fija el ritmo y la semilla. Además E3b agrega tres reglas que ADR-0001 no tiene: `no-adjacent-pair`, el placebo de fronteras corridas y PARD. Todas necesitan una definición de la palabra de una posición **enmascarada** (OD-51), que hasta ahora no existía: el código solo mira 'Ġ' (`is_predicted_word_start`, `tokenization/words.py`).

## Opciones consideradas

1. **Dejar las definiciones del spec sin ADR.** Barato, pero `one-per-word` y `random-paced` ya tienen otra definición en ADR-0001 y el código y las notas divergirían.
2. **Editar ADR-0001.** Descartado: no se reescribe una convención de nombres vigente por una nota suelta, y la regla de "un ADR `accepted` no se edita" (que pide un ADR nuevo con `supersedes`) es para ADRs `accepted`, no para uno `provisional` como ADR-0001; igual se prefirió no tocarlo.
3. **ADR nuevo que reemplaza a ADR-0001 solo en dos puntos y agrega los nombres nuevos.** Elegida. Ciro aprobó escribirlo (decisión 2 del 2026-11-08).

## Decisión

Sigue valiendo todo ADR-0001 salvo lo que dice esta sección. Un planner sigue siendo count rule x grouping rule; no se usan letras.

### Reemplaza a ADR-0001 en dos puntos

- **`one-per-word`**: usa orden de puntaje. Candidatos en orden de puntaje, saltando al candidato cuya palabra ya tiene una pieza elegida en este paso, hasta k o hasta que no queden. [fuente: spec final §6.0, citado en [[2026-11-08-e3b-arms-pard-word-rule]] (`spec.md:494`); el spec la marca "proposed definition: spec-writer, OD-30/OD-31"]
- **`random-paced`**: pasa a marcarse por `one-per-word` (no por `word-serial`) y es un **control activo**, no un placebo pasivo. Reglas:
  - c_t es la cantidad que `one-per-word` revelaría desde la misma vista.
  - Se revelan c_t posiciones sorteadas uniformemente sin reposición del conjunto top-k de `co-reveal`.
  - El generador es `torch.Generator().manual_seed(hash64(sample_seed, nfe_decode))`, con un hash fijo y documentado. Es función pura de sus entradas, sin estado entre pasos.
  - Si falta la semilla, es un error.

  [fuente: spec final §6.0, `spec.md:495`; el spec la marca "proposed definition: spec-writer, OD-30/OD-31"; el generador y el hash son decisión de Ciro, 2026-11-08]

### Nombres nuevos

- **`no-adjacent-pair`** (grouping rule): candidatos en orden de puntaje, saltando al candidato a distancia de token 1 de una posición ya elegida en este paso, hasta k. Los tokens ya revelados no cuentan. [fuente: spec final §6.0, `spec.md:496`; el spec la marca "proposed definition: spec-writer, OD-30/OD-31"; "solo contra lo elegido en el mismo paso" es decisión de Ciro]
- **`shifted-boundary`** (grouping rule, placebo):
  - Los inicios de palabra de la segmentación predicha por R3 (ver abajo) sobre los candidatos de la ventana activa se corren un token a la derecha.
  - Un inicio corrido que cae fuera de la ventana se descarta.
  - Cada candidato recibe el id del inicio falso más cercano a su izquierda o en su lugar. Los candidatos anteriores al primer inicio falso comparten el grupo de la palabra del contexto izquierdo.
  - Los inicios que coinciden se unen. La cantidad de uniones de cada paso va a `Selection.detail["placebo_merges"]`.
  - Después corre `one-per-word` sobre esa segmentación.

  [fuente: spec final §6.0, `spec.md:497`; el spec la marca "proposed definition: spec-writer, OD-30/OD-31"; los detalles de ventana, descarte y uniones son decisión de Ciro]
- **`threshold-prefix`** (count rule; nombre publicado: PARD, arXiv 2607.24306):
  - Recorre los candidatos del paso, que son las posiciones enmascaradas del sub-bloque activo, en posición ascendente.
  - Toma el prefijo contiguo inicial con `conf > tau` (estricto).
  - Si queda vacío, toma el candidato más a la izquierda.
  - `tau` por defecto 0,9.
  - Rechaza `view.score` y los conflictos.

  [fuente: 2607.24306 §4 Ec. 2 (regla y respaldo) y §5.2 (c = 0,9), leído del PDF con pdftotext por un subagente, no por un humano]. Que el barrido sea sobre el sub-bloque y no sobre el bloque es `[hipótesis]`: el paper no lo dice (solo App. D.3, "default sub-block inference strategy"); Ciro lo fijó así. Que corra con la caché de sub-bloque es un posible desvío del paper, que no aclara si la caché estaba prendida.

### Palabra de un candidato enmascarado: R3 sobre tokens predichos (OD-51)

Una posición se une a la palabra de su vecino izquierdo si y solo si valen las cuatro:

1. la pieza cruda de su token no empieza con `Ġ`;
2. el texto decodificado del vecino izquierdo no termina en salto de línea;
3. el primer carácter no blanco de su texto decodificado es una letra;
4. el texto decodificado del vecino izquierdo termina en letra.

Una posición cuyo texto decodificado no tiene letras no pertenece a ninguna palabra. Letra es la categoría Unicode L*, o sea la misma palabra `\p{L}+` de §2.6. Un texto decodificado igual a U+FFFD (UTF-8 parcial) cuenta como letra; esta elección queda documentada en el código. Del lado de la salida, la palabra es `\p{L}+` (§2.6); `broken_words@1` conserva `\S+`.

Evidencia: R3 coincide 100 % con la segmentación `\p{L}+` por token, en es y en (300 prompts por idioma, semilla 0, tokenizer de Fast-dLLM v2 sin pesos) `[medido: scratchpad/wordrule/wordrule.py, 2026-11-08]`. Es el caso oráculo (predicciones = tokens finales) y R3 y la verdad son ambas reglas de corridas de letras, así que es en parte circular. No se midió con ruido de predicción. Se espera que el acuerdo baje con tokens predichos que no son los finales `[hipótesis]`; hay que medirlo sobre trazas del piloto antes de confiar en la regla (decisión 1 de Ciro).

### Faltante (shortfall)

- Para `top-k`: `requested = min(k, n_candidatos)` y `shortfall = requested - revealed`. Así `co-reveal` y top-k puro tienen siempre faltante 0, y los brazos reportan lo que su restricción quitó.
- Las reglas sin k (`threshold`, `threshold-prefix`, calendarios) registran `requested=None` y `shortfall=None`.

### Chequeo c

Con k = 1, todo brazo elige exactamente lo mismo que `co-reveal`, sobre cualquier vista. Se prueba con batch 1 y con el loop batcheado.

### Fuera de alcance

- SetCommit (2610.31120) queda fuera por ahora (Ciro, 2026-11-08).
- La k de E3b no está decidida: k es un parámetro y no hay k por defecto en los brazos. Esto reemplaza lo de spec §6.0 ("top-k with k = 4 [decided]", `spec.md:486`), por decisión de Ciro, 2026-11-08.
- E3b en inglés: sí, más adelante [fuente: [[2026-11-08-e3b-arms-pard-word-rule]], "Decisiones de Ciro (2026-11-08)", punto 5].
- Reemplazo parcial de ADR-0001: solo en `one-per-word` y `random-paced`; el resto de ADR-0001 sigue vigente.

## Consecuencias

- Tocar la interfaz del planner y la definición de palabra de la métrica cambia contratos compartidos; el trabajo de código va por PR con una revisión humana.
- Las grillas de E3b se describen con estos nombres. ADR-0001 sigue `provisional` y **no se editó**: `conventions.md` y el README de `40-decisions/` no dicen nada sobre notas "superseded in part" en un ADR `provisional` (README:17 solo habla de ADRs `accepted`, que no se editan salvo correcciones de ruta) y no mencionan notas "superseded in part"; el reemplazo parcial vive en el campo `supersedes` de este ADR. Quien lea ADR-0001 debe leer este.
- Si este ADR pasa a `accepted`, `one-per-word` y `random-paced` de ADR-0001 quedan reemplazados; conviene entonces actualizar el glosario y [[grouping-rule]].
- Pendientes: medir R3 con ruido de predicción; PARD sin código oficial (se revisó abstract, HTML de arXiv, HF papers y `gh search`; no se revisaron páginas de autores ni OpenReview); el barrido de PARD sobre sub-bloque es hipótesis.

## Estado

`proposed`, 2026-11-08. Contenido aprobado por Ciro ese día; el paso a `accepted` lo hace una persona.
