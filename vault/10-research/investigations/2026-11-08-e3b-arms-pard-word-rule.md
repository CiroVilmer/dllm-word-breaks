---
type: research
status: draft
created: 2026-11-08
updated: 2026-11-08
author: ciro
written_by: claude-code
tags: [research, planners, grouping, e3b, pard, od-51, word-membership, issue-22]
stage: 2
related: ["[[2026-11-07-harness-gaps-final-spec]]", "[[2026-11-07-batched-dllm-decoding]]", "[[ADR-0001-planner-naming]]"]
---

# Brazos E3b, PARD y la palabra de una posición enmascarada (OD-51)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Corresponde a la tarea T5 de [[2026-11-07-harness-gaps-final-spec]]. Todavía no hay código (reemplazado: ver "Adenda de implementación (2026-11-08)" al final; está implementado en la rama `cv/feat-e3b-arms`).
>
> **Método.** Cuatro subagentes de solo lectura trabajaron el 2026-11-08: (1) leyeron las definiciones de los brazos en el spec, (2) leyeron PARD en el paper, (3) midieron la regla de palabra con el tokenizer real, (4) mapearon el código del harness en `3661c04`. **Ningún humano revisó esta nota.** Cada afirmación va marcada `[fuente]`, `[medido]` o `[hipótesis]`.

## Pregunta

Para correr el checkpoint 2 (brazos E3b con k = 4) y el 3 (frontera de `one-per-word` con k = 2 y 8, más PARD), hay que definir:

- cómo se implementa cada brazo sobre el decoder en batch;
- a qué palabra pertenece una posición todavía enmascarada (OD-51);
- cómo se reporta el faltante.

## Lo que dice el spec

### Definiciones de los brazos

| Brazo | Definición textual | Fuente | Qué necesita al decodificar |
|---|---|---|---|
| `co-reveal` | "the E3a-1 k = 4 cell (shared)" | `spec.md:493` `[fuente]` | nada nuevo |
| `one-per-word` | "at most one piece per word per step; candidates in score order, skipping a candidate whose word already has a piece chosen in this step, until 4 or none left" | `spec.md:494` `[fuente]` | la palabra de cada candidato enmascarado |
| `random-paced` | "compute the count c_t that `one-per-word` would reveal from the current state (c_t ≤ 4), then reveal c_t positions drawn uniformly at random (seeded RNG) from the 4 positions `co-reveal` would choose … ignores word identity" | `spec.md:495` `[fuente]` | palabras (para calcular c_t) y un RNG con semilla |
| no-adjacent-pair | "candidates in score order, skipping any candidate adjacent to a position already chosen in this step, until 4 or none left" | `spec.md:496` `[fuente]` | solo posiciones |
| placebo de fronteras corridas | "`one-per-word` applied to fake word boundaries, obtained by shifting every word-start position of the predicted segmentation by one token to the right" | `spec.md:497` `[fuente]` | la segmentación predicha y el corrimiento |

Requisitos que acompañan a los brazos:

- **Faltante.** "When fewer than 4 positions are eligible, reveal fewer and report the shortfall" (`prompt-final.md:198`). El faltante y el NFE resultante se reportan por brazo (`spec.md:488`, decidido por Ciro el 2026-11-02) `[fuente]`.
- **Tabla 38.** Tokens realizados por forward, pasos con faltante y forwards extra frente a `co-reveal`, con el formato de la tabla T3b.1 (`prompt-final.md:229`, `shells.md:336`) `[fuente]`.
- **Chequeo c.** "at one token per step, every arm equals `co-reveal`" (`prompt-final.md:158`) `[fuente]`.

### Conflictos entre documentos `[fuente]`

1. **Ritmo de `random-paced`.** ADR-0001 (provisional) lo marca con `word-serial`. El spec y OD-31 (propuesta) lo marcan con `one-per-word`.
2. **Orden de `one-per-word`.** ADR-0001 dice "en cualquier orden". El spec dice "score order".
3. **Rol de `random-paced`.** ADR-0001 lo llama "placebo". El spec lo llama "active control, not a neutral placebo".
4. **E3b en inglés.** `prompt-final.md` pide español y después inglés. El spec, OD-50 y X15 dejan el inglés para después. Manda el prompt.
5. **Paso o forward en el plot 34.** El plot 34 habla de "step" y Q3a.3 de "forward". En nuestro loop son lo mismo, porque hay una selección por cada forward de decode.
6. **Palabra.** OD-51 (la palabra de una posición enmascarada) sigue **abierta**. La definición de palabra para la salida (§2.6, `\p{L}+`) está propuesta, no decidida, y el código usa `\S+`.

## PARD (2607.24306)

Leído del PDF con pdftotext `[fuente]`:

- **Regla (§4, Ec. 2).** De las posiciones enmascaradas M, ordenadas de izquierda a derecha, revela el prefijo contiguo con confianza top-1 estrictamente mayor que τ (`c_j > τ`). Las posiciones ya reveladas no están en M, así que no cortan el prefijo.
- **Respaldo.** Si el prefijo queda vacío, revela la posición enmascarada **más a la izquierda** (`{min M}`), no la de mayor confianza. Ahí se diferencia de nuestro `threshold`.
- **Configuración para Fast-dLLM v2 (§5.2).** `c = 0.9`, bloque 32, "default sub-block inference strategy with sub-block size 8", greedy.
- **Lo que el paper no dice:** si la caché de sub-bloque estaba prendida, y si el barrido es sobre el bloque o sobre el sub-bloque. App. D.3 solo dice que como máximo se revelan 8 por paso "because we follow its default sub-block inference strategy". De ahí sale la hipótesis de que el barrido es sobre el sub-bloque `[hipótesis]`.
- **Código oficial:** no se encontró (`gh search`).
- **Clasificación:** el paper no ubica a PARD en ninguna familia de agrupamiento.
- **Resultados que reporta:** unos 2-3 tokens por paso en Fast-dLLM v2 (D.3), y 4,4 puntos por encima de Confidence Parallel (Tabla 1). Todo en inglés y código; no habla de palabras ni de idiomas.

## La palabra de una posición enmascarada (OD-51)

Medido con el tokenizer de Fast-dLLM v2 (Qwen2.5, revisión pineada, sin pesos), sobre 300 prompts por idioma (150 de MGSM y 150 de IFEval, semilla 0) `[medido: scratchpad/wordrule/wordrule.py, sesión 2026-11-08]`:

| | es | en |
|---|---|---|
| tokens por palabra (`\p{L}+`) | 1,73 | 1,36 |
| palabras de más de un token | 31,2 % | 3,0 % |
| tokens que empiezan con 'Ġ' | 58,6 % | 72,4 % |
| piezas no iniciales de palabras multi-token sin 'Ġ' | 100 % | 100 % |

Acuerdo de cada regla con la segmentación verdadera (`\p{L}+`). Es el caso oráculo: las predicciones son iguales a los tokens finales `[medido, mismo script]`:

| Regla | es: acuerdo por token | en: acuerdo por token | Error principal |
|---|---|---|---|
| R1: palabra nueva si la pieza empieza con 'Ġ' o viene después de un salto de línea (= `is_predicted_word_start`) | 84,9 % | 78,1 % | la puntuación pegada a la palabra |
| R2: R1, pero los tokens sin letras no son palabra | 99,9 % | 98,3 % | `'s`, guiones, `/` |
| R3: una pieza se une a la palabra de su izquierda si no tiene 'Ġ', no viene después de un salto de línea, empieza con letra y el vecino izquierdo termina en letra | 100 % | 100 % | ninguno en el oráculo |

**Límites de esta medición.**

- R3 y la verdad son ambas reglas de corridas de letras, así que el 100 % es en parte circular. Lo único que muestra es que la regla se puede expresar con lo que hay al decodificar.
- No se midió con **ruido de predicción**: el caso en que el argmax de un candidato no es el token final, o en que el vecino izquierdo también es una predicción. Hay que medirlo sobre trazas del piloto.
- Las muestras son prompts, no generaciones.
- El inglés está sesgado por el andamio de MGSM ("Step-by-Step").

## Qué hay en el código y qué falta

Mapa sobre `3661c04` `[fuente: subagente 4, archivo:línea]`:

| Pieza | Hoy | Qué hay que hacer | ¿Contrato compartido? |
|---|---|---|---|
| Palabra de cada candidato | no existe en `StepView` (`types.py:200-219`) | campo `word` que llenen los dos constructores de `StepView` (`fast_dllm_v2.py:143-173` y `batch_loop.py:163-187`); hace falta un mapa derivado del tokenizer | sí |
| "Una por palabra" y "sin adyacentes" | `Units` es una partición (`types.py:223-228`) y no puede expresar conflictos entre unidades | un campo de conflictos y una selección greedy que los saltee | sí |
| Cómo usan las unidades las reglas de conteo | `TopK` funciona sobre puntajes de unidades; las reglas por calendario asumen una unidad por candidato | dejar los conflictos fuera de las reglas por calendario | sí |
| PARD | no existe | regla de conteo nueva que usa el orden de `view.pos` (ascendente) y `conf`; rechaza `view.score` | nombres de ADR-0001 |
| RNG por fila | `DecodeState.rng` existe en batch 1; el camino en batch no lo pasa | RNG sin estado, derivado de (semilla del ítem, NFE), para que los sorteos no dependan del armado del batch | no, si se deriva adentro de la regla |
| Faltante | no hay `requested` en `Choice`, `Selection`, `StepRecord` ni `StepRow` | `requested` y `shortfall`, como campos opcionales | sí (traza) |
| Bench | `RATE_KEYS` no tiene `grouping` ni PARD; `RunConfig.planner` es un Literal de dos valores | clave `grouping`, tipo de rate PARD, campos en `OMIT_WHEN_DEFAULT` para no mover los ids de celda | sí |
| `batch_agreement` | compara solo la regla de conteo | comparar también el agrupamiento (si falta, se toma `co-reveal`) | no |
| Columnas de filas | `shortfall_steps` y `shortfall_positions` diferidas; nombre viejo `exp_multitoken_words` | mapearlas | no |

## Decisiones propuestas (para Ciro) `[hipótesis: propuestas, sin revisión humana]`

1. **OD-51: regla de palabra.** R3 sobre los tokens predichos (argmax) de los candidatos, más el contexto ya revelado a la izquierda. La palabra se define como `\p{L}+`, igual que §2.6. Una sola definición de palabra para salida y decodificación, lo que también cierra la decisión pendiente `\S+` frente a `\p{L}+`. Antes de confiar en la regla, se mide su acuerdo con ruido de predicción sobre las trazas del piloto.
2. **`one-per-word`.** En orden de puntaje, como dice el spec.
3. **`random-paced`.** Su ritmo lo marca `one-per-word` (spec y OD-31). "Las 4 posiciones que elegiría `co-reveal`" son el top-k del estado actual, con k como parámetro. El sorteo usa un RNG derivado de (semilla del ítem, número de forward de decode), que es puro y no depende del batch.
4. **no-adjacent-pair.** La adyacencia se cuenta solo contra las posiciones elegidas en el mismo paso, por índice de token. Es la lectura literal.
5. **Placebo.** La segmentación predicha es R3 sobre el estado actual. Cada inicio de palabra se corre un token a la derecha. Un inicio corrido que cae fuera del sub-bloque activo se descarta. Si dos inicios coinciden, se unen sus palabras, y se registra cuántas veces pasa.
6. **PARD.** Barrido sobre las posiciones enmascaradas del sub-bloque activo (hipótesis, por D.3), con τ = 0,9, `>` estricto y respaldo en la posición más a la izquierda. Corre con nuestra caché de sub-bloque y queda registrado como desvío posible del paper, que no dice si la usaba.
7. **Faltante.** `requested` es lo que pide la regla de conteo (k). El faltante es `requested` menos lo revelado, y se registra por paso en la traza (campo aditivo). Los forwards extra frente a `co-reveal` salen de `nfe_gen`.
8. **Plot 34.** "Paso" y "forward" son lo mismo en nuestro loop.
9. **E3b en inglés.** Manda `prompt-final.md`: español primero, después inglés.
10. **ADR.** ADR-0001 es provisional. Los cambios 2 y 3 lo contradicen, así que hace falta un ADR nuevo que lo reemplace en esos puntos. Lo escribo solo si Ciro lo aprueba.
11. **k de E3b.** Sigue abierto (4 o 2, espera a Juan) y se implementa como parámetro. SetCommit queda fuera salvo que k = 2.

## Decisiones de Ciro (2026-11-08)

1. OD-51: se usa R3 sobre los tokens predichos, con palabra = `\p{L}+` igual que §2.6, y la misma definición rige para la salida. Antes de confiar en la regla, hay que medir su acuerdo con ruido de predicción en las trazas del piloto.
2. Se adoptan las definiciones del spec para `one-per-word` (orden de puntaje) y `random-paced` (ritmo de `one-per-word`, RNG derivado de la semilla del ítem y del número de forward). Ciro aprueba escribir un ADR nuevo que reemplace a ADR-0001 en esos dos puntos.
3. no-adjacent-pair: la adyacencia se cuenta solo contra las posiciones elegidas en el mismo paso. Placebo: R3, corrimiento de un token a la derecha, se descartan los inicios que caen fuera del sub-bloque y se unen las palabras cuando dos inicios chocan, contando cuántas veces pasa.
4. PARD se barre sobre el sub-bloque activo, con τ = 0,9, `>` estricto y respaldo en la posición más a la izquierda. Corre con la caché de sub-bloque, anotado como posible desvío del paper.
5. E3b en inglés: sí, pero más adelante. La k de E3b sigue sin decidir, así que queda como parámetro.

Pendiente antes del plan: investigar SetCommit (2610.31120) como posible reemplazo de uno de los brazos, y buscar código oficial de PARD y de SetCommit.

## SetCommit (2610.31120) y código oficial (2026-11-08)

Leído del PDF local y del código oficial por dos subagentes. **Sin revisión humana.**

**Código oficial.**
- **SetCommit** sí tiene: https://github.com/Kissmetothemoon/SetCommit, enlazado desde el abstract de arXiv, licencia MIT, commit `b23f32ff18261caa62cf4e3ac19cc7e14a665410`. La regla está en `setcommit/selector.py` (`select_positions` en L124-222, `_choose` en L32-85) y el preset en `setcommit/policy.py` (`NATIVE_FAST`). Está escrito en NumPy `[fuente: repo y arXiv, leídos por los subagentes]`.
- **PARD** no tiene. Se revisaron el abstract y el HTML de arXiv, la página de HF papers y `gh search`; no aparece ni código ni reimplementaciones. Quedaron sin revisar las páginas personales de los autores y OpenReview.

**Qué es SetCommit** `[fuente: §3.1-3.3, Ec. 1-9, App. C.1, A.2, A.4]`:
- **No es una regla de conteo.** Recibe la cuota q_t y el conjunto top-q_t del método base (Ec. 1) y le intercambia posiciones.
- **Riesgo entre pares.** `a_ij = d_t · exp(-|i-j|/τ_t) · u_i · u_j`: depende de la distancia y de la entropía normalizada de cada posición. No usa palabras ni el tokenizer. El paper aclara: "a locality-based proxy, not a joint-dependency estimator".
- **Selección.** Greedy por margen menos la penalización de riesgo, con un tope de 0,10. Debe conservar al menos `ceil(0,75·q)` posiciones del top-k original.
- **Re-enmascarado.** Después hay un paso de intercambio que puede volver a enmascarar tokens ya revelados. Nuestro loop no soporta esto.
- **Dónde se evaluó.** LLaDA-8B y Dream-7B, con Fast-dLLM **v1** y EB-Sampler, en GSM8K, MATH-500, MBPP y HumanEval, con 32 a 96 NFE. **No se evaluó en Fast-dLLM v2** y todo es en inglés.
- **El +4,27 pp sobre top-k "clustered" en GSM8K** es de una intervención preliminar, no del módulo final: 240 prompts, mismo estado de partida, 16 posiciones, IC95 [1,25, 7,19]. El módulo final reporta entre +4,9 y +7,4 pp con 32 NFE.
- **Pares adyacentes** (App. A.2): 0,65 con top-k, 0,15 al azar y cerca de 0 con la versión dispersa.

**k = 2 frente a k = 4** `[fuente: el código, leído sin ejecutarlo]`:
- Con k = 2, la retención `ceil(0,75·2) = 2` obliga a quedarse con todo el top-k. La selección sale idéntica a `co-reveal`, así que el brazo sería nulo.
- Con k = 4 puede cambiar como máximo **una** posición por paso.
- La atadura a k = 2 que hace el spec no tiene una justificación escrita en los archivos revisados.

**Relación con nuestros brazos.** Es dispersión por posición, sin palabras. Lo más parecido es `no-adjacent-pair`, pero en versión suave: penalización con tope, escala de distancia τ entre 16 y 4 (mayor que nuestro sub-bloque de 8), retención del 75 % y re-enmascarado. El paper no habla de palabras ni de idiomas, así que cualquier vínculo con palabras rotas es `[hipótesis]`.

**Recomendación para Ciro** `[hipótesis: propuesta]`:
- **Si hay que reemplazar un brazo, sería `no-adjacent-pair`.** Ocupa el mismo rol (dispersión de posiciones sin mirar palabras) y SetCommit es un método publicado con código. Los otros brazos no se pueden cambiar: `random-paced` controla el ritmo y el placebo controla la frontera de palabra, y sin ellos `one-per-word` no tiene interpretación causal.
- **Pero propongo no reemplazarlo, sino sumar SetCommit "solo selección"** (sin re-enmascarado, que el paper reporta en su ablación "Selection alone"). Iría como brazo publicado, igual que PARD, o en el checkpoint 3.
- **Por qué no reemplazar.**
  - Con k = 4, SetCommit cambia como máximo una posición por paso frente a `co-reveal`. Es una manipulación débil, con poco poder para detectar un efecto sobre las palabras rotas.
  - `no-adjacent-pair` elimina todos los pares adyacentes, así que es el contraste mecanístico limpio.
  - El re-enmascarado no entra en un loop que solo revela.

**Decisión de Ciro (2026-11-08):** SetCommit queda fuera por ahora. No reemplaza a `no-adjacent-pair` ni se suma como brazo extra.

## Preguntas abiertas

- El acuerdo de R3 con ruido de predicción: se mide en el piloto.
- Contracciones y compuestos ("Jan's", "hip-hop"): con `\p{L}+` se parten en dos palabras.
- Números: con `\p{L}+` los dígitos no son palabra, y eso afecta las respuestas de MGSM.
- PARD con caché de sub-bloque frente al paper: no se sabe.

## Adenda de implementación (2026-11-08)

Escrita al cerrar la rama `cv/feat-e3b-arms` (revisión final). **Sin revisión humana.** Esta adenda reemplaza lo de "Todavía no hay código" del encabezado: los brazos, PARD y la regla R3 están implementados en esa rama (ADR: [[ADR-0014-e3b-arms-and-pard]], propuesto). Lo de abajo es lo que el código y el ADR citan.

### Mediciones hechas durante la implementación

- **Salto de línea: pieza cruda vs texto decodificado.** Sobre los 151666 ids del tokenizer de Fast-dLLM v2 hay 0 desacuerdos entre `piece.endswith("Ċ")` y `decode([i]).endswith("\n")` `[medido en la revisión de la Task 2, 2026-11-08; script no incluido en el repo; se repite comparando `PieceTable.from_tokenizer(...).ends_newline` con la pieza cruda]`. Por eso `piece_table.py` prueba el texto decodificado, que es lo que dice la decisión.
- **Empates en bf16: `torch.topk` contra `argmax`.** En 819 de 2000 ensayos de empate en bf16 el resultado de `torch.topk` no es el de `argmax` `[medido en la revisión de la Task 9, 2026-11-08; script no incluido en el repo]`. Por eso `analysis/word_rule_agreement.py` reconstruye el argmax del builder (menor id entre los empatados en `top_p[j][0]`) en vez de leer `top_ids[j][0]`, y cuenta como ambiguos los candidatos con los K empatados.
- **R3 en el caso oráculo (100 % con `\p{L}+`, es y en, 300 prompts por idioma, semilla 0).** `[medido: script `wordrule.py` del scratchpad de la sesión de 2026-11-08, fuera del repo]`. Es el caso sin ruido de predicción y en parte circular (ver ADR-0014). Medir con ruido: `analysis/word_rule_agreement.py` (no corrió sobre trazas reales todavía).

### Fallos del controlador (2026-11-08), pendientes de Ciro

Estos puntos los fijó el controlador de la implementación al escribir el código; **no son decisiones de Ciro** y esperan su visto bueno. Donde difieren de lo que Ciro pidió, se dice.

1. **`shifted-boundary`: los inicios salen de toda la ventana activa** (tokens ya revelados más candidatos, `StepView.window_word_starts`), no solo de los candidatos de la ventana. Ciro (decisión 3) habló de "inicios que caen fuera del sub-bloque"; el código toma los inicios de R3 de toda la ventana activa, incluida la palabra que empezó a la izquierda y cruza a la ventana.
2. **Los candidatos sin palabra quedan fuera de las palabras falsas** (`StepView.word == -1`: puntuación, dígitos, saltos de línea), igual que en `one-per-word`; así los dos brazos difieren solo en dónde caen las fronteras.
3. **No hay uniones.** Correr un token a la derecha inicios distintos es inyectivo, así que no pueden chocar; no se cuenta nada. Ciro (decisión 3) pidió unir las palabras cuando dos inicios chocan y contar cuántas veces pasa: el fallo es que ese caso no ocurre.
4. **Los inicios corridos más allá del último candidato se descartan** (no asignarían a ningún candidato; se cuentan en `detail["placebo_dropped"]`, que no va a la traza). Es la lectura de "fuera de la ventana" que coincide con el código.
5. **Tokens agregados = sin palabra.** Todo token agregado del tokenizer (`added_tokens_decoder`: especiales, marcador de máscara, `<|im_start|>`, `<tool_call>`, `<|fim_*|>`) tiene todos los flags en falso salvo `space_start` (`tokenization/piece_table.py`). Desvío de R3 textual: la salida se corta en el token de parada y un token agregado nunca es una palabra `\p{L}+` de la salida. No medido.
6. **Letra única.** La definición de letra (`is_word_letter`, `tokenization/words.py`) es la misma del lado de la salida y del lado enmascarado.
