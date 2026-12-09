---
type: research
status: active
created: 2026-12-01
updated: 2026-12-02
author: ciro
written_by: claude-code
tags: [research, design, nemotron, fine-tuning, lora, self-distillation, pard, spanish, stage-2]
stage: 2
related: ["[[2026-12-01-nemotron-spanish-finetune-research]]", "[[2026-11-26-nemotron-language-curve-design]]", "[[2026-11-29-nemotron-checkpoint2-report]]", "[[2026-11-28-nemotron-checkpoint1-report]]", "[[nemotron-labs-diffusion-paper]]", "[[2026-12-01-training-data-nemotron-fastdllm]]"]
---

# Diseño: fine-tuning de Nemotron 3B en español, pérdida estándar contra pérdida alineada con PARD

> Diseño acordado con Ciro el 2026-12-01. Lo escribió Claude Code. **Segunda revisión de Codex (2026-12-02),** sobre el plan de implementación y sobre este diseño, a pedido de Ciro: 12 y 10 observaciones. Las aceptadas están marcadas «segunda revisión de Codex». Un subagente lo revisó como si tuviera que construirlo, y Ciro respondió sus preguntas el mismo día. Después lo revisó Codex (GPT-6.2-Astra, esfuerzo alto, veredicto `needs-attention`, 11 observaciones). Las correcciones aceptadas están marcadas "revisión de Codex" en el texto. Las que decide Ciro están en el §14. **Ciro aprobó el diseño el 2026-12-01 («Apruebo el diseño») y cerró las decisiones de la revisión de Codex el 2026-12-02.** Los números de smokes y todo lo marcado `[hipótesis]` siguen sin revisión humana. La investigación que lo respalda está en [[2026-12-01-nemotron-spanish-finetune-research]], y el cambio de alcance en [[ADR-0016-training-in-scope]] (proposed).
>
> - «Propuesta» marca lo que propuso Claude Code; «decidido: Ciro» marca lo que decidió Ciro.
> - Etiquetas de evidencia: `[medido]`, `[fuente]`, `[fuente vía subagente]` (hay que recotejarla antes del paper), `[hipótesis]`.
> - Nada de esto lo revisó todavía un humano.

## 1. Por qué

**Lo que ya medimos** (MGSM, 200 ítems por idioma, L4) `[medido: checkpoints 1 y 2 de Nemotron, sin revisión humana]`:

- En NLD-3B, la difusión rinde casi lo mismo que el modo AR sobre los mismos pesos, en todos los idiomas. En español, PARD saca 85,5 y el modo AR 86,0; en inglés, 89,5 y 90,5.
- La brecha de velocidad del español es chica en tokens por forward y grande en forwards por palabra:
  - tokens por forward con PARD τ = 0,9: 2,29 [2,23; 2,35] en español contra 2,43 [2,37; 2,49] en inglés;
  - forwards por palabra: 1,32 contra 1,01.

  La mayor parte de la diferencia viene de que las palabras del español se parten en más tokens.
- En Fast-dLLM v2 el déficit del español ya está a un token por paso, y ningún planner lo cierra (experimento 1).

**La idea** (Ciro y Juan): entrenar el dLLM para un planner específico y en un idioma específico, para que gane confianza en ese idioma y así mejore su velocidad y su calidad. La expectativa es un efecto «doble»: mejora el modelo y, además, aprende a funcionar con su planner.

**Lo decidido** (decidido: Ciro, 2026-12-01):
- español solamente;
- auto-destilación desde el modo AR, que ya era la idea de Ciro y Juan;
- dos brazos, pérdida estándar contra pérdida alineada con PARD, sin brazos en inglés;
- el adapter prendido solo en el modo difusión;
- los resultados de cada modelo se reportan lado a lado, con una columna de diferencia, y no como «efecto = X − Y».

## 2. Objetivos, no-objetivos y anti-objetivos

**Objetivos:**
- G1: entrenar M1 (pérdida estándar) y M2 (pérdida alineada con PARD) con los mismos datos, el mismo LoRA y los mismos pasos.
- G2: medir M0, M1 y M2 en MGSM-es con PARD; además, MGSM-en (E3) y la curva de aprendizaje (E7).
- G3, extras después del núcleo y en este orden: FLORES+ (E5) y el barrido de τ (E2).

**No-objetivos** (decidido: Ciro, salvo donde se indica):
- brazos entrenados en inglés (T1, T2);
- fine-tuning completo;
- Fast-dLLM v2;
- NLD 8B o 14B;
- RL;
- filtros aprendidos tipo Learn2PD;
- el modo de auto-especulación;
- datos externos;
- preentrenamiento continuado en español;
- el umbral común como decodificador de control (E4);
- medir el modo AR después de entrenar (E1): queda reemplazado por un test de identidad (§6.1), porque el adapter no toca el modo AR;
- un LoRA solo en `o_proj` como el de NVIDIA (T4).

**Anti-objetivos:**
- Afirmar que la mejora es específica de PARD. Sin E4 no se puede: el entrenamiento está alineado con PARD, pero no medimos otros planners.
- Afirmar que la mejora es específica del español. No hay brazo en inglés; E3 solo dice si el inglés cambia.
- Cambiar el modo AR.
- Entrenar con ítems de MGSM o de FLORES+.
- Elegir hiperparámetros mirando MGSM o FLORES+.
- Definir el experimento como una resta entre brazos.

## 3. Modelos

- **M0:** NLD-3B (`nvidia/Nemotron-Labs-Diffusion-3B`, rev. `0d51902d…`), sin adapter.
- **M1 y M2:** M0 más un LoRA, con la misma configuración en los dos (propuesta):
  - r = 32, α = 64, sin dropout;
  - las 7 lineales (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) de las 26 capas;
  - ~49 M parámetros entrenables, ~1,3 % del modelo `[hipótesis: aritmética con la config]`.

  Rango moderado porque el olvido crece con los parámetros entrenados `[fuente vía subagente: 2405.09673, 2401.05605]`. Las 7 lineales son las que usan Automodel y unsloth.
- **El adapter está prendido solo en las pasadas bidireccionales** (decidido: Ciro). Esas pasadas son las que desenmascaran posiciones dentro del bloque.
  - Está apagado en todas las pasadas causales: el prefill, el forward que cierra cada bloque y el modo AR.
  - Es la convención del `linear_spec_lora` de NVIDIA `[medido: modeling L645-675]`.
  - En NLD, todo el contexto fijado (la caché KV) y el primer token de cada bloque salen de pasadas causales `[medido: `generate`, L421-519]`. Por lo tanto el adapter cambia solo cómo se llenan las máscaras del bloque.
    - El modo AR es idéntico al de M0.
    - En difusión, las pasadas causales usan los pesos de M0: dado el mismo texto, calculan la misma caché y la misma semilla. Pero el texto generado puede cambiar, así que la caché y las semillas de los bloques siguientes pueden diferir de las de M0 (corrección de la revisión de Codex; verificado en `generate` L500-519).

## 4. Datos de entrenamiento (los mismos para M1 y M2)

**Prompts** (propuesta):
- **Matemática.** El train de GSM8K traducido al español, `Danielbrdz/gsm8k-ES` (7.473, MIT). Conserva la respuesta final (`#### N`) `[medido: primeras filas del viewer de HF, 2026-12-01]`. La alternativa son las filas `es` de `Mathoctopus/GSM8KInstruct_Parallel` (apache-2.0).
- **General.** 5.000 prompts sorteados con semilla de `MBZUAI/Bactrian-X` `es` (instrucción + input). Se usan solo los prompts; las respuestas las genera NLD.
  - Sirven para no angostar el modelo al formato de GSM8K: con datos angostos, CDLM sobreajustó `[fuente vía subagente: 2511.19269]`.
  - También le dan prosa en español, que es lo que mide FLORES+.
- **Validación.** Se aparta el 5 % de los prompts para mirar la pérdida. No se usa MGSM ni FLORES+.

**Chequeos de datos, antes de generar** (corregidos después de la revisión de Codex):
- **Revisiones fijadas** de todos los datasets.
- **Matemática, por identidad de origen.** Cada fila de `gsm8k-ES` se mapea a su fila del train de `openai/gsm8k`: mismo índice y misma respuesta `#### N`. MGSM es el test de GSM8K traducido, así que un prompt mapeado al train queda disjunto de MGSM por construcción. Las filas que no mapean se descartan.
  - Un chequeo de 8-gramas en español no alcanza, porque MGSM es otra traducción del mismo inglés.
- **Filas mal formadas.** Hay preguntas de hasta 26.910 caracteres y respuestas de hasta 21.463, con una mediana de 240 y 276 `[medido: estadísticas del viewer de HF]`.
  - Se descartan las preguntas más largas que un umbral fijado antes de generar.
  - También las que no están en español.
- **Correspondencia de contenido** (rechequeo de Codex). El índice más la respuesta no identifican un problema de forma única. Además, los números que aparecen en la pregunta en español tienen que ser los mismos que en la pregunta inglesa de esa fila.
- **Soluciones incrustadas.** Se descartan las preguntas que traen `####`, `<<…>>` o texto de solución.
- **Prompts generales:** 8-gramas contra FLORES+ dev y devtest (es y en), y también contra las preguntas de MGSM (es y en).
- **Fuentes de la lista prohibida** (segunda revisión de Codex): las 250 preguntas de MGSM por idioma, que son las 200 del núcleo más las 50 del piloto, en es y en, tomadas crudas del dataset. Además, las oraciones crudas de FLORES+ dev y devtest, en es y en. Un test usa un fixture cuyo único solapamiento está en un split omitido.
- **Duplicados:** se agrupan antes de apartar la validación.
- **Conteos que se registran, por fuente:** descartados por cada motivo, truncados, sin EOS y tokens de respuesta que quedan.

**Formato del prompt.** La plantilla de chat de NLD, con la pregunta como turno del usuario. No se usa el formato de evaluación de MGSM (`mgsm_native_cot_es`), para no entrenar el formato de la evaluación.

**Respuestas.**
- Las genera NLD-3B en modo AR: greedy, hasta 512 tokens nuevos, corte en EOS, B = 32 con padding.
- Se usa el motor AR batched del harness con la clave `nemotron-labs-diffusion-3b-ar`, con manifest.

**Filtros:**
Corregidos en la segunda revisión de Codex; se aplican en este orden.
- **Largo:** primero se descarta todo ejemplo cuyo prompt guardado más la respuesta completa supere 1024 tokens. Nunca se trunca, y nunca se agrega un EOS que el modelo no generó.
- **Las dos fuentes:**
  - la respuesta tiene que terminar en un EOS (11) generado de verdad. Se descarta si llegó al tope de 512 sin EOS, o si está vacía. Un EOS genuino justo en el token 512 se acepta, y pasa a los demás filtros;
  - la respuesta tiene que estar en español (fastText lid.176, como `language_fidelity@1`).
- **Matemática:** además, el extractor `final_answer` tiene que dar la respuesta correcta.
- **Conteos:** se registran por fuente y por motivo (tope, largo, idioma, respuesta incorrecta).
- **`prompt_ids`:** el entrenamiento usa los guardados por el bench tal cual, con la misma plantilla de chat y la misma tokenización que la evaluación.

**Auditoría del extractor** (agregada después de la revisión de Codex). El mismo extractor `final_answer`, que no está validado, elige los ejemplos de entrenamiento y decide el puntaje. En el checkpoint 1, PARD en español saca 85,5 con `final_answer` y 29,5 con flexible-extract sobre las mismas 200 salidas `[medido: checkpoint 1, T1 y chequeo cruzado]`.
- **Antes de entrenar,** se revisa a ciegas una muestra de respuestas aceptadas y rechazadas (propuesta: 50 y 50).
- **Después de evaluar,** se revisan todos los pares discordantes entre M1 y M2, más 20 concordantes sorteados con semilla. La probabilidad de inclusión de cada par queda registrada.
- **Corrección de Q2** (segunda revisión de Codex). La diferencia corregida se estima por estrato (discordantes y concordantes), con sus pesos, y la incertidumbre del muestreo entra en el intervalo. El resultado de la auditoría puede quedar inconcluso frente al margen de 5 pp.
- Los errores de extracción se reportan aparte de los de matemática.

**Tamaño esperado** `[hipótesis]`:
- unos 6-7 k ejemplos de matemática (el modo AR acierta ~86 % en MGSM-es) y ~4,5 k generales;
- ~11 k ejemplos y 3-4 M tokens de respuesta;
- 3 épocas, o sea ~10 M tokens procesados (propuesta).

**Límite conocido:** los datos se generan una sola vez. Renovarlos durante el entrenamiento reduce el olvido `[fuente vía subagente: 2510.18874]`, pero cuesta otra generación entera.

## 5. Las dos pérdidas

### 5.1 Lo común

Cada secuencia es prompt + respuesta. La respuesta se parte en bloques de 32 alineados con su inicio, como en la inferencia, donde los bloques empiezan justo después del prompt. La posición 0 de cada bloque está siempre visible, porque en inferencia la fija la pasada causal.

**Pasada A** (sin gradiente, adapter apagado, causal, sobre la secuencia entera). Da:
- la caché KV de todas las posiciones, que es el contexto del alumno;
- los logits del modo AR en cada posición de la respuesta, z^AR_j. Es la distribución del modo AR dado el prefijo verdadero, la misma que calcula M0.

**Tres tensores distintos por bloque** (segunda revisión de Codex):
- **Objetivo guardado:** la respuesta, rellenada con EOS hasta completar el bloque.
- **Entrada del alumno:** la posición 0 visible. Las posiciones posteriores al primer EOS van **siempre como máscara**, como en la inferencia, que abre las 31 posiciones como máscara. Si el alumno viera los EOS de relleno, sabría dónde termina la respuesta antes de predecirla.
- **Máscara de pérdida:** excluye la posición 0 y todo lo posterior al primer EOS. El primer EOS real sí se supervisa, salvo que caiga en la posición 0, la semilla.

**Pasada B** (con gradiente, adapter prendido). Todos los bloques de la respuesta entran, cada uno con sus posiciones enmascaradas M_b. Atiende de forma bidireccional dentro del bloque y a la caché de la pasada A para todo lo anterior al bloque. Es exactamente la situación de un forward de desenmascarado en inferencia: la pasada B es teacher-forced sobre la respuesta.

**Cuidado con la caché** (revisión de Codex, verificado). En modo difusión, la atención de NLD concatena toda la caché que recibe con el bloque y no usa máscara (`modeling_ministral.py` L154-176). Si la pasada B recibe la caché entera de la pasada A, el alumno ve la respuesta: las pérdidas de entrenamiento y de validación salen excelentes y no significan nada. La pasada B ve solo la caché de las posiciones anteriores a su bloque, y lo verifica el test X4 (§6.1).

**Optimización** (propuesta):
- AdamW, LR 1e-4 con coseno y 3 % de warmup;
- el LR final sale de la regla de S1 (§9), que es la única que vale, y es el mismo para los dos brazos;
- **reglas fijas de reducción** (rechequeo de Codex):
  - lo posterior al primer EOS y el padding nunca entran en la pérdida (ver los tres tensores arriba);
  - un bloque sin posiciones supervisadas (máscara aleatoria vacía o conjunto activo vacío) no suma ni al numerador ni al denominador;
  - **la reducción se define sobre una actualización del optimizador** (las 32 secuencias), no por micro-batch ni por bloque. Los conteos de la actualización se calculan antes del backward, y el gradiente no cambia si las 32 secuencias se parten en micro-batches distintos (segunda revisión de Codex);
  - las reducciones de la pérdida van en fp32;
  - la inicialización del LoRA usa la misma semilla en los dos brazos;
  - **los sorteos usan flujos separados,** derivados de (semilla, época, id del ejemplo, bloque, flujo), con flujos máscara, rama y frontera. Así, la máscara aleatoria de un bloque es la misma en M1 y en la rama aleatoria de M2;
- batch efectivo de 32 secuencias, bf16, largo máximo 1024;
- **sin el checkpointing de gradientes estándar** (segunda revisión de Codex, verificado). En transformers 4.57.6, la capa de checkpointing pone `past_key_values=None` cuando el modelo entrena (`modeling_layers.py` L60-93), así que la pasada B perdería el prefijo. El backward va por bloque, con la caché del maestro como constante. Si la memoria no alcanza, se usa una recomputación explícita que conserve la caché;
- **gate de S1:** en modo entrenamiento, cambiar un token del prefijo con el bloque ruidoso fijo tiene que cambiar los logits del alumno, igual que en la referencia del harness. Los gradientes del LoRA con y sin recomputación tienen que coincidir, y solo los parámetros del LoRA pueden cambiar;
- **una sola semilla de entrenamiento por brazo** (decidido: Ciro: no hay tiempo para dos), fija y registrada, con el mismo orden de datos en los dos brazos. Los IC pareados por ítem no incluyen la variación entre entrenamientos, y el informe lo dice;
- se guardan checkpoints al 25, 50, 75 y 100 % de los pasos (E7);
- las respuestas generadas (B = 32, bf16) y el argmax de la pasada A pueden no coincidir siempre, por ruido numérico. Se mide la tasa de coincidencia, y la CE usa el token generado;
- se reportan los tokens procesados, los supervisados por rama (aleatoria o de PARD), el peso de cada rama en la pérdida y el tiempo de GPU.

### 5.2 M1: la pérdida estándar de NLD

- Es el término de difusión de NLD `[medido: `forward_process` y L333-347]`: un t ~ U(ε, 1) por secuencia y máscaras i.i.d. en las posiciones 1-31 de cada bloque.
- Se calcula CE contra los tokens de la respuesta en las posiciones enmascaradas, pesada por 1/p_mask y normalizada por la cantidad de tokens enmascarados.
- **No lleva término AR.** Con el adapter apagado en las pasadas causales, el término AR de NLD no tiene gradiente hacia el adapter: sería una constante. M1 es la pérdida conjunta de NLD reducida a lo que el adapter puede cambiar, o sea el control "término de difusión de NLD".
- En la implementación de NLD, el término AR también suma al denominador (`num_mask + ar_w·L`, L364-365). Al sacarlo cambia la escala del gradiente, y se acepta (observación de Codex).

### 5.3 M2: la pérdida alineada con PARD (propuesta)

Cada bloque recibe, con probabilidad ρ = 0,5, la máscara y la pérdida de M1. Con probabilidad 1 − ρ recibe un **estado de PARD**:

1. Se sortea una frontera f uniforme en {1, …, 31}. Las posiciones 1 a f − 1 quedan visibles con los tokens de la respuesta, y de f a 31 quedan enmascaradas. Es el estado que ve PARD después de fijar un prefijo.
2. El alumno predice todas las posiciones enmascaradas. Sea j* la primera posición ≥ f donde su argmax no coincide con el token de la respuesta (31 si no hay ninguna).
3. El conjunto activo es A = {f, …, j*}: el prefijo acertado más la primera posición errada. Es la máscara del LoRA de NVIDIA `[fuente: 2607.05722 §3.3]`. Después del primer error, el estado ya no sigue a la respuesta, así que esas posiciones no se entrenan.
4. La pérdida en cada posición activa es la de NVIDIA, sin cambios (propuesta: no se ajusta nada) `[fuente: 2607.05722 §3.3, Ec. 6-9]`:
   - la LK-hybrid (KL + variación total) entre p^AR_j y q_j, a temperatura 3, sobre la unión de los top-200 del maestro y del alumno, con el coeficiente adaptativo η = 0,5;
   - más CE, a temperatura 1, contra el **token guardado de la respuesta**, que es la salida greedy del modo AR al generar (rechequeo de Codex). El primer error j* también se detecta contra el token guardado. La LK-hybrid usa las probabilidades recalculadas en la pasada A. Se reporta la tasa de desacuerdo entre el token guardado y el argmax recalculado;
   - con λ_KL = λ_CE = 1;
   - p^AR_j sale de la pasada A, con stop-gradient.

   El 90 % de borradores sampleados de NVIDIA no se copia, porque PARD decodifica greedy (propuesta).
5. **Ecuación única, sobre una actualización** (segunda revisión de Codex):
   - **L_rand** = Σ CE/p_mask sobre las posiciones enmascaradas de los bloques de rama aleatoria, dividido por **m_r**, la cantidad de esas posiciones.
   - **n_r** es otra cosa: la cantidad de bloques aleatorios con al menos una posición enmascarada. Se usa solo para pesar las ramas (rechequeo de Codex).
   - **L_PARD** = media, sobre los n_p bloques PARD con A no vacío, de [media_A LK + Σ_A CE / #(A con el token guardado dentro de la unión)].
     - Si ningún token guardado de A cae en la unión, la CE de ese bloque vale 0 y la LK se mantiene.
   - **L_M2** = (n_r · L_rand + n_p · L_PARD) / (n_r + n_p). Vale 0 si n_r + n_p = 0.
   - **M1** = Σ CE/p_mask / cantidad de posiciones enmascaradas, sobre toda la actualización.

ρ = 0,5 y la variante de la pérdida se fijan de antemano y no se ajustan: no hay validación que pueda elegir entre pérdidas distintas sin mirar MGSM (propuesta).

**Por qué mezclar con ρ:** PUMBA advierte que alinear el entrenamiento exactamente con la inferencia sobreajusta y reduce la diversidad `[fuente vía subagente: 2609.37974 D.2, F.6]`. La mitad aleatoria mantiene el objetivo general de difusión.

**Por qué el modo AR sirve de maestro aunque la difusión no vea los tokens del medio** `[hipótesis: argumento]`:
- Si la respuesta fuera texto cualquiera, copiar en la posición f + 3 la distribución del AR, que vio f, f + 1 y f + 2, sería entrenar sobreconfianza.
- Pero las respuestas son la salida greedy del propio modo AR: una función determinística del prompt. En principio la difusión puede predecirlas sin ver el medio; el límite es de capacidad, no de información.
- La máscara de "prefijo acertado + 1" hace crecer el prefijo seguro de a un token.
- **Dónde debería rendir en español:** en las palabras de varias piezas. Una vez fijada la primera pieza, el resto casi no tiene alternativas.
- **Límite del argumento** (revisión de Codex): el determinismo de la respuesta no garantiza que la confianza quede calibrada en las posiciones lejanas. Tampoco cubre los prefijos a los que llega el decodificador entrenado después de un error.

**Qué alinea y qué no** (revisión de Codex, verificado en `decoding/planners/count.py` L266).
- M2 entrena en los estados de PARD: prefijo limpio, sufijo enmascarado.
- Pero elige las posiciones activas por coincidencia con el modo AR, y PARD fija por confianza > τ. PARD puede postergar predicciones correctas con poca confianza, o fijar varios errores con mucha confianza en un mismo paso, y ni el conjunto activo ni la pérdida distinguen esos casos a τ = 0,9.

M2 es entonces una hipótesis de destilación del prefijo. Los diagnósticos D1 (§6.3) muestran si se traduce en commits de PARD.

## 6. Evaluación

**Condiciones fijas:**
- L4 de GCP, como los checkpoints 1 y 2; bf16; B = 32 con padding;
- difusión de NLD con PARD (`threshold-prefix`) τ = 0,9, bloque de 32, hasta 512 tokens nuevos en MGSM, como en el checkpoint 1 (`configs/experiments/nemo-a-mgsm.yaml`);
- **FLORES+ (E5) a 256 tokens** (decidido: Ciro), con el extractor de `reports/experiment_2_nemotron/checkpoint_1/flores_extract.py`, para M0, M1 y M2. En el checkpoint 1, el 84,1 % de las salidas en→es de PARD llegaron al tope de 128 `[medido: checkpoint 1, T4]`, por la etiqueta que Nemotron repite y una explicación final. Por eso los números de E5 no son comparables con los del checkpoint 1, y se reportan los cortes por tope;
- el prompt CoT nativo de MGSM, el extractor `final_answer` (flexible-extract como columna secundaria) y los mismos 200 pares de los experimentos 1 y 2.

**M0 se vuelve a correr en la misma tanda que M1 y M2,** y se compara con sus números del checkpoint 1 como chequeo de reproducibilidad. El chequeo es aproximado: el checkpoint 1 armó sus batches mezclando es y en.

**Batches iguales en todas las comparaciones en español** (segunda revisión de Codex). El bench ordena los ítems por largo antes de armar los batches, así que un mismo ítem puede tener otros vecinos y otro padding si cambia la población. Por eso MGSM-es y MGSM-en van en specs separados. Todas las celdas en español (núcleo, E7, D2, E2) usan la misma población y la misma composición de batches.

**Métricas por celda,** crudas y con IC95:
- puntaje;
- tokens por forward (`n_content / nfe_to_last_content`, media por ítem);
- forwards por palabra;
- NFE por respuesta, con el prefill incluido;
- palabras rotas cada 100 palabras (`broken_words@2`, es y en);
- cortes por largo;
- tokens de contenido generados, palabras de salida y forwards del batch (agregados después de la revisión de Codex);
- segundos por muestra (secundario). Para cada modelo cargado se corre un batch de calentamiento sin cronometrar, y después se miden los mismos batches congelados para M0, M1 y M2. Se registra un tiempo por batch y la cantidad de muestras;
- **salidas vacías** (segunda revisión de Codex). La métrica de tokens por forward vale nulo en una salida vacía, y las contrastes descartan las filas nulas. Si un brazo corta antes más seguido, la comparación de velocidad pierde justo esos ítems. Por eso:
  - se reportan, por brazo, las salidas vacías y los denominadores pareados;
  - se suma una métrica de sensibilidad sobre los 200 ítems: tokens de contenido / NFE total de la respuesta, donde una salida vacía cuenta 0;
  - se dice si la conclusión de Q2 sobre velocidad cambia con esa métrica.

En las preguntas, "más tokens por forward" y "más rápido" no son lo mismo: lo segundo se dice solo con el tiempo medido. Hay dos motivos:
- el LoRA sin fusionar suma costo a cada forward;
- un batch con padding termina cuando termina su fila más larga.

### 6.1 Tests de exactitud (antes de evaluar; no son experimentos)

- **X1.** Con el adapter de M1 o M2 cargado, el modo AR da exactamente los mismos tokens que M0, en al menos 16 prompts de MGSM, a B = 1 y a B = 32.
- **X2.** Con el adapter cargado pero apagado, PARD da exactamente los mismos tokens que M0, a B = 1 y a B = 32. El apagado es forzado: tiene prioridad sobre el encendido automático de `diffusion_mode` durante toda la decodificación, y los hooks sobre las capas LoRA prueban que no hubo llamadas.
- **X1 y X2 se repiten con los adapters entrenados finales** antes de evaluar, y también tras guardar y volver a cargar el adapter sobre una copia nueva del modelo base.
- **X3.** Un test en CPU con un modelo diminuto de pesos aleatorios verifica que el adapter se prende solo en las pasadas bidireccionales.
- **X4. Sin fuga de la caché** (agregado después de la revisión de Codex). Es requisito para entrenar.
  - En un ejemplo de dos bloques se cambian los tokens limpios del bloque evaluado y de los siguientes, sin tocar su entrada ruidosa. Los logits del alumno no pueden cambiar.
  - Además tienen que coincidir con un forward del harness que recibe solo el prefijo.
  - Cubre padding a la izquierda, un último bloque parcial y el índice del maestro: el logit AR de la posición j − 1 enseña la posición j.
  - **Agregado en la segunda revisión de Codex:**
    - el último bloque parcial se arma de forma independiente con el harness, con su lienzo ruidoso real, y los logits tienen que coincidir antes del EOS;
    - el test también corre en modo entrenamiento;
    - cambiar un token del prefijo tiene que cambiar los logits del alumno. Un alumno que ignorara el prefijo pasaría el test de fuga.

### 6.3 Diagnósticos del mecanismo (D1)

Agregados después de la revisión de Codex. Usan las trazas de PARD de MGSM-es, que ya guardan cada paso, más una pasada causal por salida.

Para M0, M1 y M2 se mide:
- el largo medio de cada commit de PARD;
- la frecuencia de la posición forzada, la de más a la izquierda cuando nada pasa τ;
- el largo del prefijo que coincide con lo que fijaría el modo AR;
- la fracción de commits que no coinciden con el modo AR sobre el mismo prefijo.

Además (segunda revisión de Codex): la frecuencia de cada frontera visitada por PARD, la confianza en el vocabulario completo en la frontera, y la coincidencia con el AR, separando f = 1 de las fronteras posteriores. M2 sortea f uniforme en el entrenamiento, pero PARD empieza cada bloque en f = 1, así que esto muestra si la pérdida mejoró las decisiones que PARD toma de verdad.
- **Cómo se alinea:** las posiciones de la traza incluyen el prompt y se restan para alinear con el AR.
- **Commits que cruzan el primer EOS:** se cortan en el EOS.

Estos diagnósticos describen cómo cambiaron los commits. No responden Q2 por sí solos.

### 6.2 Celdas

| Parte | Modelos | Benchmark | Decodificador |
|---|---|---|---|
| Núcleo | M0, M1, M2 | MGSM-es (200) | PARD τ 0,9 |
| E3 (núcleo) | M0, M1, M2 | MGSM-en (200) | PARD τ 0,9 |
| E7 (núcleo) | M1 y M2 al 25, 50 y 75 % de los pasos | MGSM-es (200) | PARD τ 0,9 |
| D2, diagnóstico de escala (núcleo) | M1 con los logits × s, s ∈ {1,15; 1,3} | MGSM-es (200) | PARD τ 0,9 |
| E5 (extra 1) | M0, M1, M2 | FLORES+ en→es (962), 256 tokens | PARD τ 0,9 |
| E2 (extra 2, decidido: Ciro) | M0, M1, M2 | MGSM-es (200) | PARD τ ∈ {0,7; 0,8; 0,95} |

**D2, diagnóstico de escala** (sumado por Ciro después de la revisión de Codex). Pregunta: ¿M2 aprendió algo útil para PARD, o solo se volvió más confiado en todo?
- **Cómo se hace.** Se decodifica M1 con PARD usando las confianzas de softmax(s · logits), con s > 1. El token elegido en cada posición no cambia, solo se afila la confianza. Hace falta un parámetro de temperatura de confianza en el harness.
- **Cómo se lee** (acotado en la segunda revisión de Codex). Solo se dice si alguna de las dos escalas probadas reproduce el punto de operación de M2 (puntaje y tokens por forward), con incertidumbre pareada.
  - No alcanza para concluir qué aprendió M2: otra escala podría coincidir, y métricas agregadas iguales pueden esconder predicciones distintas.
- **D2b, la prueba del mecanismo.** Se comparan los argmax de M1 y M2 sobre los mismos bloques ruidosos de validación, en estados PARD fijos. Multiplicar los logits por un escalar positivo no cambia el argmax, así que cada argmax distinto entre M2 y M1 muestra un cambio que el reescalado no puede reproducir. Corre en GPU, sobre los prompts apartados, con unos minutos de forwards.
- Va en el núcleo (propuesta), porque es barato (~0,3 h) y es lo que permite leer Q2.

- **E3** suma la coincidencia con M0: la fracción de ítems con la misma respuesta extraída y con la salida idéntica token a token, en es y en. Son medidas de olvido más sensibles que el puntaje `[fuente vía subagente: 2509.04259; 2401.05605]`.
- **E5** va solo en la dirección en→es, porque la salida es español, que es lo que entrenamos (propuesta). Depende de una decisión pendiente sobre el puntaje de FLORES+ ([[open-questions]]): el corte oficial (OD-74) puntúa la etiqueta «**Spanish sentence:**» que repite Nemotron. El extractor de `reports/experiment_2_nemotron/checkpoint_1/flores_extract.py` acierta en 110 de 115 salidas, contra 65 del corte oficial `[medido: muestra etiquetada por un agente]`. E5 usa la regla que Ciro decida, la misma para M0, M1 y M2.
- **Los extras corren después del núcleo,** cada uno con su propio OK de Ciro: en el worker son checkpoints separados (2 = E5, 3 = E2).

## 7. Preguntas

Cada pregunta da los resultados de cada modelo lado a lado; las tablas suman columnas de diferencia (M1 − M0, M2 − M0, M2 − M1) con IC95 pareado por ítem.

- **Q1 (núcleo).** En MGSM-es con PARD τ = 0,9, ¿qué puntaje, tokens por forward, forwards por palabra y NFE por respuesta logran M0, M1 y M2?
- **Q2 (núcleo, la principal).** En las mismas condiciones, ¿M2 logra más tokens por forward que M1, con un puntaje que no queda más de δ por debajo del de M1?
  - **Sí:** el IC95 pareado de los tokens por forward de M2 contra M1 queda entero sobre 0, y el límite inferior del IC95 pareado del puntaje (M2 − M1) es ≥ −δ.
  - **Más tokens por forward, sin poder descartar pérdida de calidad:** los tokens por forward cumplen, pero el límite inferior del puntaje queda por debajo de −δ.
  - **Sin diferencia de tokens por forward detectable:** el IC incluye 0.
  - **M2 con menos tokens por forward:** el IC queda entero bajo 0.
  - Se reportan los discordantes en las dos direcciones.
  - **Alcance:** las conclusiones valen para estos dos checkpoints, entrenados con una semilla, y no para la receta en general. Q2 compara las recetas completas y no le atribuye la diferencia a un ingrediente de M2 (revisión de Codex).
  - **δ = 5 pp** (decidido: Ciro). Con 200 ítems, el IC95 de una diferencia de puntaje es de unos ±5 pp, así que no podemos afirmar diferencias de calidad menores `[hipótesis: cálculo con un 15 % de discordantes supuesto]`. En tokens por forward, el IC marginal de M0 es de ±0,06 `[medido]`. El IC pareado de M2 contra M1 se calcula directamente; no sale de ese número.
  - **La lectura es sobre todo cualitativa** (Ciro): con una semilla y un entrenamiento corto, Ciro espera cambios chicos. Las reglas de arriba ordenan la lectura; no prueban un efecto general.
- **Q3 (E3).** En MGSM-en, ¿qué puntaje, tokens por forward y coincidencia con M0 logran M1 y M2, al lado de M0? No hay olvido detectable si el límite inferior del IC pareado del puntaje en inglés contra M0 es ≥ −δ. La coincidencia de respuestas y la de salidas idénticas se reportan aparte, como datos descriptivos (rechequeo de Codex). Se reporta el límite de detección. Los ítems que mejoran, los que empeoran y la deriva de las salidas se reportan por separado.
- **Q4 (E7).** ¿Cómo cambian los tokens por forward y el puntaje de M1 y M2 en MGSM-es al 25, 50, 75 y 100 % de los pasos? Se grafican las diferencias pareadas contra M0 en cada checkpoint, con la cantidad de tokens de entrenamiento vistos. No se declara un "umbral de datos" por el primer checkpoint que sale del IC de M0 (revisión de Codex).
- **Q5 (E5).** En FLORES+ en→es, ¿qué chrF++, tokens por forward, forwards por palabra y palabras rotas logran M0, M1 y M2?
- **Q6 (E2).** ¿Cómo son las curvas de puntaje contra tokens por forward de M0, M1 y M2 al barrer τ? Con los mismos tokens por forward, interpolando entre puntos, ¿cuál tiene más puntaje?

## 8. Predicciones, escritas antes de correr

Son las de Claude Code, todas `[hipótesis]`. Ciro y Juan escriben las suyas debajo antes de entrenar, y se congelan antes de S3.

- **Pr1.** M1 en MGSM-es: tokens por forward entre 2,3 y 2,6 (M0: 2,29); puntaje a ±3 pp de M0 (85,5).
- **Pr2.** M2 en MGSM-es: más tokens por forward que M1, entre 2,6 y 3,4 (1,15-1,5 veces M0), y puntaje entre 81 y 87. Confianza ~55 %.
  - A favor de una mejora: el LoRA de NVIDIA sube 14 % en auto-especulación en el 3B `[fuente]`.
  - Techo de referencia: CForce llega a 1,8 veces sobre un umbral, pero con fine-tuning completo en 64 GPUs `[fuente vía subagente]`.
  - Nuestro presupuesto y nuestro LoRA son chicos, así que espero el extremo bajo.
- **Pr3.** Los forwards por palabra en español bajan con M2, y la brecha es/en en forwards por palabra sigue por encima del 20 %. No predigo que bajen en la misma proporción en que suben los tokens por forward: también depende de cómo cambie la redacción (largo, ecuaciones, EOS), como señaló la revisión de Codex.
- **Pr4.** E3: en MGSM-en, M1 y M2 quedan a ±3 pp de M0 (89,5). Los tokens por forward en inglés también suben con M2, pero proporcionalmente menos que en español.
- **Pr5.** E7: M2 alcanza la mayor parte de su mejora de velocidad antes del 50 % de los pasos.
- **Pr6.** E2: con los mismos tokens por forward, M2 tiene un puntaje igual o mayor que M1.
- **Pr7.** Las palabras rotas en español no suben de forma detectable con M2: las respuestas de entrenamiento son texto AR bien formado.

## 9. Etapas

**Cómo se corre** (decidido: Ciro):
- S1, S2 y S3 (smoke, generación y entrenamiento): scripts que lanza una persona, asistida por una sesión de Claude Code, con OK antes de cada job de GPU.
- S4 y los extras (evaluación): el worker autónomo de siempre, con un prompt nuevo, en la L4.

Por eso S0 incluye también el prompt del worker y los specs de los checkpoints de evaluación.

**Dónde se entrena: la máquina del laboratorio** `[fuente vía subagente: vault y runbooks de tpf-vision, `docs/vault/50-Runbooks/etiquetar-en-el-laboratorio-s004.md`, logs del 2026-11-22 al 2026-11-30]`:
- **Hardware y software.** `labo-s004-12` (S004, UDESA): una RTX 4090 de 24 GB compartida con otros alumnos, Ubuntu 24.04, driver 580, Python 3.12, `uv` y `tmux`. bf16 funciona.
- **Acceso.** VPN y SSH (`labs004`), sin cola de trabajos, con un máximo de 2 conexiones simultáneas.
- **Cortes.** De lunes a viernes, las sesiones se cortan a las 07:00 y la máquina se reinicia a las 07:30. Los fines de semana no hay corte. Por clases puede no estar disponible.
- **Almacenamiento.** `$HOME` tiene 2 GB de cuota, así que los pesos y la caché de HF van en `/scratch/<user>`, que se borra al fin del semestre. Bajar de Hugging Face funciona.
- **Uso compartido.** Otro usuario llegó a ocupar ~15,6 GB y duplicó los tiempos por paso. Como nuestro LoRA necesita 12-16 GB `[hipótesis]`, solo se lanza si hay memoria libre suficiente.

**Consecuencias para S1-S3** (propuesta):
- el entrenamiento guarda un checkpoint y retoma (adapter, optimizador, posición en los datos y RNG), para sobrevivir al corte de las 07:00;
- cada brazo apunta a entrar en una noche, o va el fin de semana;
- si la 4090 está ocupada, se usa la L4, que alcanza con el presupuesto del §10.

Ciro había mencionado hasta 4 GPUs; las notas de tpf-vision registran una sola máquina, así que quedan por confirmar las otras.

- **S0. Código** (sin GPU):
  - el script de entrenamiento, con las dos pérdidas y las dos pasadas;
  - la carga del adapter en el harness, con el interruptor por tipo de pasada, en los caminos de B = 1 y en batch;
  - el pipeline de datos: prompts, chequeos de contaminación, generación y filtros;
  - los specs de evaluación y el prompt nuevo del worker (en `specs/`, siguiendo el patrón del experimento de Nemotron);
  - tests en CPU con un modelo diminuto de pesos aleatorios: máscaras, frontera, conjunto activo, normalización de la pérdida y X3.
- **S1. Smoke con datos piloto** (GPU, con OK de Ciro; ~1-2 h). Reordenado después de la revisión de Codex: la versión anterior necesitaba los datos de S2 y gastaba ~58 % de las actualizaciones previstas.
  - **Datos piloto** (corregido en la segunda revisión de Codex): ~1.200 prompts de entrenamiento y ~100 de validación, de grupos disjuntos, generados sin esperar a S2. Hay que verificar que los dos conjuntos sobrevivan al filtro.
    - Con 100 actualizaciones de 32 secuencias, ~1.100 ejemplos dan unas 3 pasadas por ejemplo, la misma exposición que el entrenamiento real.
    - Con 300 serían ~11 pasadas, y un aumento de la pérdida podría deberse solo a la repetición.
    - La generación cuesta ~0,7 h de L4.
  - **Smoke de velocidad y retome, separado de la decisión del LR:**
    - memoria pico con backward y paso del optimizador;
    - tokens útiles por segundo de cada brazo;
    - tiempo con acumulación;
    - X1, X2 y X4 en GPU, y el gate de modo entrenamiento del §5.1.
  - **Prueba de retome:** se corta fuera de la cadencia de guardado y a mitad de una acumulación, se retoma (adapter, optimizador, scheduler con su horizonte original, sampler y RNG), y se compara contra una corrida sin corte con el mismo horizonte. Es necesaria por el corte de las 07:00 del laboratorio.
  - si el entrenamiento corre con transformers 4.57.6. Si no corre, se usa un entorno aparte solo para entrenar, como ya se hizo con el smoke de Nemotron ([[2026-11-26-nemotron-language-curve-design]] §6, E2). La evaluación sigue en el entorno del repo, y X1 y X2 verifican el adapter cargado ahí;
  - **Regla del LR, fijada de antemano** (propuesta, simplificada después de la revisión):
    - un solo LR común, 1e-4. El horizonte sale de los ejemplos de entrenamiento que sobreviven al filtro: H = ⌈3 × retenidos / 32⌉ actualizaciones, o sea 3 pasadas por ejemplo, como en S3. Si sobreviven menos de 800, se completa con grupos de entrenamiento disjuntos. La exposición real se registra antes de aplicar la regla (rechequeo de Codex). El warmup y el coseno se calculan sobre H, y se valida en el paso 0 y en el último;
    - **la medida de validación tiene soporte fijo** (segunda revisión de Codex): CE en todo el vocabulario, sobre las mismas posiciones enmascaradas fijas, con semilla, en los dos brazos. La pérdida propia de M2 no sirve, porque su conjunto activo cambia con el alumno: mejorar puede subirla. La pérdida propia de M2 y el largo del prefijo activo se reportan aparte;
    - si algún brazo da NaN o gradientes no finitos, se corta enseguida;
    - si algún brazo diverge, se baja a 5e-5 para los dos, una sola vez. Divergir quiere decir que la medida fija queda al final por encima de su valor inicial;
    - si también falla 5e-5, S1 se detiene y decide Ciro;
    - la validación usa los prompts apartados, nunca MGSM ni FLORES+.

  Con lo medido se recalcula el costo del entrenamiento. Hasta ahora no está medido: los COST.md cronometran inferencia. El costo se presupuesta contra los 35 USD antes de S2.
- **S2. Generación de las respuestas** (GPU): ~11-12 k salidas del modo AR.
- **S3. Entrenamiento** de M1 y M2, con los checkpoints de E7. Arranca de cero, no desde el piloto: el mismo adapter inicial congelado para los dos brazos, con optimizador, scheduler y cursor de datos nuevos.
- **S4. Evaluación del núcleo** en la L4: M0, M1 y M2 en MGSM-es y MGSM-en, más E7.
- **S5. Informe:** PDF en español con el patrón de `reports/nemotron_checkpoint_{1,2}/`, los resultados de los modelos lado a lado y las columnas de diferencia.
- **S6. Extras:** E5 y después E2, cada uno con OK.

## 10. Costo estimado

Es `[hipótesis]`. Parte de lo medido en los checkpoints 1 y 2 en la L4 con B = 32: modo AR 1,95 s por muestra de MGSM, PARD 2,65 en MGSM y 0,78 en FLORES+ `[medido: COST.md]`. El entrenamiento sale de una estimación aritmética de 3-4,5 M tokens por hora en la L4. S1 mide los valores reales y con eso se recalcula.

| Parte | L4-horas |
|---|---|
| S1: smoke | 1-2 |
| S2: generación (~12 k × 1,95 s) | ~6,5 |
| S3: entrenamiento (2 brazos × ~10 M tokens) | ~4,5-7 |
| S4: núcleo (3 modelos × 400 muestras × 2,65 s) + E7 (6 celdas × 200 × 2,65 s) | ~1,8 |
| D2: diagnóstico de escala (2 × 200 × 2,65 s) | ~0,3 |
| E5: FLORES+ en→es a 256 tokens (3 × 962 × ~1,5 s, el doble de lo medido a 128) | ~1,2 |
| E2: barrido de τ (3 τ × 3 modelos × 200 × 2,65 s) | ~1,3 |
| **Total** | **~17-20** |

- Todo en la L4 son unos 12-14 USD, a ~0,74 USD por hora: es la estimación del vault, con 50 USD ≈ 65-70 h `[hipótesis]`. Entra en los 35 USD que quedan.
- Si S2 y S3 corren en las GPUs de la facultad, la L4 queda en ~4-5 h (3-4 USD).
- La evaluación va en la L4, para que sea comparable con lo ya medido.

## 11. Por qué NLD-3B y no Fast-dLLM v2

1. **Entra, y hay herramientas.**
   - NLD tiene 3,8 B parámetros contra 7,6 B, y un LoRA sobre el 3B entra en 24 GB `[hipótesis]`.
   - El código de entrenamiento publicado de FDv2 es solo fine-tuning completo con LMFlow y DeepSpeed, sin LoRA, y su pérdida procesa 4 veces los tokens por paso `[fuente vía subagente]`.
   - NLD tiene su pérdida en el código de HF y lo soportan tres entrenadores con LoRA.
2. **Tiene el maestro y el control en los mismos pesos.**
   - El modo AR de NLD es el maestro de la auto-destilación.
   - Con el adapter solo en las pasadas bidireccionales, el modo AR no cambia y las pasadas causales usan los pesos de M0.
   - El ancla AR de FDv2 es otro modelo (Qwen2.5-7B-Instruct).
3. **Hay un antecedente sobre este mismo modelo.** NVIDIA ya entrenó un LoRA alineado con el prefijo y con el modo AR como maestro, y en el 3B sube 14 % los tokens por forward `[fuente: 2607.05722 §3.3, Tabla 6]`.
4. **El margen que queda es de velocidad, y es lo que este entrenamiento busca.** La difusión de NLD rinde como su modo AR en todos los idiomas `[medido: checkpoints 1 y 2]`.
5. **Contrapunto.** El déficit grande de calidad en español lo tiene FDv2: MGSM-es 67,0 contra 81,0 de Qwen `[medido]`, así que ahí hay más margen de calidad. Esa es otra pregunta: recuperar lo que se perdió en la conversión, que era el plan original del issue #27. No la elegimos por costo y porque FDv2 no tiene modo AR sobre los mismos pesos.

## 12. Restricciones y qué queda a criterio de quien implementa

**Restricciones:**
- `AGENTS.md`: research-first, etiquetas de evidencia y NFE contado en el loop.
- Un manifest por corrida, también para la generación y el entrenamiento: SHA de git, hashes de los datos, semilla, config y versiones.
- Pedir OK antes de cada job de GPU y de cualquier descarga de más de 2 GB.
- `peft` entra al repo (decidido: Ciro). Cualquier otra dependencia pide OK.
- La evaluación corre en la L4. El entrenamiento puede correr en la L4 o en las GPUs de la facultad, en bf16, y la máquina queda registrada en el manifest.
- Sin atribución a IA en commits ni PRs.

**Congelamiento** (propuesta):
- todo lo que define los datos (prompts, chequeos, plantilla, configuración de generación, filtros) se congela antes de S2, porque cambiarlo después obliga a generar de nuevo (~6,5 L4-horas);
- lo que define el entrenamiento (LoRA, regla del LR, ρ, pérdida de M2, épocas) se congela antes de S3, junto con las predicciones.

Lo aprueba Ciro.

**Cómo llegan los adapters al harness** (propuesta):
- Un campo opcional `adapter` en el registro de modelos (`configs/models.yaml`), con la ruta, una huella y el alcance (`bidirectional`). Cada checkpoint de E7 es una entrada propia.
- **La huella cubre los pesos y `adapter_config.json`** (segunda revisión de Codex), porque PEFT lee de ahí la escala y otros ajustes.
  - La huella y el alcance entran en la identidad de la celda del bench. Si no, cambiar el adapter bajo la misma clave reusaría resultados de otro checkpoint, porque el bench saltea los grupos ya completos.
  - Las celdas del modelo base no cambian.
  - Si falta la metadata del adapter, o choca con una corrida existente, el bench se niega a correr.
- El registro es un contrato compartido, así que el cambio va por PR con una revisión humana (`AGENTS.md`).
- El manifest de cada corrida guarda el hash del adapter y el paso del checkpoint.

**A criterio de quien implementa:**
- la estructura de archivos;
- cómo la pasada B atiende a la caché de la pasada A (flex attention o SDPA con máscara explícita);
- si los logits del maestro se calculan en el momento o se guardan;
- la CE por partes;
- la plantilla exacta del prompt de entrenamiento, que no puede ser la de MGSM;
- el detalle de los tests.

## 13. Cambio de alcance

Hasta ahora el proyecto era solo inferencia: [[project-overview]] dice «Solo inferencia, sin entrenamiento». Este diseño agrega:
- código de entrenamiento;
- una dependencia nueva (`peft`);
- el uso de las GPUs de la facultad.

Ciro aprobó un ADR: [[ADR-0016-training-in-scope]] (`proposed`, falta la revisión del equipo).

## 14. Preguntas abiertas

- **Propuestas de la revisión de Codex que decide Ciro:**
  - **Pasar un τ extra de E2 antes de E7: no** (decidido: Ciro). E2 queda de extra, después de E5, y E7 queda en el núcleo.
  - **Diagnóstico de escala: sí** (decidido: Ciro). Es D2, en el §6.2.
  - **E5: sí, a 256 tokens y con el extractor de `flores_extract.py`** (decidido: Ciro). Ver el §6.
  - **Pre-chequeo con el LoRA publicado por NVIDIA** (E6): **no** (decidido: Ciro, 2026-12-02). Ese adapter difiere de M2 en rango, módulos, objetivo y datos, así que su resultado predice poco del nuestro.
- ¿Hay más GPUs en la facultad además de `labo-s004-12`? Ver el §9.
- La versión de CUDA y de torch del laboratorio no está registrada. Se mira en S1.
- Las predicciones de Ciro y Juan.
- Las heredadas de la investigación: con qué datos se entrenó `linear_spec_lora`, si `gsm8k-ES` conserva las respuestas y qué versión de transformers hace falta para entrenar.
