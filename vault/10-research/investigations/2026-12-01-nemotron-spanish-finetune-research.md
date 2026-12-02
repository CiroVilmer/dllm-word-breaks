---
type: research
status: draft
created: 2026-12-01
updated: 2026-12-02
author: ciro
written_by: claude-code
tags: [research, nemotron, fine-tuning, lora, self-distillation, planner-aware-training, pard, spanish, forgetting, datasets, stage-2]
stage: 2
related: ["[[2026-12-01-nemotron-spanish-finetune-design]]", "[[2026-12-01-training-data-nemotron-fastdllm]]", "[[nemotron-labs-diffusion-paper]]", "[[nemotron-labs-diffusion-3b]]", "[[2026-11-29-nemotron-checkpoint2-report]]", "[[2026-11-28-nemotron-checkpoint1-report]]", "[[ADR-0004-research-before-doing]]"]
---

# Fine-tuning de Nemotron-Labs-Diffusion-3B en español: herramientas, pérdidas, datos y olvido

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]), escrita antes de cualquier código. La escribió Claude Code el 2026-12-01, en una sesión con Ciro. El diseño que sale de acá está en [[2026-12-01-nemotron-spanish-finetune-design]]. **Ningún humano revisó esta nota.**
>
> **Cómo se hizo.**
> - Seis subagentes, cuatro `paper-researcher` y dos generales: entrenamiento para decodificar en paralelo, entrenamiento alineado con el planner, adaptación a idiomas, olvido, herramientas y datos.
> - Leyeron arXiv (HTML y abs), las extracciones de texto de los PDFs de `literature/pdfs/`, repos de GitHub, la API de Hugging Face y el código local.
> - Claude Code verificó por su cuenta lo que lleva `[medido]` o `[fuente: ...]` sin "vía subagente".
>
> **Etiquetas.**
> - `[medido]`: lo leímos o contamos nosotros en el código, en el repo de HF o en nuestras corridas.
> - `[fuente: ...]`: lo leyó Claude Code en el paper.
> - `[fuente vía subagente: ...]`: lo leyó un subagente, a veces a través de un extractor que resume; hay que recotejarlo antes de citarlo en el paper.
> - `[hipótesis]`.
>
> Los números de papers son "reportados por los autores", no resultados nuestros.

## Pregunta

Cómo hacer fine-tuning de Nemotron-Labs-Diffusion-3B (NLD-3B) en español para que la difusión con PARD (`threshold-prefix`, τ = 0,9, bloque de 32) fije más tokens por forward sin perder calidad. En concreto:

- qué trae el modelo para entrenar;
- qué pérdidas usa la literatura para ganar paralelismo y para alinear el entrenamiento con el planner;
- qué datos hay;
- cuánto cuesta en 24 GB;
- qué se sabe del olvido.

## Respuesta corta

- **Lo que trae NLD.**
  - El código de HF trae la pérdida de entrenamiento (AR + difusión, formato de bloques). No trae LoRA `[medido]`.
  - El "modo LoRA" es un adapter publicado, `linear_spec_lora`: rango 128, solo `o_proj`. NVIDIA lo entrenó para que el borrador de difusión coincida con el modo AR en el prefijo aceptado más una posición, y en el 3B sube 14,4 % los tokens por forward de la auto-especulación `[fuente: 2607.05722 §3.3 y Tabla 6]`. El código de entrenamiento no está publicado `[fuente vía subagente]`.
- **La literatura en inglés.** La auto-destilación sube los tokens por forward entre 1,8× y 3,5× frente a un umbral sin entrenar, con caídas de 0 a 4 puntos `[fuente vía subagente: CForce, dSpark]`. Nadie entrenó para un planner de prefijo como PARD ni en otro idioma: el paper de PARD lo deja como trabajo futuro `[fuente vía subagente: 2607.24306, Limitations]`.
- **Riesgos.**
  - Sobreconfianza: los modelos destilados se equivocan con confianza ≥ 0,9 hasta 9 veces más que el base `[fuente vía subagente: dSpark, Tabla 8]`.
  - Olvido: aun con LoRA y poco dato puede ser grande sin mitigación, y entrenar sobre las salidas del propio modelo olvida mucho menos `[fuente vía subagente: 2512.22337; SDFT]`.
- **Costo** `[hipótesis]`. Un LoRA sobre el 3B entra en 24 GB; el fine-tuning completo no. Con 10 M tokens por brazo, son unas horas de GPU por brazo.

## 1. Lo que trae NLD para entrenar

### 1.1 El código del modelo en HF

`modeling_nemotron_labs_diffusion.py`, snapshot `0d51902d…` `[medido: leído; líneas según el informe del subagente de herramientas, recotejadas en parte]`:

- **Arquitectura.** Hidden 3072, 26 capas, 32 cabezas de atención (8 KV), intermedia 9216, vocabulario 131.072, cabeza no atada. Son 3.831.659.520 parámetros (API de HF).
- **`forward_process`** (L201-233). Sortea un t ~ U(0,1) por secuencia (no por bloque) y enmascara cada token i.i.d. con p = (1 − eps)·t + eps. Las posiciones con `loss_mask = 0` no se enmascaran nunca.
- **`dlm_paradigm`.**
  - `bidirectional`: el de la config publicada y el que usamos al decodificar.
  - `autoregressive`.
  - `block_diff`: concatena `[ruidoso | limpio]` (2L tokens). Usa flex attention compilada; el bloque ruidoso i ve su bloque y los bloques limpios anteriores, y el flujo limpio es causal.
- **Pérdida conjunta** (L307-366). Difusión: CE en posiciones enmascaradas dividida por `p_mask`, por `dlm_loss_weight`. AR: CE sumada sobre la copia limpia, por `ar_loss_weight`. Devuelve una tupla (suma, conteo).
  - **Rareza:** el divisor AR usa L y no B·L, así que con B > 1 el peso de la AR queda inflado `[fuente vía subagente: lectura del código]`.
  - `is_teacher=True` devuelve logits; `skip_loss=True` deja calcular la pérdida afuera.
- **Config publicada.** `ar_loss_weight = 1.0`, `dlm_loss_weight = null`, `block_size = 32`, `mask_token_id = 100` `[medido: config.json]`. El paper usa α = 0,3 sobre la difusión `[fuente: 2607.05722 Ec. 3]`.
- **Decodificación en difusión (`generate`, L380-529)** `[medido: leído]`:
  - el prefill es causal, en modo AR, y da la caché KV y el primer token del bloque;
  - las posiciones 1-31 del bloque se desenmascaran con forwards bidireccionales que leen esa caché;
  - al cerrar el bloque, un forward causal sobre el bloque actualiza la caché y da la semilla del bloque siguiente.

  O sea: **todo el contexto fijado lo calcula el modo AR; solo el relleno de las máscaras dentro del bloque es difusión.**

### 1.2 El LoRA publicado (`linear_spec_lora`)

- **Qué es.** El repo de HF trae `linear_spec_lora/` (`adapter_config.json` y 95 MB de pesos): PEFT LoRA con r = 128, α = 512, `target_modules: ["o_proj"]`, sin dropout `[medido: API y raw de HF]`.
- **Cómo se usa.** `linear_spec_generate` lo prende en el borrador bidireccional y lo apaga en el prefill y la verificación causales (L627-675) `[medido]`. El README muestra cómo cargarlo con `PeftModel.from_pretrained(..., subfolder="linear_spec_lora")` `[medido: README]`.
- **Cómo se entrenó** `[fuente: 2607.05722 §3.3, pp. 6-8]`:
  - LoRA solo en `o_proj` (~36 M parámetros, ~0,4 %), "leaving the AR pathway unchanged";
  - pérdida = LK-hybrid (KL + variación total sobre la unión de los top-200 del maestro y del alumno, temperatura 3,0) + CE contra el argmax del verificador AR;
  - el verificador AR es el mismo modelo, congelado, con stop-gradient;
  - la máscara activa es el **prefijo aceptado más la primera posición rechazada**: las posiciones posteriores se descartan porque su contexto sería contrafáctico;
  - el 90 % de los borradores se samplea a temperatura 1.
- **Efecto.** +14,4 %, +32,5 % y +27,6 % de tokens por forward en el 3B, 8B y 14B, en auto-especulación lineal `[fuente: Tabla 6 y §6.1]`.
- **Qué no se sabe.** El paper no evalúa el modo AR después del LoRA: dice que no cambia por cómo está construido `[fuente vía subagente]`. Datos y pasos del entrenamiento del LoRA: no los encontramos en el texto `[medido: búsqueda en la extracción]`.
- **Por qué importa.** Es entrenamiento para una regla que acepta un prefijo, sobre este mismo modelo, con el modo AR como maestro. Es la plantilla más cercana a "entrenar para PARD".

### 1.3 Entrenadores externos

`[fuente vía subagente: repos leídos el 2026-12-01; commits en el informe]`

| Herramienta | ¿NLD? | Pérdida | LoRA | Un GPU de 24 GB |
|---|---|---|---|---|
| NeMo Automodel (`examples/dllm_sft/nemotron_labs_diffusion_{sft,lora}.yaml`) | Solo recetas del 8B-Base | Conjunta (`hybrid`, 0,3 sobre la difusión, `block_diff`, bloque 32) | Sí (rango 16, las 7 lineales) | No tal cual: 8 GPUs, FSDP2 |
| Megatron-Bridge (`examples/models/nemotron_labs_diffusion/`) | Sí (CPT y AR→DLM desde Ministral 3) | AR→DLM con `sbd_block_diff`, bloque 64, 0,3 | No | No (8 GPUs) |
| axolotl (`diffusion_lm`) | 3B y 8B | Solo difusión, modo `bidirectional`, sin AR ni `block_diff` | LoRA y QLoRA | Sí (smoke de 3B) |
| unsloth (`diffusion_masked.py`) | Perfil `nemotron_labs_diffusion` | Solo difusión | Sí | Probablemente |
| ZHZisZZ/dllm | No | — (referencia útil: `bd3lm.py` arma `[x_t \| x_0]`) | Sí | — |
| `NVlabs/Nemotron-Labs-Diffusion` | Chat, eval, sglang | Sin código de entrenamiento | — | — |

Ningún entrenador hace lo que queremos: la pérdida alineada con PARD, con el adapter apagado en las pasadas causales. Hay que escribir un script propio con PEFT. Automodel (`HybridStrategy`) y `dllm` sirven de referencia.

### 1.4 Fast-dLLM v2, para comparar

`[fuente vía subagente]`
- **Entrenamiento publicado.** `NVlabs/Fast-dLLM/v2/train_scripts/` (LMFlow + DeepSpeed ZeRO-2): fine-tuning completo, sin LoRA.
- **Pérdida.** El `modeling.py` local tiene un forward de entrenamiento que concatena `[ruidoso | limpio]` y suma una copia con la máscara complementaria: 4× tokens por paso.
- **Tamaño.** ~7,6 B parámetros.
- **Sin modo AR propio:** su ancla AR es otro modelo (Qwen2.5-7B-Instruct).

## 2. Literatura

### 2.1 Entrenar para decodificar en paralelo

Todos los papers de esta sección usan LLaDA, Dream o LLaDA2 y datos en inglés de matemática o código. Las mejoras de velocidad son contra un paso por token, salvo donde se indica. `[fuente vía subagente; dSpark, D2F, Learn2PD y dUltra leídos de nuestras extracciones locales, el resto por HTML resumido]`

| Paper | Qué entrena | Datos | Resultado reportado | Nota |
|---|---|---|---|---|
| dParallel (2509.26488) | LoRA (r 16-128). CE consistencia + entropía sobre lo que ya acierta (certainty forcing), sobre salidas propias semi-AR filtradas por correctas | ~92 k (LLaDA), inglés | GSM8K 75,7 → 76,1 con 256 → 30 pasos; MATH −2 | La pérdida de certeza sola rompe la calidad (57,8) |
| dSpark (2610.35804) | LoRA; orden de destape aprendido + CE + nitidez, con KL al base en trayectorias fallidas | 52 k correctas + 13 k incorrectas | Tokens por forward 10,12 contra 2,91 de Fast-dLLM, mismo puntaje en GSM8K | **Tabla 8: errores con p ≥ 0,9: base 2,5 %, dParallel 21,7 %, d3LLM 22,9 %, dSpark 15,5 %** |
| d3LLM (2601.07568) | LoRA r 256, pseudo-trayectorias con currículo | 40-65 M tokens | 9,1 tokens por forward en LLaDA GSM8K | Caídas de 1,4 a 5,5 puntos fuera de dominio |
| CDLM (2511.19269) | LoRA (r 32/64), destilación de consistencia | ~15 k trayectorias, 8-16 h en 4×A100 | Dream GSM8K 79,1 → 78,8 con 256 → 44 pasos | Datos angostos sobreajustan (MATH −5,6) |
| TAD (2605.09536) | LoRA r 128, maestro que ve la respuesta | ~26 k | LLaDA 46,2 → 51,6 con 5,08 tokens por forward | **Tabla 4: control de SFT sobre la verdad con la misma data** |
| D2F (2508.09192) | LoRA r 32 en q/k/v/o, destilación asimétrica | Bespoke-Stratos 17 k | — | **App. A.2: el mismo dato con fine-tuning común no da velocidad** |
| CForce (2608.13925) | Fine-tuning completo en 64 GPUs, consistencia sobre rollouts con umbral | OpenMath, OpenCode | LLaDA2.0-mini τ 0,9: 3,60 → 6,42 tokens por forward, 84,3 → 80,9 | La única comparación contra un umbral sin entrenar |
| Learn2PD (2509.25188) | Un MLP de 2 capas que filtra commits; el modelo queda congelado | 2.640 ejemplos, minutos en una T4 | — | Cambia el planner, no el modelo |

### 2.2 Entrenar alineado con el planner

`[fuente vía subagente]`

- **El paper de PARD (2607.24306)** no entrena nada. Propone "sampling-aware fine-tuning" como trabajo futuro. Argumenta que el entrenamiento de un MDM casi nunca muestra contexto de izquierda a derecha, y que el de difusión por bloques sí, con probabilidad no despreciable (§3.3, Limitations).
- **2611.20693**, análisis de commits de umbral en NLD y otros: "faster decoding should come from committing more tokens at the frontier" (§8).
- **PUMBA (2609.37974).** Entrena sobre los estados que produce la política de umbral en inferencia.
  - Reporta 26 % menos forwards a igual puntaje en modo bloque.
  - Advierte que **la alineación exacta sobreajusta**: con u ≤ 8, pérdida de validación 6,92 contra 4,72, y cae la diversidad.
  - Fine-tuning completo de un 8B, con un presupuesto lejos del nuestro.
- **Blockwise SFT (2508.19529).** Prefijo limpio, bloques posteriores enmascarados, máscara aleatoria dentro del bloque activo. Con LoRA r 256 sobre LLaDA, GSM8K 76,0 contra 67,7 del SFT clásico. Las ablaciones muestran que el prefijo limpio y el sufijo enmascarado importan. No mide velocidad.
- **GoldiMask (2609.38385).** LoRA r 128; 15-21 % menos pasos con umbral 0,95 en bloques de 32; puntaje −2,2 a +1,4.
- **AlphaDLM (2609.38066).** Pérdida a nivel secuencia; +27-32 % de tokens por forward con umbral 0,99.
- **PAPL (2509.23405).** ELBO pesado por el planner de confianza, barato. No probado con planners de prefijo.
- **PACS (2610.18001).** SFT que supervisa cada token cuando el modelo lo fijaría. Unas 12 veces el costo del SFT común.
- **TraceRL (2509.06949) y similares.** RL sobre trayectorias propias: caros, fuera de presupuesto.
- **Mix-FT (2611.02666, "Train the Sampler You Run", 2026-11-02).** Lo encontró Codex en su revisión. Hace fine-tuning sobre una cota pesada por importancia de la verosimilitud del propio sampler, sin maestro. Con LoRA sobre LLaDA-8B mejora frente a seguir con cross-entropy, con la mitad de evaluaciones del modelo. En un modelo de difusión por bloques de 110 M, tarda menos de 4 horas de T4 `[fuente: abstract leído por Claude Code; el cuerpo no se leyó]`. Es el trabajo más cercano a "entrenar para el sampler que se corre". Hay que leerlo antes de implementar M2.

**Conclusión del subagente** `[hipótesis]`: "entrenar para PARD" puede ser:
- (1) entrenar en estados de prefijo limpio y sufijo enmascarado, mezclados con máscaras aleatorias;
- (2) eso más destilación del modo AR, como el LoRA de NVIDIA.

Ningún paper aísla "mejor modelo × alineación con el planner".

### 2.3 Adaptación a idiomas

`[fuente vía subagente]`

- **dLLMs en otros idiomas.** No hay fine-tunings de un dLLM para español ni para otro idioma de muchos recursos. Diffutron (2603.20466, turco, un MDLM de 0,3 B con LoRA r 256) no mide olvido.
- **2610.25835.** Los forwards por token crecen con los tokens por palabra entre idiomas (r = +0,65; DiffusionGemma y DreamReasoner). Es una correlación.
- **Conversión AR → difusión.** DiffusionGemma pierde 3,1 puntos de MGSM contra su padre AR, sin desglose por idioma. No encontramos papers que muestren que la conversión daña más a un idioma poco visto. Nuestro contraste FDv2 contra NLD es propio y está confundido por base, datos y receta.
- **LoRA contra fine-tuning completo** (Biderman 2405.09673). LoRA aprende menos y olvida menos. El rango es una perilla. Para LoRA, el LR va de 2e-4 a 5e-4.
- **Réplica del idioma original.** Entre 5 y 30 % evita el olvido en preentrenamiento continuado (2407.02118, 2403.08763). Sin inglés en la mezcla, el aprendizaje en contexto colapsa; con LoRA el efecto es parecido a incluir inglés (2506.00288).
- **Datos de tarea traducidos.** GSM8K traducido (MathOctopus 2310.20246) y 10 k ejemplos de matemática por idioma (2604.13286) mejoran el idioma y no dañan el inglés, en modelos AR.

### 2.4 Olvido con pocos datos

`[fuente vía subagente]`

- **Escala.** El olvido crece con los pasos y los parámetros entrenados. A igual aprendizaje no se puede esquivar con early stopping ni cambiando el rango (Kalajdzievski 2401.05605). Con LoRA de rango bajo olvida menos (Biderman).
- **Magnitud sin mitigación.** Qwen2.5-Instruct con LoRA r 32 y 1.000 ejemplos por tarea olvidó 14,4 puntos en el 3B. Con un ancla KL de β = 0,1 quedó en ~0 (2512.22337, Tabla 1). No verificamos en qué tareas lo midieron.
- **Datos propios.** Con SDFT (2402.13669), después de entrenar en GSM8K, AlpacaEval queda en 23,4 con las respuestas de referencia y en 66,7 con las reescritas por el propio modelo, contra 66,0 antes. Pero los datos propios estáticos igual olvidan; renovarlos ayuda (2510.18874). El olvido sigue a la KL contra el modelo base (2509.04259).
- **Entre idiomas.** Ningún estudio entrena solo en español un modelo instruct y mide el inglés. Sumar un idioma que no es inglés suele ayudar al inglés (2604.13286).
- **dLLMs.** Los fine-tunings de velocidad no analizan el olvido.
- **Detectabilidad** `[hipótesis: cálculo del subagente con un 15 % de discordantes supuesto]`. Con 200 ítems pareados, el IC95 de una diferencia de puntaje es de unos ±5 pp. Medidas más sensibles: la coincidencia de respuestas con el modelo base y la KL contra el base en texto inglés.

## 3. Datos

`[fuente vía subagente: API, viewer y cards de HF, 2026-12-01]`. Los ids y revisiones de nuestras evaluaciones están en `src/dllm_planners/data/benchmarks.py`: MGSM `juletxara/mgsm` @ b2f13d42 y FLORES+ `openlanguagedata/flores_plus` @ 1147e2dc `[fuente vía subagente: lectura del archivo]`.

| Uso | Dataset | Tamaño | Licencia y acceso | Contaminación |
|---|---|---|---|---|
| Prompts de matemática (es) | `Danielbrdz/gsm8k-ES` (Llama 3.3 70B) | 7.473 (train de GSM8K) | MIT, abierto | Baja: solo train |
| Alternativa paralela es/en | `Mathoctopus/GSM8KInstruct_Parallel` | ~7,3 k por idioma, 10 idiomas | apache-2.0, abierto | Por las primeras filas, viene del train de GSM8K; **falta el diff contra MGSM** |
| Prompts generales (es) | `MBZUAI/Bactrian-X` `es` (Alpaca + Dolly traducidos) | 67.017 | cc-by-nc-4.0 (las respuestas son de ChatGPT; nosotros usamos solo los prompts) | Baja |
| Evitar | `ericrisco/gsm8k-translated-spanish`, `frank-rg/gsm8k-es` | — | — | **Incluyen el test de GSM8K, o sea ítems de MGSM** |
| Evaluación aparte | `Mathoctopus/MSVAMP` `es` | 1.000 (de SVAMP, no de GSM8K) | apache-2.0 | — |
| Texto crudo (no se usa en el diseño) | FineWeb2-HQ `spa_Latn`, HPLT 2.0, Wikipedia es | Muy grande | odc-by, cc0, CC-BY-SA | Riesgo web contra FLORES+ |
| Pendiente | `nvidia/Nemotron-CC-v2` | — | Gating manual; nuestro pedido sigue pendiente | — |

- **Riesgo de "ajuste a la tarea".** Entrenar con el train de GSM8K traducido y evaluar en MGSM (el test de GSM8K traducido) puede medir "aprendió el formato" y no "mejoró en español". Por eso existe E5 (FLORES+) en el diseño. MSVAMP queda como opción.
- **GSM8K traducido en los datos de NLD.** No apareció en las muestras abiertas de Nemotron (0 coincidencias de «La respuesta es» y de «Natalia» en un shard de cada una). Es evidencia débil.

## 4. Memoria y costo

`[hipótesis: aritmética; se mide en el smoke]`

- **LoRA** (bf16, checkpointing, r 16-32 en todas las lineales). Pesos 7,7 GB, más el LoRA, sus gradientes y Adam (< 1 GB), más activaciones y logits. Calculo 12-16 GB a L = 1024 con el formato 2L. Entra en 24 GB.
- **Fine-tuning completo** con AdamW de 8 bits. Pesos + gradientes + Adam ≈ 23 GB antes de activaciones: no entra.
- **Throughput.** Unos 2-3 M tokens por hora en la L4 y 4-5 M en una 4090 (subagente, con 6·N FLOPs por token y 30-60 TFLOPS efectivos). Con el esquema de dos pasadas del diseño (una pasada sin gradiente para el contexto y el maestro, otra con gradiente para el alumno), unos 8·N FLOPs por token de dato.
- **Referencia de evaluación** `[medido: COST.md de los checkpoints 1 y 2, L4, B = 32]`: MGSM 1,9-2,0 s por muestra en modo AR y 2,65-3,1 en PARD; FLORES+ en PARD, 0,78 s.

## 5. Qué existe y qué hay que construir

- **Reutilizar.**
  - La pérdida y el formato del código de HF de NLD.
  - El patrón de encendido y apagado del adapter de `linear_spec_generate`.
  - Nuestro harness para la evaluación: carga de NLD, PARD, batch con padding, métricas y specs `nemo-a-*`.
  - El extractor `final_answer`, `language_fidelity@1` (fastText) para filtrar idioma, y los reportes de `reports/nemotron_checkpoint_{1,2}/`.
- **Construir.**
  - El script de entrenamiento, con las dos pérdidas.
  - La atención del alumno sobre la caché del maestro.
  - La generación y el filtrado de los datos.
  - La carga del adapter en el harness, con el interruptor por tipo de forward.
  - Los specs nuevos y el reporte.

  Detalle en [[2026-12-01-nemotron-spanish-finetune-design]] §7.
- **Dependencias:** `peft`, que no está en `uv.lock`. Agregarla requiere el OK del equipo (`AGENTS.md`).

## 6. Enfoque elegido

Ver [[2026-12-01-nemotron-spanish-finetune-design]]: auto-destilación desde el modo AR, en español, con dos brazos LoRA (la pérdida estándar de NLD contra la alineada con PARD) y el adapter prendido solo en las pasadas bidireccionales.

**Alternativas descartadas** (decidido: Ciro, 2026-12-01):
- datos externos (respuestas de ChatGPT o traducidas);
- preentrenamiento continuado en español antes de la auto-destilación;
- brazos en inglés;
- fine-tuning de FDv2.

## 7. Preguntas abiertas

- ¿Con qué datos y cuántos pasos se entrenó `linear_spec_lora`? No está en el paper.
- ¿El modo AR de NLD queda idéntico con el adapter apagado en las pasadas causales? Por construcción debería; se verifica con un test de identidad de tokens.
- `Danielbrdz/gsm8k-ES` conserva las respuestas (`#### N`), pero tiene filas mal formadas: preguntas de hasta 26.910 caracteres `[medido: viewer de HF, 2026-12-01]`. El chequeo contra MGSM pasa a ser por identidad de origen; ver el diseño, §4.
- ¿El entrenamiento corre con transformers 4.57.6 (el de nuestro `uv.lock`), o hace falta ≥ 5 como pide la config remota? La inferencia ya corre con 4.57.6 `[medido: checkpoints 1 y 2]`.
- ¿Cuántos tokens hacen falta para mover los tokens por forward en un 3B? Ningún paper lo dice para este tamaño; E7 lo mide.

## Fuentes

- NLD: https://arxiv.org/abs/2607.05722 (texto local, §3.3, Tabla 6); repo HF `nvidia/Nemotron-Labs-Diffusion-3B` (README, `config.json`, `linear_spec_lora/adapter_config.json`, `modeling_nemotron_labs_diffusion.py` @ `0d51902d`).
- Herramientas: https://github.com/NVIDIA-NeMo/Automodel, https://github.com/NVIDIA-NeMo/Megatron-Bridge, https://github.com/axolotl-ai-cloud/axolotl, https://github.com/unslothai/unsloth, https://github.com/ZHZisZZ/dllm, https://github.com/NVlabs/Fast-dLLM, https://github.com/NVlabs/Nemotron-Labs-Diffusion.
- Paralelismo: https://arxiv.org/abs/2509.26488, https://arxiv.org/abs/2610.35804, https://arxiv.org/abs/2601.07568, https://arxiv.org/abs/2511.19269, https://arxiv.org/abs/2605.09536, https://arxiv.org/abs/2508.09192, https://arxiv.org/abs/2608.13925, https://arxiv.org/abs/2509.25188, https://arxiv.org/abs/2609.15177.
- Alineación con el planner: https://arxiv.org/abs/2607.24306, https://arxiv.org/abs/2611.20693, https://arxiv.org/abs/2609.37974, https://arxiv.org/abs/2508.19529, https://arxiv.org/abs/2609.38385, https://arxiv.org/abs/2609.38066, https://arxiv.org/abs/2509.23405, https://arxiv.org/abs/2610.18001, https://arxiv.org/abs/2509.06949.
- Idiomas: https://arxiv.org/abs/2610.25835, https://arxiv.org/abs/2603.20466, https://arxiv.org/abs/2608.00146, https://arxiv.org/abs/2405.09673, https://arxiv.org/abs/2407.02118, https://arxiv.org/abs/2403.08763, https://arxiv.org/abs/2506.00288, https://arxiv.org/abs/2310.20246, https://arxiv.org/abs/2604.13286.
- Olvido: https://arxiv.org/abs/2401.05605, https://arxiv.org/abs/2512.22337, https://arxiv.org/abs/2402.13669, https://arxiv.org/abs/2510.18874, https://arxiv.org/abs/2509.04259, https://arxiv.org/abs/2510.19546.
- Datos: https://huggingface.co/datasets/Danielbrdz/gsm8k-ES, https://huggingface.co/datasets/Mathoctopus/GSM8KInstruct_Parallel, https://huggingface.co/datasets/MBZUAI/Bactrian-X, https://huggingface.co/datasets/Mathoctopus/MSVAMP.
