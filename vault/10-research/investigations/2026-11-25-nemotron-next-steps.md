---
type: research
status: draft
created: 2026-11-25
updated: 2026-11-25
author: ciro
written_by: claude-code
tags: [research, nemotron, issue-30, fast-dllm-v2, finetuning-branch, planner-vs-model, stage-2]
stage: 2
related: ["[[2026-11-02-comparison-models]]", "[[nemotron-labs-diffusion-paper]]", "[[fast-dllm-v2-paper]]", "[[2026-11-21-checkpoint4-analysis]]", "[[2026-11-17-professor-audio-planner-vs-model]]", "[[2026-11-25-ciro-nemotron-next-steps]]"]
---

# Nemotron-Labs-Diffusion: diferencias con Fast-dLLM v2, el issue #30 y qué tests del experimento 1 correr

> Nota de research-first (ADR-0004), escrita antes de cualquier código. Investigación y discusión, sin GPU. **Ningún humano revisó esta nota.** Los subagentes leyeron el paper, las cards y el código remoto; Claude Code re-abrió las fuentes que sostienen la propuesta y las marca abajo como «re-verificado». Lo que viene solo de un subagente dice «vía subagente».
>
> Pendiente: las transcripciones de las reuniones con los profesores. La propuesta del §5 es provisoria hasta leerlas.

## 1. Pregunta

¿Conviene testear Nemotron-Labs-Diffusion con los tests clave del experimento 1? Si conviene, ¿con cuáles, qué responde cada uno y cuánto cuesta? Para decidirlo hacen falta tres cosas: qué declaran los autores que distingue a Nemotron de Fast-dLLM v2, qué pide el issue #30 y si nuestras trazas alcanzan para responderle.

## 2. Qué se leyó

**Del repo:**
- Issues #30, #29 y #27.
- §3 de [[2026-11-02-comparison-models]] y `specs/comparison_experiment/decisions/03-models.md`: Nemotron era el segundo modelo de block diffusion, detrás del «gate» de GPU.
- [[fast-dllm-v2-paper]].
- `reports/checkpoint_4/checkpoint-4-lectura-critica.pdf` (§5 y §7) y `reports/experiment_1/experimento-1-resultados.pdf` (checkpoints 0 a 3).
- `results/comparison-final/checkpoint-4/COST.md` y `checkpoint-0/tables/table40.csv`.
- Una traza L2R (`runs/cp4-dllm-mgsm-fast-dllm-v2-7b-ptau1.0-b16-s0/samples/mgsm-es-0000/steps.jsonl`).
- `src/dllm_planners/decoding/planners/count.py` (`ThresholdPrefix`) y la transcripción [[2026-11-17-professor-audio-planner-vs-model]].

**Fuentes externas:**

| Fuente | URL | Qué aporta |
|---|---|---|
| Paper de Nemotron-Labs-Diffusion, v1 | https://arxiv.org/abs/2607.05722 | Receta, modos, Tablas 3, 5 y 7. PDF local, texto extraído con pymupdf |
| Paper de Fast-dLLM v2, v1 | https://arxiv.org/abs/2509.26328 | Objetivo, datos, escala. PDF local, texto extraído |
| Card y API de HF, 8B (rev. `16c67f05…`) y 3B (rev. `0d51902d…`) | https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B | Tamaños, licencia, acceso, uso, `transformers>=5.0.0` |
| Código remoto `modeling_nemotron_labs_diffusion.py` (8B, rev. `16c67f05…`; igual en el 3B) | https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B/raw/16c67f0560b912e93e0cabb6e0c4f5c3086d95fc/modeling_nemotron_labs_diffusion.py | `generate`, `ar_generate`, `linear_spec_generate`, `_get_transfer_index`. Bajado y leído con números de línea |
| Paper de Nemotron Nano 2 | https://arxiv.org/html/2508.14444 | Idiomas del pretraining que usó Nemotron-Labs-Diffusion |
| Paper de Nemotron 3 Super | https://arxiv.org/html/2604.12374 | Idiomas del SFT que usó Nemotron-Labs-Diffusion |
| Card de Ministral-3-8B-Base-2512 | https://huggingface.co/mistralai/Ministral-3-8B-Base-2512 | Idiomas de la base (vía subagente) |

## 3. Diferencias declaradas entre Fast-dLLM v2 7B y Nemotron-Labs-Diffusion

Son las diferencias que declaran las fuentes, no medidas nuestras, salvo donde dice `[medido]`. El 3B y el 8B comparten código, tokenizer y receta. Solo cambian el tamaño y `config.json` `[fuente: API de HF, vía subagente]`.

| Aspecto | Fast-dLLM v2 7B | Nemotron-Labs-Diffusion (8B; 3B igual salvo tamaño) | Fuente |
|---|---|---|---|
| Punto de partida | Qwen2.5-7B-Instruct, un modelo instruct | Base de Ministral3-8B. Para el 3B el paper dice «Ministral3 base models» sin nombrarla | FDv2 §3.2 y §4.1; NLD §2.3 y §5.1 (re-verificado) |
| Escala de la adaptación | 2.500 pasos × 524.288 = 1,31 B tokens, en 64 A100 durante 12 h | 1 T tokens solo AR (etapa 1), 300 B de AR más difusión (etapa 2) y un SFT de 45 B tokens, en 256 H100 | FDv2 §4.1 y A.1; NLD §5.1–5.2 (re-verificado) |
| Objetivo | Solo cross-entropy sobre los tokens enmascarados, con token shift y complementary masking | L_AR + 0,3·L_diff juntos (Ec. 3), con atención dual-stream y una vista limpia causal. En la ablación, la pérdida AR es la mejora individual más grande del modo difusión (+7,48) | FDv2 §3 (re-verificado); NLD §2.1–2.4 (re-verificado) |
| Datos de adaptación | Un subconjunto del dataset de post-entrenamiento LLaMA-Nemotron: matemática y código en inglés. En nuestra muestra, 0 de 1.600 registros están en español | El pretraining de Nemotron Nano 2 (15 idiomas, español incluido, más GSM8K traducido con «La respuesta es…») y el SFT de Nemotron 3 Super (traducciones a 6 idiomas, español incluido). **Qué subconjunto usó Nemotron-Labs-Diffusion no lo dice nadie** | FDv2 §4.1 y A.1; `[medido: checkpoint-4/analysis/nemotron/language.csv]`; Nano 2 §2 y Super §3.1.1 (re-verificado); NLD §5 |
| Idiomas declarados | Ninguno | Ninguno, ni en el paper ni en la card. La card de la base Ministral 3 lista `es` | Papers; card de Ministral (vía subagente) |
| Tokenizer | El de Qwen2.5. FLORES+: 1,627 tokens por palabra en español y 1,257 en inglés | BPE (`PreTrainedTokenizerFast`), vocab 131.072, máscara id 100 (`<SPECIAL_100>`), EOS `<\|im_end\|>` id 11. Fertilidad en español sin medir | `[medido: tabla 35, checkpoint 0]`; `tokenizer.json` (vía subagente) |
| Ventana del planner | Bloque 32 alineado a posiciones absolutas, sub-bloque 8: los candidatos son las máscaras del sub-bloque activo | Bloque 32 que empieza al final del prompt, sin sub-bloques: los candidatos son todo el bloque | `[medido: traza L2R, win de 8]`; `modeling` L437–446 |
| Primer token del bloque | Sale del forward de commit, fuera del planner | La posición 0 la fija el pase causal (modo AR) que cierra el bloque anterior. El planner elige 31 de 32 | `modeling` L441–442 y L502–519 |
| Caché | Prefijo más caché de sub-bloque | KV del prefijo, escrito por un pase **causal** al cerrar cada bloque; un forward de commit por bloque, contado en `nfe` | `modeling` L421–427 y L500–511 |
| Regla de umbral nativa | `conf > τ` (estricto), argmax forzado | `conf ≥ τ` sobre todo el bloque, top-1 forzado | [[2026-11-02-comparison-models]] §1; `modeling` L852–860 |
| Modo AR con los mismos pesos | No existe. L2R es el modo difusión con máscaras a la derecha | `ar_generate`: causal, `DynamicCache`, greedy. Deja `diffusion_lm=False` sin restaurarlo | `modeling` L534–623 |
| Auto-especulación | No | `linear_spec_generate`: borrador en modo difusión con un LoRA y verificación AR. Con greedy debería dar el texto AR, salvo empates numéricos | `modeling` L627+ (vía subagente); card |
| Control de entrenamiento publicado | Nemo-FT: next-token prediction con los mismos datos, solo en inglés y sin pesos liberados | «AR only» contra AR más difusión, 8B, en inglés y sin pesos liberados (Tabla 3). El modo AR del mismo checkpoint sí está liberado | FDv2 Tabla 1; NLD Tabla 3 (re-verificado) |
| Costo de la difusión en inglés (reportado por los autores) | Contra Nemo-FT: IFEval 69,5 → 61,4; MATH 72,0 → 61,6; GSM8K 84,1 → 83,7 | Modo AR contra modo difusión. 8B: promedio 63,61 contra 63,18 (IFEval 68,65 contra 68,32), 2,57 tokens por forward. 3B: 55,50 contra 52,90 (IFEval 69,39 contra 68,93), 1,91 tokens por forward. El umbral no está declarado | FDv2 Tabla 1; NLD Tablas 5 y 7 (re-verificado) |
| Benchmarks en español en el paper | Ninguno | Ninguno; no hay MGSM | Papers |
| Pesos bf16 | — | 3B: 7,76 GB; 8B: 17,12 GB, incluido el LoRA de auto-especulación | API de HF (vía subagente) |
| transformers | Corre en 4.57.6 `[medido: checkpoints 0 a 4]` | La card pide `>=5.0.0` y `config.json` dice 5.0.0. Los imports de primer nivel resuelven en 4.57.6 `[medido: chequeo de imports, 2026-11-25]`. La carga completa con pesos reales no se probó | Card; chequeo propio |
| Batch | Engine batched propio `[medido]` | El `generate` remoto no pasa `attention_mask`, así que solo admite prompts de igual largo | `modeling` L424 y L477–481 |
| Acceso | — | NVIDIA Nemotron Open Model License, sin gating | API de HF (vía subagente) |

**Lo que implica la tabla** `[hipótesis]`:
- Nemotron difiere de Fast-dLLM v2 en casi todo lo que podría explicar el déficit del español: datos, objetivo, escala, base y tokenizer.
- Una comparación Nemotron contra Fast-dLLM v2 no separa esas causas entre sí. Sirve para preguntar si el déficit es propio de la difusión por bloques en español o propio de la adaptación de Fast-dLLM v2.
- Lo que Nemotron agrega y Fast-dLLM v2 no tiene es el modo AR sobre los mismos pesos: separa decodificación de pesos sin entrenar nada.
- Ojo con la estructura: en modo difusión Nemotron ya escribe un token de cada 32 en modo AR (la posición 0), y su caché es causal. Por eso «modo AR contra L2R en modo difusión» aísla la atención bidireccional dentro del bloque y las máscaras a la derecha: es la hipótesis H-máscaras del checkpoint 4.

## 4. El issue #30

### 4.1 Qué propone

`[fuente: issue #30, Juan, 2026-11-24; texto escrito por Claude Opus 5.5 y marcado «not yet human verified»]`. Nada de esto está reproducido por nosotros.

- **Punto de partida:** el checkpoint 4 cerró el lado del puntaje: PARD no empeora el español más que L2R. Pero el trabajo de un planner es la velocidad, y ahí hay una brecha. Con PARD en MGSM, Fast-dLLM v2 revela 1,76 tokens por forward en español y 2,25 en inglés: el español necesita un 28 % más de forwards. **Lo reproducimos sobre `results/cp4-dllm-mgsm/report.json`: 1,762 y 2,250, sumando los 200 ítems por idioma** `[medido: recálculo propio, 2026-11-25]`.
- **Nemotron-Labs-Diffusion-3B en los 50 pares de MGSM** (`r50s0`), con un extractor laxo que no es nuestro scorer:
  - modo AR: 84 en español y 94 en inglés;
  - difusión con τ 0,9: 92 y 94;
  - Fast-dLLM v2 en los mismos ítems: 54 y 82.
  - Cada puntaje tiene unos ±13 puntos de error.
- **Un solo job de GPU** (71 min en una L4) guardó logs con teacher forcing. La referencia es el texto AR greedy del propio modelo, en los primeros 8 bloques. Para cada estado de izquierda a derecha guardó, por posición enmascarada, el argmax, su probabilidad y la del token de referencia. Cualquier planner que escriba una corrida desde la máscara más a la izquierda (L2R, PARD, un oráculo, la auto-especulación) se evalúa exacto desde esos logs.
- **Resultado en Nemotron:** el español es entre un 3 % y un 15 % más lento según el decodificador. Cuanto mejor decodifica, más grande es la brecha. Probaron unas 900 reglas de prefijo por confianza y ninguna la cierra.
- **Modelo de latencia:**
  - c_p es la probabilidad del token de referencia en p cuando el modelo escribe de a un token.
  - S(f, j) = c_f · … · c_(f+j) es la certeza secuencial del camino.
  - Si S > 0,5, el token de referencia es la moda de la marginal en f+j. Un borrador paralelo consistente con la distribución secuencial del modelo no debería errarle.
  - h(S) es la tasa de acierto del borrador por bin de S. Una programación dinámica por bloque da los forwards esperados.
  - Validado en mitades de 25 pares: −5,2 % en español y −3,3 % en inglés.
- **Descomposición de la brecha** (auto-especulación, bootstrap sobre 50 pares): +1,32 forwards por 32 tokens [+0,78; +1,87].
  - 62 %: el borrador falla donde S > 0,5. Según el argumento de arriba, es del modelo.
  - 18 %: el borrador falla más en español donde S ≤ 0,5.
  - 20 %: el español cae más seguido en S bajo. Es lo único que podría ser el idioma, y no se distingue de cero.
  - El tokenizer explica alrededor del 4 %.

### 4.2 Qué nos pide (§4 del issue)

Correr el mismo análisis sobre nuestras trazas L2R del checkpoint 4, sin GPU, con el texto L2R de Fast-dLLM v2 como referencia. Cuatro entregables:
1. PARD 0,9 simulado desde las trazas L2R contra nuestro PARD medido, en español y en inglés.
2. Las curvas h(S) en español y en inglés, con los mismos bins.
3. La latencia predicha contra la simulada, ajustando en una mitad de los pares y reportando en la otra.
4. La descomposición en tres partes con intervalos bootstrap.

Su predicción, escrita antes de ver nuestras trazas: la curva del español de Fast-dLLM v2 queda bien por debajo de la del inglés, y la parte «del modelo» supera el 62 %.

### 4.3 ¿Alcanzan nuestras trazas?

Revisé los tres directorios L2R `ptau1.0` (`runs/`, solo en la laptop de Ciro) y una traza de MGSM. Por paso, la traza guarda `cand`, `conf`, `top_ids` y `top_p` (top-5) de cada máscara del sub-bloque activo, más `chosen`, `tok` y `win` `[medido]`. Con L2R, el elegido es siempre el de más a la izquierda (`forced_leftmost`).

| Entregable | ¿Factible? | Condiciones `[hipótesis]` salvo indicación |
|---|---|---|
| 1. PARD simulado contra medido | Sí | Nuestro `ThresholdPrefix` revela la corrida inicial con `conf > τ` estricto o, si no hay, la de más a la izquierda (`count.py` L266–308). Con eso se simula desde los `conf` de cada estado L2R. Si PARD revela un argmax distinto del token L2R, la simulación sigue sobre el estado L2R: eso es justamente el atajo con teacher forcing que el chequeo pone a prueba. Abierto: si con la caché de sub-bloque el estado de PARD y el de L2R dan los mismos logits cuando coinciden los tokens revelados |
| 2. Curvas h(S) | Sí, hasta 7 posiciones | c_p = `top_p[0]` de la máscara de más a la izquierda en el paso que la escribe. Acierto en el offset j = `top_ids[j][0]` igual al token que L2R escribe después. Los borradores se cortan en el borde del sub-bloque de 8, como avisa #30 |
| 3. Latencia predicha contra simulada | Sí, redefiniendo el decodificador | Fast-dLLM v2 no tiene modo AR: no hay verificación y un fallo del borrador no se rechaza, queda escrito como error. El análogo es el planner de prefijo oráculo, que es un techo y no un decodificador alcanzable, con 1 forward por iteración más el commit por bloque. Hay que acordar con Juan qué latencia se modela. Con 200 pares, las mitades son de 100 |
| 4. Descomposición con bootstrap | Sí | La regla de S > 0,5 vale para un borrador ideal. Nuestro c sale del mismo lugar que el de #30 (offset 0 en modo difusión, con máscaras a la derecha). El contrafáctico del tokenizer usa el de Qwen2.5, que está local |

Costo: solo CPU, con las trazas de la laptop. Escribir los scripts lleva alrededor de una sesión `[hipótesis]`, o menos si se reusan los de Juan, que los ofrece. **No se escribe código de #30 sin el OK de Ciro.**

Además, nuestras trazas L2R cubren FLORES+ e IFEval, no solo MGSM. Las curvas se pueden sacar por benchmark.

## 5. Qué tests del experimento 1 correr sobre Nemotron (propuesta provisoria)

> **Reemplazada** por el diseño aprobado el 2026-11-27: [[2026-11-26-nemotron-language-curve-design]] (Nemotron 3B; experimento A: control en español e inglés en MGSM y FLORES+; experimento B: curva por idioma en MGSM). Esta sección queda como registro de la primera propuesta.

### 5.1 Por qué testear Nemotron

1. **Un control pareado sin entrenar.** El modo AR sobre los mismos pesos permite partir la brecha del español en dos partes:
   - la del modelo: el modo AR en español contra el modo AR en inglés;
   - la de decodificar en paralelo: la difusión contra el modo AR, con los pesos fijos.

   Es la pregunta del profesor («cuánto es modelo y cuánto es planner») sobre un segundo modelo. En Fast-dLLM v2 solo se pudo con Qwen, que tiene otros pesos y otros datos.
2. **Un contraste de adaptación.** Nemotron conserva la pérdida AR y se entrenó sobre mezclas que incluyen español; Fast-dLLM v2 no. Si Nemotron difusión conserva el español en 200 pares (los 50 de #30 lo sugieren, ±13), el déficit de Fast-dLLM v2 no es de la difusión por bloques en español, sino de su adaptación `[hipótesis]`. Eso no separa datos de objetivo, pero dice si vale la pena la rama de entrenamiento de #27 antes de pagarla.
3. **Generalidad de lo que encontró el experimento 1:** la tabla 37, PARD ≈ L2R y la brecha de velocidad de #30, con otro tokenizer y otro modelo.

### 5.2 Tests, en orden

Costos de GPU: para Fast-dLLM v2 7B a B = 16 en una L4 la decodificación midió 1.480 s en MGSM L2R, 1.130 s en MGSM PARD, 1.551 s en FLORES+ L2R y 9.610 s en IFEval L2R `[medido: checkpoint-4/COST.md]`. A B = 1, MGSM en español rindió 25,6 tokens/s contra 71,5 a B = 16 `[medido: checkpoint-0, tabla 40]`. Trasladar esos números al 8B de Nemotron es `[hipótesis]`: tiene parámetros parecidos, pero otro loop.

| # | Test | Qué responde | Celdas | Costo |
|---|---|---|---|---|
| N0 | Fertilidad del tokenizer de Nemotron (tabla 35) y la regla de palabra R3 | Si Nemotron fragmenta menos el español que Qwen (1,627 tokens por palabra). Eso fija cuánto margen tiene la pregunta de integridad de palabras en este modelo | Sin GPU | Solo el tokenizer (unos MB), minutos de CPU. Hay que agregar el tokenizer a `fertility.py` |
| N1 | «Gate» de `decisions/03`: adapter y paridad | Que nuestro harness reproduzca `generate` (τ 0,9) y `ar_generate`, con pesos reales y transformers 4.57.6 | Smoke y chequeo de memoria a 1.280 tokens | Ingeniería: perfil del modelo, StepView sobre el bloque de 32, posición 0 fuera del planner, NFE con el commit, adapter AR y batch. 1 o 2 sesiones `[hipótesis]`. GPU: menos de 1 L4-hora. Corrida humana |
| N2 | El núcleo: modelo contra decodificación con los mismos pesos (análogo del checkpoint 4 más el ancla AR del 3) | (i) la brecha del español del modelo en modo AR; (ii) H-máscaras: L2R en difusión contra modo AR; (iii) el costo de PARD contra L2R en español y en inglés. Con los tests pareados del checkpoint 4 | Modo AR, L2R (`threshold-prefix` τ 1,0), PARD τ 0,9 y umbral nativo τ 0,9. MGSM primero (200 pares), después IFEval y FLORES+ | Solo MGSM: unas 1,5 L4-horas a B = 16, o 4 a 5 a B = 1. Los tres benchmarks: unas 6 a 8 L4-horas a B = 16, o alrededor de 20 a B = 1 `[hipótesis]` |
| N3 | Réplica de la tabla 37: co-reveal top-k con k = 1 contra k = 4 | Si revelar varios tokens por paso rompe más palabras en español con otro tokenizer y con pérdida AR. Es el único resultado etiquetado del experimento 1 (+7,75 WB/100) | 2 celdas × 3 benchmarks | Alrededor de 8 L4-horas a B = 16 `[hipótesis: 2/5 de las 20,85 del checkpoint 1]`. Conviene esperar a validar la métrica de palabras rotas (tabla 36) |
| N4 | Los entregables de #30 sobre nuestras trazas L2R | La brecha de velocidad en Fast-dLLM v2, comparable con la de Nemotron | Sin GPU | Alrededor de una sesión de scripts `[hipótesis]`. Necesita el OK de Ciro |
| N5 (opcional) | MGSM en otros idiomas, en modo AR y en difusión | Si Nemotron conserva todos los idiomas y Fast-dLLM v2 pierde todos los que no son inglés. Es el paso 1 del §7 del checkpoint 4 | 2 decodificadores × idiomas | Alrededor de 12 min por celda e idioma a B = 16 `[hipótesis, como en el checkpoint 4]` |

**Orden recomendado:** N0, N1 y N2 (MGSM primero), con N4 en paralelo porque es CPU. N3 va después de validar la métrica.

### 5.3 Qué decide Ciro

1. **Tamaño.** Recomiendo el 8B: tiene el tamaño de Fast-dLLM v2 7B y respeta la decisión del 2026-11-02 de usar solo modelos grandes. El 3B solo serviría para cruzar los números de #30. Iría contra esa decisión, así que lo decide Ciro.
2. **Batch.** El `generate` remoto no admite prompts de largos distintos. La rama de difusión ignora `attention_mask` (verificado después, §8.2). Las opciones, con números, están en el §8.2.
3. Si se corre N0 ya (CPU, minutos) y si se da el OK para el código de N4.
4. Si respondemos en #30, y qué. Se pregunta antes de comentar.

### 5.4 Qué refutaría la lectura del §5.1

Todo esto es `[hipótesis]`, escrito antes de cualquier corrida.
- **Contra «es de la adaptación de Fast-dLLM v2».** En Nemotron, la difusión (L2R o PARD) pierde contra su propio modo AR bastante más en español que en inglés, con el intervalo pareado de la interacción entero sobre 0. Entonces la difusión por bloques le cuesta al español también con otra adaptación, y H-máscaras tiene peso en un segundo modelo.
- **Contraste sin poder.** El modo AR de Nemotron ya tiene en MGSM una brecha español-inglés grande. Como referencia, Qwen2.5-7B tiene 75,5 contra 79,0 y Fast-dLLM v2 L2R 64,5 contra 83,0 `[medido: checkpoint 4]`. En ese caso el modelo base es flojo en español, y comparar con Fast-dLLM v2 no separa nada.

## 6. Preguntas abiertas

- Qué subconjunto de los datos de Nano 2 y de Super usó Nemotron-Labs-Diffusion, y si tenía español. Ninguna fuente lo dice.
- Qué umbral y qué tamaño de bloque produjeron las Tablas 5 y 7 del paper. No están declarados.
- Si el modelo carga completo con transformers 4.57.6. La card pide 5.0 y los imports resuelven.
- ~~Si la atención de difusión de Nemotron respeta `attention_mask`, para batch con padding.~~ No la respeta (§8.2).
- Si, con la caché de sub-bloque de Fast-dLLM v2, un estado alcanzado por PARD da los mismos logits que el mismo estado alcanzado por L2R. Es la base del atajo de #30.
- Qué dijeron los profesores en las reuniones: transcripciones pendientes.
- El scorer oficial de MGSM toma el último número, y eso interactúa con el estilo de cada modelo: `\boxed` en el 90 % de las respuestas en inglés de Fast-dLLM v2 y en el 16 % de las de Qwen (§8.1). Hay que validarlo con etiquetas humanas sobre una muestra, o pedir el formato en el prompt, antes de volver a comparar modelos distintos en MGSM. Afecta la comparación Fast-dLLM v2 contra Qwen del checkpoint 4, no la pareada L2R contra PARD.

## 7. Decisión

Ninguna todavía: se discute con Ciro. Esta nota no cambia decisiones ni ADRs.

## 8. Agregado del 2026-11-25, tras la primera discusión con Ciro

Ciro pidió los números del 3B, preguntó por el batching y autorizó smokes. Las transcripciones quedan para después. Los scripts de los smokes están en el scratchpad de la sesión, no versionados; los números `[medido: smoke]` no tienen revisión humana.

### 8.1 ¿Es mejor Nemotron 3B que Fast-dLLM v2 7B?

**Benchmarks en inglés reportados por los autores.** Cada paper evalúa con su pipeline. El mismo Qwen2.5-7B da números muy distintos en uno y otro, así que no se comparan columnas de papers distintos.

| Benchmark | NLD-3B AR | NLD-3B difusión | Qwen2.5-7B (pipeline NVIDIA) | Fast-dLLM v2 7B | Qwen2.5-7B (pipeline Fast-dLLM v2) |
|---|---|---|---|---|---|
| GSM8K | 87,87 | 88,40 | 91,89 | 83,7 | 71,4 |
| MATH (Math500 en NVIDIA) | 77,60 | 74,80 | 75,10 | 61,6 | 73,3 |
| IFEval | 69,39 | 68,93 | 74,58 | 61,4 | 70,8 |
| MMLU | 71,70 | 72,06 | 74,86 | 66,6 | 68,7 |
| GPQA | 39,39 | 33,84 | 37,12 | 31,9 | 33,5 |
| HumanEval | 76,22 | 74,39 | 77,44 | 63,4 (base) | 51,2 |
| MBPP | 71,16 | 73,54 | 81,55 | 63,0 (base) | 57,7 |
| Tokens por forward | 1 | 1,91 (umbral no declarado) | 1 | 1 (τ = 1) | 1 |

Fuentes: NLD Tablas 5 y 7; FDv2 Tabla 1 (verificadas en el texto extraído).

- **Mismo modelo, dos pipelines.** Qwen2.5-7B difiere hasta 26 puntos entre los dos papers (HumanEval 77,44 contra 51,2; GSM8K 91,89 contra 71,4).
- **Contra Qwen2.5-7B, cada uno en su paper** `[hipótesis: supone que el efecto del pipeline se cancela]`:
  - NLD-3B difusión queda debajo en todo: GSM8K −3,5, MATH −0,3, IFEval −5,7, MMLU −2,8, GPQA −3,3, HumanEval −3,1, MBPP −8,0.
  - Fast-dLLM v2 queda arriba en GSM8K (+12,3), HumanEval (+12,2) y MBPP (+5,3), y debajo en MATH (−11,7) e IFEval (−9,4).
  - En inglés, los papers no dicen que el 3B sea mejor que Fast-dLLM v2 7B: depende del benchmark.

**MGSM, los 50 pares de Juan (`r50s0`).** Nuestras celdas se re-puntuaron con tres extractores `[medido: smoke; las dos heurísticas no están validadas]`:
- **oficial:** el nuestro, que en la práctica toma el último número;
- **laxo:** el de #30, último `\boxed{}` o, si no hay, el último número;
- **final:** heurística propia, `\boxed{}` o, en la última oración con números, el número en negrita, el que sigue al último `=` o el primero.

> Corrección: una primera versión de este cálculo tenía un bug de escape. El regex de `\boxed` nunca matcheaba, y la columna laxa salía mal. Los números de abajo son los corregidos.

| Celda | es: oficial / laxo / final | en: oficial / laxo / final | % de salidas con `\boxed` (es / en) |
|---|---|---|---|
| NLD-3B, modo AR (#30) | — / 84 / — | — / 94 / — | ? |
| NLD-3B, difusión τ 0,9 (#30) | — / 92 / — | — / 94 / — | ? |
| Fast-dLLM v2 PARD τ 0,9 | 54 / 54 / 54 | 82 / 86 / 86 | 34 / 90 |
| Fast-dLLM v2 L2R | 54 / 54 / 54 | 82 / 86 / 86 | 36 / 90 |
| Qwen2.5-7B-Instruct AR | 74 / 74 / 82 | 72 / 76 / 86 | 0 / 18 |
| **200 pares:** Fast-dLLM v2 PARD | 63,5 / 64,5 / 65,0 | 83,5 / 86,5 / 86,5 | 34 / 90 |
| **200 pares:** Fast-dLLM v2 L2R | 64,5 / 65,5 / 67,0 | 83,0 / 86,0 / 85,5 | 34 / 89 |
| **200 pares:** Qwen2.5-7B AR | 75,5 / 76,5 / 81,0 | 79,0 / 83,0 / 89,5 | 0 / 16 |

- **El 54/82 de #30 es nuestro scorer oficial**, de PARD (y también de L2R) sobre esos 50 pares. Con el extractor de Juan, Fast-dLLM v2 da 54/86: #30 comparó extractores distintos.
- **Con el mismo extractor (laxo):** Nemotron 3B difusión da 92/94 y Fast-dLLM v2 54/86.
  - En inglés la diferencia es 8 puntos, dentro del ruido de n = 50.
  - En español son 38 puntos, y ningún extractor los mueve: Fast-dLLM v2 da 54 con los tres.
- **El scorer oficial castiga a Qwen.** Qwen casi nunca usa `\boxed` y cierra repitiendo la respuesta junto a otro número («pay **$64** for 16 glasses»). Con la heurística final, Qwen pasa de 79,0 a 89,5 en inglés y de 75,5 a 81,0 en español (200 pares). Eso queda cerca del 91,9 de GSM8K que NVIDIA le reporta `[hipótesis: la heurística no está validada]`.
- **Fast-dLLM v2 usa `\boxed` en el 90 % de las respuestas en inglés, pero solo en el 34 % en español.**
- **Esto toca la lectura del checkpoint 4 contra Qwen.** Con la heurística final, en inglés L2R (85,5) queda por debajo de Qwen (89,5); con el oficial quedaba arriba (83,0 contra 79,0). El déficit del español contra Qwen sigue y crece: 81,0 contra 67,0. La comparación pareada L2R contra PARD casi no cambia, porque es el mismo modelo con el mismo estilo. Hace falta un extractor validado con etiquetas humanas antes de reescribir nada.
- **Es una muestra difícil para Fast-dLLM v2 en español:** 54 sobre esos 50 pares contra 63,5–67 sobre los 200.
- **Por qué Nemotron 3B conserva el español y Fast-dLLM v2 no** `[hipótesis]`. Las candidatas, de mayor a menor peso a mi juicio:
  1. La adaptación de Fast-dLLM v2: un ajuste chico, solo en inglés y solo con pérdida de difusión. Agrega unos 10 puntos de déficit del español sobre su padre Qwen, que es del modelo según el checkpoint 4.
  2. Los datos de Nemotron incluyen GSM8K traducido al español con «La respuesta es» (Nano 2 §2), muy cerca de MGSM.
  3. Escala y objetivo: 1,3 T tokens con pérdida AR, contra 1,3 B solo de difusión.
  4. Una base de otra generación: Ministral3-3B-Instruct ya da 87,4 en GSM8K en el pipeline de NVIDIA, contra 91,9 de Qwen2.5-7B.
  5. Menor fragmentación del español en el tokenizer (§8.3).
- **Para separar estas causas** hacen falta N2 (Nemotron en nuestro pipeline, 200 pares, modo AR y difusión), N5 (otros idiomas) y la rama de entrenamiento de #27.

### 8.2 Batching

**¿Sirve nuestro batching de Fast-dLLM v2?** No tal cual.
- **Cómo funciona el nuestro.** Copia el `batch_sample` oficial (`models/fast_dllm_v2_batch.py`): bloques alineados a posiciones absolutas, prefill sobre el prefijo común y la cola de los prompts más largos cae dentro del primer bloque como tokens fijos. Por eso nunca hace falta máscara de padding.
- **Por qué no pasa a Nemotron:**
  - Nemotron empieza cada bloque al final de su prompt y siembra la posición 0 con un pase causal (`modeling` L437–446).
  - En modo difusión, su atención pasa `None` como máscara con `is_causal=False` (`modeling_ministral.py` L168–178), así que ignora cualquier `attention_mask`.
  - `generate` y `ar_generate` usan las mismas `position_ids` para todas las filas (L563–573).

**Opciones:**
1. **Agrupar prompts de largo idéntico.** Da la misma decodificación que la oficial. Los 400 prompts de MGSM tienen 103 largos distintos con el chat template de Nemotron, así que el batch medio es 3,9 en lugar de 16 `[medido: smoke]`. Costo estimado: 1,3 a 1,5 veces el de B = 16 `[hipótesis: interpolado de la tabla 40 de Fast-dLLM v2]`.
2. **Parchear la atención en tiempo de carga**, con máscara de padding en la rama de difusión y `position_ids` por fila. Es exacto en principio, pero es más ingeniería y toca código remoto fijado.
3. **Adaptar nuestro truco de bloques absolutos.** Cambia la decodificación de Nemotron. Descartado.

Con 1 o 2, `scripts/batch_agreement.py` (chequeo d) mide la identidad de tokens a B > 1 contra B = 1.

### 8.3 N0: fertilidad del tokenizer de Nemotron

Medido con el tokenizer de la revisión `16c67f05…`, solo el tokenizer, sobre FLORES+ devtest (1.012 oraciones), con IC95 por bootstrap `[medido: smoke con scripts/fertility.py]`.

| Tokenizer | Idioma | Tokens por palabra [IC95] | % de palabras multi-token [IC95] |
|---|---|---|---|
| Qwen2.5 | es | 1,627 [1,615; 1,639] | 33,4 [32,8; 34,0] |
| Qwen2.5 | en | 1,257 [1,245; 1,269] | 5,9 [5,5; 6,3] |
| Nemotron | es | 1,418 [1,407; 1,429] | 20,0 [19,5; 20,5] |
| Nemotron | en | 1,267 [1,254; 1,279] | 6,7 [6,3; 7,1] |

- Los valores de Qwen2.5 reproducen la tabla 35.
- Nemotron parte en varios tokens el 20 % de las palabras del español, contra el 33 % de Qwen; en inglés están parejos.
- La razón español/inglés de tokens por palabra baja de 1,294 a 1,119.

### 8.4 #30, entregables 1 y 2 sobre las trazas L2R del checkpoint 4

`[medido: smoke]`.
- **Simulación:** PARD τ 0,9 con nuestra regla `ThresholdPrefix` (corrida inicial con `conf > τ` o, si no hay, la de más a la izquierda) sobre los estados L2R.
- **Conteo:** tokens antes del primer stop sobre forwards de revelado. El primer token de cada bloque sale del commit en ambos casos.

| Benchmark | Idioma | Simulado | Medido (PARD libre) | Simulado / medido | Tokens de la corrida PARD distintos del L2R |
|---|---|---|---|---|---|
| MGSM | es | 1,760 | 1,762 | 0,999 | 1,32 % |
| MGSM | en | 2,245 | 2,250 | 0,998 | 0,61 % |
| FLORES+ | es | 1,180 | 1,177 | 1,003 | 2,20 % |
| FLORES+ | en | 1,319 | 1,319 | 1,000 | 2,39 % |

- **El atajo con teacher forcing se sostiene en Fast-dLLM v2.** El español necesita un 27,6 % más de forwards simulado contra 27,7 % medido en MGSM, y 11,8 % contra 12,1 % en FLORES+.
- **h(S) en MGSM**, tasa de acierto por bin de S con offsets 1 a 7 dentro del sub-bloque:

| Bin de S | <0,1 | 0,1–0,3 | 0,3–0,5 | 0,5–0,7 | 0,7–0,9 | 0,9–0,97 | ≥0,97 |
|---|---|---|---|---|---|---|---|
| es | 0,10 | 0,22 | 0,44 | 0,61 | 0,76 | 0,87 | 0,97 |
| en | 0,24 | 0,39 | 0,59 | 0,76 | 0,90 | 0,96 | 1,00 |

- En FLORES+ las curvas son más bajas en los dos idiomas: en ≥ 0,97, 0,74 en español y 0,92 en inglés.
- **La curva del español queda debajo de la del inglés en todos los bins**, como predijo #30.
- **Contra Nemotron:** en S > 0,5 la curva de Fast-dLLM v2 en español también queda debajo de la que #30 reporta para Nemotron en español (0,61 contra 0,73; 0,76 contra 0,87; 0,87 contra 0,93). Ojo: son otro modelo, otra referencia y borradores de hasta 7 offsets contra hasta 31.
- **Pendiente:** los entregables 3 y 4 (latencia y descomposición) necesitan acordar con Juan qué decodificador se modela (§4.3).
- **Hardware:** estos smokes y el N0 no dependen de la GPU. N0 cuenta tokens y los de #30 analizan trazas que ya salieron de la L4, así que no hace falta repetirlos en una L4. Lo que va a L4 es N1 y N2. En la laptop no entran: la RTX 4050 tiene 6 GB y los pesos del 3B ocupan 7,76 GB.
