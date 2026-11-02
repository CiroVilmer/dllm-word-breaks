---
type: research
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [research, experiment-spec, issue-14, issue-12, planners, ar-baseline, efficiency, metrics, spanish]
stage: both
related: ["[[2026-10-31-bilingual-benchmarks]]", "[[2026-10-31-dllm-candidates-for-harness]]", "[[2026-10-31-harness-cost-metrics-audit]]", "[[2026-10-17-compute-accounting]]", "[[H-001-co-reveal-broken-words]]", "[[stage-1-investigation]]", "[[stage-2-efficient-planners]]", "[[open-questions]]"]
---

# Investigación para el spec de experimentos (issue #14): pares AR, métricas, planners y protocolo de eficiencia

> Fase de orquestador del issue #14 (sesión de Ciro, 2026-10-31). Nueve subagentes de investigación de solo lectura (Opus, esfuerzo medio), más dos jueces que después revisaron las preguntas (sección 9), leyeron los PDFs de `literature/pdfs/` (extracciones de texto con `pdftotext`; figuras renderizadas cuando hizo falta), model cards de HF y algunos papers de arXiv. **Ningún humano revisó esta nota.** `[fuente: X, vía subagente]` = lo leyó un subagente en el paper en esta sesión; el controlador no lo volvió a cotejar. Los números de papers son "reportados por X". Las decisiones que salgan de acá van al archivo de decisiones del spec, no a esta nota.

## 1. Qué necesitaba saber el spec

1. De qué AR sale cada dLLM y qué tan limpio es cada par (para la comparación dLLM vs AR, español vs inglés).
2. Cómo se mide "qué tan bien habla un idioma" más allá de la accuracy, y si existe una métrica estándar de palabras inexistentes.
3. Cómo compara planners la literatura y qué planners conviene incluir (E3a: cuánto paralelismo; E3b: qué se revela junto).
4. Qué mide y grafica la literatura para comparar dLLM vs AR en calidad, velocidad y costo (E2), qué entra en una L4 de 24 GB y qué falta en el harness.

## 2. Pares AR

| dLLM | Sale de | Tipo de par | ¿Nuestro AR registrado sirve? | Fuente |
|---|---|---|---|---|
| Fast-dLLM v2 1.5B / 7B | `Qwen2.5-{1.5B,7B}-Instruct` + fine-tuning por bloques (~1B tokens según el abstract; App. A.1 calcula ~3,15B y ~1,31B) | conversión del mismo instruct | Sí | `[fuente: 2509.26328 §4.1, Tabla 1, App. A.1; HF cards, vía subagente]` |
| Dream-v0-Instruct-7B | "Qwen2.5 7B" (no dice base o instruct) + 580B tokens de difusión + SFT | misma base, otro post-entrenamiento | Sirve con esa salvedad | `[fuente: 2508.15487 §4.1-5.3, vía subagente]` |
| LLaDA-8B-Instruct | nada: desde cero, tokenizer propio (vocab 126464) | solo por tamaño | Llama-3-8B-Instruct empareja tamaño; la interacción mezcla paradigma, tokenizer y datos | `[fuente: 2502.09992 §2.1, Tablas 1-2, App. B, vía subagente]` |
| Qwen3-0.6B MDLM | `Qwen/Qwen3-0.6B` + SFT (Tulu-3, SmolTalk, OPC) | conversión | Sí | `[fuente: HF card; ZHZisZZ/dllm README, vía subagente]` |
| SDAR 1.7B/4B/8B-Chat | Qwen3 Base + 50B tokens + 4B SFT | misma base, otro post-entrenamiento | No: su control AR-Chat no está publicado | `[fuente: 2510.06303 §5.1, vía subagente]` |
| Nemotron-Labs-Diffusion 8B | Ministral3 + AR + difusión conjunta | **mismos pesos** (modo AR propio) | No: el par es su modo AR | `[fuente: 2607.05722 §2.4, Tabla 5, vía subagente]` |

- Aun el mejor par (Fast-dLLM v2 contra Qwen2.5-Instruct) difiere por SFT extra; el control de los autores (Nemo-FT) no está publicado. Una comparación dLLM vs AR mide "conversión + post-entrenamiento + decodificado", no "la difusión". `[hipótesis]`
- Que los tokenizers de los pares Qwen sean idénticos es `[hipótesis]`: solo se comparó el tamaño del vocabulario.
- El efecto de la conversión depende de la tarea: Fast-dLLM v2 7B contra su Qwen pierde ~12 pts en Math y ~9 en IFEval, y gana en HumanEval `[fuente: 2509.26328 Tabla 1, vía subagente]`.
- **Descomponer conversión y paralelismo es práctica publicada:** Fast-dLLM v2 (Tabla 1 con threshold 1 contra el control Nemo-FT; Fig. 4 barre el threshold) y SDAR (§5.1 a 1 token por paso; §5.2 barre bloque y threshold). Nemotron lo hace a medias. Peng, Kim, ParallelBench y Uno no. **Nadie lo hace por idioma.** `[fuente: vía subagente]`
- Receta oficial con la que los autores reportan calidad: LLaDA `steps = gen_length` (`EVAL.md`, ver [[llada-8b]]); Dream `diffusion_steps = max_new_tokens` (`eval_instruct/eval.sh`, ver [[dream-7b]]); Fast-dLLM v2 calidad con threshold 1 y velocidad con 0,9; SDAR 1 token por paso; Nemotron ~2,57 tokens por forward. `[fuente: notas de modelo y papers, vía subagente]`

## 3. Métricas de idioma y de palabras inexistentes

- **Fidelidad de idioma:** *line-level pass rate* (LPR) del Language Confusion Benchmark: % de respuestas en las que toda línea de más de 4 palabras pasa el detector fastText `[fuente: Marchisio et al. 2406.20052 §2.2, vía subagente]`. Lo adoptan el reporte de Command A (2504.00698, Tabla 10) y otros `[fuente: vía subagente]`. Para es/en solo LPR tiene señal (el WPR solo marca caracteres fuera del script en lenguas latinas) y en MGSM (números, líneas cortas) es ruidoso `[hipótesis]`.
- **Fluidez:** ParallelBench usa un puntaje binario de gramática con LanguageTool, que cae fuerte con el paralelismo, mientras ROUGE-L y BERTScore son "substantially less sensitive to parallelism" `[fuente: 2510.04767 §C, §D.6, vía subagente]`. LanguageTool tiene 1644 reglas para español y 6074 para inglés `[fuente: dev.languagetool.org/languages, vía subagente]`: solo sirve comparar dentro de cada idioma. chrF++ probablemente es poco sensible a palabras rotas `[hipótesis]`.
- **Perplejidad generativa:** se puede inflar (baja con menos entropía) `[fuente: ReMDM 2503.00307 §E.2.2, vía subagente]`; la repetición "de de" la baja. No sirve como métrica principal.
- **Palabras inexistentes: no hay métrica estándar validada, y ninguna en español.** Precedentes:
  - NEWR, % de palabras ausentes de un léxico grande `[fuente: Kiulian et al. 2410.18836 §6.2, vía subagente]`; no especifica nombres propios, números ni flexiones.
  - Intent-Triggered Anchoring: palabras fuera del vocabulario como "candidatas a palabra rota" + detección de empalmes (prefijo de una palabra pegado a la continuación de otra; "Noression"); 7,39-14,64 % de las candidatas son empalmes `[fuente: 2610.16516 §4.6, Tabla 5, vía subagente]`. Inglés, informes radiológicos, un dLLM.
  - Ninguno validó contra etiquetas humanas. Ningún paper liga la fertilidad del tokenizer con palabras inexistentes en lo generado `[fuente: búsqueda no sistemática del subagente]`.
- **Anclaje de formato:** con SDAR-b32 en GSM8K, `\boxed{}` parseable baja de 98,8 % (1 token por forward) a 49,2 % (8) `[fuente: 2610.16516, vía subagente]`. A alto paralelismo la accuracy mezcla errores de razonamiento con roturas de formato: reportar tasa de parseo y accuracy permisiva aparte.

## 4. Cómo compara planners la literatura

- **Baselines estándar:** el threshold de Fast-dLLM aparece en toda comparación reciente; EB-Sampler es el segundo (Sakurai §5, DAPD §5, SetCommit §5). ParallelBench usa top-k con puntajes Random, Confidence, Left-to-Right, Margin y Entropy, más threshold τ 0,5-1,0, Factor y semi-AR `[fuente: vía subagente]`.
- **Eje de presupuesto:** top-k por tokens por paso (ParallelBench Figs. 3 y 7); threshold y EB barriendo una grilla y graficando contra NFE real (Sakurai App. C.4) `[fuente: vía subagente]`. CaRE: 256 pasos nominales escondían entre 128 y 513 forwards reales; hay que reportar NFE real `[fuente: CaRE 2607.24763 Tabla 1, vía subagente]`.
- **Normalizar contra una referencia propia:** Sakurai fija como referencia la decodificación de a un token por confianza y reporta "NFE hasta llegar al 90/95/98 % de esa accuracy", con IC 95 % por bootstrap pareado sobre problemas (10.000 remuestreos), greedy y una decodificación por prompt `[fuente: 2610.31576 Tabla 27, App. C.5, vía subagente]`. El paper de sesgo del sampler recomienda separar el sesgo del modelo de la amplificación del sampler `[fuente: 2610.24795, Conclusión, vía subagente]`. Aplicado a idiomas: medir la degradación de cada idioma contra su propia referencia de bajo paralelismo y comparar degradaciones `[hipótesis]`.
- **Los siete puntos de CaRE:** NFE real, varias métricas, evaluador externo, controlar la estocasticidad (pasar la temperatura de 0 a 0,1 movió MAUVE más que cualquier diferencia entre estrategias), filtrar por idioma, incluir el baseline sin remasking, reportar incertidumbre `[fuente: CaRE Tabla 1, vía subagente]`. CaRE estudia remasking en modelos Base; extenderlo a Instruct es `[hipótesis]`.
- **Estadística:** CaRE usa 3 semillas con t pareado y bootstrap; el error binomial por ítem a n = 100 es 4,7 pp contra ~0,3 de semillas `[fuente: CaRE Tabla 11, vía subagente]`. Con greedy la varianza relevante es la de ítems.
- **Bloque fijo:** fuera de bloques, las heurísticas de confianza caen por debajo del orden aleatorio `[fuente: Jazbec et al. 2512.09106 §4.2, vía subagente]`. Comparar LLaDA de canvas completo contra Fast-dLLM v2 por bloques confunde el tamaño de bloque.
- **Planners fuera del inglés:** solo Entropy-Valley (WMT22 en-zh; seis órdenes guiados por la fuente difieren en 0,0081 COMET-22) `[fuente: 2608.22274 Tabla 15, vía subagente]`. Ningún paper compara planners en español.

## 5. Planners candidatos

Seam: (a) entra en `Planner.select(StepView)` con commits irreversibles; (b) necesita atención o estados ocultos; (c) necesita cambiar el loop; (d) específico de un modelo.

### Para E3a (cuántos tokens por paso)

| Planner | Qué hace | Seam | Por qué | Fuente |
|---|---|---|---|---|
| Default de cada modelo | threshold 0,9 (Fast-dLLM v2), top-k por baja confianza (LLaDA), top-k por entropía (Dream) | ya está | Punto de uso | harness |
| top-k por confianza, k ∈ {1, 2, 4, 8} | k fijo por paso | (a), ya está | Eje estándar de paralelismo | ParallelBench §5 |
| top-k en orden aleatorio | control | (a) | Le gana a top-k por confianza en tareas con dependencias fuertes | ParallelBench §5 |
| threshold de Fast-dLLM, barrido de τ | confianza > τ, si no el mejor | (a), ya está | Baseline más usado | Fast-dLLM §3.3 |
| factor de Fast-dLLM | mayor n con (n+1)(1−c_n) < f | (a) | 1,4-1,5× el throughput del threshold por 1-3 pts | Fast-dLLM Tabla 11 |
| EB-Sampler, barrido de γ | prefijo más largo con Σ entropía − máx ≤ γ | (a) | Segundo baseline más usado; ~2-3× menos NFE a igual accuracy | 2505.24857 §4-5 |
| Puntaje de orden (margin, entropía) | cambia qué posiciones van primero | (a) | Barato; Dream ya usa entropía | ParallelBench |

Opcionales: PARD (prefijo contiguo para modelos por bloques; Fast-dLLM v2 HumanEval 64,6 → 71,3 contra AR 72,0, a releer en el PDF) `[fuente: 2607.24306 Tablas 1-2, vía subagente]`; la parte de presupuesto de entropía de RPD (2609.36452); CAI-DLLM (2608.22646). La parada temprana (Prophet, CVEE de C⁴) es otro eje, "cuándo parar", y Prophet no aplica a tareas sin región de respuesta como FLORES o IFEval `[fuente: 2508.19982 Limitaciones, vía subagente]`.

### Para E3b (qué se revela junto)

**Antecedente más cercano:** Intent-Triggered Anchoring define unidades léxicas (Imp|ression|:) y muestra que la segunda pieza se predice sin ver la primera si las dos se fijan en el mismo forward. Solo repara unidades de formato con completado único; las palabras de contenido quedan fuera explícitamente; inglés `[fuente: 2610.16516 §3.1, §4.6, Limitaciones, vía subagente]`. **Nadie trata las piezas de palabras de contenido ni el español.**

**La literatura se divide en dos campos:**
- **Separar posiciones adyacentes:**
  - la confianza co-revela 49-58 % de tokens adyacentes y DUS los separa `[fuente: 2506.19037 Tabla 11]`;
  - SetCommit disperso le gana al top-k agrupado por +4,27 pp `[fuente: 2610.31120 Fig. 3]`;
  - los lotes elegidos por confianza tienen más posiciones adyacentes y eso predice el costo extra `[fuente: 2608.25505 §6.2]`;
  - la política aprendida de Jazbec revela tokens adyacentes mucho menos que Fast-dLLM `[fuente: 2512.09106 Fig. 24]`.

  Todo eso en LLaDA y Dream de canvas completo.
- **Prefijo contiguo:** PARD en Fast-dLLM v2 y SDAR `[fuente: 2607.24306]`; LSP corta en delimitadores para no terminar "a mitad de palabra" `[fuente: 2603.05454 §3.2]`; frontier gating en LLaDA `[fuente: 2608.05687]`.
- ParallelBench reporta DUS por debajo del threshold `[fuente: 2510.04767 l. 3613-3614, vía subagente]`.

**Riesgo** `[hipótesis]`: una regla por palabra que le gane a `co-reveal` puede ser solo un efecto de separar posiciones adyacentes. E3b necesita controles de separación con el mismo número de commits, estratificados por familia de modelo.

| Planner | Rol en E3b | Seam | Costo `[hipótesis]` | Fuente |
|---|---|---|---|---|
| `co-reveal` (mismo count rule) | referencia | ya está | — | harness |
| `one-per-word`, `word-serial`, `word-gated` | nuestras reglas | (a) + mapa token-palabra | a implementar | ADR-0001 |
| `random-paced` | placebo con el mismo ritmo | (a) | definir bajo threshold ([[open-questions]]) | ADR-0001 |
| DUS (dilatado) | control de separación dura | (a) | ~0,5 día | 2506.19037 |
| SetCommit, solo la selección | control de separación suave (penalidad exp(−\|i−j\|/λ)) | (a) | ~1 día | 2610.31120 Ec. 4 |
| PARD | control de prefijo contiguo (bloques) | (a) | horas | 2607.24306 |
| LSP | prefijo cortado en delimitadores; el pariente publicado más cercano a `word-gated` | (a) + tokenizer | 1-2 días | 2603.05454 |
| DAPD (opcional) | independencia por grafo de atención | (b): atención eager en el último 30 % de capas | 2-3 días | 2603.12996 |
| CoDR / ReMDM (opcional) | "reparar" en vez de "prevenir": remasking | (c): `select()` tiene que poder revocar; cambia la interfaz del planner (contrato compartido, PR) | 3-5 días / 1-2 | 2610.08833; 2503.00307 App. D.4 |

Sobre el remasking la evidencia está dividida:
- **A favor:** TIPS pierde 7-13 pp sin remasking `[fuente: 2610.22099 §B.2.2]`.
- **En contra:** ParallelBench no ve mejoras con ReMDM `[fuente: App. E.4]`; LookUM ve ganancias inconsistentes `[fuente: 2511.05563]`.

**Excluidos:**
- **Entrenados:** Learn2PD, dSpark, D2F, UPO, dUltra, TIPS, ADJUST, CoDD. La política de Jazbec (Apple, `apple/ml-rl-dllm`) entra solo si hay checkpoints publicados `[no verificado]`.
- **Forwards extra que rompen la comparación por NFE:** RPS, LookUM, DARD.
- **APD:** necesita un AR verificador.
- **Específicos:** OBA (DiffusionGemma), PACE (cambia la ventana entrenada de v2).
- **Teoría:** 2603.22248, 2608.13520, 2608.23554.
- **Batch-Paced:** solo como referencia de protocolo con presupuesto por batch. Mezclar idiomas en un batch movería presupuesto entre idiomas `[hipótesis]`.

## 6. E2: calidad, velocidad y costo, dLLM vs AR

### Lo que mide la literatura

| Paper | Calidad | Velocidad / costo | Batch, hardware | Fuente |
|---|---|---|---|---|
| Peng et al. | no | throughput (tokens / reloj), intensidad aritmética, FLOPs/token analíticos | batch 1-64, A800 80 GB, HF+SDPA, FP16; AR y bloques forzados a seguir después del EOS | 2510.18480 §4.2, §5 |
| Kim et al. | GSM8K, HumanEval, solo LLaDA y en tablas aparte | latencia separada en prefill y decode, roofline, throughput vs batch con OOM | A6000 48 GB (batch 1), A100 80 GB (batch) | 2510.04146 §3 |
| Fast-dLLM v2 | GSM8K vs throughput (Fig. 1a, Fig. 4) | throughput vs batch (Fig. 5) | A100, H100 | 2509.26328 §4 |
| LLaDA | accuracy vs tokens/s contra LLaMA3 con y sin caché | memoria pico (Tabla 11: 17-19 GB a batch 1) | A100 80 GB, bf16, batch 1 | 2502.09992 App. B.7 |
| Lafa | accuracy vs TPF (Fig. 7) y vs TPS real (Fig. 8) | — | H100, batch 1 | 2610.28559 App. C |
| TiDAR | puntaje vs speedup relativo; Pareto puntaje vs T/NFE | latencia vs tokens por forward | H100, batch 1 | 2511.08923 |
| Nemotron | accuracy vs throughput; Pareto vs TPF | throughput del sistema vs por usuario, concurrencia 1-128 (SGLang) | GB200 y otras | 2607.05722 Figs. 1, 8, 9 |
| Uno | pass@1 | throughput por request (batch 1) y del sistema (batch máximo); test 1K/8K con n/TPF pasos | H200, Nano-vLLM | 2609.04010 §5 |
| Energía | no | J/token por NVML, s/token | A100, HF, 5 warmup + 10 corridas | 2610.19855 |

`[fuente: todas vía subagente]`

### Kim et al. en detalle (el paper de referencia que eligió el humano)

`[fuente: 2510.04146, lectura completa con figuras, vía subagente; valores de gráficos aproximados]`

- **No tiene preguntas de investigación explícitas**, solo contribuciones. Las preguntas implícitas que sí decide:
  - los dLLMs tienen más intensidad aritmética que el decode AR;
  - el dLLM ingenuo escala mal con el contexto;
  - los bloques con caché bajan la latencia 2-3×, pero siguen detrás del AR con K = Lg;
  - el AR escala mejor con batch.
- **"¿Menos pasos hacen ganar al dLLM?" no lo decide.** Fig. 5: con K = 16 (8 tokens por forward) el throughput le gana al AR. Tabla 3: GSM8K cae de 73,6 a 29,7.
- **Fig. 4** (A100, Lg = 128, bloque 32, K = Lg): el AR sube de ~25 a ~575 tok/s a batch 32. El dLLM por bloques se aplana en ~125-130 tok/s desde batch ~8-12. Con prompt de 2k, OOM del dLLM en batch ~8 y del AR en ~24.
- **Fig. 3a:** ~91 ms por paso de bloque contra ~31 ms por token AR, unas 3× por forward. El costo relativo por forward hay que medirlo, no suponerlo `[hipótesis del subagente]`.
- **Límites:**
  - la calidad nunca se une a la velocidad (no hay accuracy de LLaMA);
  - K = Lg es un baseline débil;
  - sin warmup ni repeticiones;
  - motor sin nombre;
  - un par de modelos, solo inglés.
- **Peng contra Fast-dLLM v2:** Peng (HF, AR forzado más allá del EOS) ve que Fast-dLLM v2 en paralelo solo le gana al AR hasta batch ~2-4. Fast-dLLM v2 reporta 1,5-1,8× sobre Qwen2.5-7B hasta batch 64, con caché de sub-bloque y un AR de solo ~320 tok/s a batch 64. Causas candidatas `[hipótesis]`:
  - la caché de sub-bloque;
  - el motor AR y la regla de parada;
  - la GPU;
  - largos no reportados.

  Kim coincide con Peng.
- **Errores encontrados en el resumen del repo** (`literature/paper-summaries/2510.04146-.../summary.md`):
  - §4.2 dice que el término de MOPs "re-lee la KV", pero es carga de activaciones;
  - la derivación "AI = L exacto" contradice la Fig. 3b;
  - §8.3 afirma "sin vLLM ni kernels optimizados" sin etiqueta;
  - N = Lg/G en vez de ⌈Lg/G⌉.

  Pendientes de corregir.

### Guías de reporte (serving)

- **Latencia ≈ Σ_t [G_t · C_fwd + C_policy] + C_sys.** Usar los pasos T como proxy de velocidad es un error `[fuente: survey 2607.12829 §3 Ec. 1, §7, vía subagente]`.
- **Solo el 24,4 % del tiempo es GPU** (LLaDA+D2F, H200, batch 1): el resto es el loop de control en CPU. Hace falta `torch.cuda.synchronize()` en los bordes y sumar los kernels del trace del profiler `[fuente: 2608.23807 §IV-C/D, vía subagente]`. En nuestro harness, sincronizar en cada forward infla C_sys mucho más en dLLMs que en AR `[hipótesis]`.
- **Presupuestos cortos esconden varianza:**
  - CV 0,067 a 128 tokens (100 % truncado) contra 0,283 a 512 (P99/P50 1,78×);
  - correr hasta el largo natural y reportar truncamiento `[fuente: 2608.23807 Tabla I]`;
  - reportar p95 y memoria `[fuente: survey §5.3]`.
- **Rezagados en batch:**
  - En batch estático "the entire batch is gated by the slowest request"; el cómputo efectivo cae a 0,07 con batch 16 en TruthfulQA `[fuente: BlockServe 2607.08930 Ec. 2, Fig. 4]`.
  - Batch-Paced separa NFE por secuencia de forwards del batch (el máximo) `[fuente: 2610.17917 §5.7]`.
  - **Nadie midió la pérdida causada solo por el threshold con canvas fijo** (nuestro caso LLaDA/Dream). Se puede estimar ya por Monte Carlo con las distribuciones de NFE a batch 1 `[hipótesis]`.
- **Proxies de costo:**
  - El largo de salida falla: hasta 11,47× de diferencia a igual largo.
  - Los pasos son "razonables pero inexactos" `[fuente: Denoising Surface 2610.00499 §1, §3]`.
  - Los tokens por forward mezclan "menos forwards" con "salidas más largas"; reportar forwards y tokens por separado `[fuente: Redline 2609.33887]`.
- **Sesgos:**
  - Medir solo batch 1 esconde cruces: FOCUS pierde contra LMDeploy a batch 1 y gana 3,52× a batch grande; dKV-Cache puede ser más lento que no usar caché a batch 1.
  - Comparar motores distintos mide sobre todo el motor: dInfer es 10× más rápido que Fast-dLLM por trabajo de sistema.

  `[fuente: vía subagente]`
- **Por palabra:** ningún paper mide velocidad o costo por palabra o por carácter. Fayyaz es el único que compara idiomas, y solo en forwards por token `[fuente: vía subagente]`. Propuesta: normalizar por palabras de la referencia (los datos son paralelos), para que un modelo que escribe menos no parezca más rápido `[hipótesis]`.

### Qué entra en una L4 (24 GB, 300 GB/s, ~121 TFLOPS BF16 denso)

`[fuente: nvidia.com/en-us/data-center/l4, vía subagente; resto hipótesis: aritmética del subagente sin medir]`

- Pesos de 7-8B en bf16: 15-16 GB; quedan ~4,5-6 GB.
- **Batch máximo estimado:**
  - Qwen2.5-7B AR y Fast-dLLM v2 7B: ~32-64.
  - Llama-3-8B: ~16-32.
  - LLaDA y Dream (canvas completo sin caché): ~1-4. Solo los logits de un canvas de 1024 son ~0,5 GB por secuencia.
- **Conclusión:** el régimen de batch máximo tiene sentido en la L4 para AR y modelos por bloques. Para canvas completo no. Los barridos de batch de los papers (64 o más) necesitan 80 GB (A100/H100).
- **Ancho de banda:** con el ancho de banda bajo de la L4, el punto de equilibrio sube a ~403 FLOP/B, contra ~153 en A100. A batch 1 un forward de bloque de hasta ~400 tokens cuesta casi lo mismo que uno de 1 token. La L4 sería relativamente más favorable al dLLM a batch 1 que las A100/H100 de los papers, así que los números absolutos no se trasladan entre GPUs.

### Qué falta en el harness

Todo lo de velocidad necesita:
- **un modo de tiempo sin traza:** sin `synchronize` por forward (`decoding/loop.py:34-47`) y sin `.item()` por paso;
- **decodificado por batch para dLLMs:** hoy `decode()` es batch 1 (`loop.py:253-260`);
- **para dLLMs:** memoria pico, batch de OOM, FLOPs y bytes analíticos por forward, separación prefill/decode y CPU/GPU.

Lo que se puede hacer ya con las trazas:
- distribuciones de NFE por idioma;
- FLOPs analíticos desde `q_tokens` y `n_ctx`;
- truncamiento;
- la estimación de rezagados por Monte Carlo.

`speed_ar.py` ya registra VRAM pico (`speed/ar.py:347`). `[fuente: código, vía subagente]`

## 7. Huecos de la literatura (donde está nuestro aporte)

- Nadie compara dLLMs en español, ni planners en otro idioma que inglés, salvo en-zh en traducción.
- Nadie descompone conversión y paralelismo por idioma.
- Nadie mide palabras inexistentes como métrica validada, ni las liga a la fertilidad.
- Nadie agrupa piezas de palabras de contenido (ITA solo formato).
- Nadie mide rezagados causados por el threshold, ni normaliza la velocidad por palabra.
- Fayyaz mide el "doble peaje multilingüe" en un modelo de difusión uniforme, sin costo en inglés y sin mirar qué se co-revela.

## 8. Preguntas abiertas

- ¿Los pares Qwen tienen tokenizer idéntico? (chequeo sin pesos)
- ¿Dream sale de Qwen2.5-7B base o instruct?
- ¿La política de Jazbec tiene checkpoints públicos para LLaDA y Dream?
- ¿Código de PARD, RPD, LSP? ¿Números de PARD Tabla 1 (texto extraído roto)?
- ¿La L4 alcanza para el barrido de batch de 7-8B, o hace falta una GPU de 80 GB para E2?
- ¿Qué es el "punto de uso" de cada modelo (defaults de Fast-dLLM v2 en conflicto: 1 / 0,95 / 0,9; LLaDA y Dream rápidos necesitan la caché de Fast-dLLM v1, que el harness no tiene)?
- ¿Remasking (cambia la interfaz del planner) entra en E3b?

## 9. Correcciones de los jueces sobre el borrador v1 de preguntas

Dos subagentes jueces independientes (Opus, esfuerzo medio) leyeron los papers por su cuenta y juzgaron el borrador v1. Las revisiones están en `specs/comparison_experiment/drafts/review-e0-e2-v1.md` y `specs/comparison_experiment/drafts/review-e3-v1.md`; las preguntas corregidas, en `specs/comparison_experiment/drafts/questions-v3.md`; las decisiones del humano, en `specs/comparison_experiment/decisions/01-experiments-and-questions.md`. Correcciones principales:

**Citas mal atribuidas:**
- Kim no encuentra cruce a batch ≤ 4: con un token por paso el dLLM queda debajo del AR a todo batch.
- Fast-dLLM v2 reporta ventaja hasta batch 64, no 32.

`[fuente: Kim §3.5, App. C; Fast-dLLM v2 §4; vía juez]`

**Diseño:**
- **Presupuesto de tokens por idioma:** con canvas completo (steps = L), un presupuesto más largo en español da más forwards por construcción. Va un tope único por modelo × benchmark.
- **Dream con muestreo contra AR greedy:** rompe la regla de decodificado igual.
- **δ sacado de la discordancia del piloto:** es circular. δ se fija ahora como el efecto mínimo que importa.
- **Agrupar ítems por TPF realizado, y comparar palabras co-reveladas contra el resto dentro de una corrida:** las dos selecciones están sesgadas por el tratamiento. El diseño principal pasa a top-k con k fijo.
- **Igualar TPF ±5 % bajo threshold no es factible** para varios brazos (word-serial, PARD, DUS).

**Controles mal elegidos:**
- `random-paced` no es un placebo neutro: el agrupamiento aleatorio puede ganarle al de confianza `[fuente: 2608.25505 §6.2; ParallelBench]`.
- SetCommit completo deshace commits; solo su selección es admisible.
- LSP no ignora las palabras.
- Faltaban un placebo de fronteras corridas y una regla sin pares adyacentes.

**Potencia:**
- MGSM no puede decidir la interacción dLLM vs AR (efecto mínimo detectable de ~7-15 pp).
- Los efectos publicados de agrupamiento son de 3,5-5,4 pp.
- Por eso las palabras rotas pasan a ser el resultado principal de E3b.

**Costo:** el grid de v1 era de ~1.200 h de L4 solo para E3a `[hipótesis: estimación del juez]`.
