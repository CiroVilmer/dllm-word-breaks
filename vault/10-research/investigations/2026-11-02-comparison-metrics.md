---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, metrics, experiment-spec, issue-14, issue-12, broken-words, language-fidelity, efficiency, lm-eval]
stage: both
related: ["[[2026-10-31-experiment-spec-research]]", "[[2026-10-31-harness-cost-metrics-audit]]", "[[2026-10-31-bilingual-benchmarks]]", "[[H-001-co-reveal-broken-words]]", "[[open-questions]]"]
---

# Métricas del experimento de comparación (punto 2 del spec del issue #14)

> Continúa [[2026-10-31-experiment-spec-research]]. Cuatro subagentes de solo lectura (Opus, esfuerzo medio) investigaron, el 2026-11-02:
> 1. cómo se corren los batches;
> 2. la calidad por benchmark;
> 3. las fórmulas de eficiencia;
> 4. las métricas de idioma y de palabras rotas.
>
> **Ningún humano revisó esta nota.** `[fuente: X, vía subagente]` = lo leyó un subagente en esta sesión. `[medido]` acá = corridas chicas de CPU de un subagente, no experimentos del proyecto. Las decisiones van a `specs/comparison_experiment/decisions/`.

## 1. Batches y rezagados (cierra P2.5)

- Peng et al. fuerzan la generación hasta el largo objetivo "even after an '<eos>' token is produced" (§4.2.2) y corren en HF Transformers. Kim et al. fijan K pasos por bloque. En los dos, los rezagados son imposibles por construcción, salvo en las corridas con threshold ("+parallel") de Peng, donde no se discute `[fuente: 2510.18480 §4.2; 2510.04146 §3.5, vía subagente]`.
- El `generate()` remoto de Fast-dLLM v2 tiene tres problemas para batch `[fuente: modeling.py L653, L707, L758, L813; snapshot 1.5B 25093b6f y main de HF, vía subagente]`:
  - avanza el batch sincronizado por sub-bloque y no avanza hasta que todas las filas terminan;
  - corta el batch entero cuando cualquier fila emite EOS;
  - no acepta máscara de atención.
- El "continuous batching" para dLLMs existe solo como prototipo: BlockServe (2607.08930) desaloja por bloque y está probado en LLaDA y Dream, sin link a código. Ninguno soporta Fast-dLLM v2 en HF `[fuente: vía subagente]`. HF `generate` es batch estático; HF tiene aparte `generate_batch` (continuous batching) `[fuente: docs de HF, vía subagente]`.
- Orca (OSDI 2022) define el scheduling por iteración, y vLLM (2309.06180) agrega PagedAttention `[fuente: vía subagente]`.
- Decisión de Ciro (2026-11-02): P2.5 deja de ser un experimento medido. El protocolo de P2.4 queda en batch estático con largo forzado.

## 2. Calidad por benchmark

Fuente principal: lm-evaluation-harness `main` = tag v0.4.13 `[fuente: YAMLs y utils en GitHub, vía subagente]`.

| Benchmark | Métrica y extracción en lm-eval | Trampas | Cómo evalúan los papers de dLLMs |
|---|---|---|---|
| MGSM native CoT (`juletxara/mgsm`, 250) | `exact_match`; `strict-match` = `La respuesta es (\-?[0-9\.\,]+)` (primera coincidencia); `flexible-extract` = último número; 0-shot por defecto; 256 tokens por defecto del wrapper HF | strict distingue mayúsculas y falla con "La respuesta es: 18" o "**18**"; quitar puntuación convierte "18,00" en "1800" | LLaDA: OpenCompass, 4-shot chat, último número; Dream: `gsm8k_cot` 0-shot chat, 256 tokens, T 0,1; Fast-dLLM v2: lm-eval 0-shot chat con un prompt `\boxed{}` modificado y 2048 tokens |
| IFEval (`google/IFEval`, train, 541) / IFEval_es (`BSC-LT/IFEval_es`, test, 541) | prompt-level y instruction-level, strict y loose; 0-shot; 1280 tokens | **No es del todo paralelo:** en 18 de 31 instrucciones `response_language` el idioma pedido difiere. Las palabras y oraciones se cuentan con spaCy en es y con nltk en en. `langdetect` sin semilla. spaCy `es_core_news_sm` e `iso639` no vienen en el extra `ifeval` | Dream 1280 tokens, chat; LLaDA 512 |
| MMLU-ProX-Lite (`li-lab/MMLU-ProX-Lite`: **588 test** + 70 validación por idioma; paralelo ítem a ítem) | 5-shot CoT, 2048 tokens; extracción es `La respuesta es \(?([A-J])\)?`, en `answer is \(?([A-J])\)?` | **Extracción asimétrica:** la de en no exige "The" y la de es exige "La" con mayúscula, sin flags. Baja el español | Dream `mmlu_pro` 4-shot, 128 tokens; LLaDA vía OpenCompass |
| FLORES+ (`openlanguagedata/flores_plus`, gated) | No hay tarea chrF++ de FLORES+ en lm-eval (búsqueda no exhaustiva); `spanish_bench/flores_es` usa chrF con nw:0 | chrF++ es una estadística de corpus: el bootstrap re-muestrea estadísticas suficientes por oración y recalcula (`sacrebleu/significance.py` L248-262). sacrebleu trae `--paired-bs` y `--paired-ar`. La comparación es-vs-en cambia la referencia y el idioma destino | — |

- **Puntuar con lm-eval sobre nuestras salidas:** `--predict_only` hace lo contrario (genera sin puntuar). Propuesta del subagente: un "modelo replay" registrado con `register_model`, que devuelve nuestras salidas para el prompt exacto que arma lm-eval. Fijar `lm-eval==0.4.13`, `sacrebleu==2.6.0` y `es_core_news_sm`. Probarlo antes en CPU. `[hipótesis: no probado]`
- **Diferencias relevantes en la literatura:**
  - CaRE: error estándar binomial ±4,7 pp a n = 100; GSM8K a n = 200 da 55-64 % "with no significant differences" (SE ~3,5 %); usa t pareado con 3 semillas y bootstrap.
  - Sakurai: IC por bootstrap pareado sobre speedups de NFE, no sobre accuracy.

  `[fuente: 2607.24763 l. 559, 588-589; 2610.31576 Tabla 27, vía subagente]`

## 3. Eficiencia: definiciones, fórmulas y L4

- **Mínimo de Kim y Peng** `[fuente: vía subagente]`:
  - throughput = tokens generados / tiempo de reloj desde el inicio hasta el último token, a nivel sistema (B·Lg);
  - throughput contra B y contra Lg;
  - intensidad aritmética = FLOPs / bytes, contra el punto de equilibrio del roofline;
  - FLOPs por token (Peng Ec. 4);
  - el batch donde se queda sin memoria;
  - solo Kim: latencia separada en prefill y decode.

  Ninguno de los dos dice cuántos warmups ni repeticiones hace. El App. A de Peng es de orden de magnitud: ignora GQA y cuenta elementos, no bytes.
- **Arquitecturas** `[fuente: config.json en caché HF, vía subagente]`:
  - Qwen2.5-7B, Fast-dLLM v2 7B y Dream: 28 capas, d = 3584, 4 cabezas KV, d_ff 18944.
  - Llama-3-8B: 32 capas, d = 4096, 8 cabezas KV, d_ff 14336.
  - LLaDA: 32 capas, d = 4096, MHA (32 cabezas KV), d_ff 12288, vocabulario 126464.
- **Fórmula por forward** (q = tokens de consulta, n = contexto, n_logit, B):
  - FLOPs = 2Bq·n_l·P_l + 4Bq·n·d_q·n_l + 2B·n_logit·d·V, con P_l = 2d·d_q + 2d·d_kv + 3d·d_ff.
  - Bytes = pesos (una vez por forward) + KV leída y escrita + activaciones.

  La fórmula de la auditoría del 31/10 está bien en FLOPs: hay que sacar el término `2·(hd/2)·n`. En bytes, la KV leída es n_ctx − q con caché y 0 en LLaDA/Dream, y se deriva del `role` del forward. `[hipótesis: derivación del subagente]`
- **Hallazgo:** el forward de sub-bloque de Fast-dLLM v2 procesa **los 32 tokens del bloque** (q = 32, no 8) en cada paso `[fuente: fast_dllm_v2.py:145-172, vía subagente]`. Con ~2,3-2,5 tokens por forward cuesta ~197 GFLOP por token generado, contra ~14 del decode AR: unas 13× `[hipótesis: aritmética]`.
- **L4** `[fuente: nvidia.com/en-us/data-center/l4]`: 242 TFLOPS BF16 "with sparsity" (121 denso) y 300 GB/s, así que el punto de equilibrio está en ~403 FLOP/B `[hipótesis]`. Con prompt 200 y salida 256, a batch 1 `[hipótesis: aritmética]`:
  - el decode AR tiene AI ~1, limitado por memoria;
  - el **prefill AR queda por debajo del punto de equilibrio**, limitado por memoria, a diferencia de la A6000 de Kim;
  - el forward de Fast-dLLM v2 tiene AI ~32, limitado por memoria;
  - los forwards de canvas de LLaDA y Dream (~360-370) quedan en el borde, sin resolver sin medir.
- **Procedimientos** `[fuente: vía subagente]`:
  - **tiempo:** sincronizar solo en los bordes o usar `torch.cuda.Event` (notas CUDA de PyTorch); warmup 5 + 10 corridas (2610.19855);
  - **memoria:** `max_memory_allocated` y `max_memory_reserved` (nvidia-smi ve también la caché del allocator);
  - **fracción de GPU:** sumar los kernels del trace de Chrome de `torch.profiler`; en el paper de serving, `key_averages()` duplicó el valor (2608.23807 §IV-C, App. A);
  - **FLOPs:** `FlopCounterMode` (torch 2.9.1) registra SDPA efficient/flash/cudnn pero no `_for_cpu`, lo que explica el 0,749 de la auditoría; en GPU debería servir como control (sin probar);
  - **energía:** NVML, opcional.
- **Lo que falta en el harness:**
  - tiempo de punta a punta (`loop.py:34-46` sincroniza en cada forward y en cada select);
  - batch;
  - memoria pico de dLLMs;
  - dimensiones de arquitectura en el manifest;
  - marca de lectura/escritura de KV.

## 4. Idioma y palabras rotas

- **Auditoría de `broken_words@1`** `[fuente: src/dllm_planners/metrics/broken_words.py, words.py; medido: CPU, subagente]`:
  - **Solo español:** idioma fijo "es".
  - **Diccionario asimétrico:** pyspellchecker tiene 86k entradas en es contra 161k en en. Cubre 53 % (es) contra 99 % (en) de las palabras con Zipf ≥ 4. Le faltan "posiciones" y "fotosíntesis".
  - **Falsos negativos:** el rescate por Zipf ≥ 1,5 deja pasar truncamientos ("económ", 1,62).
  - **Palabras extranjeras como rotas:** marca "dioxide" como rota en vez de extranjera.
  - **Empalmes:** no los detecta.
  - **Puerta incompleta:** solo exige precisión; las 50 etiquetas humanas están vacías y las 200 que hay son de LLM.
- **Léxicos** `[medido: CPU, subagente]`:
  - Hunspell (LibreOffice, vía `spylls`, Python puro) cubre 0,91 (es) contra 0,90 (en) a Zipf ≥ 4: es simétrico. Acepta flexiones raras y rechaza truncamientos, pero falla con enclíticos de imperativo ("explícalo") y préstamos.
  - wordfreq tiene 342k (es) y 321k (en) entradas, datos CC BY-SA 4.0 `[fuente]`.
  - Piso de falsos positivos en texto limpio (prompts paralelos, por 100 palabras): regla actual 0,26 (es) / 0,13 (en); Hunspell + Zipf < 1,5: 0,19 / 0,13.
  - `spylls` sería una dependencia nueva (última versión en 2022).
- **Empalmes:** ITA §4.6 cuenta las palabras fuera del vocabulario de referencia como candidatas y busca un "prefijo de vocabulario + continuación de otra palabra", con la palabra donante entera en el mismo texto. No da longitudes mínimas ni validación humana `[fuente: 2610.16516 §4.6, App. B.1, vía subagente]`.
- **Validación** `[hipótesis: aritmética del subagente]`:
  - **Precisión ±0,10:** n ≈ 62 con p = 0,8.
  - **Recall estratificado:** con ~100 marcadas + 400-800 no marcadas al azar por idioma, el IC queda en ±0,09-0,13.
  - **Acuerdo:** doble etiquetado de 100 palabras por idioma, con porcentaje de acuerdo y kappa de Cohen (κ < 0,60 es inadecuado según McHugh 2012) `[fuente: PMC3900052]`.
- **Fidelidad de idioma (LCB)** `[fuente: 2406.20052 §2.2; compute_metrics.py del repo for-ai/language-confusion]`:
  - procedimiento: fastText `lid.176`; líneas de ≥ 5 palabras; umbral 0,3 (por debajo es "unknown" y cuenta como error);
  - LCB excluyó los prompts de matemática y código;
  - alternativa: GlotLID (Apache-2.0, ~1,7 GB).
- **Gramática:**
  - ParallelBench usa un puntaje binario con language-tool-python `[fuente: 2510.04767 §C]`.
  - language-tool-python necesita Java ≥ 17 y es GPL-3.0 `[fuente: README]`.
  - Propuesta: contar solo GRAMMAR y CONFUSED_WORDS por 100 palabras y comparar solo dentro de cada idioma `[hipótesis]`.

## 5. Preguntas abiertas

- ¿Funciona el modelo replay de lm-eval? Hace falta una prueba en CPU.
- ¿`spylls` anda en Linux? ¿Qué licencia tienen los datos Hunspell es?
- NEWR (2410.18836 §6.2) no se volvió a leer.
- ¿L4 sostiene en la práctica 121 TFLOPS y 300 GB/s?
- Las activaciones de LLaDA y Dream deciden su régimen; hay que medirlas.
- ¿Qué filtro de GSM8K reportan Fast-dLLM v2 y Dream?
