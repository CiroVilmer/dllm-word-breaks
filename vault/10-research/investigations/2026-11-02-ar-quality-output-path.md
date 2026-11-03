---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, ar-baseline, quality, generate, decode-loop, batching, experiment-spec, issue-14]
stage: 2
related: ["[[2026-10-27-ar-baselines-harness]]", "[[2026-10-28-ar-laptop-smoke]]", "[[2026-11-02-comparison-metrics]]", "[[2026-11-02-comparison-models]]", "[[runbook-ar-baselines]]", "[[open-questions]]", "[[ADR-0007-claims-and-evidence]]"]
---

# De dónde salen los outputs de calidad de los baselines AR (comparison experiment, issue #14)

> Pedida por Ciro como evaluación independiente. Un agente de solo lectura leyó el repo (rama `main`, commit 9a5a844) y las fuentes de abajo el 2026-11-02. No se escribió código ni se corrió GPU ni se bajaron pesos. **Ningún humano revisó esta nota.** Etiquetas: `[medido]` solo si lo midió este repo; `[fuente: archivo/§]` solo si lo leyó el agente en la fuente; todo lo demás es `[hipótesis]`.

## 1. Pregunta

Los AR (Qwen2.5-7B-Instruct, par de Fast-dLLM v2 7B y Dream 7B; Llama-3-8B-Instruct, par de LLaDA-8B) deben producir generaciones greedy para MGSM, IFEval/IFEval_es, MMLU-ProX-Lite (0-shot CoT) y FLORES+, y esas mismas salidas alimentan las métricas de idioma. ¿Salen de (A) `generate_greedy` / HF `generate`, (B) el loop propio con `ARAdapter` (celdas `autoregressive`), o (C) un híbrido?

## 2. Fuentes leídas

- lm-evaluation-harness v0.4.13, `lm_eval/models/huggingface.py` (raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/v0.4.13/lm_eval/models/huggingface.py).
- LLaDA, arXiv 2502.09992 (arxiv.org/html/2502.09992): §3.2, App. B.6, B.7.
- Dream: arXiv 2508.15487 (Tabla 1, Tabla 2) y `eval_instruct/eval.sh` en github.com/DreamLM/Dream (main).
- Fast-dLLM v2, 2509.26328: §4 y App. A.4.
- Peng et al. 2510.18480 §4.2; Kim et al. 2510.04146, App. B.
- transformers v4.57.6: `generation/utils.py` y `docs/source/en/llm_tutorial.md`.
- Thinking Machines, "Defeating Nondeterminism in LLM Inference" (thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).
- `Qwen/Qwen2.5-7B-Instruct@a09a3545/generation_config.json` (huggingface.co).
- Del repo: `AGENTS.md`, `ARCHITECTURE.md`, `models/ar.py`, `decoding/loop.py`, `speed/ar.py`, `runs/config.py`, `trace/{sample,io}.py`, `metrics/`, tests de paridad, `specs/comparison_experiment/decisions/01..04`.

No se leyó Kim et al. completo ni otros papers de `literature/` que comparen contra AR; el sondeo fue parcial.

## 3. Práctica general (nivel 1)

- **lm-eval, backend HF, generación.**
  - `generate_until` ordena los requests por longitud de contexto descendente (L1580-1588) y agrupa por `gen_kwargs`. Codifica cada batch con padding **a la izquierda**, valor por defecto `padding_side="left"` (L1068; llamada en L1653), y pasa `attention_mask`. `batch_size` por defecto es 1 (L90). El EOS del tokenizer se agrega a las secuencias de parada (L1638). El `generate` de HF corre con `stopping_criteria` por strings (L1174) y `use_cache=True` (L1181). Después se recorta el texto en el stop (L1700) `[fuente: huggingface.py v0.4.13, L90, 1068, 1153-1181, 1580-1700]`.
  - Greedy: con `temperature` 0 y sin `do_sample`, pone `do_sample=False` (L1160-1168) `[fuente: ídem]`. No pasa `use_model_defaults=False` ni una `GenerationConfig` completa.
  - Qwen2.5-7B-Instruct trae `repetition_penalty: 1.05`, `top_k: 20`, `top_p: 0.8` y `temperature: 0.7` en su `generation_config.json` `[fuente: generation_config.json @ a09a3545]`. `[hipótesis]` El greedy de lm-eval sobre ese modelo hereda `repetition_penalty` 1.05, porque `model.generation_config` es la base y lm-eval solo toca `do_sample`/`temperature`. No se corrió. Nuestro harness lo desactiva a propósito (`harness_generation_config`, `use_model_defaults=False`) `[medido: tests/oracle/test_ar_tiny_parity.py::test_ar_generation_config_leak, CPU, modelo tiny]`. Entonces nuestro AR no es lm-eval-idéntico, y eso hay que decirlo.
- **LLaDA (2502.09992).** Tabla 2 marca con ∗ a LLaMA3 8B y LLaDA 8B ("evaluated under the same protocol", App. B.6). §3.2 dice que re-evaluaron a LLaMA en su implementación. App. B.6: para el modelo instruct usaron una librería interna, porque lm-eval "shows greater deviation from the LLaMA3 results reported by Yang et al." `[fuente: §3.2, B.6]`. El análisis de velocidad (B.7) corre en A100-80GB, batch 1, bf16, LLaMA3 con y sin KV cache `[fuente: B.7]`. La calidad AR se obtuvo con el mismo pipeline de generación del autor, no con un loop especial.
- **Dream (2508.15487 y repo).** Tabla 1: Qwen2.5 7B∗ y LLaMA3 8B "evaluated under the same protocol". `eval_instruct/eval.sh` usa lm-eval con un modelo propio `diffllm`, `--batch_size 1`, `--apply_chat_template`, T 0.1, top-p 0.9 `[fuente: Tabla 1 caption; eval.sh]`. La Tabla 2 (post-SFT) no lleva esa marca en el texto leído. No se encontró el protocolo del AR de ese cuadro.
- **Fast-dLLM v2 (2509.26328).** App. A.4: evaluación greedy, 0-shot, todas las tareas no-código con LM-Eval harness; los baselines se evalúan en la misma tabla `[fuente: A.4, §4]`. El texto no aclara cómo se corrió Qwen2.5 ni con qué batch.
- **Peng et al. 2510.18480 §4.2.** Todo en HF Transformers, SDPA, FP16, una A800. Para velocidad **fuerzan el largo** de AR y de block-diffusion "even after an `<eos>`" `[fuente: §4.2.1-4.2.2]`. Es decir, el protocolo de timing ya difiere del de calidad en la literatura. Lo leído de Peng es de eficiencia, no de calidad de AR.
- **Kim et al. 2510.04146.** El Apéndice B leído reporta calidad solo para DLM (GSM8K 4-shot, HumanEval) con distintos bloques y pasos. No hay calidad de ARM `[fuente: App. B, Tablas 2-3]`.
- **Lectura de conjunto.** Todos los papers leídos usan para el AR el mismo pipeline de generación (lm-eval o interno) que para el dLLM, y ninguno describe un loop de decodificación AR a medida. `[hipótesis]` Para calidad, lo que importa es que el greedy sea correcto y que prompt y stop sean iguales. El camino de código en sí no importa.
- **Batching y numérica.**
  - HF documenta left-padding como requisito para `generate` por lotes `[fuente: llm_tutorial.md, "Padding side"]`, y `generate` arma `position_ids` desde el `attention_mask` (`position_ids = attention_mask.cumsum(-1) - 1`, `utils.py` L604-606) `[fuente: transformers v4.57.6]`.
  - Thinking Machines sostiene que los kernels no son batch-invariantes: el resultado de un elemento depende del tamaño del batch, y esto es la causa principal de la no-determinación de los endpoints `[fuente: sección "Batch invariance"]`. Su demostración usa Qwen3-235B en vLLM a temperatura 0 (80 salidas distintas de 1000). `[hipótesis]` En nuestro caso, el greedy batcheado con padding en bf16 puede diferir del batch 1 en empates cercanos. Ninguna fuente leída mide esa tasa para Qwen2.5-7B/Llama-3-8B sobre HF.

## 4. Nuestro caso (nivel 2)

**Qué existe hoy.**
- `generate_greedy` (`models/ar.py`) hace batch 1 y devuelve ids. Solo `speed/ar.py` usa `generate` batcheado, con left-pad, y no guarda outputs ni trazas `[fuente: código]`.
- La ruta del loop está completa: `ARAdapter` con prefill `logits_to_keep=1` y un forward por token con `DynamicCache`. Hay celdas `autoregressive` en el bench, resumibles por muestra, que escriben `manifest.json`, `steps.jsonl` y `result.json` por muestra. `result.json` trae `output_ids`, `output_text`, `prompt_ids` y los tokens con `char_span` `[fuente: bench/execute.py; trace/sample.py L95-120]`.
- Los scorers solo leen `result.json`: `metrics/words.py` usa `char_span` y `output_text`, sin tokenizer `[fuente: words.py L20-21]`.
- `build_result` exige que toda posición de salida tenga un registro de revelado (`reveal_fwd`, `reveal_group`, `conf`; `sample.py` L88-90). Un camino `generate` necesita sintetizar esos pasos o un escritor distinto.

**Evidencia de paridad.**
- `tests/oracle/test_ar_tiny_parity.py`: modelos tiny aleatorios en CPU, con y sin stop. Prueba lógica de loop y cache, no numérica bf16.
- `tests/gpu/test_parity_ar_gpu.py`: 3 prompts x 64 tokens por modelo; solo Qwen3-0.6B y Qwen2.5-1.5B-Instruct; RTX 4050 laptop, bf16; 3 funciones pasaron `[medido: vault/30-experiments/2026-10-28-ar-laptop-smoke.md, 190,61 s, no revisado por humano]`.
- **No verificado:** 7B y 8B en bf16, la L4, secuencias de 256-1280 tokens, prompts reales de benchmark en es y en. Qwen2.5-7B y Llama-3-8B nunca corrieron. La prueba de 64 tokens no ejercita la acumulación de ruido numérico de salidas largas.
- No existe ninguna medición de batch vs batch-1 sobre salidas de calidad. `speed/ar.py` solo mide velocidad (batch 1 a 8 con Qwen3-0.6B: x6,9 en tok/s, p50 casi plano `[medido: runs/speed, laptop, n = 10 prompts]`).

**Prompt, stop y recorte.**
- Rutas del registro: Qwen2.5-7B con `prompt: dllm-ids` en ambos pares (stop `[151645]` para Fast-dLLM v2, `[151645, 151643]` para Dream); Llama-3 con `own-template` y stop `[128009, 128001]` (`configs/models.yaml`). `prompt_encoder` renderiza con el tokenizer del dLLM y sus kwargs, de modo que el AR lee los mismos ids `[fuente: runs/config.py L200-224]`.
- El loop recorta tras el primer stop, inclusive (`StopPolicy.truncate`), que es la regla de `02-metrics.md` §1.1. Con `generate`, la fila terminada queda rellenada con `pad` (en Qwen el pad es 151643, que es stop del par Dream), así que habría que recortar igual en post-proceso.

**Qué necesitan las métricas de cada salida AR.** Ids de salida y texto (calidad, idioma, palabras rotas, palabras por ítem, fertilidad E0, FLOPs por token con `q_tokens`/`n_ctx`). El NFE de un AR es trivial (n tokens + 1 prefill). No hacen falta `conf`, entropía ni top-k por paso; el co-reveal de un AR es cero por construcción (`AGENTS.md`). `[hipótesis]` Un escritor mínimo de traza sirve a todas las métricas de `02-metrics.md`.

**Costo en una L4.** Conteo de ítems por modelo AR `[derivado de 02/04]`: MGSM 250x2 + IFEval 541x2 + MMLU-ProX-Lite 588x2 + FLORES 1012x2 direcciones = 4782 generaciones (~9,6 k para los dos AR, ~14,3 k contando Qwen dos veces).
- `[hipótesis: aritmética del agente, sin medir]` Cota de bandwidth: 15,2 GB de pesos / 300 GB/s = ~51 ms por token, o sea <= ~20 tok/s en batch 1. Con largos medios supuestos (MGSM 200, IFEval 350, MMLU CoT 300, FLORES 50 tokens) salen ~0,93 M tokens por modelo, o sea ~17 h por modelo a 15 tok/s: ~34 h para dos AR en batch 1, un 12-13 % del presupuesto de 260-280 L4-horas `[hipótesis]`.
- Batch 8 con `generate` podría dar un factor 3-6 (en Qwen3-0.6B en la laptop fue x6,9 `[medido]`, pero en otro régimen), menos lo que se pierde esperando al más largo del batch. El ahorro neto sería del orden de 12-25 h, un 5-9 % del presupuesto `[hipótesis]`. El overhead del loop (softmax fp32 sobre 152 k, top-k, entropía, `synchronize` por paso, escritura de `steps.jsonl`) no está medido para 7B; en 0,6B del smoke el wall de 64 tokens fue 3,47 s, pero esa cifra "no es una medición de velocidad" `[fuente: nota del smoke]`.
- **Duplicado sin resolver:** las celdas AR llevan un `pairs_with` único. `[hipótesis]` Qwen2.5-7B correría dos veces con los mismos ids de prompt (Fast-dLLM v2 y Dream comparten template, hash 44d5f08f3f en la nota 2026-10-27), con stop sets casi iguales. Eso sería ~17 h tiradas en el loop batch 1. Esto pesa más que la diferencia loop vs `generate`.

**Protocolo de timing (Q2.7).** HF `generate` es el baseline primario de tiempo y el loop en modo timing es el chequeo (`01`, Q2.7). El modo timing sin sync/traza (`timed=False`) **no está construido** (`ARCHITECTURE.md`, "speed/"). Peng ya separa timing (largo forzado) de calidad (para en EOS), así que compartir camino entre calidad y timing no es práctica estándar `[fuente: Peng §4.2.2]`.

**Reproducibilidad.** El loop corre bajo `manifest` con SHA, dirty, config efectiva, `decoding_record` y estado de `attn_implementation`; es resumible por muestra. `generate` batcheado necesita un escritor de manifest con batch, `padding_side`, orden de los ítems y bucket, y su propia semántica de reanudación.

## 5. Opciones

| | A: HF `generate` (batcheado) | B: loop propio, batch 1 | C: híbrido |
|---|---|---|---|
| Costo de construir | Medio: runner nuevo, escritor de manifest y result.json (traza mínima sintética), reanudación, tests; el left-pad ya existe en `speed/ar.py` | Ninguno de código: la celda `autoregressive` existe. Falta el gate de paridad 7B/8B | B para calidad; `generate` ya existe para timing |
| Costo de correr (L4) | Menor: ahorro de ~5-9 % del presupuesto `[hipótesis]` | Mayor: ~34-50 h entre los dos AR `[hipótesis]` | Igual que B + ~1-3 h de chequeos |
| Paridad con dLLM | Más débil: batch/padding cambian la numérica; la paridad batcheada no está probada | Igual regla de stop, prompt y manifest que los dLLM, también batch 1 | Como B |
| Riesgo | Greedy distinto según el batch (hipótesis, sin medir para estos modelos) | Overhead del loop; 17 h duplicadas de Qwen | Dos caminos que documentar |
| Cierra con Q2.7 | Sí, pero mezcla calidad y timing | Calidad aparte del timing | Sí |

## 6. Recomendación (condicional, no revisada)

**C con B como camino de calidad:** outputs de calidad por el loop propio a batch 1 (celdas `autoregressive`), y HF `generate` solo para timing, como ya decidió Q2.7. Razones: un solo escritor, mismo prompt/stop/recorte/manifest que los dLLM, reanudación ya construida, sin construir nada, y el ahorro del batcheo es del orden de 5-9 % del presupuesto (hipótesis). Condiciones:
1. **Gate de paridad 7B/8B antes de lanzar:** loop vs `generate_greedy` (batch 1, bf16, L4) sobre >= 50 ítems reales de cada benchmark en es y en, con los caps de `04-benchmarks.md`. Reportar tasa de ítems token-idénticos y, en los distintos, el primer índice de divergencia y el cambio de score. Lo corre un humano (GPU).
2. **Resolver el duplicado de Qwen2.5-7B** (una corrida con el stop set unión, reusada por ambos pares, o aceptar el costo). Pesa más que A vs B.
3. **Piloto de costo:** medir tok/s del loop en AR 7B en la L4. Si el loop es >= 1,3x más lento que `generate` batch 1, o si el costo de los dos AR supera ~10 % del presupuesto, pasar a A con escritor mínimo de traza, y antes medir la divergencia batcheado vs batch 1 sobre los mismos ítems.

**Qué lo refutaría:** (a) el gate muestra divergencia material (cambia el score) entre loop y `generate`; entonces timing y calidad no miden el mismo modelo y hay que elegir un camino único; (b) el piloto muestra que el overhead del loop hace inviable el presupuesto; (c) batch 8 de `generate` resulta token-idéntico a batch 1 en el gate (entonces A pierde su único riesgo y gana por costo).

## 7. Preguntas abiertas (a `open-questions.md`, vía Ciro)

- ¿Cuántas generaciones del AR divergen entre loop y `generate` en 7B/8B, bf16, L4? Sin medir.
- ¿El greedy batcheado con left-pad en HF difiere del batch 1 en estos modelos, y cuánto cambia el score?
- ¿Las celdas AR pueden compartir salidas entre pares (Qwen2.5-7B)? ¿Los ids de prompt son realmente idénticos en Fast-dLLM v2 y Dream (solo hay un hash de template como evidencia)?
- ¿Cómo comparar con números publicados si lm-eval hereda `repetition_penalty` 1.05 de Qwen? (hipótesis, sin correr)
- ¿Cuántos tokens por ítem y qué tok/s en la L4 real? Todo número de costo de acá es aritmética.

*Sin revisión humana: ninguna conclusión de esta nota fue revisada por una persona del equipo.*
