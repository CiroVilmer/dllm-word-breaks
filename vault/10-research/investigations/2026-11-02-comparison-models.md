---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-25
author: ciro
written_by: claude-code
tags: [research, models, experiment-spec, issue-14, nemotron, sdar, llada, dream, fast-dllm-v2, ar-baseline]
stage: both
related: ["[[2026-10-31-experiment-spec-research]]", "[[2026-10-31-dllm-candidates-for-harness]]", "[[2026-11-02-comparison-metrics]]", "[[ADR-0008-model-set]]", "[[models-comparison]]", "[[sdar]]", "[[llada-8b]]", "[[dream-7b]]", "[[fast-dllm-v2]]"]
---

# Modelos y baselines del experimento de comparación (punto 3 del spec del issue #14)

> Tres subagentes de solo lectura (Opus, esfuerzo medio) investigaron el 2026-11-02:
> 1. los puntos de uso y el decodificado;
> 2. SDAR y otros candidatos;
> 3. Nemotron-Labs-Diffusion.
>
> No se descargaron pesos. `[medido]` = pruebas chicas en CPU de un subagente (config en meta, tokenizer, modelo diminuto con pesos aleatorios), no experimentos del proyecto. **Ningún humano revisó esta nota.** Las decisiones van a `specs/comparison_experiment/decisions/03-models.md`.

## 1. Punto de uso y decodificado por modelo

**Fast-dLLM v2 (1.5B / 7B).** `[fuente: HF modeling.py L653-666, L810-812; card L85-91; paper 2509.26328 §4 L304, Fig. 4, App. A.4; vía subagente]`
- El `generate()` remoto usa por defecto threshold = 1 con `>` estricto y argmax forzado, o sea un token por paso.
- La card y el README usan threshold 0,9.
- El paper reporta calidad con threshold 1 y elige 0,9 para velocidad (2,6×; 39,1 → 101,7 tok/s en GSM8K, A100).
- No hay fuente para 0,95.
- La caché de sub-bloque no cambia la accuracy (Fig. 6a). Nuestro harness sin esa caché reproduce calidad y NFE; solo cambia el tiempo.
- Corta temprano en `<|im_end|>`.
- `eval_script.sh` usa threshold 1 en gsm8k, math e ifeval, y 0,9 por defecto en mmlu y gpqa: es inconsistente con el paper.

**LLaDA-8B-Instruct.** `[fuente: paper 2502.09992 L1546, L1616, L1621, L1734; EVAL.md; chat.py L32; generate.py L261; Fast-dLLM v1 v1/llada/eval_gsm8k.sh, generate.py L337; vía subagente]`
- Los resultados del paper son con difusión pura, steps = largo y supresión de la confianza de EOS solo en algunas tareas.
- El bloque 32 semi-AR está documentado: GSM8K 77,5 contra 69,4 con difusión pura (Tabla 8).
- `chat.py` usa steps 128, gen 128, bloque 32, greedy, low-confidence y **sin** supresión de EOS.
- Lo rápido de Fast-dLLM v1 es threshold 0,9 con bloque 32 (sin caché: "+Parallel").
- **Nuestro piloto prende la supresión de EOS con bloque 32, combinación que no está documentada** (`models/llada.py` L51).
- Jazbec et al.: las heurísticas de confianza "degrade significantly" fuera del régimen semi-AR (2512.09106 L107, Fig. 10).

**Dream-v0-Instruct-7B.** `[fuente: eval_instruct/eval.sh; README L82-86; issue #56 y #84 de DreamLM/Dream; vía subagente]`
- Receta oficial de evaluación: `alg=entropy`, T 0,1, top_p 0,9, steps = max_new_tokens.
- **Con T = 0 y `entropy`, GSM8K cae de 81,80 a 34,95** (#56). Según el mantenedor, el modelo genera primero los EOS y el padding.
- Contexto: 2048 tokens en total.
- No tiene bloques.
- Fast-dLLM v1 solo documenta Dream-Base.
- `threshold` no acepta el puntaje de entropía; solo funciona `top-k-schedule`.

**Qwen3-0.6B MDLM.** La card usa bloque 64, steps 256 y T 0. El eval usa bloque 256. Nuestro piloto usa 32, que no está documentado `[fuente: card; examples/a2d/mdlm/eval.sh; vía subagente]`.

## 2. Pares AR

- **Llama-3 contra Llama-3.1.** La card de Llama 3 dice "Intended … in English" y deja "Use in languages other than English" fuera de alcance. La de **Llama 3.1 lista el español** entre sus 8 idiomas `[fuente: MODEL_CARD de Meta, vía subagente]`. Peng et al. y 2610.19855 usan LLaMA-3.1-8B-Instruct; el paper de LLaDA usa LLaMA 3 `[fuente]`. Para medir una brecha español-inglés, un AR solo inglés la exageraría `[hipótesis]`.
- **Fast-dLLM v2:** sale de Qwen2.5-Instruct; el par es correcto. El control Nemo-FT no está publicado.
- **Dream:** se mantiene Qwen2.5-7B-Instruct (el paper compara contra Qwen2.5 7B con SFT+RL).

## 3. Nemotron-Labs-Diffusion 8B

`[fuente/medido: vía subagente]`
- **Repo y revisión:** `nvidia/Nemotron-Labs-Diffusion-8B` (chat), revisión `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc`.
- **Tamaño:** 16,98 GB bf16, más un LoRA de 0,14 GB. El 3B pesa 7,66 GB.
- **Licencia** (NVIDIA Nemotron Open Model License, 15/12/2025): uso comercial e investigación permitidos. Las condiciones aplican solo al redistribuir. Investigar, publicar y tener un repo privado está bien.
- **Corre con transformers 4.57.6** `[medido: CPU, config en meta sin claves faltantes; tokenizer; `ar_generate` y `generate` en un modelo diminuto con pesos aleatorios]`. El código remoto tiene compatibilidad con la 4.x. Esto **corrige** la nota del 31/10, que pedía ≥ 5.0.
- **Costura para el planner:**
  - los logits por paso salen de L477-481;
  - la elección de posiciones va en `_get_transfer_index` (L835-862);
  - la posición 0 de cada bloque la fija el modo AR, así que el planner elige 31 de 32;
  - `ar_generate` es greedy estándar con `DynamicCache`;
  - `ar_generate` deja `diffusion_lm=False` sin restaurarlo.
- **Batch:** sin máscara de atención; los batches tienen que ser de prompts de igual largo.
- **Español:** sin afirmaciones. Parte de Ministral3-8B; la mezcla de idiomas no se reporta.
- **Reportado por NVIDIA (Tabla 5):** modo AR 63,61 contra difusión 63,18 a 2,57 tokens por forward.
- **Margen para planners:** el threshold de confianza llega a ~3 tokens por forward contra un techo de 7,60 (11,26 en la categoría "multilingual"). El paper mismo dice que hay margen para samplers mejores (§4, Tabla 4).

**Actualización 2026-11-25** (Claude Code; detalle y fuentes en [[2026-11-25-nemotron-next-steps]] §3; sin revisión humana):
- **Revisiones y tamaños:** el 8B sigue en `16c67f05…` y el 3B está en `0d51902d…`. Sumando los `.safetensors` (con el LoRA) dan 17,12 GB y 7,76 GB `[fuente: API de HF, vía subagente]`. Existen además `-3B-Base`, `-8B-Base`, `-14B`, `-14B-Base` y `-VLM-8B`. Ninguno es gated.
- **transformers:** la card y `config.json` piden `>=5.0.0`. Los imports de primer nivel del código remoto resuelven en 4.57.6 `[medido: chequeo de imports, 2026-11-25]`. La carga con pesos reales no se probó. El «corre con 4.57.6» de arriba vale para el modelo diminuto con pesos aleatorios.
- **Decodificación** `[fuente: modeling L380-529, L835-861, leído con números de línea]`:
  - sin sub-bloques: el planner ve las 31 máscaras del bloque;
  - umbral `conf ≥ τ` con top-1 forzado;
  - la posición 0 la fija el pase causal que cierra el bloque anterior;
  - un forward de commit por bloque, contado en `nfe`.
- **Español:** el paper no dice nada. Sus fuentes de datos (Nemotron Nano 2 y Nemotron 3 Super) sí incluyen español; el subconjunto que se usó no está dicho `[fuente: 2508.14444 §2; 2604.12374 §3.1.1]`.
- **Receta:** 1 T tokens solo AR, después 300 B con pérdida conjunta AR más difusión (α = 0,3) y un SFT de 45 B `[fuente: 2607.05722 §5.1-5.2]`. Nota del paper: [[nemotron-labs-diffusion-paper]].

## 4. SDAR

`[fuente: modeling_sdar.py de JetLM/SDAR-8B-Chat @ac4528d2 L46, L49, L83-93, L276-289, L736; JetAstra/SDAR generate.py; paper §5.1-5.2; vía subagente]`
- **No carga en 4.57.6:** importa `LossKwargs`, que no existe en esa versión, e importa el RMSNorm de flash-attn sin `try`. flash-attn 2.8.3 no tiene wheel para torch 2.9.1.
- **Solución:** una copia parcheada, que cambie a SDPA, al RMSNorm de torch y a `TransformersKwargs`. La paridad numérica no está verificada.
- **Uso en la literatura:** 6 papers locales lo corren, casi siempre 8B con bloque 32.
- **Par AR:** Qwen3-8B sin thinking. Es la misma inicialización con otro post-entrenamiento; el AR-Chat del paper no está publicado.
- **Ojo:** 1.7B y 4B son sensibles al tamaño de bloque.

## 5. Otros

- **LLaDA-1.5:** misma arquitectura y tokenizer que LLaDA-8B-Instruct, con VRPO encima. Sirve solo como chequeo de robustez del ranking de planners.
- **LLaDA2.x-mini:** ~32,5 GB, no entra en bf16, aunque 6 papers lo usan.
- **DiffusionGemma:** ~52 GB.
- **DreamReasoner-8B:** 1 paper; guardado con transformers 5.7.
- **dParallel:** un modelo destilado a pocos pasos; responde otra pregunta.

## 6. Puntos de velocidad sin un token por paso (sesión del spec, 2026-11-02)

> Dos subagentes de solo lectura (`paper-researcher`), 2026-11-02. Sin revisión humana. Lo que vino por WebFetch pasa por un resumidor: es `[fuente]` de segunda mano hasta chequearlo en el PDF o el código. Decisiones que salieron de acá: `specs/comparison_experiment/decisions/01` (Q2.2) y `03` §2.

### LLaDA-8B-Instruct y Dream-v0-Instruct-7B en full diffusion

- **Corren siempre todos los pasos.** Ni el `generate()` oficial de LLaDA ni `_sample` de Dream cortan en el EOS, así que los forwards por ítem son largo / tokens por paso, iguales en es y en `[fuente: código oficial vía WebFetch, sin números de línea]`. Nuestro harness hace lo mismo `[fuente: runs/profiles.py:303,315,329, early_exit=False; decoding/stop.py:32-38, leído en la sesión]`. Por eso Q2.2 queda decidida solo para los modelos con umbral.
- **No hay regla adaptativa de los autores con resultados en full diffusion.** Fast-dLLM v1 trae `threshold` y `factor` para LLaDA (con bloques) y un `confidence_threshold` para Dream, sin números reportados `[fuente vía WebFetch]`. Jazbec et al. (2512.09106, App. J, Tablas 2 y 4) reportan que el umbral de Fast-dLLM colapsa fuera de bloques: 38,7 % en GSM8K con bloque 256, contra 79,7 % con bloque 32 `[fuente vía WebFetch]`.
- **No hay calidad publicada del modelo Instruct a 2 o 4 tokens por paso en full diffusion.**
  - La Fig. 5 de LLaDA es del modelo Base; el subagente no pudo leer sus valores.
  - Lo más cercano es Kim et al. (2510.04146), Tabla 3: LLaDA con bloque 32 (no full diffusion), Lg 128, GSM8K 4-shot, 73,6 con 128 pasos y 70,6 con 64 `[fuente: Tabla 3, leída con pdftotext en la sesión]`.
  - Que 2 tokens por paso conserve la calidad del Instruct en full diffusion es `[hipótesis]`; lo mide el piloto.
- **Dream:** `eval_instruct/eval.sh` usa `diffusion_steps = max_new_tokens`, T 0,1, top-p 0,9, `alg=entropy`, sin top-k `[fuente vía WebFetch]`. El top-k 50 y las 2 semillas de nuestra config no tienen fuente de los autores.

### Fast-dLLM v2 7B y Nemotron-Labs-Diffusion-8B

- **Fast-dLLM v2, Fig. 4 (GSM8K, barrido de umbral)** `[fuente: 2509.26328 §4.2, Fig. 4, leída en el PDF]`.
  - Throughput: 152,8 / 138,2 / 127,2 / 114,7 / 101,7 / 39,1 tok/s para τ = 0,5 / 0,6 / 0,7 / 0,8 / 0,9 / 1,0.
  - Etiquetas 4,06 / 3,66 / 3,36 / 3,00 / 2,64 / 1,00. Que sean tokens por paso es `[hipótesis]`: la leyenda no lo dice.
  - Exactitud leída del gráfico, aproximada: ≈ 65 / 71 / 75,5 / 78 / 80,5 / 81.
  - La figura no dice modelo ni GPU.
  - Los autores eligen τ = 0,9. Los puntajes de su Tabla 1 usan umbral 1 (§4.1, App. A.4), así que no se comparan directo con nuestro τ = 0,9.
- **Nemotron:** el paper no da exactitud por umbral para el modelo de texto. La Tabla 5 reporta el modo difusión con 2,57 tokens por forward y 63,18 de promedio, contra 63,61 del modo AR, sin decir el umbral `[fuente: 2607.05722 Tabla 5, leída en el PDF por el subagente]`.
- **Decisión de Ciro (2026-11-02):** los dos corren solo con τ = 0,9, sin segundo punto. Ver `decisions/03` §2.
