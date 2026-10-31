---
type: research
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [research, models, sdar, nemotron, llada, block-diffusion]
stage: both
related: ["[[ADR-0008-model-set]]", "[[models-comparison]]", "[[sdar]]", "[[llada-moe-7b-a1b]]", "[[llada-8b]]", "[[dream-7b]]", "[[fast-dllm-v2]]", "[[2026-10-31-harness-cost-metrics-audit]]", "[[open-questions]]"]
---

# Qué otros dLLMs conviene agregar al harness

> La hizo un subagente de solo lectura el 2026-10-31; el controlador agregó la lectura del `config.json` y la model card de Nemotron. **No se descargaron pesos. Sin revisión humana.** Los tamaños en GB son parámetros × 2 bytes (bf16), aritmética, no medidos.

## Conteo de menciones en los 84 PDFs locales `[medido: grep sobre literature/pdfs, aproximado]`

Cuenta menciones (incluye trabajo relacionado; cortado en la última sección "References"; regex gruesas, puede contar doble). "Papers" = cuántos PDFs lo nombran.

| Modelo / familia | Menciones | Papers |
|---|---|---|
| LLaDA-8B (cualquier variante) | ~1570 | 64 |
| Dream-7B | ~1100 | 56 |
| LLaDA-1.5 | 484 | 16 |
| SDAR (8B el más citado) | 325 | 12 |
| LLaDA 2.x | 223 | 14 |
| Fast-dLLM v2 | 89 | 10 |
| DiffusionGemma 26B-A4B | 175 | 6 |
| Nemotron-Labs-Diffusion | 69 | 4 |
| LLaDA-MoE | 21 | 2 |
| DiffuCoder / Dream-Coder | 22 / 15 | 6 / 3 |

Único paper local con experimento multilingüe de difusión: Fayyaz et al. 2610.25835, con DiffusionGemma-26B-A4B-it y DreamReasoner-8B. `[fuente: 2610.25835 §2, §5, App. D, vía el subagente]`

## Dos familias de dLLM (lo que importa para los planners)

| Familia | Cómo decodifica | Qué decide el planner | Modelos |
|---|---|---|---|
| Canvas completo | Reserva las L posiciones enmascaradas y elige en cualquier orden | Entre todas las posiciones | LLaDA-8B (ya está), Dream-7B (ya está), LLaDA-1.5 |
| Bloques (semi-AR) | Avanza por bloques de 4-32 tokens con difusión adentro y caché KV entre bloques | Solo dentro del bloque | Fast-dLLM v2 (ya está), SDAR, Nemotron-Diffusion, DreamReasoner |

## Candidatos

| Candidato | Params | Licencia | bf16 | ¿Entra en 24 GB? | Tokenizer / mask id | Notas | Par AR |
|---|---|---|---|---|---|---|---|
| **SDAR** (`JetLM/SDAR-1.7B-Chat`, `-4B-Chat`, `-8B-Chat`, variantes `-b8..b64`) | 2.03 / 4.41 / 8.19B | Apache-2.0 | 4.1 / 8.8 / 16.4 GB | Sí (1.7B también cerca de 6 GB) | Qwen2/3, vocab 151936, mask 151669 | Código remoto con `import flash_attn` obligatorio (`modeling_sdar.py` L49 según [[sdar]]); bloque 4 por defecto; tamaño de bloque no está en `config.json`; "greedy" del autor = `top_k=1` | Qwen3 del mismo tamaño (convertido desde Qwen3-Base) |
| **Nemotron-Labs-Diffusion** (`nvidia/Nemotron-Labs-Diffusion-3B/-8B/-14B`) | 3.83 / 8.49 / 13.5B | NVIDIA Nemotron Open Model License (no leída) | 7.7 / 17.0 / 27.0 GB | 3B y 8B sí; 14B no | vocab 131072, mask 100, EOS 11 | Ver abajo | Los mismos pesos en modo AR |
| **LLaDA-1.5** (`GSAI-ML/LLaDA-1.5`) | 8.02B | MIT | 16.0 GB | Sí | igual que LLaDA-8B | `config.json` idéntico a LLaDA-8B-Instruct (diff del subagente): una línea en el registro | Llama-3-8B-Instruct |
| DreamReasoner-8B (`Dream-org/DreamReasoner-8B`) | 8.19B | Apache-2.0 | 16.4 GB | Sí | vocab 151936, mask 151669, bloque 32 | README vacío; guardado con transformers 5.7 | desconocido |

### Nemotron-Labs-Diffusion-8B `[fuente: config.json y model card en HF, leídos 2026-10-31]`

- Transformer denso: 34 capas, hidden 4096, MLP 14336, 32 cabezas de atención / 8 KV (GQA), head dim 128, RoPE yarn (factor 16), `max_position_embeddings` 262144.
- `dlm_paradigm: bidirectional`, `block_size: 32`: difusión por bloques, bidireccional dentro del bloque.
- Tres modos con los mismos pesos, cambiando el patrón de atención: `ar_generate` (AR), `generate` (difusión por bloques, `threshold=0.9` en el ejemplo) y `linear_spec_generate` (auto-especulación: borrador por difusión, verificación AR, caché KV compartido; LoRA opcional).
- Requiere `transformers>=5.0.0` y `trust_remote_code=True`. Nosotros fijamos `transformers==4.57.6`: conflicto a resolver (entorno aparte o probar si carga en 4.57).
- Base: el subagente leyó en el paper (§2.3) que parte de Ministral3-8B, cuya card lista `es`. La card de Nemotron no dice base ni idiomas. `[fuente: paper vía subagente; sin cotejar]`
- Hook para planners: cada paso llama `self(x_block, past_key_values=...).logits` y luego `_get_transfer_index` elige posiciones (`modeling_nemotron_labs_diffusion.py` ~L380-535, 835-864 según el subagente). Encaja con nuestra costura `StepView -> Planner.select`. `[fuente: código remoto vía subagente]`

## Recomendación de esta sesión (no decidida)

1. **SDAR-8B-Chat** (+1.7B para desarrollo): par natural con nuestros Qwen3 AR, eje de tamaño de bloque, el más citado de los que faltan.
2. **Nemotron-Diffusion-8B** (+3B): el más reciente, AR con los mismos pesos (quita el confusor "otro modelo AR") y auto-especulación como baseline AR fuerte; tokenizer distinto (otra fertilidad en español).
3. LLaDA-1.5: casi gratis de integrar; chequeo de robustez del ranking.

El humano dijo (2026-10-31) que quiere "agregar uno o los dos modelos" (SDAR y/o Nemotron). Todas las descargas superan 2 GB: preguntar antes.

## Descartados

LLaDA2.0/2.1-mini (32.5 GB, no entra; 2.1 re-enmascara y rompe el supuesto de commit irreversible), DiffusionGemma (~52 GB, ruido uniforme), dQwen3.5 (solo base, backbone híbrido), LLaDA-MoE (2 papers; opcional en [[ADR-0008-model-set]]), modelos de código y multimodales, modelos cerrados (Mercury, Gemini Diffusion, Seed Diffusion), modelos académicos chicos (MDLM, SEDD, BD3-LM).

## Preguntas abiertas

- Términos de la licencia NVIDIA Nemotron Open Model License.
- ¿Nemotron carga con transformers 4.57.6? ¿`ar_generate` es comparable con nuestro `ARAdapter` (stop ids, camino de tiempo)?
- Ningún candidato tiene calidad en español medida. Fertilidad en español del vocab de Nemotron (131k) vs Qwen (152k): chequeo barato, solo tokenizer.
- SDAR-8B: revisión, mask id (no está en el config) y tokenizer sin leer; `flash_attn` en Windows/laptop.
- El conteo no distingue "evaluado en una tabla" de "mencionado".
