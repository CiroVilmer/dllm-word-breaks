---
type: log
status: draft
created: 2026-10-20
updated: 2026-10-20
author: ciro
written_by: claude-code
tags: [log, harness, parity, qwen3-mdlm, fp16, eos, block-size]
stage: 1
branch: "cv/feat-qwen3-mdlm-adapter"
prompt: ""
related: ["[[qwen3-0.6b-mdlm]]", "[[2026-10-20-ciro-qwen3-mdlm-gpu-parity]]", "[[open-questions]]", "[[H-001-co-reveal-broken-words]]", "[[fast-dllm-v2]]", "[[nfe]]"]
---

# 2026-10-20 Qwen3-0.6B MDLM: decodificación por bloques, exploración y paridad en GPU

> Conclusiones sin revisión humana. Las corridas en GPU las hizo Ciro en su PC; el texto lo redactó un agente a partir de lo que Ciro reportó, sin volver a correr nada. Nada de esto alimenta el paper todavía. Sigue a [[2026-10-20-ciro-qwen3-mdlm-gpu-parity]] (sesión anterior, bloque único).

## Objetivo de la sesión

Entender por qué [[qwen3-0.6b-mdlm]] da respuestas de chat cortísimas con un bloque único, probar las recetas de decodificación de los autores y verificar en GPU que el harness reproduce el `MDLMSampler` oficial también con bloques semi-autorregresivos.

## Qué se hizo

- Setup de todo lo medido: RTX 2060, fp16, greedy, Windows, modelo `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1` @ `c8d24a3f`. Sampler: la copia textual de `MDLMSampler` de dLLM @ `ca17675` (`tests/support/official_mdlm.py`) o nuestro harness, que tiene paridad en GPU con esa copia (abajo).
- Lectura de las recetas de los autores (citadas en la tabla de §6 de [[qwen3-0.6b-mdlm]] y en el docstring de `scripts/explore_qwen3_mdlm.py`, commit `2115b4c`):
  - `examples/a2d/mdlm/chat.py`: `steps=128`, `max_new_tokens=128`, `block_size=32`, sin system prompt. [fuente: `examples/a2d/mdlm/chat.py`, defaults de `SamplerConfig`]
  - Model card: `steps=256`, `max_new_tokens=256`, `block_size=64`, con system prompt "You are a helpful AI assistant.". [fuente: model card, quick start]
  - Eval GSM8K del README de a2d: un solo bloque de 256 (`max_new_tokens = steps = block_size = 256`). [fuente: README de `examples/a2d`, `eval.sh`]
  - Nuestro prompt de chat es idéntico en tokens al de `chat.py` (`enable_thinking=False`; `chat.py` parchea el tokenizer para que ese sea el default). [fuente: `dllm/utils/models.py` L211-224, citado en el docstring de `scripts/explore_qwen3_mdlm.py`]
  - Issue #81 de dLLM: los autores reconocen la predicción de EOS como un problema conocido (el padding se entrena con pérdida). [fuente: issue #81, citado también en §5 de [[qwen3-0.6b-mdlm]]; este agente no la releyó en esta sesión]
- `scripts/explore_qwen3_mdlm.py --quick` (sampler oficial), `tests/gpu/test_parity_qwen3_mdlm_gpu.py -k blocks` y un smoke de `scripts/run.py` con el nuevo default de bloque 32.
- Código de la rama: `--block-size` en `run.py` (default 32 para Qwen3), ventanas `GenerationBlocks`, test de paridad con bloques y un caso de oráculo en CPU con menos pasos que bloques.

## Resultados

### Exploración con el sampler oficial (`--quick`)

Prompts (n = 4): "¿Por qué el cielo es azul?", "¿Cuál es la capital de Francia?", "Explicá en una oración qué es la fotosíntesis.", "Why is the sky blue?". "Contenido" = tokens generados antes del primer `<|im_end|>`, sin contar `<|endoftext|>`; "eot" = cantidad de `<|endoftext|>` en todo lo generado; tiempo = segundos por prompt. Promedios sobre los 4 prompts. [medido: `scripts/explore_qwen3_mdlm.py --quick`, corrida de Ciro 2026-10-20]

| Receta | max_new | block | steps | contenido (media) | eot (media) | s (media) |
|---|---|---|---|---|---|---|
| bloque único (nuestro default anterior) | 128 | 128 | 128 | 10.0 | 116.0 | 7.0 |
| `chat.py` de los autores | 128 | 32 | 128 | 110.8 | 15.2 | 6.7 |
| model card | 256 | 64 | 256 | 217.2 | 36.8 | 13.7 |

Ejemplos (n = 1 cada uno, "¿Cuál es la capital de Francia?"): [medido: ídem]

- Bloque único: "La capital de Francia es París." Correcta pero escueta.
- Bloque 32: "La capital de Francia es París. Es una ciudad de 1.33 millones de habitantes, y tiene 1.44 millones…". Fluida, repetitiva y con errores de hecho.

### Paridad en GPU con bloques

Resultado de pytest: 12 passed in 209.09 s. [medido: `tests/gpu/test_parity_qwen3_mdlm_gpu.py -k blocks`, corrida de Ciro 2026-10-20]

Columnas como en [[2026-10-20-ciro-qwen3-mdlm-gpu-parity]]: "contenido" = tokens de salida contando el primer `<|im_end|>`; "forwards" = llamadas a `forward` del oficial, iguales al NFE del harness en los 12 casos; "empates" = `boundary_ties`.

| Caso | max_new / block / steps | n_prompt | contenido | stopped_by | forwards (oficial = harness) | empates |
|------|-------------------------|----------|-----------|------------|------------------------------|---------|
| chat-es-short | 128 / 32 / 128 | 20 | 99 | stop_token | 128 | 1 |
| chat-es-short | 128 / 32 / 64 | 20 | 108 | stop_token | 64 | 0 |
| chat-es-short | 256 / 64 / 256 | 20 | 247 | stop_token | 256 | 1 |
| chat-es-medium | 128 / 32 / 128 | 25 | 105 | stop_token | 128 | 0 |
| chat-es-medium | 128 / 32 / 64 | 25 | 123 | stop_token | 64 | 4 |
| chat-es-medium | 256 / 64 / 256 | 25 | 231 | stop_token | 256 | 18 |
| chat-en-short | 128 / 32 / 128 | 20 | 121 | stop_token | 128 | 5 |
| chat-en-short | 128 / 32 / 64 | 20 | 121 | stop_token | 64 | 16 |
| chat-en-short | 256 / 64 / 256 | 20 | 245 | stop_token | 256 | 13 |
| chat-en-math | 128 / 32 / 128 | 51 | 117 | stop_token | 128 | 21 |
| chat-en-math | 128 / 32 / 64 | 51 | 117 | stop_token | 64 | 7 |
| chat-en-math | 256 / 64 / 256 | 51 | 226 | stop_token | 256 | 12 |

- `mask_argmax` fue 0 contra 0 en todos los casos. [medido: ídem]
- Con hasta 21 empates en el borde del top-k la paridad se mantuvo. [medido: ídem, n = 12 casos]

### Smoke de `scripts/run.py` con el default nuevo (bloque 32)

`--prompt "¿Por qué el cielo es azul?" --chat --planner topk --steps 128 --max-new-tokens 128`: 97 tokens de salida, NFE decode 128, 7.20 s, `stopped_by = stop_token`. [medido: corrida de Ciro 2026-10-20, n = 1]

Salida (recortada): "El cielo es azul porque la luz de la Tierra se refleja en la atmósfera de la Tierra. … como el azul, el azro y el azro." Fluida y factualmente incorrecta. "azro" es otra palabra rota: es un dato para [[H-001-co-reveal-broken-words]], no evidencia (n = 1, top-k con calendario, sin telemetría por palabra).

## Decisiones

- Default `--block-size 32` para `qwen3-0.6b-mdlm` en `scripts/run.py` (Ciro, 2026-10-20). Motivo: es la receta de chat de los autores (`chat.py`) y con bloque único las respuestas quedan de pocas palabras. Es un default local de la CLI, no un contrato del equipo; no es ADR.

## Hallazgos

1. Con bloque único, el modelo llena primero la cola con `<|endoftext|>` y deja muy pocas posiciones al contenido (media 116 eot y 10 tokens de contenido de 128). [medido: exploración, n = 4 prompts] Con bloques semi-AR de 32, al mismo NFE (128), la respuesta ocupa casi todo el canvas (media 110.8 tokens de contenido). [medido: ídem] Con el mismo prompt y el mismo sampler, la longitud cambia con los bloques; el harness reproduce al oficial en ambos regímenes, así que no es un defecto del harness. Esto responde la pregunta abierta de [[open-questions]].
2. Que la causa de fondo sea el padding entrenado con pérdida es consistente con lo que dicen los autores (issue #81) pero sigue siendo [hipótesis] para este checkpoint: no lo medimos directamente.
3. Respuestas más largas no son respuestas mejores: los textos con bloques son fluidos pero repetitivos y con errores de hecho (ejemplos arriba, n = 1 cada uno). No hay métrica de calidad.
4. La impresión del lead de que Qwen3 con bloques "se lee mejor" que [[fast-dllm-v2]] es [hipótesis]: n muy chico, prompts y configuraciones distintos. Para afirmarlo hace falta el mismo conjunto de prompts y una métrica.
5. Paridad exacta (ids del canvas y NFE) entre harness y sampler oficial con bloques, en 12 casos en GPU. [medido: tabla]

## Lo que NO prueba

- Nada sobre calidad: no hay métrica; los ejemplos son n = 1.
- Nada sobre bf16, otras GPUs ni otros kernels (empates que cambien el argmax).
- Nada sobre `--planner threshold` con bloques: no tiene oráculo oficial (el sampler de dLLM solo tiene el calendario de `steps`).
- Que la causa del relleno sea el entrenamiento ([hipótesis]); lo refutaría, por ejemplo, ver el mismo relleno en un modelo cuyo SFT no entrene el padding.

## Archivos y ramas tocados

- Rama: `cv/feat-qwen3-mdlm-adapter`.
- Commits de código de la sesión: `2115b4c` (script de exploración), `b9e06d7` (bloques semi-AR), `998da22` (`--block-size`, default 32), `337c5c5` (paridad en GPU con bloques), `25ece8f` (docs), y `2a84e26` (caso de oráculo con menos pasos que bloques; `--block-size` con threshold documentado).
- Este log, [[open-questions]] (pregunta de Qwen3 respondida) y [[qwen3-0.6b-mdlm]] (línea fechada en §9).
- PR: ninguno todavía.

## Problemas / bloqueos

- Ninguno.

## Próximos pasos

- Mismo conjunto de prompts y una métrica de calidad para comparar Qwen3 con bloques contra Fast-dLLM v2.
- PR de la rama.
