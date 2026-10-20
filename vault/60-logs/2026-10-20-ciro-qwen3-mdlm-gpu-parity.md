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
related: ["[[qwen3-0.6b-mdlm]]", "[[2026-10-20-qwen3-mdlm-adapter]]", "[[2026-10-20-ciro-harness-gpu-parity]]", "[[nfe]]", "[[open-questions]]", "[[H-001-co-reveal-broken-words]]"]
---

# 2026-10-20 Paridad en GPU del adapter de Qwen3-0.6B MDLM y relleno de `<|endoftext|>` en la cola

> Conclusiones sin revisión humana. Los tests y los smokes los corrió Ciro en su PC; el texto de esta nota lo redactó un agente a partir de lo que Ciro reportó y de la traza local, que el agente releyó. Nada de esto alimenta decisiones ni el paper todavía.

## Objetivo de la sesión

Comprobar en GPU que el adapter de [[qwen3-0.6b-mdlm]] reproduce el `MDLMSampler` oficial de dLLM token por token y con el mismo NFE, y mirar una primera traza de generación de chat.

## Qué se hizo

- Setup de todo lo medido: RTX 2060, fp16 (`--dtype auto`), Windows, greedy, un solo bloque (`block_size = max_new_tokens`), modelo `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1` @ `c8d24a3f4adaeef46881b450e1bf7d1005203bd7`. Oráculo: `MDLMSampler` de dLLM, copia textual @ `ca17675`.
- Ciro corrió `tests/gpu/test_parity_qwen3_mdlm_gpu.py` y tres smokes de `scripts/run.py`.
- El agente releyó la traza `runs/20261020-235413-qwen3-0.6b-mdlm-topk-steps64` (local, gitignored) con stdlib `json` y re-derivó los números de la sección de traza.

## Resultados

### Bug encontrado y corregido antes de la paridad

`transformers` hace `check_imports` sobre el código remoto y aborta por `import dllm`, que en `modeling_qwen3.py` solo aparece dentro del bloque `__main__` (L153-159). Corrección: commit `c82ff41` (ignorar ese import de forma acotada durante la carga). Ni los tests de CPU ni el plan lo detectaron porque nunca cargaron el código real del modelo. [medido: la carga con pesos reales falló antes del fix y funcionó después, n = 1 máquina]

### Test de paridad en GPU

Resultado de pytest: 26 passed in 187.69 s. [medido: `tests/gpu/test_parity_qwen3_mdlm_gpu.py`, corrida de Ciro 2026-10-20]

Columnas: `max_new` / `steps`; `n_prompt` = tokens del prompt (con chat template en los `chat-*`); "tokens de contenido" = tokens de salida, contando el primer `<|im_end|>` si hubo (con `stopped_by = length`, todo el canvas); "forwards" = llamadas a `forward` del `MDLMSampler` oficial, que coinciden con el NFE del harness en los 26 casos; "empates" = `boundary_ties` (empates en el borde del top-k).

| Caso | max_new / steps | n_prompt | tokens de contenido | stopped_by | forwards (oficial = harness) | empates |
|------|-----------------|----------|---------------------|------------|------------------------------|---------|
| chat-es-short | 64 / 64 | 20 | 5 | stop_token | 64 | 1 |
| chat-es-short | 64 / 24 | 20 | 5 | stop_token | 24 | 0 |
| chat-es-short | 96 / 40 | 20 | 15 | stop_token | 40 | 0 |
| chat-es-short | 128 / 128 | 20 | 5 | stop_token | 128 | 1 |
| chat-es-medium | 64 / 64 | 25 | 17 | stop_token | 64 | 0 |
| chat-es-medium | 64 / 24 | 25 | 21 | stop_token | 24 | 0 |
| chat-es-medium | 96 / 40 | 25 | 21 | stop_token | 40 | 0 |
| chat-es-medium | 128 / 128 | 25 | 18 | stop_token | 128 | 0 |
| chat-es-word | 64 / 64 | 28 | 13 | stop_token | 64 | 0 |
| chat-es-word | 64 / 24 | 28 | 12 | stop_token | 24 | 0 |
| chat-es-word | 96 / 40 | 28 | 14 | stop_token | 40 | 0 |
| chat-es-word | 128 / 128 | 28 | 12 | stop_token | 128 | 0 |
| chat-en-short | 64 / 64 | 20 | 7 | stop_token | 64 | 0 |
| chat-en-short | 64 / 24 | 20 | 8 | stop_token | 24 | 0 |
| chat-en-short | 96 / 40 | 20 | 8 | stop_token | 40 | 0 |
| chat-en-short | 128 / 128 | 20 | 7 | stop_token | 128 | 0 |
| chat-en-math | 64 / 64 | 51 | 16 | stop_token | 64 | 1 |
| chat-en-math | 64 / 24 | 51 | 64 | length | 24 | 1 |
| chat-en-math | 96 / 40 | 51 | 80 | stop_token | 40 | 4 |
| chat-en-math | 128 / 128 | 51 | 77 | stop_token | 128 | 6 |
| raw-es | 64 / 64 | 21 | 64 | length | 64 | 3 |
| raw-es | 64 / 24 | 21 | 64 | length | 24 | 1 |
| raw-es | 96 / 40 | 21 | 96 | length | 40 | 5 |
| raw-es | 128 / 128 | 21 | 128 | length | 128 | 25 |

Además, 2 casos con `mask-suppressed` (suprimir el token de máscara): chat-es-short 64 / 24 con 5 tokens de contenido, `stop_token`, 24 forwards, 0 empates; chat-en-short 64 / 24 con 8 tokens de contenido, `stop_token`, 24 forwards, 0 empates. [medido: ídem]

- `mask_argmax` fue 0 contra 0 en el oficial y en el harness en todos los casos. [medido: ídem]
- Hubo empates en el borde del top-k de hasta 25 y la paridad se mantuvo, así que el desempate de `torch.topk` en CUDA coincidió con el del oficial en estos casos. [medido: ídem, n = 26 casos]

### Smokes de `scripts/run.py` (fp16, n = 1 por fila)

[medido: corridas de Ciro 2026-10-20]

| Prompt | Opciones | Salida | Tiempo |
|--------|----------|--------|--------|
| "¿Por qué el cielo es azul? Respondeme en español" | `--chat --steps 64 --max-new-tokens 64` | 5 tokens: "Por siento.<|im_end|>", NFE decode 64 | 3.73 s |
| "¿why is the sky blue?" | ídem | "Because of sunlight.<|im_end|>" | 3.71 s |
| el de español | ídem + `--dtype bf16` | idéntico: "Por siento.", NFE decode 64 | 4.79 s |

### Traza de la corrida en español

Corrida `runs/20261020-235413-qwen3-0.6b-mdlm-topk-steps64` (fp16, top-k con 1 token por paso, 64 pasos, canvas de 64 posiciones, posiciones 26 a 89). Números re-derivados de `steps.jsonl`: [medido: esa traza, n = 1 prompt, greedy]

- Los forwards 0 a 57 (58 forwards) revelaron cada uno `<|endoftext|>` (151643), de a una posición, desde el final del canvas hacia la izquierda: posiciones 89, 88, ..., 32, sin saltos.
- La confianza de esos 58 reveals va de 0.54 a 0.93. Fue 0.91-0.93 solo en los primeros forwards (0 a 5; el forward 6 ya da 0.90), bajó a 0.78-0.89 en la mayor parte del recorrido y a 0.67 y 0.54 en los forwards 56 y 57 (posiciones 33 y 32).
- Solo los forwards 58 a 63 (6 forwards) revelaron el resto: `<|im_end|>` en la posición 30 (conf 0.58), un salto de línea en la 31 (conf 1.0, queda después del `<|im_end|>` y se corta de la salida) y los 4 tokens de contenido "." (0.38), "Por" (0.30), "iento" (0.46), "Ġs" (0.20). Fuera del salto de línea, esos reveals tienen conf entre 0.20 y 0.58.
- La salida (hasta el primer `<|im_end|>`) tiene 4 tokens de contenido más el `<|im_end|>`: "Por siento.<|im_end|>".
- Consistencia con el resumen de forwards: NFE decode 64 = 58 + 6.

## Decisiones

- Ninguna.

## Hallazgos

1. Paridad exacta (mismo NFE y mismas salidas) entre el harness y el `MDLMSampler` oficial en los 26 casos de GPU, en fp16 en la 2060. [medido: ver tabla]
2. Con un bloque único y top-k por confianza, en esta traza el modelo rellena primero la cola con `<|endoftext|>` y deja pocas posiciones para el contenido, lo que acompaña a respuestas de chat muy cortas. [medido: la traza, n = 1] Que la causa sea el relleno aprendido en entrenamiento (las posiciones de padding son enmascarables y se entrenan a predecir `<|endoftext|>`, ver [[qwen3-0.6b-mdlm]], sección de entrenamiento) es [hipótesis]. El sampler oficial se comporta igual (paridad), así que no es un defecto del harness. [medido: paridad]
3. fp16 no parece la causa de lo anterior: bf16 dio la misma salida. [medido: n = 1 prompt] Con n = 1 no descarta diferencias en otros prompts.
4. Los ejemplos de chat de los autores usan `block_size` 32 o 64 (commit semi-AR en el sampler); eso no se probó acá. [fuente: `examples/a2d/mdlm/chat.py` y model card, tabla de §6 de [[qwen3-0.6b-mdlm]]]

## Lo que NO prueba

- Nada sobre `block_size < max_new_tokens`.
- Nada sobre otras GPUs ni otros kernels (empates que cambien el argmax).
- Nada sobre calidad de las respuestas: no hay métrica, y los tres textos son n = 1.
- Que el relleno de cola sea la causa de las respuestas cortas (es [hipótesis]); lo refutaría que con `block_size` 32 o 64 la longitud de la respuesta no cambie, o que el relleno aparezca igual con el prompt completo.

## Archivos y ramas tocados

- Rama: `cv/feat-qwen3-mdlm-adapter`.
- Commits: este log, [[open-questions]] (pregunta nueva en "Modelos") y [[qwen3-0.6b-mdlm]] (línea fechada en las trampas de implementación). El fix del `check_imports` es `c82ff41`.
- PR: ninguno todavía.

## Problemas / bloqueos

- Ninguno.

## Próximos pasos

- Agregar `--block-size` (semi-AR) a `scripts/run.py` y volver a probar.
- Comparar bloque único contra bloque 32 con el mismo prompt.
- PR de la rama.
