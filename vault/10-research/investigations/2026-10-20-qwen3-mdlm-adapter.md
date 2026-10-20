---
type: research
status: draft
created: 2026-10-20
updated: 2026-10-20
author: ciro
written_by: claude-code
tags: [research, harness, adapter, qwen3-mdlm, parity]
stage: both
related: ["[[qwen3-0.6b-mdlm]]", "[[2026-10-19-harness-design]]", "[[fast-dllm-v2]]", "[[ADR-0001-planner-naming]]"]
---

# Adapter de Qwen3-0.6B MDLM: qué replica el sampler oficial y cómo se mapea al harness

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). **Ningún humano revisó estas conclusiones.** Lo marcado `[medido]` salió de tests en CPU con un stub de pesos aleatorios (sin pesos reales, sin GPU). La paridad con los pesos reales todavía no se corrió: la corre Ciro con `tests/gpu/test_parity_qwen3_mdlm_gpu.py`. Plan: `docs/plans/2026-10-20-qwen3-mdlm-adapter.md`.

## Pregunta

¿Qué hace exactamente el sampler oficial de dLLM para `Qwen3-0.6B-diffusion-mdlm-v0.1` y cómo se mapea al loop único del harness para compararlos token a token?

## Fuentes leídas

- `ZHZisZZ/dllm` @ `ca176752fbceec49c6b4777a2c18ae88e4eb10ed` (Apache-2.0): `dllm/core/samplers/{mdlm,utils,base}.py` y `dllm/core/schedulers/alpha.py`, con números de línea.
- `modeling_qwen3.py`, `config.json`, `generation_config.json` y `README.md` del modelo en la revisión fijada.
- [[qwen3-0.6b-mdlm]] y [[2026-10-19-harness-design]] (§3-5).
- No releídos: `examples/a2d/mdlm/eval.sh`, `chat.py`, issues y paper (de segunda mano, vía la nota del modelo).

## Qué hace el sampler `[fuente: mdlm.py, utils.py]`

- Canvas = prompt + `max_new_tokens` máscaras, un solo forward completo por paso con `attention_mask` de unos, sin cache, sin shift de logits.
- Token = argmax de los logits (temperatura 0); confianza = softmax en el dtype del modelo (sin upcast) en ese token.
- Selección = `torch.topk` sobre un vector de ancho `T` con `-inf` fuera de las candidatas; los empates los resuelve `torch.topk`.
- Sin parada anticipada por EOS: corre todos los pasos efectivos y devuelve el canvas completo.
- `k` por paso: `round(m / (steps - j))` sobre las máscaras que quedan, descartando los pasos con 0 (ver abajo).

## Qué cambia respecto de lo que decía el vault

- **Calendario de `k`.** La nota del modelo lo daba como "casi uniforme" `[hipótesis]`. `[medido ad hoc]` (CPU, sin pesos; el caso de 10 máscaras en 4 pasos y una grilla de 12 x 14 contra la copia literal están en `tests/unit/test_schedules.py`; la grilla mayor de 69 x 79 fue un script no guardado en el repo): es `round(restantes / (steps - j))`, distinto del reparto base + resto de la función `generate()` de la model card (10 máscaras en 4 pasos: (2, 3, 2, 3) contra (3, 3, 2, 2); lo segundo leído en el código de la card, no ejecutado). La model card trae otro sampler (canvas con pad, sin attention mask, `remasking="random"` por defecto en la firma); no es el oráculo.
- **Empates.** `[medido ad hoc]` En el stub en bf16 con desempate al índice más bajo, 5 de 108 corridas divergieron del sampler; llamando a `torch.topk` sobre el vector del canvas como hace el sampler no divergió ninguna (fp32, fp16, bf16). `[hipótesis]` Con el modelo real habrá muchos empates en bf16/fp16 (confianzas saturadas en la cola de relleno).

## Decisión: mapeo al harness

`SingleWindow` + regla de conteo nueva `top-k-schedule` (calendario calculado en el constructor, pura) + `StopPolicy(early_exit=False)` + adapter sin prefill ni commit. Bloques semi-AR (`block_size < max_new_tokens`) fuera de alcance. Oráculo en CPU: copia textual de `MDLMSampler.sample` (con hash verificado por un test) contra el adapter sobre un stub, ids y forwards iguales.

## No verificado

- Paridad con pesos reales (pendiente), determinismo de `torch.topk` en CUDA con empates, fp16 en Turing, si el modelo predice alguna vez el token de máscara.

## Decisiones (2026-10-20, Ciro)

- `stopped_by = "stop_token"` en Qwen3-mdlm significa "se generó un marcador de fin" (salida truncada en el primer `<|im_end|>`), no "la decodificación paró antes". Se documenta la diferencia con Fast-dLLM v2 en ambos README.
- La regla de conteo se llama `top-k-schedule` (clase `ScheduledTopK`).
- Los desempates quedan distintos: cada regla replica su propio oráculo oficial (`top-k`: índice más bajo, como Fast-dLLM v2; `top-k-schedule`: `torch.topk`, como `MDLMSampler` de dLLM). Se documenta en los docstrings.
- `numpy` se declara como dependencia de desarrollo (`uv add --dev numpy`), porque solo lo importa el oráculo de tests.

## Preguntas abiertas para el equipo

- Bloques semi-AR (`block_size < max_new_tokens`): fuera de alcance por ahora.
- ¿Flag de CLI o default distinto para la guarda del logit de máscara (`exclude_mask_logit`)?
- ¿El test que compara contra GitHub (se saltea sin red) va en el `pytest` por defecto?
