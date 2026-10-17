---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [meta, readme]
stage: both
related: ["[[conventions]]", "[[frontmatter]]", "[[models-comparison]]", "[[ADR-0008-model-set]]", "[[ADR-0007-claims-and-evidence]]"]
---

# 10-research/models

Una nota por **modelo** (checkpoint o familia de checkpoints con el mismo código y tokenizer). Nombre: `<model-slug>.md`, ASCII kebab-case, con el tamaño solo si distingue (`llada-8b.md`, `dream-7b.md`, `fast-dllm-v2.md`). Plantilla: `_meta/templates/model.md` (`type: model`; campos en [[frontmatter]]). Comparación lado a lado y trampas transversales: [[models-comparison]]. Qué modelos usamos y para qué: [[ADR-0008-model-set]] (propuesto).

## Nota de modelo vs nota de paper

| | `papers/` (`type: paper`) | `models/` (`type: model`) |
|---|---|---|
| Describe | un método o un documento: mecanismo, teorema, resultados | un checkpoint concreto que vamos a cargar y correr |
| Unidad | un paper | un modelo (sus variantes base / instruct / tamaños) |
| Contenido central | qué propone y qué reporta | arquitectura real (`config.json`), tokenizer, cómo decodifica el código oficial, dónde engancha un planner, VRAM, trampas |
| Ejemplo | [[fast-dllm-v1]] (método que se aplica sobre LLaDA y Dream) | [[llada-8b]], [[fast-dllm-v2]] |

Un método que no es un modelo va en `papers/`. Un modelo cuyo paper no tiene nota propia resume lo que reporta el paper (entrenamiento, loss, claims) dentro de su nota de modelo; no se duplica en `papers/`. El resumen del paper de un método se hace una sola vez, en `papers/` ([[conventions]]).

## Regla de fuentes: leer los cuatro y fijar el SHA

Una nota de modelo no se escribe de memoria ni desde otra nota. Antes de marcarla, quien escribe lee de las fuentes primarias:

1. **Paper**: la versión exacta (arXiv HTML o PDF), con sección o tabla en cada cita.
2. **Código**: el repo oficial y el código remoto de HF (`modeling*.py`, `configuration*.py`, `generation*.py`), con el commit fijado y las líneas citadas.
3. **Config**: `config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `generation_config.json` y, si hace falta, `tokenizer.json` / `vocab.json`.
4. **Model card**: el README del repo de HF.

`verified_against` lista solo lo que se leyó de verdad. Hay que **fijar la revisión**: el SHA de `https://huggingface.co/api/models/<hf_id>` (campo `sha`) va en `hf_revision`, y el mismo SHA se usa en el manifest de cada run y en `from_pretrained(..., revision=...)`; con `trust_remote_code=True` la revisión fija también el código que se ejecuta. Cada afirmación lleva su etiqueta (`[fuente: ...]`, `[hipótesis]`, `[no verificado]`; `[medido]` solo con un run nuestro enlazado); lo que ninguna fuente dice es "no reportado".

Las notas nuevas arrancan en `status: draft` y nadie las revisó hasta que una persona lo deje asentado ([[ADR-0007-claims-and-evidence]]). Al crear una, agregarla a [[models-comparison]] y a los mapas de etapa.
