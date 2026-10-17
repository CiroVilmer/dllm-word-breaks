---
type: model
id: # slug = nombre del archivo, ej. llada-8b
status: draft
created: {{date}}
updated: {{date}}
author: # ciro | baltasar | lorenzo | franco
written_by: # human | claude-code | codex | cursor | other
tags: [model, dllm]   # agregar paradigma y familia, ej. full-diffusion, qwen2-5
stage: # 1 | 2 | both
hf_id: ""             # lista si cubre varios tamaños o variantes
hf_revision: ""       # SHA de 40 hex de la API de HF (campo sha); lista en el mismo orden que hf_id
params_total: ""
params_active: ""     # igual que params_total si es denso; en MoE, los activos por token
paradigm: # full-diffusion | block-diffusion
origin: ""            # "from-scratch" o "converted from <modelo AR>"
tokenizer: ""         # familia (ej. "Qwen2.5 byte-level BPE")
vocab_size: 0         # filas de embedding del config.json; lista si hay varios tamaños
mask_token_id: 0
context_length: ""    # entero, o "no reportado"
license: ""
paper: ""             # URL de arXiv
code_url: ""          # URL del repo oficial
verified_against: []  # solo lo que se leyó de verdad: paper, code, config, model-card
related: []
---

# {{title}}

> Convención de la nota: `[fuente: ...]` = leído por quien escribe en el paper (versión y sección o tabla), el código (archivo y función o líneas, con el commit fijado) o los archivos de HF; `[hipótesis]` = inferencia nuestra, no ejecutada; `[no verificado]` = no se pudo abrir o probar; `[medido: experimento]` = solo si hay un run nuestro enlazado. Cifras del paper: "reportadas por los autores". Lo que no está dicho en ninguna fuente: "no reportado", nunca un valor supuesto. Reglas completas: [[conventions]] y [[ADR-0007-claims-and-evidence]].

## Resumen

3 a 5 líneas: qué es el modelo y por qué importa para el proyecto.

## Identidad y versiones

IDs de HF, tamaños, SHA de revisión fijada (de `https://huggingface.co/api/models/<id>`, campo `sha`), variantes (base / instruct), licencia, commit del código oficial.

## Arquitectura

Tabla desde `config.json`: capas, hidden size, intermediate size, heads, KV heads, head dim, máscara de atención (bidireccional / block-causal / otra, explicada), norma, activación, posiciones (RoPE theta), embeddings atados, dtype de los pesos publicados. Prosa: qué cambia frente a un transformer autoregresivo estándar.

## Tokenizer

Familia, tamaño de vocabulario, token de máscara (string e id), EOS / pad, especiales. **Cómo se marca el inicio de palabra** (`Ġ` en byte-level BPE, `▁` en SentencePiece), verificado sobre los archivos reales del tokenizer o `[no verificado]`, con los casos donde falla (inicio de secuencia, tras `¿`, `(`, comillas, saltos de línea). Si comparte vocabulario con otros modelos del set.

## Entrenamiento

Datos y tokens, parte de español o multilingüe ("no reportado" si falta), etapas (pretrain / continued pretrain / SFT / RL), objetivo y pérdida (fórmula como en el paper, `$$...$$`), schedule de ruido, largo de secuencia, cómputo reportado.

## Inferencia y decodificación

Función oficial (archivo, función, firma y defaults: steps, gen_length, block size, threshold, temperatura, remasking). Cuántos tokens por paso y cuáles = planner incorporado, descrito en nuestro vocabulario de dos ejes (count rule x grouping rule, mapeo `[hipótesis]`). Soporte de KV cache. **Dónde engancha un planner propio** (archivo:función, líneas y variables que eligen las posiciones). Cómo contar NFE.

## Claims del paper

Resultados clave como "reportados por los autores", con tabla o figura. Idioma de todos los benchmarks.

## Requisitos y VRAM

`trust_remote_code`, versiones de transformers / torch fijadas por los autores, requisito de flash-attn, Windows, bf16 vs fp16 (Turing), VRAM estimada (pesos + logits = vocab x seq x bytes) para 6 / 12 / 24 GB, todo `[hipótesis]` salvo el tamaño de los pesos.

## Trampas de implementación

Cargadores equivocados, defaults que no son los esperados, comportamiento de EOS, issues de GitHub relevantes (con número).

## Relevancia para nuestro proyecto

Rol en el set de modelos, relación proxy chico a grande, qué podríamos observar, limitaciones (por ejemplo, habilidad en español desconocida).

## No verificado / preguntas abiertas

- 

## Fuentes

- Paper (versión leída), código (repo y commit), HF (archivos leídos), issues.
