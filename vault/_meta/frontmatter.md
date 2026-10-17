---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [meta]
stage: both
related: ["[[conventions]]"]
---

# Esquema de frontmatter

Claves y valores de enum en inglés. Toda nota empieza con un bloque YAML entre `---`.

## Campos comunes (obligatorios)

| Clave | Valores | Notas |
|-------|---------|-------|
| `type` | `paper`, `concept`, `hypothesis`, `research`, `experiment`, `decision`, `map`, `reference`, `log`, `prompt`, `model` | Uno solo. Define la plantilla. |
| `status` | `draft`, `active`, `validated`, `refuted`, `obsolete`, `proposed`, `accepted`, `provisional`, `superseded`, `open`, `consumed` | Los valores válidos dependen del tipo (tabla más abajo). |
| `created` | `YYYY-MM-DD` | No cambia nunca. |
| `updated` | `YYYY-MM-DD` | Se actualiza en cada edición sustancial. |
| `author` | `ciro`, `baltasar`, `lorenzo`, `franco` | La persona responsable de la nota. |
| `written_by` | `human`, `claude-code`, `codex`, `cursor`, `other` | Quién escribió el texto. |
| `tags` | lista | Minúsculas, kebab-case, sin `#`. Ej.: `[planner, fertility]`. |

## Campos comunes (opcionales)

| Clave | Valores | Notas |
|-------|---------|-------|
| `stage` | `1`, `2`, `both` | Etapa a la que sirve la nota (1 = investigación, 2 = planners eficientes). Escribirlo sin comillas. |
| `related` | lista de wikilinks entre comillas | Ej.: `related: ["[[planner]]", "[[ADR-0001-planner-naming]]"]`. |

## Campos por tipo

| Tipo | `status` válidos | Campos extra |
|------|------------------|--------------|
| `paper` | `draft`, `active`, `obsolete` | `source` (URL o cita), `arxiv_id`, `verified_against_pdf` (`true` / `false`) |
| `model` | `draft`, `active`, `obsolete` | `id` (slug = nombre de archivo), `hf_id`, `hf_revision` (SHA de 40 hex), `params_total`, `params_active`, `paradigm` (`full-diffusion` / `block-diffusion`), `origin`, `tokenizer`, `vocab_size` (entero), `mask_token_id` (entero), `context_length`, `license`, `paper` (URL), `code_url` (URL), `verified_against` (lista con lo realmente leído: `paper`, `code`, `config`, `model-card`) |
| `reference` | `active`, `obsolete`, `superseded` | `source` (ruta del documento dentro del repo) |
| `concept` | `draft`, `active`, `obsolete` | ninguno |
| `hypothesis` | `draft`, `active`, `validated`, `refuted`, `obsolete` | ninguno |
| `research` | `draft`, `active`, `obsolete` | ninguno |
| `experiment` | `draft`, `active`, `validated`, `refuted`, `obsolete` | `hypothesis` (wikilink entre comillas), `model`, `planner`, `dataset`, `commit` (SHA), `result` |
| `decision` | `proposed`, `provisional`, `accepted`, `superseded` | `supersedes` (wikilink entre comillas) |
| `log` | `draft`, `active` | `branch`, `prompt` (wikilink entre comillas, opcional) |
| `prompt` | `open`, `consumed` | `log` (wikilink entre comillas), `consumed_by` (wikilink entre comillas, opcional; se completa al consumirlo) |
| `map` | `active`, `obsolete` | ninguno |

Notas de `model` (ver `10-research/models/README.md`): si la nota cubre varios tamaños o variantes, `hf_id`, `hf_revision`, `params_total`, `params_active` y `vocab_size` pasan a ser listas en el mismo orden (el índice i de cada lista es la misma variante). Lo que el paper no dice se escribe `"no reportado"` (nunca un valor inventado); los valores con `:` o paréntesis van entre comillas.

Los documentos de `_meta/` y los README de carpeta usan `type: map` y el tag `meta` (el enum no tiene un tipo `meta`).

## Ejemplo mínimo

```yaml
---
type: concept
status: draft
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [planner]
stage: both
related: ["[[count-rule]]", "[[grouping-rule]]"]
---
```

## Trampas de YAML

- **Los `:` dentro de un valor** obligan a poner comillas: `source: "Wu et al. (2025): Fast-dLLM"`. Sin comillas, YAML lo lee como un mapa anidado y rompe.
- **Los wikilinks van entre comillas**: `related: ["[[planner]]"]`. Sin comillas, `[[planner]]` se interpreta como una lista dentro de una lista.
- **Fechas siempre `YYYY-MM-DD`** y sin comillas, para que Obsidian y Bases las traten como fecha.
- **`stage: 1` sin comillas** es un número y `stage: both` es texto. Hay que ser consistente: no mezclar `"1"` con `1` entre notas.
- **`yes`, `no`, `on`, `off`, `null`, `~`** pueden leerse como booleanos o nulos según el parser. Para booleanos, usar siempre `true` / `false`.
- **Un `#` precedido por espacio** empieza un comentario y se pierde el resto de la línea. Entre comillas si hace falta.
- **Listas**: `tags: [a, b]` o con guiones, sin mezclar. Una lista vacía es `[]`, no se deja en blanco.
- **Tabulaciones** no son válidas: indentar con espacios.
- **Claves duplicadas** hacen que gane una sola, en silencio. No repetir `tags` ni `related`.
- **Valores vacíos** (`author:`) quedan en `null`. Las plantillas los dejan así a propósito; una nota terminada no debería tenerlos.
- **Las plantillas no son notas**: `{{date}}` y `{{title}}` solo se reemplazan al insertar la plantilla con el plugin Templates. El YAML del archivo de plantilla no es válido hasta entonces.
