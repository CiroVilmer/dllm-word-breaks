---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [meta]
stage: both
related: ["[[frontmatter]]", "[[glossary]]", "[[ADR-0003-language-policy]]"]
---

# Convenciones del vault

## Idioma

- Contenido de las notas: español rioplatense neutro, claro y sin relleno.
- Nombres de carpetas y archivos, claves de frontmatter y valores de enums: inglés (ver [[ADR-0003-language-policy]]).
- Los términos técnicos se quedan en inglés dentro del texto en español: planner, forward pass, NFE, unmasking, KV cache, fertility, commit, threshold, top-k.

## Nombres de archivo

- ASCII, minúsculas, kebab-case: `count-rule.md`, no `Count Rule.md` ni `regla_de_conteo.md`.
- Notas con fecha: `YYYY-MM-DD-slug.md` (research, experimentos, reuniones). Ejemplo: `2026-10-20-harness-research.md`.
- Notas numeradas: `H-NNN-slug.md` (hipótesis, tres dígitos) y `ADR-NNNN-slug.md` (decisiones, cuatro dígitos).
- Notas sobre un documento interno: `ref-<slug>.md`. Notas sobre un paper: `paper-<primer-autor>-<año>-<slug>.md`.
- El título H1 puede estar en español y con acentos; el nombre del archivo no.
- El nombre de archivo es único en todo el vault (los wikilinks no llevan ruta).

## Numeración y colisiones

Cuatro personas pueden tomar el mismo número siguiente al mismo tiempo. Regla:

1. Antes de crear, hacer `git pull` y listar los archivos de esa carpeta.
2. Tomar el número siguiente al máximo existente.
3. Si dos PRs terminan con el mismo número, la colisión se resuelve en la revisión: el PR que llega segundo renumera su nota y actualiza los enlaces.

## Enlaces

- Usar `[[wikilinks]]` sin ruta y sin extensión: `[[planner]]`, no `[[20-concepts/planner]]`.
- Alias solo cuando mejora la lectura: `[[count-rule|count rule]]`.
- En frontmatter, los wikilinks van entre comillas: `related: ["[[planner]]"]`.
- PDFs: `![[extension_fastdllm.pdf]]` (embebido) o `[[extension_fastdllm.pdf]]` (enlace).
- Toda nota nueva enlaza al menos a una nota existente (concepto, hipótesis o mapa) y se agrega al mapa que corresponda en `80-maps/`.

## Etiquetas de afirmación (claim labels)

Cada afirmación no trivial lleva una etiqueta entre corchetes al final:

| Etiqueta | Significa |
|----------|-----------|
| `[source]` | Lo dice un documento o paper, con cita. Si no se cotejó contra el PDF original, hay que decirlo. |
| `[observed]` | Lo medimos nosotros, en una corrida identificable (experimento + commit). |
| `[hypothesis]` | Es una conjetura o inferencia nuestra. Todavía no se midió. |

Un dato que viene de un documento interno (por ejemplo `main_idea.pdf`) es `[source]` solo de ese documento; si además hay que re-medirlo, se aclara ("a re-medir por nosotros").

## Citas

- Paper: autores (año), sección o tabla, y página si es un PDF local. Ejemplos: "Wu et al. (2025a), §3.4"; "Nie et al. (2025), Tabla 1".
- Documento interno: nota `ref-*` + sección y página. Ejemplo: "[[ref-dllm-resumen]], §3.4, p. 8".
- En la nota de un paper, completar `arxiv_id`.

## Quién escribe qué

- Toda nota declara `author` (la persona responsable) y `written_by` (quién escribió el texto: `human`, `claude-code`, `codex`, `cursor`, `other`).
- Las conclusiones y el `status` de la nota de otra persona no se cambian sin dejar un comentario en la nota o en el PR.
- Un ADR `accepted` no se edita; se reemplaza con un ADR nuevo.
- Los mapas (`80-maps/`) tienen un dueño humano; no hay un índice global que todos editen a mano.
