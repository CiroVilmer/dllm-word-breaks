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
- Logs y prompts: `YYYY-MM-DD-<author>-<topic>.md`, con `<author>` = nombre de pila en minúsculas (`ciro`, `baltasar`, `lorenzo`, `franco`). Carpeta plana; ver `60-logs/` y `70-prompts/`.
- Notas con fecha: `YYYY-MM-DD-slug.md` (investigations, experimentos, logs, prompts). Ejemplo: `2026-10-20-harness-research.md`.
- Notas numeradas: `H-NNN-slug.md` (hipótesis, tres dígitos) y `ADR-NNNN-slug.md` (decisiones, cuatro dígitos).
- Notas sobre un documento interno: `ref-<slug>.md`.
- Notas sobre un paper o método: `<slug>.md` corto en kebab-case, con el nombre del método y la versión si hace falta (`fast-dllm-v1.md`). Sin autor ni año en el nombre: van en el frontmatter (`source`, `arxiv_id`).
- Notas sobre un modelo: `<model-slug>.md` (`llada-8b.md`, `fast-dllm-v2.md`), con el tamaño solo si distingue.
- Como el nombre es único en todo el vault, un paper y un modelo no pueden compartir slug: el paper lleva el nombre del método (`fast-dllm-v1`) y el modelo el del checkpoint.
- El título H1 puede estar en español y con acentos; el nombre del archivo no.
- El nombre de archivo es único en todo el vault (los wikilinks no llevan ruta).

## Numeración y colisiones

Cuatro personas pueden tomar el mismo número siguiente al mismo tiempo. Regla:

1. Antes de crear, hacer `git pull` y listar los archivos de esa carpeta.
2. Tomar el número siguiente al máximo existente.
3. Si dos PRs terminan con el mismo número, la colisión se resuelve en la revisión: el PR que llega segundo renumera su nota y actualiza los enlaces.

## Enlaces

- Usar `[[wikilinks]]` sin ruta y sin extensión: `[[planner]]`, no `[[10-research/concepts/planner]]`.
- Alias solo cuando mejora la lectura: `[[count-rule|count rule]]`.
- En frontmatter, los wikilinks van entre comillas: `related: ["[[planner]]"]`.
- PDFs: `![[extension_fastdllm.pdf]]` (embebido) o `[[extension_fastdllm.pdf]]` (enlace).
- Toda nota nueva enlaza al menos a una nota existente (concepto, hipótesis o mapa) y se agrega al mapa que corresponda en `50-maps/`.

## Decisiones de reuniones

No hay carpeta ni tipo de nota para reuniones. Si una reunión toma una decisión que cumple el criterio de la sección siguiente, se registra como ADR en `40-decisions/`; si no, va en la sección "Decisiones" del log de esa sesión. Los pendientes van a issues o a un log.

## Cuándo escribir un ADR

No toda decisión de una sesión es un ADR: somos cuatro personas y, si todo lo es, `40-decisions/` deja de servir. Un ADR es para decisiones "arquitectónicamente significativas" (Nygard, 2011: afectan estructura, dependencias, interfaces o técnicas de construcción). Acá exigimos las tres condiciones:

1. **Afecta a todo el equipo o a un contrato compartido**: interfaz de planner, esquema de trazas, conjunto de modelos, herramientas o layout del repo, protocolo de evaluación, convenciones del vault.
2. **Es caro de revertir** (hay que rehacer código, corridas o notas de otras personas).
3. **Alguien va a preguntar "¿por qué hicimos esto?"** dentro de unos meses y la respuesta no se deduce del código.

Reglas:

- Los agentes **proponen** un ADR (una línea al humano: qué, por qué cumple 1-3) y solo lo escriben si una persona del equipo lo aprueba. Nunca crean uno por iniciativa propia.
- Todo lo demás (elecciones provisionales, parámetros de un experimento, defaults locales, cosas que todavía se están midiendo, decisiones de una sola persona) va en la sección "Decisiones" del log de la sesión (`60-logs/`), con una línea de motivo. Si está sin resolver, va a [[open-questions]].
- Se promueve a ADR más adelante solo si pasa a ser un contrato del equipo; el ADR enlaza al log de origen.
- Los ADR existentes no se tocan por esta regla.

Base externa: Nygard, [Documenting Architecture Decisions](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions) (alcance: decisiones significativas); Spotify, [When should I write an ADR](https://engineering.atspotify.com/2020/04/when-should-i-write-an-architecture-decision-record) ("significativo" lo define cada equipo; Spotify es más permisivo, hasta ADRs livianos para cambios chicos, y acá endurecemos el umbral a propósito por el tamaño del equipo y porque los agentes escriben rápido).

## Una nota por paper

Cada paper se resume una sola vez, en `10-research/papers/`. Las investigaciones y los conceptos enlazan a esa nota en lugar de re-resumirla. Los modelos tienen su propia nota en `10-research/models/` (ver `10-research/models/README.md`); si el paper de un modelo no tiene nota propia, lo que reporta se resume en la nota del modelo. `_meta/glossary.md` guarda definiciones de una línea; una nota en `10-research/concepts/` existe solo si la idea necesita más que un párrafo.

## Logs y prompts

- Al cerrar una sesión de agente se escribe un log en `60-logs/` (plantilla `log.md`). Nunca se edita el log de otra persona.
- Si el trabajo queda a medias, se escribe un prompt de relevo en `70-prompts/` (plantilla `prompt.md`, `status: open`). Quien lo consume pasa a `consumed` y completa `consumed_by`. El cuerpo del prompt va en inglés (es texto para agentes).
- El log y el prompt se enlazan entre sí (`prompt` en el log; `log` y `consumed_by` en el prompt).

## Etiquetas de afirmación (claim labels)

Vocabulario único, el mismo que en `AGENTS.md` (sección "Claims and evidence") y en [[ADR-0007-claims-and-evidence]]. Los términos canónicos son `measured`, `sourced` y `hypothesis`; dentro de las notas se escriben en español, entre corchetes, al final de la afirmación:

| Canónico | Marca en la nota | Significa |
|----------|------------------|-----------|
| measured | `[medido: experimento o run]` | Lo medimos nosotros, en una corrida identificable (nota de `30-experiments/` + commit). Se acompaña de n y condiciones. |
| sourced | `[fuente: paper §x p.y]` | Lo dice un paper o documento que **leyó quien escribe la nota**, con sección o página. Nunca de memoria ni de segunda mano. |
| hypothesis | `[hipótesis]` | Conjetura, expectativa teórica o inferencia nuestra; no se midió ni se verificó. Se redacta como tal ("se espera", "según la teoría", "sin verificar"). |

Reglas:

- Una afirmación sin etiqueta es trivial (definición, cita textual de la fuente) o está mal escrita. Nunca se presenta una hipótesis como hecho.
- `[fuente: ...]` nombra lo que se leyó. Casi todo este vault cita documentos internos de `90-attachments/` (notas de lectura y borradores del grupo), que son de segunda mano respecto de los papers originales. Se escribe `[fuente: <nota ref-*> §x p.y, sin cotejar con el paper]` y se redacta "según X" o "reportado por X". Un dato de un documento interno es fuente solo de ese documento.
- La marca `[fuente]` sola, seguida de la cita entre paréntesis (por ejemplo `[fuente]` ([[ref-dllm-resumen]], §3.4, p. 8)), equivale a `[fuente: ...]`.
- Las cifras de papers o de documentos viejos (fertility, velocidades, porcentajes) son "reportadas por X", no resultados nuestros, hasta que las reproduzcamos.
- Lo que un documento solo conjetura o propone (por ejemplo "el costo de co-revelar", "el ranking puede cambiar") se etiqueta `[hipótesis]` y se atribuye; "el borrador propone ..." sí es `[fuente]`.
- Si no se sabe, se dice y se agrega a [[open-questions]]. "No sé" es una respuesta válida.
- `[no verificado]` marca lo que quien escribe no pudo abrir ni probar (equivale a "no sé", no a un hecho); no es una cuarta categoría de evidencia y debe quedar listado en la sección de preguntas abiertas de la nota.
- Las conclusiones que ningún humano revisó se señalan como tales (en el log, el PR o la nota) y no pasan a decisiones ni al paper hasta que una persona las revise.
- Al reportar resultados propios: n, condiciones, y qué los refutaría.
- Vocabulario anterior (2026-10-17): `[source]` pasó a `[fuente]`, `[observed]` a `[medido]`, `[hypothesis]` a `[hipótesis]`.

## Citas

- Paper: autores (año), sección o tabla, y página si es un PDF local. Ejemplos: "Wu et al. (2025a), §3.4"; "Nie et al. (2025), Tabla 1".
- Documento interno: nota `ref-*` + sección y página. Ejemplo: "[[ref-dllm-resumen]], §3.4, p. 8".
- En la nota de un paper, completar `arxiv_id`.

## Quién escribe qué

- Toda nota declara `author` (la persona responsable) y `written_by` (quién escribió el texto: `human`, `claude-code`, `codex`, `cursor`, `other`).
- Las conclusiones y el `status` de la nota de otra persona no se cambian sin dejar un comentario en la nota o en el PR.
- Un ADR `accepted` no se edita; se reemplaza con un ADR nuevo.
- Los mapas (`50-maps/`) tienen un dueño humano; no hay un índice global que todos editen a mano.
