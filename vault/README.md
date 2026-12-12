---
type: map
status: active
created: 2026-10-17
updated: 2026-12-12
author: ciro
written_by: claude-code
tags: [meta, readme, entry-point]
stage: both
related: ["[[project-overview]]", "[[conventions]]", "[[frontmatter]]", "[[glossary]]"]
---

# Vault del proyecto

Base de conocimiento compartida del proyecto de investigación sobre planners de masked diffusion language models en idiomas de alta fertility (UDESA, Procesamiento del Lenguaje Natural). Es un vault de Obsidian que vive dentro del repo `dllm-planners` y se versiona con git. Lo leen y lo escriben las cuatro personas del equipo y sus agentes de código.

## Cómo navegar

1. Empezá por [[project-overview]] (`50-maps/project-overview.md`): el problema, el mecanismo, las dos etapas y el estado final (el proyecto está cerrado; el paper está en `paper-acl/`).
2. Para el vocabulario: [[glossary]].
3. Para decisiones tomadas: la sección "Decisiones" del log; `40-decisions/` solo para contratos de equipo (ver [[conventions]]). Para retomar trabajo de otra sesión: un prompt `open` en `70-prompts/`.
4. Para preguntas sin resolver: [[open-questions]].
5. Para comparar los modelos del proyecto lado a lado: [[models-comparison]].
6. Para operar algo (GPU de la nube, la 4090, el trace viewer): las guías paso a paso de `55-runbooks/` ([[runbook-gcp-l4]], [[runbook-gpu-4090]], [[runbook-trace-viewer]]).

## Mapa de carpetas

| Carpeta | Qué va |
|---------|--------|
| `_meta/` | Convenciones, esquema de frontmatter, glosario y plantillas (`_meta/templates/`). |
| `00-inbox/` | Captura cruda; una persona la revisa y la mueve. |
| `10-research/` | Lo que se sabe antes de experimentar, en cuatro subcarpetas: `papers/` (una nota por paper o método, `ref-*` para los documentos internos), `models/` (una nota por modelo), `concepts/` (notas de concepto) e `investigations/` (research before doing, `YYYY-MM-DD-slug.md`). Ver su README. |
| `20-hypotheses/` | Una nota por hipótesis falsable (`H-NNN-slug.md`). |
| `30-experiments/` | Una nota por experimento. |
| `40-decisions/` | ADRs (`ADR-NNNN-slug.md`), pocos y aprobados por una persona. Las decisiones de reuniones solo si cumplen el criterio. |
| `50-maps/` | Mapas de contenido (MOCs): notas que no tienen contenido propio sino que ordenan y enlazan las demás por tema (`project-overview.md` es la nota de entrada; `stage-1-investigation`, `stage-2-efficient-planners`, `open-questions`, `models-comparison`). |
| `55-runbooks/` | Guías prácticas paso a paso (`runbook-<slug>.md`): qué comandos correr y en qué orden. |
| `60-logs/` | Un log por sesión de agente (`YYYY-MM-DD-<author>-<topic>.md`). |
| `70-prompts/` | Prompts de arranque o relevo entre sesiones (`status: open` / `consumed`). |
| `90-attachments/` | Archivos chicos (hoy, los 4 PDFs del proyecto). |

## Reglas de oro (personas y agentes)

1. **Buscar antes de crear.** Si ya existe una nota sobre el tema, se actualiza; no se duplica.
2. **Un archivo por cosa.** Un concepto, una hipótesis, un experimento, un paper.
3. **Procedencia explícita.** Toda nota lleva `author` y `written_by`; toda afirmación no trivial lleva `[medido]`, `[fuente: ...]` o `[hipótesis]` (nunca una hipótesis redactada como hecho), con cita (paper + sección, o documento + página); lo que ningún humano revisó se señala. Ver [[conventions]] y [[ADR-0007-claims-and-evidence]].
4. **Inbox a curado.** Lo crudo entra por `00-inbox/`; lo que ya tiene forma va a su carpeta con frontmatter completo.
5. **No editar conclusiones ajenas.** No cambiar el `status` ni las conclusiones de la nota de otra persona sin dejar un comentario.
6. **Los ADR `accepted` son inmutables.** Si cambia la decisión, se escribe un ADR nuevo con `supersedes` y el viejo pasa a `superseded`.
7. **Research antes de código.** Antes de construir algo no trivial, nota en `10-research/investigations/` ([[ADR-0004-research-before-doing]]).
8. **Sin índices globales a mano.** Los mapas tienen un dueño humano y se cambian por PR.
9. **Cerrar la sesión con un log.** Al terminar una sesión de agente se escribe un log en `60-logs/` y, si el trabajo quedó a medias, un prompt de relevo en `70-prompts/` (Claude Code: skill `session-wrapup`).

## Idioma

El contenido de las notas va en español; nombres de carpetas y archivos, claves de frontmatter y valores de enum, en inglés; los términos técnicos se quedan en inglés ([[ADR-0003-language-policy]]).

## Más detalle

`_meta/`: [[conventions]] (nombres, enlaces, numeración y colisiones, etiquetas, citas), [[frontmatter]] (esquema completo y trampas de YAML), [[glossary]] y las plantillas.

## Configuración de Obsidian

Se comparte una configuración mínima en `.obsidian/` (`app.json`, `core-plugins.json`, `templates.json`): las notas nuevas van a `00-inbox/`, los adjuntos a `90-attachments/`, se usan wikilinks, y el plugin Templates apunta a `_meta/templates/`. El estado de la ventana y las preferencias personales no se versionan (ver `.gitignore` del vault). Para abrirlo: "Open folder as vault" sobre esta carpeta (`vault/` dentro del repo).
