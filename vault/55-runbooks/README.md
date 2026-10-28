---
type: map
status: active
created: 2026-10-25
updated: 2026-10-25
author: ciro
written_by: claude-code
tags: [meta, readme, runbook]
stage: both
related: ["[[project-overview]]", "[[conventions]]", "[[runbook-gpu-4090]]", "[[runbook-gcp-l4]]", "[[runbook-trace-viewer]]"]
---

# 55-runbooks

Guías prácticas paso a paso para operar algo: una máquina, un servicio, una herramienta del repo. Un runbook responde "¿qué comandos corro y en qué orden?"; el porqué de las decisiones vive en las notas de research y los ADR que enlaza.

| Runbook | Para qué |
|---|---|
| [[runbook-gcp-l4]] | GPU NVIDIA L4 en Google Cloud con los créditos de la materia: consola, cuota, VM, entorno, corridas y traer resultados. Probado por Ciro (2026-10-22 a 25). |
| [[runbook-gpu-4090]] | La RTX 4090 compartida por SSH. Sin probar todavía. |
| [[runbook-trace-viewer]] | Levantar el trace viewer (API local + web) y abrir corridas de `runs/`. |
| [[runbook-ar-baselines]] | Los baselines autoregresivos: smoke en la laptop, paridad en GPU (la corre una persona) y el script de velocidad AR. Sin correr con pesos todavía. |

Reglas:

- Un runbook por máquina o herramienta, nombre `runbook-<slug>.md`, `type: map` con el tag `runbook` (el esquema de frontmatter no tiene un tipo propio).
- Cada paso dice si está probado (`[medido]`, con fecha y quién) o no (`[hipótesis]`); quien lo corre por primera vez corrige el runbook.
- Los comandos van en bloques que se pueden pegar de a uno.
- Se movieron desde `50-maps/` el 2026-10-25; los enlaces `[[runbook-...]]` siguen funcionando porque Obsidian resuelve por nombre.
