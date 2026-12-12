---
type: log
status: active
created: 2026-12-11
updated: 2026-12-11
author: ciro
written_by: claude-code
tags: [log, public-readiness, readme]
stage: both
branch: "cv/docs-public-readiness"
prompt: ""
related: ["[[project-overview]]"]
---

# 2026-12-11 Auditoría para publicar el repo y README nuevo

> Archivo: `60-logs/YYYY-MM-DD-<author>-<topic>.md`. Un log por sesión; no se edita el de otra persona.

## Objetivo de la sesión

Evaluar si el repo (privado hoy) puede pasar a público, y reescribir el README raíz para contar la investigación tal como terminó (el paper en `paper-acl/`). La sesión arrancó de un prompt de relevo que Ciro guarda fuera del repo y del vault; quedó marcado como usado ahí.

## Qué se hizo

- Auditoría de solo lectura con 10 subagentes en paralelo, uno por área: secretos, datos personales e infraestructura, datos con acceso restringido y licencias de datasets, contenido de terceros, paper y reportes, vault, artefactos de `results/`, código y web, documentación, y lo que GitHub publica además de `main` (issues, PRs, ramas). Verifiqué yo los hallazgos graves leyendo los archivos.
- El reporte con los hallazgos, el arreglo propuesto para cada uno y la recomendación quedó **fuera del repo** a propósito, en la máquina de Ciro: dice dónde está lo sensible. Este log no lo repite.
- `README.md` y `README.en.md` reescritos por un subagente (402 a 102 líneas cada uno), con una pasada de revisión filtrada; cada número se cotejó con `paper-acl/generated/numbers.tex`.
- Limpieza de ramas en GitHub, a pedido de Ciro: de 41 ramas remotas (sin contar `main`) se borraron 40. 35 ya estaban en `main` (33 mergeadas, 2 por squash con el mismo árbol) y 5 sin mergear estaban superadas: `cv/exp-cp1-draft-analysis` (borrador; el reporte final está en `reports/experiment_1/`), `fs/exp-cp4-mechanism` (el análisis está en `results/comparison-final/checkpoint-4/`), `fs/exp-fertility` (reemplazada por `scripts/fertility.py`), `fs/docs-planner-broken-words-spec` (reemplazada por el test planner vs model) y `jw/docs-worker-spec` (el prompt está en `prompt-final.md`). Antes de borrar se guardó un bundle verificado con las 40 ramas y sus SHAs, fuera del repo, en la máquina de Ciro.
- Queda `fs/docs-agents-md-engineering-commands`: documenta en `AGENTS.md` tres flags que existen en el código (`--chat-stub`, `--approve-via`, `--swap-models`) y que `main` no documenta; `AGENTS.md` se cambia por PR.

## Decisiones

- Veredicto: no pasar a público el repo actual tal como está; sí publicar después de resolver los bloqueantes del reporte, con los consentimientos del equipo y una licencia elegida. Motivo: los bloqueantes también están en el historial. `[hipótesis: recomendación de la auditoría, sin revisión humana]`
- Recomendación de camino: un repo público nuevo desde una copia limpia de `main`, dejando este privado con su historial. Motivo: los manifests de las corridas guardan SHAs que una reescritura de historial rompería. Decide el equipo.
- Decisión de Ciro, después de leer el reporte: tres de los cuatro bloqueantes no le parecen graves; el repo actual se hace público tal cual, después de limpiar las ramas (eso resolvió el cuarto bloqueante, una rama). El cambio de visibilidad lo hace él.
- README: se mantiene la convención de `AGENTS.md` (`README.md` en español por defecto, `README.en.md` en inglés). Ciro no pidió cambiarla.
- README: los resultados se atribuyen al paper, con sus salvedades; la frase "no human has reviewed" se cita de `paper-acl/README.md` con fecha, no como hecho actual.
- README: no promete reconstruir los números del paper desde un clon público; el dataset de Hugging Face cubre solo el primer experimento. `[fuente: paper-acl/README.md y paper-acl/analysis/paperlib.py, leídos por el revisor]`
- Revisión del README: se aplicaron los 11 puntos del revisor, después de cotejar con el paper los números que proponía.

## Hallazgos

- Ninguna credencial viva en HEAD ni en el historial de todas las refs. `[medido: barrido de patrones sobre git log --all -p, sin revisión humana]`
- Ninguna key de anotación en todo el historial. `[medido, sin revisión humana]`
- Hay contenido que no se puede publicar tal cual (datos con acceso restringido, contenido de terceros, una comunicación privada, una rama sin mergear); el detalle está en el reporte local. `[medido, sin revisión humana]`
- Docs desactualizados que conviene cerrar antes de publicar: el estado de `ARCHITECTURE.md`, [[project-overview]] (sigue en octubre), `results/README.md`, y links a `paper/`, que ya no existe. `[medido: lectura y chequeo de links, sin revisión humana]`
- No hay LICENSE ni CITATION.cff. `[medido]`

Ninguna de estas conclusiones la revisó una persona.

## Archivos y ramas tocados

- Rama: `cv/docs-public-readiness` (worktree aparte; otra sesión trabaja en el checkout principal).
- Commits: `1e9843f` (README en ambos idiomas) y el de este log.
- PR: ninguno. Push directo a `main` (fast-forward) a pedido de Ciro.
- Ramas remotas: 40 borradas (lista arriba).
- Un subagente corrió `uv run --frozen ruff check .` y eso creó un `.venv` en el worktree (gitignored).

## Problemas / bloqueos

- Se denegó el permiso para borrar el scratchpad de la sesión: quedan ahí volcados del historial (unos 600 MB) y una copia local del FLORES+ gated. Borrarlos a mano.

## Próximos pasos

- Ciro cambia la visibilidad del repo.
- Pendientes del reporte que siguen abiertos: licencia (no hay ninguna), `CITATION.cff`, y docs desactualizados (`ARCHITECTURE.md`, [[project-overview]], `results/README.md`).
- Abrir un PR desde `fs/docs-agents-md-engineering-commands` o borrarla.
