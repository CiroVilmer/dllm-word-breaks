---
type: decision
status: accepted
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, environment, tooling]
stage: both
supersedes: ""
related: ["[[ADR-0004-research-before-doing]]", "[[project-overview]]"]
---

# ADR-0002: Repositorio y entorno de desarrollo

## Contexto

El proyecto es solo inferencia (sin entrenamiento) sobre una RTX 4090 de 24 GB, en Windows, con cuatro personas y varios agentes de código trabajando en paralelo sobre el mismo repo. Hace falta un entorno reproducible, liviano, y que no ponga en riesgo el repositorio git.

## Opciones consideradas

1. **Clonar dentro de OneDrive** (donde viven los documentos del grupo). Cómodo, pero se asume que OneDrive sincroniza archivos de `.git` en caliente y puede corromperlos (riesgo señalado en general; no lo verificamos).
2. **Clonar fuera de OneDrive, en `C:\dev`**, nativo en Windows.
3. **WSL2.** Evita diferencias con Linux, pero agrega una capa de GPU y de sistema de archivos que no necesitamos todavía.
4. Gestión de entorno: `uv` + `pyproject.toml` frente a conda/pip sueltos.
5. Configuración de experimentos: Hydra frente a YAML plano + dataclasses.
6. Seguimiento de corridas: W&B / MLflow / DVC / Git LFS frente a archivos planos.

## Decisión

- **Windows nativo, clon en `C:\dev\dllm-planners`. Nunca dentro de OneDrive** (riesgo de corrupción de git).
- **`uv` + `pyproject.toml`** (con `uv.lock` commiteado), **Python 3.11** (fijada en `.python-version`; se revisa cuando se elijan las versiones de torch y transformers para el harness).
- **PyTorch con SDPA** como atención; sin flash-attn al principio.
- **ruff + pytest + pre-commit.**
- **YAML plano + dataclasses** para configs; sin Hydra.
- **Seguimiento de corridas con archivos planos** en `runs/<run_id>/` (en `.gitignore`); los agregados chicos que se quieren conservar van a `results/`. Sin W&B, MLflow, DVC ni LFS.
- Nunca se commitean pesos de modelos, caché de Hugging Face, `.env`, `runs/` ni datos grandes.

## Consecuencias

- Menos dependencias y menos magia: cualquier persona puede reproducir una corrida leyendo el YAML y el directorio de la corrida.
- Sin tracker externo, la trazabilidad depende de disciplina: cada corrida guarda config, commit y trace.
- Si en algún momento hace falta flash-attn, Hydra o un tracker, se decide con un ADR nuevo.
- Los modelos se cargan con revisión de Hugging Face fijada por SHA.

## Estado

`accepted`, 2026-10-17.
