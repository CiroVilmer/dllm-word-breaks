---
type: log
status: active
created: 2026-10-28
updated: 2026-10-28
author: franco
written_by: claude-code
tags: [log, gpu, cloud, gcp, issues]
stage: both
branch: "fs/docs-gcp-setup-log"
prompt: "[[2026-10-28-franco-issues-12-14-handoff]]"
related: ["[[runbook-gcp-l4]]", "[[2026-10-22-gcp-education-credits-gpu]]", "[[2026-10-17-compute-accounting]]", "[[stage-2-efficient-planners]]", "[[open-questions]]"]
---

# 2026-10-28 Activación de créditos GCP y lectura de los issues de Juan

> Archivo: `60-logs/2026-10-28-franco-gcp-credits-setup.md`.

## Objetivo de la sesión

Leer los issues que abrió Juan en GitHub (qué piden y cómo encararlos) y activar los 50 USD de créditos educativos de GCP siguiendo [[runbook-gcp-l4]].

## Qué se hizo

- Se pasó a `main` actualizado (`be67a67`) para trabajar sobre el estado actual del repo. El remoto `origin` es HTTPS sin credenciales en esta máquina; se hizo `git fetch`/`pull` por SSH a `git@github.com:CiroVilmer/dllm-planners.git` sin cambiar el remoto.
- Se instaló `gh` 2.103.3 en `~/.local/bin` (release oficial, checksum verificado) y Franco lo autenticó en una terminal propia.
- Se leyeron los issues #12, #13 y #14 (autor `juanwisz`, 2026-10-27, todos marcados "Written by Claude Opus 5.5, not yet human verified"):
  - #12: cómo reportar velocidad en Stage 2 (curva calidad vs reloj, batch 1 y batch máximo, baseline AR). Pide actualizar [[2026-10-17-compute-accounting]].
  - #13: relevar en qué datasets evalúan los papers de planners recientes cada familia y tamaño de modelo; CSV con una fila por (paper, checkpoint, dataset). Solo lectura.
  - #14: spec de experimentos de un tiro con un orquestador que lanza un subagente por `claude -p` (y opcionalmente Codex), con preregistro por experimento. Depende de #12 y #13.
- Parte A del runbook completa para Franco: cupón canjeado, proyecto `dllms-planners-franco` (con "s"), billing "Cuenta de facturación para educación", Compute Engine API habilitada, cuota `GPUs (all regions)` pedida y aprobada.
- Se instaló el Google Cloud SDK 591.0.0 en `~/google-cloud-sdk` (WSL, sin sudo) y Franco hizo `gcloud auth login` con la cuenta institucional; proyecto y zona `us-central1-a` configurados.
- [[runbook-gcp-l4]]: nota de instalación en Linux/WSL (paso 6) y el resultado de la cuota de Franco en el checklist.

## Decisiones

- No crear la VM todavía: se crea recién cuando haya algo para correr, para no gastar crédito (el disco cobra aunque la VM esté detenida).
- Los issues #12-#14 quedan para otra sesión.

## Hallazgos

- Cuotas en `dllms-planners-franco`: `GPUS_ALL_REGIONS` 1, `NVIDIA_L4_GPUS` 1, `PREEMPTIBLE_NVIDIA_L4_GPUS` 1 en `us-central1`, uso 0 [medido: `gcloud compute project-info describe` y `gcloud compute regions describe us-central1`, 2026-10-28]. La global se pidió y se aprobó (dato de Franco); no se registró el tiempo de aprobación. Con Ciro son n = 2 cuentas con cuota aprobada.
- La URL del tarball de gcloud sin `/downloads/` (`.../channels/rapid/google-cloud-cli-linux-x86_64.tar.gz`) da 404; la vigente está en la página de instalación de Google [medido: 2026-10-28].
- Al revisar los issues contra el repo [medido: 2026-10-28, `main` en `be67a67`]: `results/h001-smoke/annotation_human_check.csv` tiene 0 de 50 etiquetas cargadas; CaRE (arXiv 2607.24763), punto de partida de #13, no está en `literature/papers.txt`; los papers de velocidad que cita #12 sí están; `codex` no está instalado en la máquina de Franco.
- Ninguna afirmación de los issues fue verificada contra los papers en esta sesión; siguen como las escribió el agente de Juan.

## Archivos y ramas tocados

- Rama: `fs/docs-gcp-setup-log` (desde `main` en `be67a67`).
- Commits: este log, el prompt de relevo y la actualización de [[runbook-gcp-l4]].
- PR: ninguno.
- Fuera del repo: `~/.local/bin/gh`, `~/google-cloud-sdk` (con symlinks en `~/.local/bin`), `~/.config/gh`, config de gcloud.

## Problemas / bloqueos

- `sudo` y los logins interactivos (`gh auth login`, `gcloud auth login`) no funcionan desde el `!` de Claude Code; hay que correrlos en una terminal aparte.
- No se pudo verificar el presupuesto de 50 USD desde la CLI (requiere habilitar la Billing Budget API); queda chequearlo en la consola.
- El agente asumió por error que la cuota global había venido en 1 por defecto; Franco lo corrigió (la pidió). Corregido antes de escribir este log.

## Próximos pasos

- Confirmar en la consola el presupuesto de 50 USD con alertas.
- Cuando haya algo para correr: Parte B y C de [[runbook-gcp-l4]] (crear la VM, entorno).
- Encarar #13 y #12 (en paralelo, repartibles), después #14. Ver [[2026-10-28-franco-issues-12-14-handoff]].

Sin revisión humana: la lectura y el plan de los issues, y las notas agregadas al runbook.
