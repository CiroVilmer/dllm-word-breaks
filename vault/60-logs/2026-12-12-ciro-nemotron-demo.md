---
type: log
status: active
created: 2026-12-12
updated: 2026-12-12
author: ciro
written_by: claude-code
tags: [log, engineering-project, demo, nemotron, fine-tuning, lora, web, speed, l4, vm]
stage: 2
branch: "cv/feat-nemotron-demo"
prompt: ""
related: ["[[2026-12-11-nemotron-demo]]", "[[2026-12-05-ft-es-speed-plan]]", "[[runbook-gcp-l4]]", "[[open-questions]]", "[[engineering-project]]", "[[2026-12-10-franco-ai-fest-prep]]"]
---

# 2026-12-12 Nemotron 3B y el LoRA español en la demo de la AI Fest

> Sesión autónoma de Claude Code, noche del 2026-12-11 al 12 (02:14-06:10Z). Ciro estuvo de 02:37 a ~03:20Z: hizo `gcloud auth login` y dejó dos reglas, no pushear a `main` y pushear la rama al final. Arrancó desde un handoff fuera del vault (`~/Documents/dllm-handoffs/2026-12-11-nemotron-demo.md`, marcado como usado). **Nada de esto tiene revisión humana.**

## Objetivo de la sesión

Sumar Nemotron-Labs-Diffusion-3B y los adapters LoRA M1/M2 a la demo del proyecto de ingeniería para la AI Fest (2026-12-12, laptop de Franco), generar en la L4 de Baltasar y comparar la velocidad del LoRA contra Nemotron sin LoRA de forma justa. Por fases; la fase 1 tenía que poder mostrarse en la feria.

## Qué se hizo

- **Investigación y plan.** Nota [[2026-12-11-nemotron-demo]] (opciones A-E, fases, diseño de velocidad justa) y plan `docs/plans/2026-12-11-nemotron-demo.md` (4 tareas). Ejecución con un subagente por tarea, review por tarea, review final de la rama y review cruzado con Codex.
- **Fase 1, archivo de demo con corridas existentes**, probado contra `main` limpio. Primero salió el v3 y después el v3.1, que es el que vale: `~/Downloads/dllm-demo-runs-20261212-v3.1.tar.gz` (322,7 MB, sha256 `dbd64508…c95f`) con su guía `…-v3.1-LEEME.md`, que también queda en `runs/DEMO-NEMOTRON.md` al extraerlo.
  - Trae el v2, 17 corridas de Nemotron en `runs/aifest/`, las filas de métricas que usa la vista por ítem y el spec de la demo.
  - Se lanza con un solo comando: `serve.py --runs-dir runs/aifest …`.
  - Un subagente independiente revisó la guía número por número (22 afirmaciones). Se corrigieron todas las imprecisiones y re-verifiqué cada número nuevo contra los archivos.
- **Fase 1b, en la rama `cv/feat-nemotron-demo`** (no está en `main`):
  - `/api/compare` acepta corridas del mismo modelo base (`hf_id` y revisión: el base, sus adapters y su modo AR) y un `sample` elegido.
  - La vista por ítem de Benchmarks tiene un link "Comparar en el tiempo" (las primeras 4 celdas en el orden del spec).
  - En corridas por batch, el comparador ya no rankea el tiempo de pared como velocidad, y aclara que el eje es el del batch.
  - El modelo de cada columna se ve entero.
- **Fase 2 en la L4 `cv-l4`** (proyecto de Baltasar, us-central1-c, tope de 4 h con STOP):
  - prendió a las 02:46Z, al tercer intento por falta de stock;
  - 4a, trazas de demo: `demo-aifest-es`, 50 prompts de prosa en español a B = 1, con M0/M1/M2 a PARD τ 0,9 y a top-k k = 4 y el modo AR. 350/350 muestras;
  - 4b-4c, timing justo a B = 1 en MGSM-es: M0, y M1 y M2 con y sin pesos mergeados;
  - 4d, timing crudo en prosa: primeros 25 prompts, M0/M1/M2 mergeados, 2 pasadas. Terminó a las 05:57Z, y la VM se apagó a las 06:01:55Z: 3 h 15 min encendida, unas 3,25 L4-h de las 8 del presupuesto.
- **Vault:** [[runbook-gcp-l4]] (incidente de unattended-upgrades y `systemd-run`), [[2026-12-05-ft-es-speed-plan]] (réplica con M1), [[open-questions]] (prosa).

## Decisiones

- Sin VM al principio (auth vencida): fase 1 con las corridas que había. Después del login de Ciro, la fase 2 corrió la misma noche.
- FLORES+ fuera del archivo (dataset gated).
- Un solo `--runs-dir` (`runs/aifest/`) con copia de las respuestas del chat de s004: la API descarta links que salen de `--runs-dir`.
- Corridas de la demo a B = 1: a B = 32 el `fwd` de la traza es el forward del batch y el visor muestra el eje del batch.
- Sumé M1 a k = 4 y el modo AR al spec de la demo con la VM ya prendida: dos celdas baratas, validadas por el `plan` de la VM.
- El spec de la demo quedó byte a byte igual al de `ffaa350`, porque las corridas registran su sha256. La corrección de su comentario va en el README del kit.
- Tope de la VM en 4 h, dentro de las 8 h del handoff. Rechacé el hallazgo de Codex que pedía 3 h.
- El timing de prosa solo junta datos crudos de las versiones mergeadas sobre 25 prompts, para no pasar el tope de la VM. El reporte espera un modo de `speed_report.py` que no sea solo MGSM.
- El link del ítem queda aunque el spec mezcle modelos base: la negativa del comparador es clara (menor del review final, estacionado).

## Hallazgos

- **"M0 peft-fp32" es el modelo base sin adapter, en bf16**, no algo en fp32. La etiqueta es el valor por defecto de la columna `lora_impl`, y `ft_diagnostics.py` rechaza otro valor en una clave sin adapter `[fuente: scripts/ft_diagnostics.py; [[2026-12-05-ft-es-speed-plan]]]`. Corrige la inferencia del handoff.
- **Velocidad a B = 1 en MGSM-es** (50 ítems, 2 pasadas, `cv-l4`) `[medido: results/ft-es/speed/demo-b1/summary.md]`:
  - M0: 4,414 s por respuesta (4,411 en `fs-l4`);
  - M1 mergeado: 0,840 de M0; sin mergear: 1,471;
  - M2 mergeado: 0,797 de M0; sin mergear: 1,511;
  - tokens por forward y NFE de M0 y M2, iguales a `phase2-b1` en la otra VM.
- **Prosa en español, B = 1, n = 50** `[medido: results/demo-aifest-es/]`:
  - PARD τ 0,9 revela 1,12 tokens por forward en M0 y 1,17 en M2 (AR: 1,00);
  - la mediana de NFE de M2 sobre M0 es 0,975, y M2 usa menos forwards en 29 de 50 prompts;
  - k = 4 revela ~3,5 tokens por forward con 37-39 palabras rotas cada 100 (PARD 0,27-0,39; AR 0,24) y deja cortadas en 512 tokens 16-26 de 50 respuestas.
  - Timing crudo en prosa, primeros 25 prompts, B = 1, 2 pasadas `[medido: runs/speed/demo-prose-b1/b1.csv, sin reporte ni IC]`: M0 tarda 13,9-14,1 s por respuesta, M1 mergeado 13,1 (0,93-0,95 de M0) y M2 mergeado 13,0 (0,92-0,94).
  - Lectura: la ganancia del LoRA se ve en MGSM, no en prosa libre `[hipótesis sobre la causa: confianza baja en texto abierto o dominio del fine-tuning]`. Quedó como pregunta en [[open-questions]].
- **Ejemplos para la demo** `[medido]`:
  - `mgsm-es-0171`: NFE 75 / 61 / 31 para M0 / M1 / M2; es el 3.º de 200 con más diferencia, no un caso típico;
  - `mgsm-es-0040` en `nemo-a-mgsm`: con k = 4 aparecen "resolverPhone" y "ElPhone";
  - `es-hw-049` en prosa: con k = 4 aparecen "conexiónibilidad" y "frutasutas", y PARD queda limpio.
- **Incidente en la VM:** a las 03:07Z unattended-upgrades actualizó `libc6` y `dbus`, re-ejecutó systemd y mató el job que corría en tmux `[medido: journalctl, dpkg.log]`. Se relanzó como `systemd-run`, sin perder muestras.

## Archivos y ramas tocados

- Rama: `cv/feat-nemotron-demo` (worktree `.claude/worktrees/nemotron-demo`), desde `e4ae795`. Se pushea al final como rama; no se mergea a `main` (pedido de Ciro).
- Commits: `a4fc425`..`f3e804f` más el de este log. Código: `6b8c0f5`, `6957293`, `196b890`, `cae62e8`, `620fc5d`, `9ce2d69`, `8f9e2a8`. Configs y kit: `208ab89`, `ffaa350`, `127bf71` y los docs de `specs/aifest_demo/`. Resultados: `4096769` (demo) y `6b83ab6` (velocidad).
- PR: ninguno.
- Fuera del repo:
  - `~/Downloads/dllm-demo-runs-20261212-v3.1.tar.gz` y su `…-LEEME.md`;
  - staging en `~/Documents/dllm-demo-v3-staging`;
  - lo traído de la VM en `~/Documents/dllm-demo-4a` y `-4b`;
  - en la VM, `~/vm-results-backup-20261212/` (resultados sin trackear del 2026-12-09, movidos para poder hacer checkout).
- Worktrees de prueba: `.claude/worktrees/demo-check` y `demo-check2` (`main` + archivo extraído).

## Problemas / bloqueos

- El job de la VM murió una vez por unattended-upgrades (ver Hallazgos); costó ~10 min.
- `bench.py rows` rechaza `es-handwritten-v1` (no es benchmark): `run_gpu.sh` termina con salida 1 después de reportar, y no escribe `GPU_DONE`. Está documentado en el kit.
- Suite completa en la rama: 2 fallas y 1 error, ninguno nuevo `[medido]`.
  - El test de symlink falla también en `main` (permiso de Windows).
  - Los otros dos pasan aislados en `main` y en la rama.
  - `ruff format` marca 3 archivos que esta rama no toca.
  - Web: 373/373.

## Próximos pasos

- **Ciro, a la mañana:**
  - mandarle a Franco `dllm-demo-runs-20261212-v3.1.tar.gz` y su guía;
  - decidir si Franco usa la rama (comparador base vs LoRA) o `main` + archivo, que ya está probado;
  - aceptar o no el review de Codex (la terminal `rev-nemotron-demo` sigue abierta en Herdr);
  - decidir si se borra `cv-l4`, porque el disco cobra.
- Revisión humana de la rama: el cambio de contrato de `/api/compare` (ahora acepta distinto `model.key` con mismos pesos) es una interfaz pública.
- Reporte de velocidad en prosa: modo no-MGSM en `speed_report.py`. Los datos crudos están en `runs/speed/demo-prose-b1/` del worktree (gitignored) y en `~/Documents/dllm-demo-4d`. Faltan además los adapters sin mergear en prosa (otra sesión de VM).
- Fase 3, solo diseño: Nemotron en el servidor de chat (adapter por `max_new_tokens`, `set_adapter`, modelo en la clave de batch; toca ADR-0015) y un panel de velocidad.

## Sin revisión humana

Todo lo de arriba: el cambio de API y web, las cifras de velocidad y de prosa, la guía de la demo y las lecturas.
