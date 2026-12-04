---
type: log
status: active
created: 2026-12-03
updated: 2026-12-03
author: ciro
written_by: claude-code
tags: [log, nemotron, fine-tuning, lora, s1, smoke, gpu, l4, vm]
stage: 2
branch: "cv/exp-ft-es-s1"
prompt: "[[2026-12-03-ciro-ft-es-data-and-training]]"
related: ["[[2026-12-03-ciro-ft-es-s1-smoke]]", "[[2026-12-03-ft-es-smoke]]", "[[2026-12-01-nemotron-spanish-finetune-design]]", "[[2026-12-03-ciro-nemotron-finetune-implementation]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# 2026-12-03 S1 del fine-tuning ft-es en la VM de Franco

> Consumió el prompt [[2026-12-03-ciro-ft-es-s1-smoke]]. Todo lo `[medido]` corrió en `fs-l4` (proyecto `dllms-planners-franco`, L4), con OK de Ciro para cada tanda de GPU. **Nada de esta sesión tiene revisión humana**: la nota del smoke, las proyecciones, el cambio al test X4 y las decisiones de Claude Code.

## Objetivo de la sesión

Correr la etapa S1 del fine-tuning en español de Nemotron 3B (datos piloto, tests de GPU, memoria y velocidad, retome, regla del LR, costo) y dejar resuelto lo necesario para generar los datos completos y entrenar.

## Qué se hizo

- **VM:** `fs-l4` arrancó al intento 29 (stockout de L4 en us-central1-a). Worktree aparte `~/dllm-ft-es` (rama `cv/exp-ft-es-s1`) desde un `git bundle`; el checkout de Franco `~/dllm-planners` quedó intacto. Prompts piloto copiados desde la laptop (mismo sha256).
- **S1 completo** ([[2026-12-03-ft-es-smoke]]): generación piloto, filtro, tests de GPU, smoke de memoria y velocidad de los dos brazos, retome con SIGTERM, regla del LR (1e-4, después 5e-5), chequeo ad hoc de X4 en fp32, probe del tope de generación a 960 y proyección del costo.
- **Resultados livianos** en `results/ft-es/smoke/` (64 archivos: logs, manifests, registro de tests, logs por actualización, probe, scripts ad hoc). No incluyen filas de entrenamiento ni adapters; el manifest de la generación va sin `dataset.prompt_ids`.
- **Código:** X4 juzga el delta del bloque parcial en fp32 (1e-2) y registra bf16 sin juzgarlo (`tests/gpu/test_ft_adapter_gpu.py`). No corrió en GPU.
- **Revisión cruzada de Codex** (GPT-6.2-Astra, high): 8 hallazgos y 3 más en el recheck. Se arreglaron todos menos uno, que se dejó para Ciro (ver Problemas).
- **Suite completa:** desde Git Bash, todo verde. 3917 pasan en la corrida completa; las 66 fallas de esa corrida eran del entorno y `test_worker_scripts.py` pasa 92 de 92 aparte. Tardó 30 min con `-n 4` `[medido]`. `ruff` limpio.
- **Merge a `main`** (fast-forward, pusheado): `d48f2bc`.
- **VM apagada** a las 23:20:44Z. Prendida 4,47 h (~3,3 USD a 0,74 USD/h `[hipótesis: precio del vault]`), ~1 h de GPU ociosa.

## Decisiones

De **Ciro**:
- Aceptar 798 ejemplos de train en el piloto (el umbral era 800).
- Correr el probe a 960 antes de apagar.
- Tope de generación **512**.
- Las respuestas de matemática en inglés se siguen descartando; no se pide español en el prompt.
- La regla `not_spanish` queda estricta y `not_spanish_unidentified` se queda.
- **LR 5e-5**, como dio la regla, sin margen a posteriori.
- X4 se juzga en fp32 con 1e-2.
- El clip queda en 1,0.
- Alineación de GSM8K-es: `ordered`.
- Mergear a `main` después de la revisión de Codex.

De **Claude Code**, con lo que cuesta si está mal:
- No correr M2 a 1e-4 después de que M1 divergiera, porque la regla manda las dos ramas a 5e-5 igual. Si está mal: falta ese dato.
- `.log` a `.txt` en `results/` (el `.gitignore` ignora `*.log`).
- Los scripts ad hoc quedan como corrieron; las correcciones de Codex a las proyecciones van en la nota.
- Un NaN en el bloque parcial hace fallar X4 también en bf16. Codex lo objetó en el recheck; decide Ciro.

## Hallazgos

Todo `[medido]` salvo donde se indica; detalle en [[2026-12-03-ft-es-smoke]].
- Generación piloto: 1300 muestras en 0,63 L4-h.
- Filtro: 859 de 1300 (798 train, 61 val). Se corta el 42 % de las generales, y el 15 % de las de matemática sale en inglés.
- Tests de GPU 6/7. El bloque parcial de X4 da 2,625 en bf16 y 2,2e-4 en fp32: ruido de bf16 `[hipótesis apoyada por el chequeo fp32]`.
- Micro-batch 4 entra, con un pico de 11,4 GiB; 20,4 s por actualización y ~445 tokens reales/s.
- Retome idéntico bit a bit en bf16.
- Regla del LR: M1 diverge a 1e-4 (+0,0032); las dos ramas pasan a 5e-5.
- El clip actúa en todas las actualizaciones; la norma da ~3-4.
- Probe a 960: recupera 119 de 237 generales y 101 siguen sin terminar. Las actualizaciones con solo respuestas largas tardan 53,5 s.
- Proyección `[hipótesis]` con tope 512: generación completa ~5,7 h; entrenamiento ~4,3 h por brazo, ~8,6 h los dos.

## Archivos y ramas tocados

- **Rama:** `cv/exp-ft-es-s1`, mergeada a `main` por fast-forward.
- **Commits:**
  - `a47fc18` (X4 en fp32);
  - `3b5330b` (resultados y nota del smoke);
  - `d48f2bc` (arreglos de la revisión de Codex);
  - el commit de este cierre.
- **PR:** ninguno.
- **Vault:**
  - [[2026-12-03-ft-es-smoke]] (nueva);
  - [[open-questions]];
  - [[stage-2-efficient-planners]];
  - [[2026-12-03-ciro-ft-es-s1-smoke]] (consumido);
  - este log;
  - [[2026-12-03-ciro-ft-es-data-and-training]] (nuevo).
- **En la VM** `fs-l4`, como `franco`:
  - worktree `~/dllm-ft-es`, con `datasets/ft-es/` (piloto y probe), `artifacts/ft-es/` (adapters de smoke, LR y probe), `runs/` y `configs/experiments/ft-es-probe-960.yaml` (sin trackear);
  - logs y scripts en `~/ftes-logs/` y `~/ftes-*.sh`;
  - en `~/dllm-planners`, solo la ref `refs/remotes/bundle/main-ftes` y el registro del worktree.
  - La VM quedó TERMINATED, con `max-run-duration` todavía en 10 h.

## Problemas / bloqueos

- **GPU ociosa ~1 h** por dos errores del vigilante de Claude Code:
  - `~` expandido al home equivocado en `sudo -iu franco bash ~/x`;
  - `-match` de PowerShell sin distinguir mayúsculas, que confundió `"stopped"` con `STOP`.
  - Lección: usar rutas absolutas y `-cmatch`.
- **Suite desde PowerShell:** `bash` resuelve al de WSL, y 66 tests de `test_worker_scripts.py` fallan por CRLF. Corriéndola desde Git Bash pasa. Quedó en la memoria de Claude Code.
- **La suite tarda ~30 min con `-n 4`.** Ciro pidió bajarla. Propuesta sin aplicar: `-n 6`, limitar los hilos de torch por proceso y medir con `--durations`.
- **Codex, recheck 1** (para Ciro): con la regla "bf16 registrado, no juzgado", ¿un NaN en bf16 debe hacer fallar X4? Hoy sí falla.
- **El costo de S2 a 960 quedó sin determinar** (escenarios de ~9-10 h y ~13,9 h). Ciro eligió 512 viendo 13,9 h.
- El revisor de Codex (terminal `t4g`) sigue abierto hasta que Ciro acepte el resultado.

## Próximos pasos

Decisiones pendientes de Ciro:
- tope de la VM (propuesta: 18 h, con la VM apagada);
- construir o no el comando de puntaje de la auditoría;
- ADR-0016 (sigue `proposed`);
- el recheck 1 de Codex;
- `results/ft-es/smoke/HUMAN_APPROVED` (antes de S4).

Siguiente sesión, con el prompt [[2026-12-03-ciro-ft-es-data-and-training]]:
1. Generar las respuestas completas, filtrar y exportar la auditoría.
2. Etiquetado humano, congelamiento y predicciones.
3. Entrenar M1 y M2 a 5e-5.
4. Verificar los adapters (X4 en GPU, huellas).
