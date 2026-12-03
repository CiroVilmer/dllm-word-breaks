---
type: log
status: active
created: 2026-12-03
updated: 2026-12-03
author: ciro
written_by: claude-code
tags: [log, nemotron, fine-tuning, lora, implementation, subagent-driven-development]
stage: 2
branch: "cv/feat-ft-es"
prompt: "[[2026-12-03-ciro-ft-es-s1-smoke]]"
related: ["[[2026-12-02-ciro-nemotron-finetune-implementation]]", "[[2026-12-02-ciro-nemotron-finetune-design]]", "[[2026-12-01-nemotron-spanish-finetune-design]]", "[[2026-12-01-nemotron-spanish-finetune-research]]", "[[ADR-0016-training-in-scope]]", "[[open-questions]]"]
---

# 2026-12-03 Implementación del fine-tuning de Nemotron 3B en español (ft-es)

> La sesión arrancó del prompt [[2026-12-02-ciro-nemotron-finetune-implementation]] el 2026-12-02 y terminó el 2026-12-03. Lo escribió Claude Code. **Ninguna conclusión de esta sesión tiene revisión humana.**

## Objetivo de la sesión

Implementar las 12 tareas del plan `docs/plans/2026-12-02-nemotron-spanish-finetune.md`. El trabajo se hizo con desarrollo por subagentes: por cada tarea, un implementador, una revisión de spec y calidad, y rondas de fix. Después vinieron una revisión final de la rama, la revisión cruzada de Codex y un PR. Todo en CPU: las etapas S1-S6 con GPU quedan afuera.

## Qué se hizo

- **Rama.** Se creó `cv/feat-ft-es` desde `cv/docs-nemotron-finetune-design`. Ninguna de las dos ramas de docs estaba en `main` ni en `origin/main` `[medido: git merge-base]`.
- **Las 12 tareas, una por vez.** Cada una tuvo su revisión. Diez de las doce necesitaron una ronda de fix, y todas cerraron limpias:
  1. **Adapter PEFT** (`models/nemotron_lora.py`):
     - prendido solo en pasadas bidireccionales, con apagado forzado;
     - huella (pesos + `adapter_config.json`) en la identidad de la celda;
     - control estricto de claves;
     - registro con `adapter_of`, que solo acepta `nemotron-labs-diffusion-3b`.
  2. **`conf_scale` por celda** para D2, que también compara `batch_agreement`; un test del bench con adapters por el camino real de carga.
  3. **Set de prompts en español:** GSM8K-es alineado con el train de `openai/gsm8k`, más Bactrian-X `es`, con filtros de fuga contra MGSM y FLORES+.
  4. **Specs de generación AR,** el filtro en orden y la auditoría a ciegas del extractor.
  5. **Lienzo, sorteos y pérdidas:** el lienzo, los sorteos con clave y las pérdidas M1/M2 reducidas por actualización. La LK-hybrid se verificó contra 2607.05722 Ec. 6-9.
  6. **Pasadas del maestro y del alumno:** la caché se recorta al prefijo; no se usa el gradient checkpointing estándar.
  7. **Trainer:**
     - actualizaciones de 32 que cruzan épocas;
     - snapshots atómicos;
     - SIGTERM y `--stop-at`, también durante la validación;
     - retome exacto;
     - validación fija estratificada por fuente.
  8. **Tests de aceptación en GPU** (X1, X2, X4, recarga, efecto): escritos y recolectados, **no corridos**.
  9. **Diagnósticos:** D1 (commits de PARD), D2b (comparación de argmax, estratificada por fuente) y timing.
  10. **Tablas lado a lado, veredictos y auditoría:** veredictos Q2 y Q3 con δ = 0,05 como proporción; sensibilidad a salidas vacías; auditoría con diferencia corregida (Dirichlet ½); re-puntaje de FLORES+.
  11. **Evaluación:**
      - 4 specs de evaluación;
      - 8 claves de registro con `fingerprint: HUMAN-FILL`;
      - la preregistración (`specs/ft_es_experiment/`);
      - el worker `ft-es`, con 3 checkpoints, `HF_HUB_OFFLINE=1` y un gate estricto sobre `FT_RECORD`.
  12. **Docs:** `AGENTS.md` (150 líneas), `ARCHITECTURE.md` y los dos README.
- **Revisión final de la rama** ("With fixes", sin críticos) y una tanda de 13 arreglos con re-revisión limpia.
- **Revisión de Codex** (GPT-6.2-Astra, esfuerzo alto, por config personal):
  - 10 hallazgos: 7 confirmados y arreglados, 2 rechazados con motivo, 1 queda para Ciro;
  - la única re-verificación dejó 2 residuales, que también se arreglaron, y 1 rechazado.
- **PR #38** contra `main` (https://github.com/CiroVilmer/dllm-planners/pull/38). Lleva también los commits de las dos ramas de docs, por decisión de Ciro.
- **`pytest-xdist`** agregado al grupo dev (OK de Ciro): usar `-n N`, nunca `-n auto` en el CPU compartido.

## Decisiones

Decisiones de Ciro (2026-12-03):
- un solo PR con las ramas de docs incluidas;
- volver a correr la suite completa;
- agregar `pytest-xdist`;
- gradient clipping a norma L2 1,0 por defecto, logueando la norma previa al recorte;
- aceptar `weight_decay` 0 y lr 0 en la primera actualización;
- mergear el PR #38 a `main` sin esperar a otro revisor ni a S1, y correr el smoke S1 en la VM de Franco.

Decisiones tomadas en la sesión, a revisar por Ciro (motivo y costo en el ledger de la sesión; las de más peso):
- **GSM8K-es se alinea por contenido**, no por índice: misma respuesta y mismo multiconjunto de números, uno a uno, global. El motivo es que los datos no están alineados por índice: solo 5.577 de 7.473 filas comparten la respuesta en el mismo índice `[medido, 2026-12-02]`. El objetivo del diseño (§4), identidad de origen y disjunción con MGSM, se mantiene.
- **Empates de alineación (`--alignment ordered`, por defecto):** se resuelven por orden; el modo estricto queda disponible.
- **Licencia de Bactrian-X** (CC-BY-NC-4.0): aceptada; ya figuraba en la nota de investigación aprobada.
- **Horizonte:** H = ⌈épocas·n/32⌉ con actualizaciones siempre llenas, como dice el diseño. El plan tenía una última actualización parcial por época.
- **Validación fija:** tope de 256 ejemplos, elegidos por round-robin con semilla por fuente. Sin esto, el orden por id daba casi todo Bactrian-X.
- **Q3 (olvido) y límite de detección:** se implementaron en `ft_es.py` (diseño §7).
- **Hallazgos de Codex rechazados:**
  - descarga de pesos en el trainer: no hay contrato de caché, el entrenamiento lo lanza una persona y el README avisa;
  - test de recarga sin B = 32: los tests 1 y 2 ya cubren B = 32 sobre adapters recargados;
  - código de salida 0 en la validación final: el entrenamiento ya terminó.
- **`git_info` no cuenta archivos sin trackear:** se dejó así a propósito, porque alimenta la regla de procedencia de todos los experimentos.

## Hallazgos

- **Conteos de datos** `[medido: corrida de ft_data.py prompts en el laptop, 2026-12-03, sin revisión humana]`:
  - 11.587 prompts: 6.587 de matemática sobre 7.473 (562 por desempate ordenado) y 5.000 de Bactrian-X;
  - piloto: 1.200 de train y 100 de val.
  - Los archivos están en `datasets/ft-es/` (gitignored).
- **Fallas de largo en los pares desempatados** `[medido, sin revisión humana]`: el 2,1 % de los pares desempatados falla el filtro de razón de largos, contra el 0,2 % de los pares estrictos. Algunos `gsm-<idx>` pueden nombrar a un problema hermano `[hipótesis]`.
- **Suite completa** `[medido: corrida por la sesión principal en el laptop de Ciro]`:
  - en `a2dff00`: 3973 passed, 49 skipped, 3 xfailed (1 h 06 min);
  - `ruff check` limpio;
  - `ruff format --check` marca solo 4 archivos previos a la rama.
- **Tests de los oráculos chicos** (NLD de pesos aleatorios con el código remoto real): corrieron en CPU, sin skips. Fijan:
  - que el adapter corre solo en pasadas bidireccionales;
  - que no hay fuga de la caché;
  - el índice del maestro;
  - que el gradiente no cambia según cómo se parta la actualización;
  - el retome bit a bit en CPU fp32.
- **Memoria de entrenamiento en una L4 de 24 GB:** ~11-14 GB por micro-batch de 4 `[hipótesis: aritmética de la sesión]`. Lo mide S1.
- **Prior de la auditoría** `[hipótesis: aritmética del revisor final]`: con 20 concordantes auditados y prior Dirichlet ½, el Q2 corregido por humanos casi nunca puede dar "dentro del margen" (~±0,08 solo por ese estrato con n ≈ 200). Va a [[open-questions]].
- **Ejecución de la suite:** tarda ~45-66 min y la mayor parte es la suite previa. Las tres primeras pasadas: la 2.ª se pudo evitar, y la 3.ª la cortó Claude Code por poca memoria del sistema.

## Archivos y ramas tocados

- **Rama:** `cv/feat-ft-es`, pusheada.
- **Commits:** 31, de `9b0265d` a `fe47538`, más este del vault. Los principales:
  - Task 1: `9b0265d`, `bea3f8a`; Task 2: `6ec5e54`, `95cb2d8`; Task 3: `37f7128`, `edd7b39`; Task 4: `ee27e69`;
  - Task 5: `5cd8c09`, `24dd32a`; Task 6: `8d15f37`; Task 7: `158838f`, `a7b2e39`; Task 8: `77e22f5`, `8612269`;
  - Task 9: `27f7556`, `3f44201`; Task 10: `8afe7f8`, `d54f65b`; Task 11: `5ede7e4`, `6fd4e8a`; Task 12: `b895495`, `a72ce5a`;
  - revisión final: `cee11b6`, `b804d6e`, `160602f`, `5453e0c`;
  - Codex: `73f2e33`, `843ce58`, `56a4c89`, `a2dff00`;
  - deps: `fe47538`.
- **PR:** #38. La revisa Ciro o alguien del equipo. ADR-0016 sigue `proposed`, y la revisión tiene que aceptarlo o mergear sabiendo que no lo está.
- **Archivos nuevos principales:**
  - `src/dllm_planners/models/nemotron_lora.py`, `src/dllm_planners/training/`;
  - `analysis/commit_diag.py`, `analysis/ft_es.py`, `scoring/flores_extract.py`;
  - `scripts/ft_data.py`, `ft_train.py`, `ft_diagnostics.py`, `ft_report.py`;
  - `configs/experiments/ft-es-*.yaml`, `specs/ft_es_experiment/`;
  - `tests/gpu/test_ft_adapter_gpu.py`.

## Problemas / bloqueos

- **Nada corrió en GPU ni con los pesos reales.** S1 es la primera validación real.
- **La 3.ª pasada de la suite** la cortó Claude Code por poca memoria (no fue una falla de tests). Se repitió con el OK de Ciro.
- **Mix-FT (2611.02666):** [[open-questions]] pedía leerlo antes de implementar M2, y solo se leyó el abstract. M2 quedó implementado como dice el diseño.

## Próximos pasos

Prompt de relevo: [[2026-12-03-ciro-ft-es-s1-smoke]].
1. **PR #38:** mergeado a `main` el 2026-12-03 a pedido de Ciro. Falta decidir ADR-0016 (sigue `proposed`).
2. **Decisiones antes de S1:** tomadas por Ciro el 2026-12-03 (ver Decisiones).
3. **S1 en la VM de Franco** (con OK antes de cada job de GPU):
   - generación del piloto (~0,6 h de L4 `[hipótesis]`) y filtro, mirando el conteo `not_spanish_unidentified`;
   - `pytest -m gpu tests/gpu/test_ft_adapter_gpu.py` (calibra las tolerancias);
   - smoke de memoria y velocidad;
   - prueba de retome;
   - regla del LR;
   - nota `vault/30-experiments/<fecha>-ft-es-smoke.md`.
4. **Antes del congelamiento de S2:** modo de alineación (`ordered` o `strict`) y regla de números.
5. **Antes de S4:** tamaño de la auditoría (`n_concordant`) o prior.
6. **Más adelante:** `--durations=30` en una corrida para ver qué tests dominan el tiempo.
