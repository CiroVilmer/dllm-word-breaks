---
type: log
status: active
created: 2026-12-05
updated: 2026-12-05
author: ciro
written_by: claude-code
tags: [log, nemotron, fine-tuning, lora, s2, s3, s4, gpu, l4, vm, worker, reports]
stage: 2
branch: "cv/exp-ft-es-data, cv/exp-ft-es-c1, cv/exp-ft-es-c2, cv/chore-reports-layout, cv/docs-ftes-c1-report, cv/docs-ftes-c2-report y otras (todas mergeadas a main)"
prompt: "[[2026-12-05-ciro-ft-es-speed-options]]"
related: ["[[2026-12-03-ciro-ft-es-data-and-training]]", "[[2026-12-04-ft-es-data]]", "[[2026-12-04-ft-es-training]]", "[[2026-12-05-ft-es-eval]]", "[[2026-12-05-ft-es-lora-forward-cost]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# 2026-12-05 ft-es: datos, entrenamiento y evaluación (S2, S3, S4 checkpoints 1 y 2)

> Consumió el prompt [[2026-12-03-ciro-ft-es-data-and-training]]. La sesión duró del 2026-12-03 a la noche al 2026-12-05. Todo lo `[medido]` corrió en `fs-l4` (proyecto de Franco). **Nada tiene revisión humana**: notas, reportes, lecturas y las decisiones de Claude Code.

## Objetivo de la sesión

Generar los datos completos, entrenar M1 y M2, evaluarlos con el worker (S4) y entender por qué el modelo con adapter no es más rápido.

## Qué se hizo

- **S2, datos** ([[2026-12-04-ft-es-data]]): generación completa en 4,25 L4-h; filtro de 7.603 ejemplos (7.206 train, 397 val); congelamiento por sha256; comando `ft_data.py audit-score`. Ciro decidió no etiquetar la auditoría: la reemplazó un chequeo automático entre extractores.
- **S3, entrenamiento** ([[2026-12-04-ft-es-training]]): M1 y M2 a LR 5e-5, 676 actualizaciones cada una, ~4,2 h por rama. Las dos quedaron marcadas `diverged` por la regla de S1.
- **Revisión cruzada de Codex** de la rama de datos: 10 hallazgos y un recheck. Se arreglaron todos menos uno (el script del encadenado, que se guarda tal como corrió).
- **S4, preparación:** huellas cargadas en el registro y en el preregistro; topes del worker 6,0 / 2,5 / 2,5 L4-h; predicciones de Ciro y Juan registradas como no escritas; scripts de lanzamiento, preflight y auto-apagado para ft-es; `HUMAN_APPROVED` del smoke y del checkpoint 1, creados por Ciro.
- **S4, checkpoints 1 y 2** ([[2026-12-05-ft-es-eval]]): el worker corrió MGSM-es/en con E7, D1, D2, D2b y timing (3,9 L4-h), y FLORES+ en→es (1,7 L4-h). Todos los jobs salieron con exit 0.
- **Arreglo de la GPU de la VM:** kernel 1017 fijado y paquetes de kernel congelados (`results/ft-es/launch/fix-kernel-1017.sh`).
- **Reportes:** `reports/experiment_2_nemotron/` (reorganización pedida por Ciro); `reports/experiment_3_ft_es/checkpoint_1` (19 → 10 páginas, con la sección sobre el costo por forward) y `checkpoint_2` (4 páginas). Los escribieron subagentes y cada uno trae un verificador de números.
- **Análisis del costo por forward** ([[2026-12-05-ft-es-lora-forward-cost]]).

## Decisiones

De **Ciro**:
- Tope de la VM de 18 h y entrenar sin esperar la auditoría.
- Umbral de freno de la auditoría: 10 % de falsos aceptados.
- No etiquetar la auditoría; en su lugar, chequeo automático.
- Las predicciones de §7 no se escriben.
- M1 queda como control.
- Topes del worker 6,0 / 2,5 / 2,5; 80 USD por sesión del worker.
- Lanzar el checkpoint 2 solo con FLORES+ (ya era así).
- Reorganizar los reportes.

De **Claude Code**, con lo que cuesta si está mal:
- No correr X4 aparte antes de S4, porque la puerta del worker corre el mismo módulo. Si está mal: nada, la puerta pasó.
- Volver al kernel 1017 en vez de pasar al driver 580.196.07, para quedar con el mismo driver del entrenamiento. Si está mal: la VM queda con un kernel viejo congelado y hay que revertirlo a mano.
- Pisos de disco de 25 GB para el lanzador (la VM tiene ~28-30 GB libres).

## Hallazgos

- MGSM-es: M2 hace +36 % de tokens por forward que M0 con los mismos aciertos, pero es 23 % más lento en reloj `[medido, una medición de timing]`.
- El adapter está en fp32 y PEFT lo corre sin fusionar: el tráfico de memoria de los tensores intermedios explicaría el ~37 % extra por forward `[hipótesis: aritmética]`. A eso se suma el padding, que diluye el ahorro de forwards.
- Calibrar la confianza de M1 (×1,3) da los tokens por forward de M2 `[medido]`; que esa sea la causa de la ventaja de M2 es una `[hipótesis]`.
- FLORES+: +10 % de tokens por forward y −0,6 chrF++ contra M0 `[medido]`.
- La pérdida de train baja por época y `val_fixed` no; Codex corrigió una lectura mía al respecto ([[2026-12-04-ft-es-training]]).

## Archivos y ramas tocados

- **Ramas:** todas mergeadas a `main` por fast-forward y pusheadas.
- **Commits principales:**
  - `da36063` y `9312cbb` (`audit-score`);
  - `d4403ff` (S2) y `0de102c` (S3);
  - `feba84b` y `457d789` (arreglos de Codex);
  - `0f0eac0` (puertas de S4);
  - `870d0c4` (arreglo del kernel);
  - `27c79d5` y `a62caca` (resultados de los checkpoints 1 y 2);
  - `4ec7b59` (reportes reorganizados);
  - `9aa764d`, `80a1874` y `0132a30` (reportes de ft-es);
  - el commit de este cierre.
- **PR:** ninguno.
- **Fuera de git:** en la laptop, `artifacts/ft-es/` (adapters, snapshots, adapters de S1 y los paquetes de la VM) y `runs/` (generaciones y trazas de S4). En la VM, lo mismo, más el worktree `~/dllm-ft-es` en `cv/ftes-eval` (`b297fe8`).

## Problemas / bloqueos

- **VM ociosa 8 h (02:51-10:52Z del 2026-12-05)** por un error de Claude Code: encontró la GPU sin driver y le preguntó a Ciro cómo seguir con la VM prendida, cuando Ciro había avisado que se iba. Costó ~6-7 USD `[hipótesis: precio]`. Quedó como regla en la memoria de Claude Code: ante un bloqueo, primero se apaga la VM.
- **La GPU no andaba:** las actualizaciones automáticas de Ubuntu instalaron el kernel 1018 sin el módulo de NVIDIA. Ya está arreglado y congelado; Franco debería saberlo, porque la VM es suya.
- **La sesión de `gcloud` venció dos veces** y Ciro tuvo que hacer `gcloud auth login`.
- **El vigilante en segundo plano se cortó** por falta de memoria de la laptop.
- **Crédito:** quedan ~12 USD en el proyecto de Franco `[hipótesis: 17 USD según Ciro, menos ~5 de los checkpoints]`.

## Próximos pasos

- **Prompt** [[2026-12-05-ciro-ft-es-speed-options]]: analizar con datos y con Codex qué opciones valen la pena para que el modelo con adapter sea más rápido, y proponer un plan de medición, sin GPU hasta que Ciro lo apruebe.
- **Checkpoint 3 (barrido de τ):** necesita `results/ft-es/checkpoint-2/HUMAN_APPROVED`.
- **Validar los extractores** (MGSM y FLORES+) con etiquetas humanas.
