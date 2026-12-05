---
type: experiment
status: draft
created: 2026-12-04
updated: 2026-12-04
author: ciro
written_by: claude-code
tags: [experiment, gpu, l4, vm, nemotron, fine-tuning, lora, s3, training, stage-2]
stage: 2
hypothesis: "ninguna (etapa S3 del fine-tuning ft-es: entrenar M1 y M2)"
model: "nemotron-labs-diffusion-3b (nvidia/Nemotron-Labs-Diffusion-3B @ 0d51902da1f8869f83413ce642fab402fa5641e0) + LoRA r 32, alpha 64, dropout 0"
planner: "entrenamiento: M1 (pérdida estándar de máscaras al azar) y M2 (pérdida alineada a PARD, rho 0,5); no hay decodificación"
dataset: "train-v1 (7.206, sha256 4d0d71d7…) y val-v1 (397, sha256 e44d7590…; se usan 256, 128 por fuente)"
commit: "db29adc (rama cv/exp-ft-es-data), worktree ~/dllm-ft-es en fs-l4, dirty: false"
result: "M1 y M2 terminaron 676/676 actualizaciones (H = ⌈3 × 7.206 / 32⌉), exit 0, sin valores no finitos, ~4,1-4,2 h por rama, pico 11,4 GiB. Las dos quedan marcadas `diverged` por la regla de S1: val_fixed 1,0942 → 1,0996 (M1) y → 1,1062 (M2). La pérdida completa de M2 en val baja (m2_native 1,4365 → 1,2974) y su término PARD de train también (l_pard 1,11 → 1,02 por época). La pérdida de máscaras al azar de train baja por época en las dos ramas (M1 1,426 → 1,347) y val_fixed no baja. Que el adapter ajuste los ejemplos de train sin mejorar en val es una lectura [hipótesis]. Huellas calculadas. X4 y el desglose por fracción enmascarada no corrieron. Sin revisión humana."
related: ["[[2026-12-04-ft-es-data]]", "[[2026-12-03-ft-es-smoke]]", "[[2026-12-01-nemotron-spanish-finetune-design]]", "[[ADR-0016-training-in-scope]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# Entrenamiento de M1 y M2 del fine-tuning ft-es (S3, 2026-12-04)

> **Sin revisión humana.** Todo lo `[medido]` corrió en la VM `fs-l4` (proyecto de Franco `dllms-planners-franco`, us-central1-a, g2-standard-8, 1 L4, Standard), en bf16, encadenado después de la generación y el filtro ([[2026-12-04-ft-es-data]]). Lo corrió Claude Code con la autorización de Ciro del 2026-12-04. n = 1 corrida por rama, sin repeticiones ni otras semillas.

Artefactos livianos: `results/ft-es/training/` (logs del encadenado y de cada rama, y por rama `manifest.json`, `log.jsonl` y `sessions.jsonl`; scripts ad hoc en `scripts/`). Los adapters (8 checkpoints de 189 MB) están en la VM y en la laptop de Ciro en `artifacts/ft-es/` (gitignored); los snapshots del optimizador (`state/`) quedaron solo en la VM.

## Objetivo

La etapa S3 del plan (`docs/plans/2026-12-02-nemotron-spanish-finetune.md`, "Stages after the code") y del diseño (§5, §9): entrenar M1 y M2 desde el mismo adapter inicial, con optimizador, scheduler y cursor nuevos y el LR elegido en S1.

## Setup

- **Comandos:** `ft_train.py --arm m1|m2 --data datasets/ft-es/train-v1.jsonl --out artifacts/ft-es/<arm> --lr 5e-5 --micro-batch 4`, una rama después de la otra (no entran juntas en la L4). Encadenado: `results/ft-es/data/scripts/ftes-s2s3.sh`.
- **Régimen** (`runs/<arm>/manifest.json`):
  - AdamW, LR 5e-5, betas (0,9, 0,999), eps 1e-8, sin weight decay;
  - coseno con 21 actualizaciones de warmup, H = 676 (⌈3 × 7.206 / 32⌉);
  - 32 secuencias por actualización (micro-batch 4), `max_len` 1024, 3,002 pasadas por ejemplo;
  - clip de la norma L2 a 1,0;
  - M2: rho 0,5, top-K 200, temperatura del LK 3, eta 0,5.
- **Validación** cada 100 actualizaciones y al final: 256 de los 397 ejemplos de val (128 por fuente), con máscaras fijas (sha `7770538a…`), las mismas en las dos ramas.
- **Mismo orden en las dos ramas** `[medido]`: los ids de ejemplos de las 676 actualizaciones y los hashes de las máscaras al azar coinciden en M1 y M2.

## Resultados

### 1. Ejecución

`[medido]`:

| | M1 | M2 |
|---|---|---|
| inicio → fin (encadenado) | 05:43:43Z → 09:53:51Z | 09:54:01Z → 14:06:24Z |
| horas desde el primer paso | 4,13 | 4,16 |
| actualizaciones | 676 / 676 | 676 / 676 |
| exit / no finitos / cortes | 0 / no / no | 0 / no / no |
| s por actualización (mediana) | 20,42 | 20,59 |
| pico de memoria asignada | 11,41 GiB | 11,41 GiB |
| clip activo | 676 / 676 | 676 / 676 |
| tokens reales / con padding | 6,14 M / 8,82 M | 6,14 M / 8,82 M |

La proyección de S1 era ~4,3 h por rama `[hipótesis de S1]`.

### 2. Validación

`[medido]`, una corrida por rama. Qué es cada número, según `training/trainer.py` `_validate` (corregido después de la revisión de Codex):
- `val_fixed`: la CE simple del alumno, promediada sobre las posiciones de máscaras al azar fijas. Es el tipo de máscara de M1, pero **sin** el peso 1/p_mask de la pérdida de entrenamiento, así que su escala no se compara con `l_rand`.
- `m2_native`: la pérdida **completa** de M2 sobre val, como una actualización: la mitad de los bloques (rho 0,5) con máscara al azar y peso 1/p_mask, y la otra mitad en el estado de PARD (LK + CE sobre el conjunto activo). No es solo PARD: lo de PARD sale aparte en `l_pard` de train.
- `active_len`: el largo medio del conjunto activo de PARD (desde la frontera hasta el primer error del alumno, incluido) en canvases teacher-forced de val.

El paso 0 es M0: el adapter empieza en cero.

| paso | val_fixed M1 | val_fixed M2 | M2 − M1 | m2_native M1 | m2_native M2 | M2 − M1 | active_len M1 | active_len M2 | M2 − M1 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1,0942 | 1,0942 | +0,0000 | 1,4365 | 1,4365 | +0,0000 | 5,477 | 5,477 | +0,000 |
| 100 | 1,1238 | 1,1170 | -0,0068 | 1,4310 | 1,3449 | -0,0861 | 5,617 | 5,655 | +0,038 |
| 200 | 1,1201 | 1,1212 | +0,0011 | 1,4236 | 1,3370 | -0,0866 | 5,655 | 5,924 | +0,269 |
| 300 | 1,1149 | 1,1120 | -0,0029 | 1,4158 | 1,3263 | -0,0895 | 5,792 | 5,944 | +0,152 |
| 400 | 1,1063 | 1,1088 | +0,0024 | 1,4025 | 1,3082 | -0,0943 | 5,736 | 5,839 | +0,103 |
| 500 | 1,1015 | 1,1122 | +0,0107 | 1,4001 | 1,3050 | -0,0951 | 5,832 | 5,900 | +0,068 |
| 600 | 1,0991 | 1,1056 | +0,0065 | 1,3978 | 1,3013 | -0,0965 | 5,869 | 5,913 | +0,044 |
| 676 | 1,0996 | 1,1062 | +0,0066 | 1,4007 | 1,2974 | -0,1033 | 5,891 | 5,902 | +0,012 |

- **Las dos ramas quedan `diverged`** por la regla de S1 (el `val_fixed` final no es ≤ el del paso 0): +0,0054 en M1 y +0,0120 en M2. En las dos hay un salto en las primeras 100 actualizaciones y una bajada después. La regla se pensó como chequeo de seguridad del LR en S1, no como veredicto de S3.
- **M2 baja su pérdida completa en val:** `m2_native` 1,4365 → 1,2974 (−9,7 %), casi todo en las primeras 100 actualizaciones. M1 la baja poco: 1,4365 → 1,4007. Como `m2_native` mezcla las dos ramas, cuánto de la baja de M2 viene de PARD no se lee de acá.
- **`active_len` sube en las dos ramas,** de 5,48 a 5,89 (M1) y 5,90 (M2). M2 sube antes (5,92 en el paso 200) y queda casi igual a M1 al final. Es un indicador de entrenamiento sobre canvases teacher-forced, no los tokens por forward de la decodificación real: eso lo mide S4 `[hipótesis: relación no medida]`.
- El ruido de `val_fixed` entre corridas (otra semilla, 256 ejemplos) **no se midió**; diferencias de ~0,005-0,01 pueden estar dentro de él.

### 3. Pérdida de entrenamiento

`[medido]`, media por época (cada época son ~225 actualizaciones y pasa una vez por los 7.206 ejemplos, con máscaras nuevas; entre paréntesis, el error estándar de la media por actualización). Agregada después de la revisión de Codex: la versión anterior de esta nota leía solo los tramos de 100 y concluía, mal, que la pérdida no bajaba.

| época (actualizaciones) | l_rand M1 | l_rand M2 | M2 − M1 | l_pard M2 |
|---|---|---|---|---|
| 1 (1-225) | 1,4262 (0,023) | 1,4171 (0,023) | -0,0091 | 1,1111 |
| 2 (226-450) | 1,3693 (0,024) | 1,3893 (0,026) | +0,0200 | 1,0429 |
| 3 (451-676) | 1,3469 (0,022) | 1,3571 (0,024) | +0,0102 | 1,0182 |

Dentro de la época 1, con ejemplos que la rama todavía no vio, la dirección depende de cómo se agrupe `[medido]`: por mitades sube (M1 1,408 → 1,444; M2 1,397 → 1,437), y por tramos de 100 baja de las actualizaciones 1-100 a 101-200 (M1 1,4319 → 1,3931; M2 1,4199 → 1,3877). Con este ruido no se puede decir si la pérdida baja o no antes de repetir ejemplos.

Por tramos de 100 actualizaciones: `l_rand` de M2 cubre solo sus bloques de la rama al azar (la mitad), no los mismos bloques que M1, así que la columna de diferencia compara conjuntos de bloques distintos.

| actualizaciones | l_rand M1 | l_rand M2 | M2 − M1 | l_pard M2 | norma grad. M1 | norma grad. M2 |
|---|---|---|---|---|---|---|
| 1-100 | 1,4319 | 1,4199 | -0,0119 | 1,1468 | 3,08 | 3,96 |
| 101-200 | 1,3931 | 1,3877 | -0,0054 | 1,0744 | 3,08 | 3,87 |
| 201-300 | 1,3703 | 1,3895 | +0,0192 | 1,0590 | 3,03 | 3,92 |
| 301-400 | 1,4210 | 1,4359 | +0,0150 | 1,0511 | 3,00 | 3,91 |
| 401-500 | 1,3665 | 1,3712 | +0,0048 | 1,0231 | 2,99 | 3,93 |
| 501-600 | 1,3074 | 1,3169 | +0,0096 | 1,0150 | 2,98 | 3,94 |
| 601-676 | 1,3735 | 1,3954 | +0,0220 | 1,0241 | 2,99 | 3,98 |

- **La pérdida de máscaras al azar de train baja por época en las dos ramas** `[medido]`: M1 −0,079 de la época 1 a la 3 (unos 2,5 errores estándar de la diferencia), M2 −0,060. `val_fixed`, sobre ejemplos que no se entrenan, no baja. Que la baja venga de repetir ejemplos es una lectura `[hipótesis]`: dentro de la época 1 la dirección depende de la agrupación (arriba).
- Los tramos de 100 suben y bajan juntos en las dos ramas, que ven los mismos ejemplos y máscaras. Que eso sea la composición de los batches es una lectura `[hipótesis]`, no está establecido con una corrida por rama.
- `l_pard` de M2 baja de 1,15 a ~1,02.
- La norma del gradiente previa al recorte no baja en ninguna rama (~3,0 y ~3,9).

### 4. Por qué `val_fixed` de M1 no baja

Lecturas de Claude Code, **ninguna medida** `[hipótesis]`:
1. **Ajuste a los ejemplos de train sin generalizar.** La pérdida de train baja por época y `val_fixed` no baja: el adapter aprendería algo de esos ejemplos concretos que no sirve en val. Encaja con la tabla por época; dentro de la época 1 los datos no alcanzan para decir si baja antes de repetir.
2. **Piso alto en ejemplos nuevos.** La fracción enmascarada se sortea entre ~0 y 1 por secuencia; con casi todo el bloque tapado, la incertidumbre es de la tarea. Los datos son las salidas greedy del propio modelo, así que en ejemplos nuevos quedaría poco por aprender. Encaja con `val_fixed`.
3. **Gradiente dominado por ruido y pasos de tamaño fijo.** La norma no baja y el clip actúa siempre; AdamW mueve cada parámetro ~LR por paso aunque la señal sea chica. El salto en las primeras 100 actualizaciones (LR en su pico desde la 21) y la bajada a medida que el coseno baja el LR encajan con esto. En S1, M1 subió a 1e-4 y bajó apenas a 5e-5 en 75 pasos.
4. **M2 baja su término PARD** (`l_pard` 1,11 → 1,02 por época, en train) porque en el estado de PARD el prefijo está a la vista y la continuación greedy es casi determinista: hay pérdida reducible que M0 no aprovecha. Su `val_fixed` sube porque la mitad de sus bloques empuja los pesos hacia ese objetivo.

Descartado `[medido: código]`: dropout (LoRA con dropout 0) y validación en modo de entrenamiento (corre en `eval` y sin gradientes).

Qué las distinguiría: medir la pérdida de los checkpoints sobre una muestra de **train** con las máscaras fijas de val (si baja en train y no en val, es la 1) y el desglose de `val_fixed` por fracción enmascarada, M0 contra los checkpoints de M1 (la 2 contra la 3). Las dos son ~15-20 min de GPU y necesitan un script que no existe. Lo que decide si M1 sirve como control es S4 (MGSM y tokens por forward).

### 5. Huellas de los adapters

`[medido]`: `models/nemotron_lora.py` `adapter_fingerprint`, calculadas en la VM por el encadenado y recalculadas en la laptop después de bajar los adapters: 8 de 8 iguales.

| checkpoint | paso | M1 | M2 |
|---|---|---|---|
| ckpt-p25 | 169 | `18b56cedfdf2fe1e970cf90fa40f0fd2f072f779605de23599f8b996b8649ae2` | `f3dfd111dacc055c2a20adc1cfbf32a9c0686941eeaa2286ff677ebb96fe14f5` |
| ckpt-p50 | 338 | `3d62e20214870c4bf02dfe0113cd68f9e2156fb972da23e08573450e517f8a82` | `185a10b9e75100ec56c003189eead0860a60e8d5e7ce9ed536cea706ce421d2c` |
| ckpt-p75 | 507 | `0f98c054bd8ddfa267e462d4fcc9c72ce1a6a95f220bcaf1d6034bda2a4ae3fe` | `60868d01378bbc6b53318a877b9254977313752a6e49ea91c1f747d11255ba23` |
| ckpt-p100 | 676 | `fca0f00aa34cde3f4b9bdd596b851034f9a4ec5c2acccab5dfcbcb40403478c8` | `c3ec7263f7ccf4d77bf43e7129cfaee2125803c0ddc6e54865e92bf61fe1bb85` |

No se copiaron todavía a `configs/models.yaml` ni al preregistro §2 (siguen `HUMAN-FILL`): si la auditoría frena los datos, hay que reentrenar y las huellas cambian.

### 6. Costo

`[medido]`: la VM estuvo prendida de 01:24:45Z a 14:10:36Z (**12,8 L4-h**: generación 4,25, M1 4,17, M2 4,21, el resto preparación, filtro y carga) y se apagó sola. Se volvió a prender de 17:46:49Z a 17:57:22Z (10,5 min, tope de 2 h) solo para bajar los resultados, y se apagó a mano. A 0,74-0,85 USD por hora `[hipótesis: precios del vault]`, ~10-11 USD.

## Decisiones

- **Ciro** (2026-12-04): entrenar sin esperar la auditoría; dejar que la VM se apague sola al final; prenderla de nuevo solo para bajar todos los resultados y volver a apagarla.
- **Ciro** (2026-12-04, después de ver los resultados):
  - **M1 queda como control** tal como está, sin reentrenar ni correr antes el desglose: S4 dice si se separa de M0. Si está mal: si M1 empeora a M0 por el paso de optimización y no por el piso de la tarea, el contraste M1 vs M2 mezcla las dos cosas.
  - Topes del worker de evaluación: 6,0 / 2,5 / 2,5 L4-h por checkpoint (la propuesta del orquestador).
  - X4 en GPU y el lanzamiento del worker S4 van en el mismo arranque de la VM, para no arriesgar dos stockouts.
- **Claude Code**, con lo que cuesta si está mal:
  - El encadenado siguió a M2 aunque M1 quedó `diverged`: la regla de S1 no frena S3, y M2 tiene su propio objetivo. Si está mal: nada, la decisión de qué hacer con M1 sigue abierta.
  - Las huellas no se pasan todavía a `configs/models.yaml` (arriba).
  - Se bajaron los 8 adapters y los archivos de train y val a la laptop (gitignored), sin los snapshots del optimizador ni la corrida de generación (3,3 GB).

## Desvíos del protocolo

- Entrenamiento antes de la auditoría y antes de las predicciones ([[2026-12-04-ft-es-data]], "Desvíos del protocolo").
- Ciro vio las curvas de validación de las dos ramas (pidió el estado durante M2) antes de escribir sus predicciones de §7: las suyas ya no son ciegas a los logs de entrenamiento. Las de Juan pueden serlo.

## Problemas

- **Corrección después de la revisión de Codex** (2026-12-04): la primera versión de esta nota (y lo que Claude Code le explicó a Ciro durante M2) decía que la pérdida de train de M1 no bajaba en ninguna época. Leía solo los tramos de 100; por época sí baja. En el recheck, Codex marcó también que "solo al repetir ejemplos" depende de la agrupación dentro de la época 1: quedó como hipótesis. También describía `m2_native` como pérdida de PARD, y es la pérdida completa de M2.

- El vigilante de Claude Code en la laptop lo cortó Claude Code por falta de memoria del sistema; no se relanzó. Venció también la sesión de `gcloud` (Ciro hizo `gcloud auth login`).
- El script de empaquetado (`scripts/ftes-pack.sh`, como corrió) pasó `.out` y `.err` al mismo `.txt` y el `.err` pisó al `.out`; los `.out` se bajaron aparte (`*-out.txt`).
- Al volver a prender la VM cambió su IP externa y `pscp` pidió aceptar la clave nueva del host (`echo y |` lo resolvió).

## Lo que no se midió

- X4 en GPU con el código nuevo (fp32) y los adapters entrenados.
- El desglose por fracción enmascarada.
- El ruido de `val_fixed` entre corridas; todo es n = 1.
- Cualquier métrica de decodificación (tokens por forward, MGSM, FLORES+): es S4.
