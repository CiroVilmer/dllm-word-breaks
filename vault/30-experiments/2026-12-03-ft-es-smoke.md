---
type: experiment
status: draft
created: 2026-12-03
updated: 2026-12-03
author: ciro
written_by: claude-code
tags: [experiment, gpu, l4, vm, nemotron, fine-tuning, lora, s1, smoke, memory, resume, lr, stage-2]
stage: 2
hypothesis: "ninguna (smoke S1 del fine-tuning ft-es antes de S2 y S3)"
model: "nemotron-labs-diffusion-3b y nemotron-labs-diffusion-3b-ar (nvidia/Nemotron-Labs-Diffusion-3B @ 0d51902da1f8869f83413ce642fab402fa5641e0); LoRA r 32, alpha 64"
planner: "generación de datos: AR (top-k k = 1), greedy, 512 tokens, batched B = 32; entrenamiento: M1 (pérdida estándar) y M2 (pérdida alineada a PARD); tests de GPU: PARD (threshold-prefix τ = 0,9) y AR"
dataset: "prompts-pilot-v1 (1200 train + 100 val, gitignored) → train-pilot-v1 (798) y val-pilot-v1 (61); tests: mgsm-cot-0shot-v1-main (es)"
commit: "54c6cba (main con el PR #38), worktree ~/dllm-ft-es en fs-l4, rama cv/exp-ft-es-s1, dirty: false"
result: "S1 completo. Generación piloto 0,63 L4-h; filtro 798 train / 61 val (Ciro aceptó 798); tests de GPU 6/7 (X4 bloque parcial 2,625 > 2,5 en bf16, 2,2e-4 en fp32: ruido); micro-batch 4 entra (pico 11,4 GiB), 20,4 s por actualización, ~445 tokens/s; retome idéntico bit a bit; regla del LR: M1 divergió a 1e-4, las dos ramas pasan a 5e-5 → LR 5e-5; probe a 960 tokens: recupera 50 % de las generales cortadas; S2+S3 proyectado ~14,3 L4-h con tope 512 (elegido) y ~24-29 con 960. Sin revisión humana."
related: ["[[2026-12-01-nemotron-spanish-finetune-design]]", "[[2026-12-03-ciro-nemotron-finetune-implementation]]", "[[2026-12-03-ciro-ft-es-s1-smoke]]", "[[ADR-0016-training-in-scope]]", "[[2026-11-28-nemotron-smoke]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# Smoke S1 del fine-tuning ft-es en la L4 (2026-12-03)

> **Sin revisión humana.** Todo lo `[medido]` de abajo corrió en la VM `fs-l4` (proyecto de Franco `dllms-planners-franco`, us-central1-a, g2-standard-8, 1 L4 de 23 GB, Standard), en bf16 salvo donde dice fp32. Lo corrió Claude Code con la autorización de Ciro del 2026-12-03 para S1 completo. n = 1 corrida por configuración, sin repeticiones salvo donde se dice. Las decisiones de la regla del LR y las propuestas de calibración son para que Ciro las revise. Las deja asentadas con `results/ft-es/smoke/HUMAN_APPROVED`, que Claude Code no escribe.

Artefactos: `results/ft-es/smoke/` (logs del encadenado, manifest del filtro, registro de los tests de GPU, logs por actualización de los smokes y de las corridas de LR, chequeo fp32 de X4, y en `scripts/` los scripts ad hoc que corrieron en la VM). Los datos de entrenamiento (`datasets/ft-es/`) y los adapters (`artifacts/ft-es/`) quedan solo en la VM: no se commitean.

## Objetivo

La etapa S1 del plan (`docs/plans/2026-12-02-nemotron-spanish-finetune.md`, "Stages after the code") y del diseño (§9 S1): primer contacto del código de entrenamiento con la GPU y con los pesos reales.
1. Generar y filtrar los datos piloto.
2. Correr los tests de aceptación de GPU y medir sus deltas para calibrar las tolerancias.
3. Medir memoria y throughput de cada brazo.
4. Probar el retome en GPU.
5. Aplicar la regla fija del LR.
6. Recalcular el costo contra los 35 USD.

## Setup

- **Entorno** `[medido]`: Ubuntu 24.04.5, Python 3.11.18, torch 2.9.1+cu128 (CUDA 12.8), transformers 4.57.6, peft 0.22.0, driver 580.178.04 (CUDA 13.0 en `nvidia-smi`), 8 vCPU, 31 GB de RAM, L4 con 22,0 GiB visibles. Pesos del 3B ya en el caché de la VM, snapshot `0d51902d…` (la revisión fijada).
- **Código:** worktree aparte `~/dllm-ft-es` (rama `cv/exp-ft-es-s1` en `54c6cba`), llevado con `git bundle` (la VM no tiene credenciales de git). El checkout de Franco `~/dllm-planners` (en `9f8992b`, con resultados sin trackear) quedó intacto. `.env`, `.cache` (LID, diccionarios) y los datasets de benchmarks se enlazan desde ese checkout.
- **Prompts piloto:** copiados de la laptop de Ciro, no regenerados (`prompts-pilot-v1.jsonl`, sha256 `4ab2784d…`, 1300 ítems: 1200 train, 100 val).
- **VM:** prendida a las 18:52Z (intento 29 de arranque por falta de L4 en la zona), con `max-run-duration` 10 h. GCP no deja sacar ese tope con la VM prendida.
- **Comandos** (encadenados en tmux, logs en `~/ftes-logs/`):
  - `bench.py run configs/experiments/ft-es-gen-pilot.yaml --no-report`
  - `ft_data.py filter --run runs/ft-es-gen-pilot-nemotron-labs-diffusion-3b-ar-ar-b32-s0 --dataset datasets/ft-es/prompts-pilot-v1.jsonl --tag pilot-v1`
  - `FT_RECORD=~/ftes-logs/s1-adapter-acceptance.json pytest -m gpu tests/gpu/test_ft_adapter_gpu.py tests/gpu/test_ft_losses_gpu.py -v -s` (adapter aleatorio; el registro va fuera de `results/ft-es/checkpoint-1/`)
  - `ft_train.py --arm m1|m2 --data datasets/ft-es/train-pilot-v1.jsonl --out artifacts/ft-es/smoke-<arm>-mb4 --max-steps 6 --micro-batch 4`
  - retome: lo mismo con `--out artifacts/ft-es/smoke-m1-resume-mb4`, SIGTERM a mitad de la actualización 4, y después `--resume`
  - LR: `ft_train.py --arm m1|m2 ... --max-steps 75 --lr 1e-4|5e-5 --micro-batch 4 --stop-at 04:35`

## Resultados

### 1. Generación piloto

`[medido]`: 1300 muestras en 41 batches de B = 32, de 18:56:32Z a 19:34:39Z: **38 min (0,63 L4-h)** con la carga del modelo, ~1,76 s por muestra. El plan estimaba 0,72 h con constantes de fallback.

### 2. Filtro

`[medido]` sobre las 1300 salidas:

| fuente | muestras | quedan (train / val) | capped | not_spanish | wrong_answer | not_spanish_unidentified |
|---|---|---|---|---|---|---|
| gsm8k-es | 739 | 565 (525 / 40) | 15 | 108 (15 %) | 51 (7 %) | 1 |
| bactrian-x | 561 | 294 (273 / 21) | 237 (42 %) | 30 | — | 5 |
| **total** | 1300 | **859 (798 / 61)** | 252 | 138 | 51 | 6 |

- Sobreviven los dos splits. `too_long`, `empty` y `truncated` son 0.
- **Train = 798, dos menos que el mínimo de 800** del plan para la regla del LR. **Ciro decidió aceptar 798 sin completar** (2026-12-03). El sentido del umbral (que 3 pasadas no sean pura repetición) se cumple igual.
- El sesgo de la mezcla cambia: los prompts de train eran 57 % matemática y 43 % general; lo que queda es 66 % y 34 %.
- Mirada a los rechazos (`[medido]` sobre muestras chicas, lectura de Claude Code sin revisión humana):
  - **`not_spanish` en matemática:** casi todas son **respuestas en inglés** a prompts en español (89 de 108 tienen " the ", 80 "answer"). Hay falsos positivos: respuestas en español con mucho LaTeX y números (ej. `gsm-4399`), porque la regla pide que *todas* las líneas de ≥ 5 palabras salgan `es`.
  - **`capped` en generales:** son respuestas en español bien formadas que pasan los 512 tokens; solo 6 de 237 terminan en algo que parece un loop. **Con el tope actual se pierden datos buenos.**
  - **`not_spanish` en generales:** mezcla de verdaderos (ej. una respuesta en francés) y falsos positivos (ej. una sinopsis con títulos en inglés).
- `not_spanish_unidentified` (la regla que agregó la implementación): 6 de 1300. Saca poco; decide Ciro si se queda.

### 3. Tests de GPU (adapter aleatorio r 32, seed 0)

`[medido]`: **6 pasan, 1 falla** (28 min, 19:36-20:04Z). Pico asignado: M0 9,95 GiB, con adapter 10,15 GiB.

| test | resultado | lo medido |
|---|---|---|
| X1 (modo AR idéntico con adapter) | pasa | B = 1 16/16 y B = 32 32/32 idénticos; 0 llamadas LoRA en AR |
| X2 (PARD idéntico con el adapter apagado) | pasa | B = 1 16/16 y B = 32 32/32 idénticos |
| reload (ida y vuelta en una base nueva) | pasa | 364 tensores iguales, Δlogit 0,0, PARD 4/4, X1/X2 B = 1 16/16 |
| el adapter cambia PARD | pasa | Δlogit 7,2-10,3; 0/32 idénticos a M0 (primera divergencia en el token 62-175) |
| X4, leak y prefijo | pasa | leak 0,0; prefijo del teacher 0,0; otra fila 0,0 y 0,0; fila propia 4,68 y 3,74; solo-prefijo 0,69; el teacher ve el cambio (14,7); teacher index alineado 1,0, ±1 en 0,0 |
| **X4, bloque parcial** | **falla** | canvas reconstruido bien, bloque parcial visto, filas comparadas 32 y 59; **max Δlogit student vs decoder = 2,625 > 2,5** |
| pérdidas en GPU (`test_ft_losses_gpu.py`) | pasa | — |

**Chequeo ad hoc de X4 en fp32** (`results/ft-es/smoke/x4-fp32.json`; script `results/ft-es/smoke/scripts/s1_x4_fp32.py`). Es la misma función del test (`x4_partial_block`) con el mismo adapter aleatorio, cargado por `attach_adapter`, en bf16 y en fp32, guardando el máximo |Δlogit| de cada (forward, fila) `[medido, un par de prompts, una corrida por dtype]`:

| dtype | comparaciones | mediana | p90 | máximo | > 2,5 | > 1 | pasa | pico |
|---|---|---|---|---|---|---|---|---|
| bf16 | 91 | 0,68 | 1,25 | **2,625** | 1 | 16 | no | 7,6 GiB |
| fp32 | 87 | 7,5e-5 | 1,3e-4 | **2,2e-4** | 0 | 0 | sí | 14,9 GiB |

- bf16 reproduce el fallo del test con el mismo valor (2,625) y el mismo token de stop (1617).
- En fp32 el student de entrenamiento y el decoder coinciden hasta ~2e-4. Leo el fallo en bf16 como **ruido numérico entre dos caminos que arman el caché distinto, no como un error de lógica** `[hipótesis apoyada por este chequeo]`. Es el mismo patrón que la paridad de difusión del smoke de Nemotron ([[2026-11-28-nemotron-smoke]]).

**Calibración propuesta** (para que decida Ciro; ninguna se aplicó al código):
- `SAME_PATH_ATOL` (1e-2): todos los chequeos del mismo camino dieron **0,0 exacto**. Se puede dejar 1e-2 (margen) o bajarlo a 0.
- `MOVE_MIN` (0,1): los cambios esperados dieron 0,69-14,7, muy arriba. Se puede dejar.
- Teacher index (0,9 y +0,5): dio 1,0 y 0,0. Se pueden dejar.
- `CROSS_PATH_ATOL` (2,5): en bf16 el ruido entre caminos llegó a 2,625 acá y a 1,64 en el smoke de Nemotron. Con eso, una tolerancia en bf16 que no falle por ruido (≥ ~3-4) casi no distingue un error real. **Propuesta:** juzgar `partial_block` (y `prefix_only_delta`) en fp32 con 1e-2 (lo medido es 2,2e-4) y reportar bf16 sin juzgarlo. Es lo que ya hace el chequeo de padding de `nemotron_smoke`. **Hay que resolverlo antes de S4:** el gate del worker corre este módulo entero con `FT_REQUIRE_KEYS=1` sobre los adapters entrenados, y es probable que falle por ruido `[hipótesis]`. No hace falta para S3 (entrenar).

### 4. Memoria y velocidad (micro-batch 4, 32 secuencias por actualización, 6 actualizaciones por brazo)

`[medido]`, n = 6 actualizaciones por brazo:

| | M1 | M2 |
|---|---|---|
| pico asignado (torch) | 10,44 GiB | 10,47 GiB |
| s por actualización (mediana) | 20,3 | 20,5 |
| tokens reales / s | 446 | 440 |
| tokens con padding / s | 630 | 622 |
| tokens reales por actualización (media) | 9053 | 9053 |
| `val_fixed` paso 0 → 6 | 0,682 → 0,675 | 0,682 → 0,664 |

- Micro-batch 4 entra con margen; no hizo falta bajarlo. En las corridas largas de LR el pico llegó a 11,40 GiB (M1, 1e-4).
- ~1,6 M tokens reales por hora, **2-3 veces menos** que los 3-4,5 M/h que suponía el diseño (§10, aritmética).
- **Gradient clip:** la norma previa al recorte fue 2,9-4,9 en las 12 actualizaciones y el clip a 1,0 actuó en todas. El optimizador es AdamW: escalar todos los gradientes por una constante casi no cambia su paso (salvo por `eps`), así que el tamaño del paso lo sigue marcando el LR. Lo que hace el clip es igualar el peso de cada actualización dentro de los momentos de Adam `[hipótesis: propiedad de Adam, no medida acá]`.

### 5. Retome

`[medido]`, M1, micro-batch 4, H = 6, una prueba:
- SIGTERM durante la actualización 4, en el micro-batch 5 de 8: el registro `stop` guardó el paso 3 (`snap-000003-0`) y salió con código 3.
- `--resume` desde el paso 3, sin cambios de procedencia, terminó con código 0.
- Contra la corrida sin corte (`smoke-m1-mb4`): pérdidas, normas de gradiente, LR, ids de ejemplos y hashes de las máscaras de los 6 pasos **idénticos**; `val_fixed` de los pasos 0 y 6 idénticos; los 364 tensores de `ckpt-p50` y `ckpt-p100` **idénticos bit a bit** (diferencia máxima 0).
- El trainer esperaba posible deriva en bf16 `[hipótesis: kernels no deterministas]`; en esta prueba no la hubo.
- No se probó un corte duro (`kill -9`, que retoma desde el último snapshot) ni M2.

### 6. Regla del LR (H = ⌈3 × 798 / 32⌉ = 75)

Exposición realizada: 75 × 32 = 2400 secuencias sobre 798 ejemplos = **3,008 pasadas** (las últimas 6 secuencias son de una cuarta época). Warmup de 1 actualización (lr 0 en la primera, aceptado por Ciro). La validación fija usa 61 ejemplos y 5329 posiciones enmascaradas (sha `291932e8…`), las mismas en los dos brazos.

| brazo | LR | `val_fixed` paso 0 → 75 | `diverged` | `m2_native` 0 → 75 | prefijo activo 0 → 75 | clip activo |
|---|---|---|---|---|---|---|
| M1 | 1e-4 | 0,6821 → 0,6853 (+0,0032) | **sí** | 1,180 → 1,144 | 6,38 → 6,68 | 75/75 |
| M2 | 1e-4 | no corrido | — | — | — | — |
| M1 | 5e-5 | 0,6821 → 0,6797 (−0,0023) | no | 1,180 → 1,152 | 6,38 → 6,54 | 75/75 |
| M2 | 5e-5 | 0,6821 → 0,6587 (−0,0234) | no | 1,180 → 1,036 | 6,38 → 6,90 | 75/75 |

`[medido]`, una corrida por celda:
- **Resultado de la regla: LR = 5e-5 para S3.** M1 divergió a 1e-4; las dos ramas a 5e-5 no divergen; no hubo `nonfinite`.
- Tiempo por corrida de 75 actualizaciones: 26-27 min (20,3-20,8 s por actualización, mediana). Pico asignado 11,40 GiB en las tres.
- Norma del gradiente previa al recorte (mediana por tramo de 15): M1 2,8-3,3, M2 3,7-4,3; sin tendencia a bajar.
- La divergencia de M1 a 1e-4 es +0,0032 sobre una validación de 61 ejemplos: la regla no tiene margen de ruido y no se midió el ruido de `val_fixed` entre corridas.
- Esto es una regla de seguridad sobre datos piloto, no una comparación de brazos: no se lee nada sobre M1 vs M2 de estos números.

### 7. Probe del tope a 960 (pedido por Ciro después del smoke)

Las 252 respuestas piloto cortadas en 512 (237 generales y 15 de matemática) se regeneraron con `max_new_tokens` 960, para que prompt + respuesta entren en el `max_len` de 1024 del trainer. Se filtraron y se corrió un smoke de entrenamiento de M1 de 4 actualizaciones con las que terminaron. Ese smoke es el peor caso, porque solo tiene respuestas largas. Artefactos en `results/ft-es/smoke/probe960/`; scripts en `scripts/s1-probe.sh` y `scripts/s1_probe_analysis.py`.

`[medido]`:
- **Generación:** 21 min para 252 muestras. Los batches tardan 139 s en promedio, contra 51 s a 512; son 0,145 s por paso de decode, contra 0,100.
- **Filtro de las 237 generales:** 119 se recuperan (114 train, 5 val). **101 siguen sin terminar a 960 (42,6 %, sin EOS)**: 98 quedan como `capped` y 3 como `too_long`, porque `too_long` se chequea primero. En total hay 5 `too_long` y 15 `not_spanish`. De las 15 de matemática se recuperan 2.
- **Largo de las recuperadas** (train): media 712 tokens, mediana 708, p90 891, máximo 958.
- **Entrenamiento:** micro-batch 4 entra, con un pico de 12,0 GiB. Una actualización de solo respuestas largas tarda 53,5 s (mediana), contra 20,3 s con la mezcla del piloto.
- **Modelo de costo por actualización**, ajustado sobre las 241 actualizaciones del día: `s ≈ −6,1 + 1,885 × (miles de tokens computados)`, con un residuo de ±1,2 s. Los tokens computados se reconstruyen de los ids de cada actualización como filas × (prompt más ancho + bloques de respuesta × 32), incluido el relleno izquierdo del prompt. La reconstrucción se validó contra otra cantidad, `keep` (sin el relleno izquierdo), que coincide con el `tokens_padded` del log en 241 de 241 actualizaciones. Las actualizaciones arman micro-batches de 4 ejemplos consecutivos sin ordenar por largo, así que una respuesta larga obliga a rellenar a sus compañeras.

Proyección `[hipótesis]`: tasas del piloto y del probe por fuente aplicadas al set completo, 10 simulaciones del empaquetado, validación incluida.

| | tope 512 | tope 960 |
|---|---|---|
| ejemplos de train | ~7.320 | ~8.380 |
| mezcla matemática / general | 66 / 34 | ~57 / 43 |
| tokens reales por época | 2,08 M | 2,88 M |
| H (actualizaciones por rama) | 687 | 786 |
| S2, generación | ~5,7 h | sin determinar (escenarios: ~9-10 h y ~13,9 h) |
| S3, por rama | ~4,3 h | ~7,2 h |
| S3, las dos ramas | ~8,6 h | ~14,5 h |

**Correcciones de la revisión de Codex** (2026-12-03), aplicadas a mano a la tabla; `probe-analysis.json` conserva los valores que dio el script:
- **Validación:** el script dividió el overhead de cada corrida por dos validaciones, pero en el intervalo cronometrado entra una sola (la del paso 0; el reloj arranca después de cargar el modelo y la validación final va después de la última fila). El costo por ejemplo de validación queda en ≤ 0,63 s, no ≤ 0,32, y S3 suma ~0,2 h por rama: 512 pasa de 4,1 a 4,3 h por rama, y 960 de 7,0 a 7,2 h.
- **S2:** el script sorteó 32 largos de respuesta al azar por batch, pero el bench arma los batches ordenando por largo de prompt. Las dos cifras para 960 son **escenarios**, no estimaciones: ~13,9 h si las fuentes se mezclan al azar (el script) y ~9-10 h si los batches quedan separados por fuente (cuenta a mano). En el piloto, 26 de los 41 batches canónicos mezclaban matemática y generales (lo vio Codex en el manifest), así que ninguno de los dos extremos está establecido. El costo de S2 a 960 queda **sin determinar** hasta recalcularlo con los largos por ítem y los batches canónicos; esos largos quedaron en la VM. Para 512 se usa la tasa medida del piloto (1,76 s por muestra, con la carga): ~5,7 h.

Una alternativa sin medir: quedarse en 512 y subir los prompts generales de 5.000 a ~7.250 recuperaría la mezcla ~57/43 con ~8.500 ejemplos por unas 2 h más entre S2 y S3 `[hipótesis: aritmética con las tasas del piloto]`.

### 8. Costo recalculado

`[hipótesis]`: tasas del piloto aplicadas al set completo, a ~0,74 USD por L4-hora (estimación del vault).
Con la proyección corregida de la sección 7 (tope 512, el que eligió Ciro):
- **S2:** ~5,7 L4-h (diseño: ~6,5).
- **S3:** ~4,3 h por brazo, ~8,6 h los dos (diseño: 4,5-7).
- **Total que falta** (S2, S3 y los 4,6 h del §10 para S4, D2, E5 y E2): **~19 L4-h, ~14 USD**. Con tope 960 serían ~29-33 L4-h en los dos escenarios de S2, ~21-24 USD. Los dos entran en los 35 USD; ninguno incluye el tiempo ocioso de la VM.
- **Gastado hoy:** la VM estuvo prendida de 18:52:20Z a 23:20:44Z, **4,47 L4-h** (~3,3 USD), y ~1 h de eso fue GPU ociosa.

## Decisiones

- **Ciro** (2026-12-03): aceptar 798 ejemplos de train sin completar hasta 800; correr el probe a 960 antes de apagar; las decisiones de la sección "Decisiones de Ciro después del smoke".
- **Claude Code**, con lo que cuesta si está mal:
  - Copiar los prompts piloto desde la laptop en vez de regenerarlos en la VM: mismos bytes (sha256 igual). Si está mal: nada, la generación es determinista.
  - Worktree aparte en la VM. Si está mal: un directorio para borrar.
  - No correr M2 a 1e-4 después de que M1 divergiera: la regla manda las dos ramas a 5e-5 de todos modos, así que M2 a 1e-4 no cambiaba la decisión (~27 min ahorrados). Si está mal: falta el dato de M2 a 1e-4 para saber si diverge sola.
  - `FT_RECORD` en `~/ftes-logs/` y no en `results/ft-es/checkpoint-1/` (lo pedía el prompt).
  - Chequeo ad hoc en fp32 de X4 (bloque parcial). Si está mal: 1 min de GPU.
  - En `results/ft-es/smoke/`: los `.log` pasan a `.txt` (el `.gitignore` ignora `*.log`), y el manifest de la corrida de generación va sin `dataset.prompt_ids` (son los token ids de los prompts de entrenamiento).

## Problemas

- **GPU ociosa ~1 h en total**, por errores del vigilante de Claude Code:
  - ~23 min (20:15-20:38Z): el encadenado frenó antes del paso 7 por un `HOLD` que había quedado.
  - ~36 min (21:05-21:41Z): el vigilante buscaba el log en el home equivocado y no avisó que M1 divergió.
- La VM tiene un tope de 10 h desde las 18:52Z. Para dejarla prendida sin límite hay que apagarla, sacarle el tope y volver a prenderla (con riesgo de stockout).

## Decisiones de Ciro después del smoke (2026-12-03)

Las tomó con las opciones y recomendaciones de Claude Code. Cada una indica lo que cuesta si está mal.
1. **Tope de generación: 512.** El 42 % de los prompts generales se corta en 512 tokens con respuestas buenas. Antes de decidir se corrió un probe a 960 (sección 7). Ciro eligió con la tabla previa a las correcciones de Codex (S2 ~13,9 h a 960). Después de la revisión, el S2 a 960 queda sin determinar (escenarios de ~9-10 h y ~13,9 h). Aun en el escenario barato, 960 cuesta ~10 L4-h más que 512 por ~14 % más ejemplos `[hipótesis]`. Si está mal: la mezcla queda 66/34 y faltan respuestas generales largas.
2. **Respuestas en inglés a matemática (15 %):** se siguen descartando, sin pedir español en el prompt. Si está mal: ~960 ejemplos de matemática menos, y una posible selección hacia los problemas que el modelo ya contesta en español `[hipótesis]`.
3. **Regla `not_spanish`:** queda estricta, porque coincide con `language_fidelity@1`. De los 108 rechazos de matemática, 89 contienen " the " y 19 no. Eso no acota los falsos positivos: una respuesta en español puede citar una frase en inglés. La tasa de falsos positivos **no se midió**; haría falta etiquetar los rechazos. `not_spanish_unidentified` también se queda.
4. **LR = 5e-5**, como dio la regla, sin agregarle margen de ruido a posteriori. Si está mal: S3 aprende más lento de lo que podría. La validación cada 100 actualizaciones y los checkpoints E7 lo van a mostrar.
5. **X4:** el bloque parcial se juzga en fp32 con 1e-2 y bf16 se registra sin juzgar. Está implementado en `tests/gpu/test_ft_adapter_gpu.py` (rama `cv/exp-ft-es-s1`), pero **no corrió en GPU**: hay que correrlo antes de S4.
6. **Clip a 1,0, sin cambios:** la regla del LR se validó con él.
7. **Alineación de GSM8K-es: `ordered`**, la del piloto.

## Lo que no se midió

- Corte duro (`kill -9`) y retome de M2.
- M2 a 1e-4.
- Repeticiones: todo es n = 1.
- Calidad de las respuestas retenidas: el extractor de matemática no está validado contra etiquetas humanas (la auditoría es de S2).
