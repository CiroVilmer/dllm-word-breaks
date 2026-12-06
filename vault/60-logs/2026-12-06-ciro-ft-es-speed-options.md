---
type: log
status: active
created: 2026-12-06
updated: 2026-12-06
author: ciro
written_by: claude-code
tags: [log, ft-es, lora, peft, speed, timing, codex, stage-2]
stage: 2
branch: "cv/perf-ft-es-speed"
prompt: "[[2026-12-06-ciro-ft-es-speed-phase1]]"
related: ["[[2026-12-05-ft-es-speed-plan]]", "[[2026-12-05-ft-es-lora-forward-cost]]", "[[2026-12-05-ft-es-eval]]", "[[2026-12-05-ciro-ft-es-speed-options]]", "[[open-questions]]", "[[stage-2-efficient-planners]]"]
---

# 2026-12-06 ft-es: opciones de velocidad del modelo con adapter, plan con Codex y código de la fase 0

> Sesión del 2026-12-05 al 2026-12-06, arrancada desde el prompt [[2026-12-05-ciro-ft-es-speed-options]] (ahora `consumed`).

## Objetivo de la sesión

Decidir con datos y con una crítica de Codex qué opciones valen la pena para que M2 (Nemotron-Labs-Diffusion-3B + LoRA) sea más rápido en reloj, y armar un plan de medición costeado. Después de aprobarlo, Ciro pidió arrancar el código de la fase 0 (sin GPU) en esta rama.

## Qué se hizo

- Chequeo de drift (solo el commit de wrap-up anunciado) y `check_numbers.py` del reporte del checkpoint 1: pasa (752 números).
- Análisis sin GPU de las trazas del bench del checkpoint 1, que guardaron `t_forward_ms` por forward con sincronización de CUDA: tiempo por rol, costo del adapter por forward según filas y caché, uso de las filas del batch y proyecciones (`reports/experiment_3_ft_es/speed_options/analyze_traces.py`).
- Medición en CPU de cuánto delta de M2 sobrevive al fusionarlo en bf16 y qué tan lejos queda cada camino de la salida actual, leyendo por rango solo 21 matrices del safetensors (`merge_precision.py`).
- Tres investigadores web (PEFT 0.22, kernels de LoRA fusionado y precisión de la fusión, `torch.compile` con LoRA); las fuentes de PEFT de las que depende el plan las releí en `.venv`.
- Nota del plan [[2026-12-05-ft-es-speed-plan]]: opciones ordenadas, proyecciones, plan de medición en tres fases y costo.
- Codex (GPT-6.2-Astra, high) en dos rondas: 10 hallazgos y después 7, todos confirmados y resueltos (tabla en la nota). Cambió el orden: la compactación de filas activas (idea de Codex) pasó a ser la opción 1 y el LoRA fusionado en el lugar quedó antes que los pesos fusionados.
- Explicación de cada prueba a Ciro y aprobación del plan.
- Fase 0, con subagentes (implementación, review independiente y arreglos por tarea):
  - Tarea 1: `set_lora_impl` con `peft-fp32` (por defecto), `peft-bf16`, `fused-bf16` y `merged-bf16`, por cambio de clase (`models/nemotron_lora.py`).
  - Tarea 2: `decode_rows="all"|"active"` en el decoder por batch, con una vista de caché por capa que no copia la caché entera (`models/nemotron_batch.py`).
  - Tarea 3: `ft_diagnostics.py timing --config ...` con pasadas de ida y vuelta, salidas por ítem en JSONL y manifiesto con procedencia.
  - Tarea 4: `scripts/fwd_bench.py` (microbenchmark de un forward por variante y B sobre estados reales de PARD, fidelidad de las decisiones de PARD, compactación contra forward completo, perfil opcional), con un observador `on_denoise` en el decoder.
- Suite completa: 4169 pasan, 1 falla (ver Problemas); `ruff check .` pasa.

## Decisiones

- El plan se aprueba después de explicar cada prueba (Ciro).
- Los límites de aceptación de fidelidad y velocidad se eligen después de ver los datos, no antes (Ciro). Codex había pedido fijarlos antes; queda registrado en la nota.
- La rama no se mergea todavía (Ciro).
- La fase 0 arranca en esta rama (Ciro).
- La fase 1 va en una sesión de VM aparte: se apaga la VM, Ciro mira los datos y elige qué variante(s) pasan a la fase 2.
- Las corridas de `keep`, `drop` y compactación con el adapter de hoy van a la fase 2 pase lo que pase con las variantes, porque no dependen de ellas.
- Rama renombrada de `cv/docs-ft-es-speed-plan` a `cv/perf-ft-es-speed`, porque ahora tiene código; no estaba pusheada.
- El revisor de Codex viejo de otra sesión (`t4m`) se cerró con OK de Ciro antes de lanzar el nuevo.
- El LoRA fusionado en el lugar va antes que los pesos fusionados. Los pesos fusionados quedan lejos de la salida actual (49 % de los elementos por capa) y usan +6 GB.
- Las variantes del LoRA usan cambio de clase y no closures, porque las closures dejaban vivo el modelo después de `del`.
- La compactación usa una vista de caché por capa y no una copia entera: pico extra estimado de ~4,9 GB a ~190 MB `[hipótesis: cuenta]`.
- El microbenchmark es un script aparte (`scripts/fwd_bench.py`) y no un subcomando de `ft_diagnostics.py`, para no editar el mismo archivo en paralelo.

## Hallazgos

Todo `[medido]` en datos del checkpoint 1, MGSM-es, PARD τ 0,9, L4, una medición por batch; detalle en [[2026-12-05-ft-es-speed-plan]].

- El decode bidireccional es el 89-92 % del tiempo; el arnés en Python, ~4-6 % `[medido]`.
- El adapter suma +87 ms por forward de decode a B = 32 (+41 %) y +21 ms a B = 8. El costo es proporcional a los tokens: sin parte fija y sin dependencia del largo de la caché. Con el adapter apagado (commit), +1 % `[medido]`.
- De los lugares fila × forward de decode de M2, el 29 % son filas activas, el 29 % esperan su bloque y el 42 % ya terminaron. Por eso −22 % de forwards por fila son −9 % por batch `[medido]`.
- Fusionar en bf16, en CPU, x sintética:
  - contra el resultado exacto, los cuatro caminos tienen el mismo error;
  - contra la salida actual, los pesos fusionados difieren en el 49 % de los elementos de cada capa y el `addmm_` en el lugar en el 2,7 % `[medido, CPU]`.
- En cada forward de decode, el código remoto copia la caché entera de las filas que recibe (`torch.cat`, porque con `use_cache=False` no la actualiza) `[fuente: modeling_ministral.py L159-162 de la revisión fijada, leído]`.
- Proyecciones `[hipótesis]`:
  - con compactación: M2 de 547 s a ~207 s y M0 de 444 s a ~203 s (M2/M0 1,02);
  - con LoRA fusionado: ~0,96 de M0 con `keep` y ~0,85 con compactación.
  - Con compactación, el 64 % de los forwards de M2 tendrían menos de 8 filas, donde el ajuste no tiene datos: la fase 1 lo mide.
- Tests en CPU con el modelo chico de código real: las variantes coinciden con PEFT dentro de la tolerancia; `active` da exactamente las mismas filas que `all` en fp32; con las opciones por defecto todo es idéntico a antes `[medido, CPU]`.

**Sin revisión humana:** todo lo anterior. Incluye el análisis de trazas, las proyecciones, la medición de la fusión, el orden de las opciones, la resolución de los hallazgos de Codex y el código de la fase 0 (revisado por subagentes del mismo modelo; los arreglos de la segunda ronda de Codex no los revisó Codex).

## Archivos y ramas tocados

- Rama: `cv/perf-ft-es-speed` (sin pushear, sin mergear).
- Commits:
  - `e6af4ce`, `c3bdf21`, `73f9279`: la nota del plan y el análisis, con las dos rondas de Codex;
  - `e3a17c6`: variantes del LoRA;
  - `d33dc5e`: compactación y observador;
  - `a38a06b`: timing con configuraciones y `fwd_bench.py`;
  - y el commit de este wrap-up.
- PR: ninguno. La rama toca AGENTS.md, que según sus reglas se edita solo vía PR: cuando se integre, que sea con PR.
- Fuera de la rama, sin tocar: `note21.md`, `specs/comparison_experiment/draft-checkpoints/`, `vault/.obsidian/graph.json`.

## Problemas / bloqueos

- Me adelanté a lanzar código cuando Ciro había pedido primero la explicación de cada prueba. Se la di después y no lancé nada más hasta su OK.
- Suite completa: 1 falla, `tests/integration/test_api_sessions.py::test_a_session_symlinked_from_outside_the_root_is_not_listed`. Windows no deja crear symlinks sin privilegios (`WinError 1314`); el test es de la API de sesiones y esta rama no lo toca.
- `ruff format --check .` marca 4 archivos que no son de esta rama: `note21.md`, dos markdown de `specs/comparison_experiment/reviews/` y `tests/unit/test_table37.py`. No los toqué.
- La terminal del revisor de Codex (`t5x`) se cerró al reiniciarse la sesión, después de terminar sus dos rondas.
- Falta escribir la lectura de la fase 3: un script que lea los JSONL del timing y saque aciertos, tokens por forward, NFE y salidas idénticas por configuración.
- Falta la revisión cruzada de Codex del código (regla global antes de mergear o abrir un PR).

## Próximos pasos

1. Fase 1 en la L4, pidiendo antes OK a Ciro (ver el prompt [[2026-12-06-ciro-ft-es-speed-phase1]]).
2. Con los datos de la fase 1, Ciro elige las variantes para la fase 2.
3. Escribir la lectura de la fase 3 antes de la fase 2.
4. `codex-review` del código antes del PR.
