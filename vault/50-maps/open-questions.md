---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [open-questions]
stage: both
related: ["[[project-overview]]", "[[ADR-0001-planner-naming]]", "[[nfe]]", "[[models-comparison]]", "[[ADR-0008-model-set]]"]
---

# Preguntas abiertas

> Dueño: Ciro. Para agregar una pregunta, proponerlo por PR. Cuando una se resuelve, se tacha con un enlace a la nota o al ADR que la cierra (no se borra).

## Organización del equipo

- **Mecanismo de coordinación de tareas.** ¿GitHub Issues / Project, o notas del vault? A decidir con el equipo. Mientras tanto: una rama por tarea `<iniciales>/<tipo>-<slug>`, PR a `main`, sin commits directos a `main`.
- **Quién se ocupa de qué.** A decidir con el equipo.
- **Confirmar o cambiar la nomenclatura** de [[ADR-0001-planner-naming]] (provisional), incluida la separación entre `one-per-word` y `random-paced`.

## Literatura

- **Mapeo de planners publicados a familias de grouping rule** (PARD, LSP, CLAD, DC-Leap, DUS, DAWN, DAPD, CoDiLA, etc.). La asignación de [[ref-main-idea]] no está verificada. Revisar cada paper original y escribir una nota de paper por cada uno (plantilla `_meta/templates/paper.md`, con la sección "Verificación").

## Cómputo y métricas

- **Cómo contar el cómputo de forma justa con KV cache.** Forwards completos vs parciales; NFE vs FLOPs vs reloj. Ver [[nfe]]. Ningún código oficial de los modelos del set cuenta NFE de forma usable ([[models-comparison]]). Hay que decidir cómo contar el forward de commit de [[fast-dllm-v2]] (un forward extra por bloque, más el prefill), el forward de guardado de cache de [[sdar]] (el paper lo deja fuera de su TPF), los forwards de 32 contra 8 tokens con el cache de sub-bloque, y los `num_forwards` de dInfer sobre [[llada-moe-7b-a1b]] (cuenta igual completos y parciales; el desenrollado puede contar forwards vacíos `[hipótesis]`).
- **Definición del placebo `random-paced` bajo régimen de umbral.** Con `threshold` el número de tokens por paso depende del texto; hay que decidir cómo igualar el ritmo de `word-serial` con agrupamiento aleatorio.

## Implementación

- **Qué base usar para el harness.** Loop propio y delgado (recomendado por la investigación previa del proyecto: los repos existentes hardcodean la política con `if/elif`, no tienen un contador uniforme de NFE y no tienen snapshot/restore) vs construir sobre ZHZisZZ/dllm. Lo decide la nota de research del harness (ver [[project-overview]]). `[hipótesis]` La recomendación citada no está respaldada por una nota de research en el vault todavía.

## Afirmaciones sin verificar (auditoría de 2026-10-17)

Todas siguen marcadas en las notas como `[hipótesis]`, "reportado por" o "de segunda mano / sin verificar" hasta que se resuelvan.

- ¿Los tokenizadores de LLaDA y Dream marcan la continuación de palabra como supone [[ref-main-idea]] (§2.3), y con qué tasa acierta predecir la frontera desde el token más probable? Ver [[grouping-rule]].
- ¿La identidad de Wen et al. (2026) y las cifras de Shah et al. (2026) dicen lo que citan [[ref-main-idea]] y [[nfe]]? Leer los papers originales.
- ¿Es cierto que todos los planners publicados se validaron solo en inglés y código? Afirmación de [[ref-main-idea]] y [[ref-factibilidad]], no verificada por nosotros.
- ¿El umbral traslada el costo de co-revelar a forward passes (pasos de fallback) o las piezas extra salen casi gratis? Ver [[count-rule]]; es lo que mide el diagnóstico de [[ref-extension-fastdllm]].
- Cifra de Gloaguen et al. (2026) de [[ADR-0005-agent-instruction-files]] y comportamiento de Claude Code con `AGENTS.md`: de segunda mano, no verificados en el repo.

## Modelos (notas de 2026-10-17, borradores sin revisión humana)

Salen de las notas de cada modelo ([[models-comparison]]); todo está sin ejecutar ni medir, y la selección propuesta está en [[ADR-0008-model-set]]. Se deduplicaron las que se repetían en varias notas.

- **Español.** Ninguno de los seis modelos reporta datos de entrenamiento ni benchmarks en español; la habilidad en español es desconocida en todos ([[fast-dllm-v2]], [[llada-8b]], [[dream-7b]], [[qwen3-0.6b-mdlm]], [[sdar]], [[llada-moe-7b-a1b]]). Falta verificar con generaciones, antes de la Etapa 1, que cada modelo responde en español y qué parte de lo heredado de Qwen sobrevive en los convertidos.
- **fp16 en Turing.** ¿Corren los modelos chicos ([[fast-dllm-v2]] 1.5B, [[qwen3-0.6b-mdlm]]) en fp16 en una RTX 2060 sin NaN ni inf? ¿Cuánto difieren los cruces de umbral de bf16 en la 4090? El softmax de la confianza corre en el dtype del modelo sin upcast en tres de los códigos oficiales; Fast-dLLM v1 lo calcula en float64.
- **Estrategia de frontera de palabra.** El prefijo `Ġ` falla tras `¿`, `¡`, `(`, comillas, saltos de línea y al inicio de secuencia. ¿Offsets de caracteres sobre texto reconstruido? Dream no tiene tokenizer rápido (sin `offset_mapping`). Fast-dLLM v2, Dream, Qwen3-mdlm y SDAR comparten vocabulario, merges y regex; LLaDA-8B y LLaDA-MoE tienen cada uno el suyo. En una posición aún enmascarada solo hay predicción, no token final. Relacionado con la pregunta de arriba sobre [[ref-main-idea]] (§2.3).
- **Defaults de threshold y semántica.** Los defaults de los códigos oficiales no coinciden (Fast-dLLM v2: 1 / 0.95 / 0.9; SDAR: 0.85 / 0.9; dInfer: 0.9 / 0.8; Fast-dLLM v1: 0.9), con `>` o `>=`, y con piso de uno o de `num_transfer_tokens`. ¿Qué τ, qué piso y qué comparación usamos? En [[fast-dllm-v2]] los resultados de calidad del paper son con τ = 1 (un token por forward) y el speedup con 0.9.
- **Primer token de cada bloque.** En [[fast-dllm-v2]] sale por argmax del forward de commit, fuera del planner; en la rama con cache de Dream sobre [[fast-dllm-v1]] se fuerza la primera posición del bloque. ¿Se trata como parte del planner o se fija?
- **Régimen y EOS en los full-diffusion.** [[llada-8b]] Instruct con pure diffusion tiende a EOS (los autores ponen la confianza de EOS en cero según el paper); ¿bloque 32 (semi-AR) o ventana completa? [[dream-7b]]: el default `alg=origin` es aleatorio y con temperatura 0 el Instruct se degrada (issues #56 y #84); los scripts oficiales usan `entropy` y temperatura 0.1. Qué `alg`, temperatura y tratamiento de la cola de EOS se usan es una decisión pendiente.
- **Entorno.** Los pins de transformers de los autores no coinciden (4.38.2 a 4.57.0); `modeling.py` de Fast-dLLM v2 importa `flex_attention` y `einops` al cargar; LLaDA-8B tiene un segfault reportado en Windows con transformers 5 o superior (#133). ¿Un entorno compartido o uno por modelo? Lo decide la nota de research del harness.
- **Transferencia proxy a grande.** ¿Los hallazgos de Fast-dLLM v2 1.5B valen en el 7B, y los de Qwen3-0.6B-mdlm en Dream y LLaDA? Es `[hipótesis]`; no hay proxy con el tokenizer de LLaDA.
- **Modelos opcionales.** [[llada-moe-7b-a1b]]: ¿dInfer más vLLM (Linux o WSL2) o un loop propio sobre HF sin cache?; ¿la variante Instruct-TD cambia la calibración de la confianza? [[sdar]]: ¿una copia parcheada sin flash-attn es numéricamente equivalente?; ¿qué carga `AutoTokenizer` para el id 151669?

## Datos a re-medir

- Cifras de fertility (49,1 % / 5,4 %; 1,771 / 1,461): vienen de [[ref-main-idea]]; re-medir con nuestro pipeline ([[fertility]]).
