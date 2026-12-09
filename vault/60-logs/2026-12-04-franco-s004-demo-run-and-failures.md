---
type: log
status: active
created: 2026-12-04
updated: 2026-12-04
author: franco
written_by: claude-code
tags: [log, engineering-project, s004, gpu, personas, demo, failures, web]
stage: both
branch: "fs/feat-s004-demo-replay, fs/feat-reply-failures, main, fs/docs-agents-md-engineering-commands, fs/docs-vault-s004-session"
prompt: "[[2026-12-04-franco-demo-selection-and-review]]"
related: ["[[2026-12-04-s004-demo-replay]]", "[[2026-12-04-s004-demo-run]]", "[[2026-12-04-reply-failure-flags]]", "[[2026-11-26-franco-engineering-gpu-validation]]"]
---

# 2026-12-04 Corridas de demo en s004, repetición de conversaciones y marcas de fallas

## Objetivo de la sesión

Pedido de los profesores (vía Franco): cargar los modelos grandes en s004, grabar muchas conversaciones simuladas con sus trazas y mostrar en la web cómo se generó cada una, para que se vean las fallas el día de la presentación (2026-12-12), cuando probablemente no se puedan cargar los modelos.

## Qué se hizo

- Diseño e investigación de la demo ([[2026-12-04-s004-demo-replay]], `specs/engineering_project/2026-12-04-s004-demo-replay-design.md`) y runbook (`specs/engineering_project/2026-12-04-s004-demo-runbook.md`).
- Código (antes de la corrida, probado en CPU con el stub):
  - `--swap-models` en `personas.py`: persona y servidor se turnan la GPU por ronda; rutas `POST /api/chat/model/load|release`.
  - Archivo `configs/personas/demo-20.yaml` (20 personas, 10 es / 10 en).
  - Página de repetición `/personas/[id]/[persona]`: cada respuesta se revela paso a paso desde su traza, con latencia y marcas por turno.
  - Listas de Personas, Agentes y Chat más legibles, con chats con nombre.
- Corrida en s004 (RTX 4090 24 GB), resultados en [[2026-12-04-s004-demo-run]]: smoke y tres corridas de demo-20 (τ 0,9 con tope 256, τ 0,7 con tope 256, τ 0,9 con tope 512), y una evaluación del agente (Qwen 7B con servidor 1.5B). Datos copiados a `runs/s004/` en la laptop; pesos borrados de s004.
- Merge a main de `fs/feat-s004-demo-replay` (40c5880), sin el cambio a AGENTS.md (va por PR, rama `fs/docs-agents-md-engineering-commands`).
- Marcas automáticas de fallas ([[2026-12-04-reply-failure-flags]], `specs/engineering_project/2026-12-04-reply-failures-design.md`, opción A elegida por Franco):
  - `personas.py failures` escribe `failures.json` por sesión: `broken_words@2` y `language_fidelity@1` importados sin cambios, más `limit`, `loop`, `empty` y `persona_echo`.
  - La web muestra los conteos y resalta cada falla en el texto, con leyenda y `?vista=completa`.
  - Mergeado a main (bb06eb7, 8676f1e).

## Decisiones

- Los dos 7B (Fast-dLLM v2 7B como servidor, Qwen2.5-7B como persona) en vez de la persona 1.5B: lo pidió Franco.
- `--swap-models` y no los dos modelos juntos: Qwen 7B dio OOM al lado del servidor 7B `[medido]`.
- Sesión de agente con el servidor 1.5B (opción A de Franco): el loop de agente no tiene swap.
- Agente con `--yes` (queda registrado como `yes-flag`) en vez de aprobar por la web: no correspondía que Claude aprobara en nombre de una persona.
- Pesos bajados en la laptop y copiados por rsync: s004 baja de Hugging Face a ~240 KB/s `[medido]`.
- Trabajo en `/scratch/fsandri/dllm` con `UV_CACHE_DIR` ahí: el home NFS de s004 está sobre la cuota.
- Tope de 512 tokens recomendado para la demo: con 256 casi la mitad de las respuestas quedaban cortadas `[medido]`.
- Opción A (detectores automáticos) para contar fallas; B (Claude lee todo) y C (planilla humana) quedan para después (Franco).
- Umbrales provisorios de `loop` (6 palabras, 3 veces) y `persona_echo` (40 caracteres): decisión de Claude, anotada en cada failures.json.
- AGENTS.md raíz fuera del merge porque solo se cambia por PR (regla del repo).

## Hallazgos

- Detalle en [[2026-12-04-s004-demo-run]] y [[2026-12-04-reply-failure-flags]]. Todo exploratorio, n = 1 por configuración, sin revisión humana:
- Pico de GPU con swap y batches de hasta 20: 18,4 GB (tope 256), 20,5 GB (tope 512) `[medido]`.
- Carga y liberación de modelos por ronda: cargar el servidor 3-9 s, liberar cada modelo hasta 2,2 s `[medido]`.
- El 7B co-revela a τ 0,9: 21-22 % de los pasos revelan más de un token; a τ 0,7, 32 % `[medido]`. Antes era hipótesis (el stub revelaba un token por paso).
- Corridas sin errores ni respuestas faltantes (8 + 93 + 90 + 91 respuestas) `[medido]`.
- Agente: 2 de 3 tareas pasan; `cp4-pard-language-gap` concluye bien pero no cita la corrida `[medido]`.
- Detectores, tope 512: 56 de 91 respuestas con alguna marca y 10 de 93 mensajes de persona que copian al modelo `[medido]`.
- Los detectores tienen falsos positivos vistos a ojo: «tupla», código Python como "otro idioma", repeticiones legítimas. No ven errores de contenido `[hipótesis sobre la magnitud: sin anotación humana]`.
- Sin revisión humana: las notas de experimento e investigación, los conteos de fallas, los umbrales, y todo el código nuevo (swap, repetición, marcas). El JavaScript de la repetición y los resaltados no corrió en un navegador visto por Claude; Franco vio la animación con el stub y la dio por buena.

## Archivos y ramas tocados

- Ramas: `fs/feat-s004-demo-replay` (mergeada), `fs/feat-reply-failures` (mergeada), commit 8676f1e directo en main (Claude quedó en main tras el merge; tests completos pasaron antes del push), `fs/docs-agents-md-engineering-commands` (subida, PR sin abrir), `fs/docs-vault-s004-session` (este log).
- Commits principales: e37f57a, 0111c18, 9dce872, 59a2f72, feb05ec, f8c4933, 5b8e9cf, merge 40c5880; 3ed26b2, merge bb06eb7; 8676f1e.
- PR: ninguno abierto. Enlace para el de AGENTS.md: https://github.com/CiroVilmer/dllm-planners/pull/new/fs/docs-agents-md-engineering-commands
- Merge con main: conflicto en `tests/unit/test_serve_script.py` contra los tests de Nemotron de Ciro; se conservaron los dos lados. El diff no toca código de investigación (decoding, runs, trace, models, planners, bench, metrics, results, paper).
- Tests en main tras el último cambio: 3917 passed en Python, 302 en web; lint, tipos y openapi al día. Ruff marca 5 errores en `reports/checkpoint_4/` y el formato de `tests/unit/test_table37.py`; no son de esta sesión y no se tocaron.

## Problemas / bloqueos

- El primer intento de medir memoria falló por un bug del script de prueba (`ServerClient()` sin `connect`); se corrigió y se repitió.
- No se pudieron borrar desde Claude `~/hf-s004-staging` (32 GB de pesos en la laptop) ni temporales de uv en el home de s004: el permiso lo negó. Franco los borra a mano.
- En s004 quedan 7,9 GB en `/scratch/fsandri/dllm` (repo, entorno, caché de uv, logs); sin pesos.
- `persona_echo` no detecta la persona que continúa el texto del modelo sin copiarlo.

## Próximos pasos

- Prompt de relevo: [[2026-12-04-franco-demo-selection-and-review]].
- Elegir con Ciro las conversaciones para la demo; mirar en un navegador los resaltados y la animación.
- Abrir el PR de AGENTS.md.
- Si se van a citar porcentajes de fallas, validar con una planilla humana (opción C).
- El prompt [[2026-11-26-franco-engineering-gpu-validation]] queda `open`: esta sesión cubrió sus pasos 3 (corridas en GPU, salvo `/chat` en un navegador) y 4 (nota de experimento), no empezó desde él; faltan el paso 1 (snapshot parcial y suite sin deselect) y el 5 (conceptos contra el programa). Franco decide si lo cierra.
