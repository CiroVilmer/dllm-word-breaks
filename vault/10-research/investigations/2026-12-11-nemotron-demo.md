---
type: research
status: draft
created: 2026-12-11
updated: 2026-12-11
author: ciro
written_by: claude-code
tags: [research, engineering, demo, nemotron, fine-tuning, lora, web, speed]
stage: 2
related: ["[[engineering-project]]", "[[2026-12-05-ft-es-eval]]", "[[2026-12-05-ft-es-speed-plan]]", "[[2026-11-28-nemotron-smoke]]", "[[2026-12-09-paper-gap-runs-plan]]", "[[runbook-gcp-l4]]", "[[ADR-0015-interactive-server-and-agent-tools]]"]
---

# Nemotron 3B y el LoRA español (M1/M2) en la demo del proyecto de ingeniería

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]), escrita antes de tocar código. Sesión autónoma de Claude Code de la noche del 2026-12-11, con Ciro ausente. **Nada de esto tiene revisión humana.**

## Pregunta

Qué hace falta para que la app del proyecto de ingeniería muestre Nemotron-Labs-Diffusion-3B y nuestros adapters LoRA M1 y M2 en la AI Fest (2026-12-12, laptop de Franco, hora desconocida), y cómo comparar la velocidad del LoRA contra Nemotron sin LoRA de forma justa. Se entrega por fases; la fase 1 tiene que poder mostrarse en la feria.

## Restricción de esta noche

`gcloud compute instances list --project dllm-planners-baltasar` falla: el token de `cvilmer@udesa.edu.ar` pide `gcloud auth login`, que es interactivo `[medido: 2026-12-12 02:14Z]`. El handoff dice que en ese caso se planifica y se programa sin la VM, así que la fase 1 sale de las corridas que ya están en el laptop.

> **Actualización (2026-12-12 ~02:37Z):** Ciro hizo `gcloud auth login` y la fase 2 corrió esta misma noche en `cv-l4`. Lo que salió está en el log de la sesión ([[2026-12-12-ciro-nemotron-demo]]).

## Notas del vault y código existente consultados

- Notas: [[2026-11-28-nemotron-smoke]], [[2026-12-05-ft-es-eval]], [[2026-12-05-ft-es-speed-plan]], [[2026-12-06-ciro-ft-es-speed-options]], [[2026-12-09-paper-gap-runs-plan]], [[runbook-gcp-l4]]; `web/README.md`; `results/ft-es/speed/phase2-b32/summary.md` y `phase2-b1/summary.md`.
- Código: `serving/backend.py` (`nemotron_refusal`), `serving/types.py` (clave de batch), `api/service.py` (grupos y `compare`), `api/bench.py` (vista por ítem), `api/studies.py` (estudio ft-es), `web/src/app/compare/page.tsx`, `web/src/components/compare/CompareView.tsx`, `web/src/app/benchmarks/[exp]/prompts/[sampleId]/page.tsx`, `models/nemotron_lora.py`, `scripts/ft_diagnostics.py`.

## Qué existe (verificado esta noche)

**Serving.** `serve.py --chat-model nemotron-labs-diffusion-3b` sale con 1 y el mensaje de `nemotron_refusal` `[medido]`. El motivo está en el código `[fuente: src/dllm_planners/serving/backend.py, nemotron_refusal]`: el servidor guarda un solo adapter cargado y el adapter de Nemotron se queda con el `max_new_tokens` del primer pedido, que fija dónde termina su último bloque.

**Corridas.** `runs/` tiene 48 corridas de Nemotron con trazas por paso (`steps.jsonl` por muestra): ft-es c1 (MGSM-es y -en, 11 + 3 celdas), c2 (FLORES+), c3 (barrido de τ), gap-h3 y gap-h4, nemo-a y nemo-b `[medido: ls runs/]`. La API de solo lectura las sirve: la muestra `mgsm-es-0000` de M2 carga en 0,14 s, con los campos de presentación ya escritos (no carga tokenizer) `[medido, puerto 8011]`. Tamaños: una corrida de 200 muestras pesa ~75 MB y ~15 MB en tar.gz; `results/<exp>/metrics/` (gitignored) pesa ~200-560 MB por spec `[medido: du]`.

**Lo que la app ya muestra con esas corridas, sin cambiar código:**
- Corridas: cada corrida con su visor paso a paso.
- Benchmarks, vista por ítem (`/benchmarks/ft-es-c1-mgsm-es/prompts/<id>`): pone las 11 celdas del spec (M0, M1, M2, checkpoints, `conf_scale`) sobre el mismo problema, con el texto, NFE, tokens por forward y las palabras marcadas `[medido: /api/experiments/ft-es-c1-mgsm-es/prompts/mgsm-es-0000]`. Necesita las corridas en `--runs-dir` y las filas de `results/<exp>/metrics/`.
- Benchmarks, estudio ft-es: checkpoints 1-3 y carpetas auxiliares (`results/ft-es/` está en git).
- Comparar: solo corridas del **mismo** grupo, clave `modelo@revisión#sha del prompt` de la **primera** muestra (`api/service.py`, `group_key` y `compare`). M0 y M2 tienen claves de modelo distintas, así que nunca se comparan ahí; y de una corrida de 200 ítems solo se ve el primero.

**El lanzamiento de la demo.** `web/README.md` arranca la API con `--runs-dir runs/s004/chat/runs`. El Chat lee sus respuestas de `--chat-dir` (`api/chat_store.py`: `store.runs_dir`) y enlaza a `/chat/requests/<rid>`, no al visor de corridas; `--runs-dir` solo alimenta Corridas, Comparar y Benchmarks `[medido: grep de runHref y chat_store]`. La API descarta corridas que sean links hacia fuera de `--runs-dir` (`is_inside`), así que hay que copiar, no enlazar.

**Velocidad: ya hay una comparación justa, medida en `fs-l4` (Franco) el 2026-12-06.**
- "M0 peft-fp32" en los resúmenes de velocidad **es el modelo base sin adapter**, en bf16: `ft_diagnostics.py` rechaza un `lora_impl` distinto del valor por defecto en una clave sin adapter, y el plan dice "M0 (modelo base cargado aparte)" `[fuente: scripts/ft_diagnostics.py L694-713; [[2026-12-05-ft-es-speed-plan]] L217]`. Corrige la inferencia del handoff ("la referencia es fp32"): la etiqueta `peft-fp32` es solo el valor por defecto de la columna.
- B = 1, 50 ítems de MGSM-es, 2 pasadas, PARD τ 0,9 `[medido: results/ft-es/speed/phase2-b1/summary.md]`:

| | s/muestra (media de 2 pasadas) | relación con M0 | tokens por forward | NFE por respuesta |
|---|---|---|---|---|
| M0 (base, bf16) | 4,411 | 1,000 | 2,191 | 110,3 |
| M2, PEFT con adapter fp32 (lo que usa el bench) | 6,517 | 1,477 | 2,955 | 90,6 |
| M2, pesos fusionados en bf16 | 3,475 | 0,788 | 2,977 | 85,2 |

- B = 32, 200 ítems, `keep`: M2 fusionado 0,86 de M0 `[medido: phase2-b32/summary.md]`. Los pesos fusionados cuestan por forward lo mismo que M0 en todos los B `[medido: fase 1, [[2026-12-06-ciro-ft-es-speed-options]]]`, así que la ganancia en reloj viene de hacer menos forwards.
- Falta: M1 sin mergear tiene una sola medición (checkpoint 1, B = 32, una pasada, 1,20 de M0 `[medido: results/ft-es/checkpoint-1/RESULT.md]`) y ninguna con pesos mergeados; también faltan prompts que no sean MGSM (prosa en español, donde se ven palabras rotas) y una medición en `cv-l4`. Los tiempos de las corridas del bench a B = 32 (`wall_s`) son el reloj del batch dividido por sus filas: no son latencia por respuesta y no sirven para la demo `[fuente: manifest de cada corrida, regime.engine.wall_s]`.

**Calidad (para el guion, sin revisión humana).** MGSM-es, n = 200: aciertos M0 83,5 %, M1 84,0 %, M2 84,0 % (extractor `final_answer` sin validar); tokens por forward 2,27 / 2,74 / 3,08 `[medido: [[2026-12-05-ft-es-eval]]]`. La mediana por ítem de NFE de M2 sobre NFE de M0 es 0,75 (0,73 en los 149 ítems que los tres aciertan) `[medido: results/ft-es-c1-mgsm-es/items.csv, esta noche]`. Ítems donde la diferencia se ve mucho (elegidos a propósito, no típicos): `mgsm-es-0171` (75 / 61 / 31 forwards; 166 / 207 / 159 tokens) y `mgsm-es-0132` (130 / 89 / 62; 285 / 273 / 254).

**Datos que no se pueden llevar.** FLORES+ es gated: sus corridas (c2, nemo-a-flores) quedan fuera del archivo.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| PEFT, LoRA: `load_adapter` y `set_adapter` | https://github.com/huggingface/peft/blob/main/docs/source/package_reference/lora.md | Varios adapters LoRA sin fusionar en un mismo `PeftModel`, con `set_adapter` para elegir el activo; `disable_adapter` (context manager) corre el base sin fusionar. Base de la opción D. Leído vía Context7 (documentación actual, no la 0.22.0 que usa el repo). |
| PEFT, cuantización y merge | https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/quantization.md | Fusionar y desfusionar repetidas veces acumula error de redondeo; para alternar base y adapter se recomienda `disable_adapter` sin fusionar. |
| Next.js 16, `page` y `searchParams` | `web/node_modules/next/dist/docs/01-app/03-api-reference/03-file-conventions/page.md` | En Next 16 `searchParams` es una promesa que el page awaitea (el patrón que ya usa `/compare`). |

Las implementaciones de referencia de dLLMs (LLaDA, Fast-dLLM, Dream, dllm) no aportan a esta pregunta: no hay servidores de demo con adapters en ellas que cambien la decisión `[hipótesis: no revisado esta noche]`.

## Opciones, de la más barata a la más grande

| | Qué | Qué muestra | Costo | ¿Llega a la feria? |
|---|---|---|---|---|
| A | Archivo de corridas existentes (MGSM, sin FLORES+) más `runs/s004` y `runs/mcp-test`, un `--runs-dir` propio y un comando de lanzamiento | Visor paso a paso de Nemotron en español; M0 / M1 / M2 lado a lado en la vista por ítem; el estudio ft-es con la velocidad | Sin código ni GPU; ~200-300 MB comprimido | Sí, con el código de `main` |
| B | `/compare` acepta corridas del mismo modelo base (mismo `hf_id` y revisión, cualquier adapter) y un ítem elegido (`sample`), con el modelo en cada columna; link "comparar en el tiempo" desde la vista por ítem | M0 y M2 animados en la misma línea de tiempo: M2 termina en menos forwards | API + web, chico; tests de pytest y de módulos puros | Solo si Ciro mergea y pushea a la mañana y Franco hace pull |
| C | Corridas nuevas en la L4: prosa en español (`datasets/es-handwritten-v1.jsonl`, 50 prompts de chat) con M0 / M1 / M2, PARD τ 0,9 y top-k k = 4 (palabras rotas), y el timing justo a B = 1 con M1 incluido | Texto libre en español en vez de problemas de matemática; la velocidad de M1; una medición en `cv-l4` | ~1-1,5 h de VM `[hipótesis: desde 4,4 s por muestra a B = 1]` | Solo si `gcloud auth login` anda temprano |
| D | Nemotron en el servidor de chat: un adapter por `max_new_tokens` (o tope fijo por servidor), M0 / M1 / M2 en un `PeftModel` con `set_adapter` y el modelo en la clave de batch; después personas y agente con Nemotron | Chat en vivo con base o LoRA | Trabajo de serving real; cambia [[ADR-0015-interactive-server-and-agent-tools]] (propuesta) | No: la feria corre sin GPU en vivo `[hipótesis: no sé qué GPU tiene Franco]` |
| E | Panel de velocidad en la web (figura del estudio ft-es desde `phase2-b1` y `-b32`) | La relación de tiempo M2 / M0 como gráfico | Chico si se usa el mecanismo de `Chart` de `studies.py` | Igual que B |

## Enfoque elegido

- **Fase 1 (esta noche): A.** Un archivo v3 autocontenido (lo del v2 más Nemotron), extraído sobre un checkout de `main` y probado contra la app en puertos aparte. Contenido mínimo para la demo: las celdas M0, M1 y M2 de `ft-es-c1-mgsm-es` (más sus filas de `metrics/`), y algunas de `nemo-a-mgsm` y `ft-es-c3-tau` para Comparar entre planners del mismo modelo. Guion con URLs exactas y los números con su etiqueta.
- **Fase 1b (rama, decide Ciro): B.** Cambio chico y con tests. Va a la feria solo si Ciro lo mergea y pushea.
- **Fase 2 (cuando haya `gcloud auth`): C.** Spec y comandos listos para lanzar con tope de VM y STOP; se trae, se empaqueta como agregado del v3.
- **Fase 3 (después de la feria): D y E.** Solo plan; D necesita una decisión sobre ADR-0015.

Descartado: copiar corridas a `runs/s004/chat/runs` (mezcla stores y en el laptop de Ciro es una junction al demo); enlaces simbólicos (la API los descarta); FLORES+ en el archivo (gated); correr Nemotron en el laptop (RTX 4050 de 6 GB; los pesos son 7,8 GB `[medido en el smoke]`, y la regla es medir solo en las L4).

## Comparación de velocidad justa (diseño para la fase 2)

- Mismos ítems, mismo orden, mismo B (1, como un chat), misma política (`finished_rows: keep`, todas las filas), bf16 en el base, greedy, seed 0, misma VM.
- M0 contra M1 y M2 con `lora_impl=merged-bf16` (el que se usaría para servir; mismo costo por forward que M0) y con `peft-fp32` (el del bench), para separar "menos forwards" de "forward más caro".
- Un batch de calentamiento sin medir por cada carga de modelo, y 2 pasadas medidas (la segunda en orden inverso); `ft_diagnostics.py timing --config` y `speed_report.py`: s/muestra, tokens por forward, NFE, salidas idénticas, IC 95 % bootstrap pareado por ítem.
- Prompts: MGSM-es (comparable con fase 2) y `es-handwritten-v1` (prosa). Para la prosa, `timing` rechaza el spec de la demo (dos celdas por modelo) y `speed_report.py` solo puntúa MGSM: se usa un spec aparte solo para timing y el reporte de prosa queda para después de la feria. Riesgo: `es-handwritten-v1` lo redactó un agente y no tiene revisión humana; sirve para la demo, no para el paper.

## Preguntas abiertas

- Hora de la feria y si Franco ya tiene el archivo v2 y una GPU.
- Si la fase 1b se pushea antes de la feria.
- Si se borra `cv-l4` (el disco cobra) o se guarda para la fase 2.
- Si la mediana de 0,75 de NFE se sostiene en prosa (fase 2).
