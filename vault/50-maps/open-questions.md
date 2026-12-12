---
type: map
status: active
created: 2026-10-17
updated: 2026-12-12
author: ciro
written_by: claude-code
tags: [open-questions]
stage: both
related: ["[[project-overview]]", "[[ADR-0001-planner-naming]]", "[[nfe]]", "[[models-comparison]]", "[[ADR-0008-model-set]]", "[[ADR-0010-model-handling]]", "[[2026-10-17-model-handling]]", "[[2026-10-17-cloud-gpu-options]]", "[[2026-10-17-compute-accounting]]", "[[runbook-gpu-4090]]", "[[2026-10-19-ciro-fast-dllm-v2-first-runs]]", "[[H-001-co-reveal-broken-words]]", "[[2026-10-20-ciro-qwen3-mdlm-gpu-parity]]", "[[2026-10-20-ciro-qwen3-mdlm-blocks]]", "[[2026-10-27-ar-baselines-harness]]", "[[runbook-ar-baselines]]"]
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

- **Cómo contar el cómputo de forma justa con KV cache.** Forwards completos vs parciales; NFE vs FLOPs vs reloj. Ver [[nfe]]. Ningún código oficial de los modelos del set cuenta NFE de forma usable ([[models-comparison]]). Hay que decidir cómo contar el forward de commit de [[fast-dllm-v2]] (un forward extra por bloque, más el prefill), el forward de guardado de cache de [[sdar]] (el paper lo deja fuera de su TPF), los forwards de 32 contra 8 tokens con el cache de sub-bloque, y los `num_forwards` de dInfer sobre [[llada-moe-7b-a1b]] (cuenta igual completos y parciales; el desenrollado puede contar forwards vacíos `[hipótesis]`). Hay que decidir además si el NFE ponderado cuenta el prefill y qué es S_ref (secuencia completa o bloque); ver [[2026-10-17-compute-accounting]].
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
- **fp16 en Turing.** Actualizado 2026-10-19 ([[2026-10-19-ciro-fast-dllm-v2-first-runs]]): [[fast-dllm-v2]] 1.5B corre en fp16 en la 2060 sin fallar `[medido: corrida manual, n=1 prompt]` (no se verificó `isfinite(logits)` forward por forward `[no verificado]`); la calidad en fp16 es sospechosa (pregunta siguiente). Sigue abierto para [[qwen3-0.6b-mdlm]] y cuánto difieren los cruces de umbral de bf16 en la 4090. El softmax de la confianza corre en el dtype del modelo sin upcast en tres de los códigos oficiales; Fast-dLLM v1 lo calcula en float64.
- **¿fp16 degrada Fast-dLLM v2 respecto de bf16?** En una corrida manual (n = 1 prompt en español, greedy, th=1.0) fp16 mostró más palabras rotas que bf16 `[medido]`; que fp16 degrade el modelo es `[hipótesis]`. La política de dtype de desarrollo depende de esto: si se confirma, las mediciones de calidad deben ser bf16 (emulado en Turing, velocidad sin medir; nativo en la 4090) y fp16 en la 2060 no es proxy fiel. Falta: más prompts (español e inglés), una métrica cuantitativa y la velocidad de bf16 en la 2060. Ver [[2026-10-19-ciro-fast-dllm-v2-first-runs]].
- **¿Las palabras rotas con threshold bajo se deben a co-revelar piezas de una misma palabra?** Observado: más reveals multi-token y más palabras rotas a threshold bajo `[medido, n=1]`; la causa es `[hipótesis]` ([[H-001-co-reveal-broken-words]]), porque bajar el threshold también compromete tokens sueltos menos confiables. Atribuirlo requiere telemetría por token del harness (paso de reveal, co-reveals, misma palabra) en el esquema de trace.
- **Estrategia de frontera de palabra.** El prefijo `Ġ` falla tras `¿`, `¡`, `(`, comillas, saltos de línea y al inicio de secuencia. ¿Offsets de caracteres sobre texto reconstruido? Dream no tiene tokenizer rápido (sin `offset_mapping`; confirmado el 2026-10-25 con el tokenizer real, `return_offsets_mapping` lanza `NotImplementedError`). LLaDA sí tiene tokenizer rápido con offsets. Fast-dLLM v2, Dream, Qwen3-mdlm y SDAR comparten vocabulario, merges y regex; LLaDA-8B y LLaDA-MoE tienen cada uno el suyo. En una posición aún enmascarada solo hay predicción, no token final. Relacionado con la pregunta de arriba sobre [[ref-main-idea]] (§2.3).
- **Defaults de threshold y semántica.** Los defaults de los códigos oficiales no coinciden (Fast-dLLM v2: 1 / 0.95 / 0.9; SDAR: 0.85 / 0.9; dInfer: 0.9 / 0.8; Fast-dLLM v1: 0.9), con `>` o `>=`, y con piso de uno o de `num_transfer_tokens`. ¿Qué τ, qué piso y qué comparación usamos? En [[fast-dllm-v2]] los resultados de calidad del paper son con τ = 1 (un token por forward) y el speedup con 0.9.
- **Un prompt de exactamente 32 tokens no entra al contexto en `generate()` de [[fast-dllm-v2]].** Leyendo `generate()` (revisión 25093b6f) `[fuente: modeling.py L684-710]`: el prefill solo corre si el prompt tiene más de 32 tokens (`> block_size`), así que con exactamente 32 no hay prefill y el primer bloque alimenta solo `x_t[:, -32:]`, que son las 32 máscaras; el prompt nunca entra al contexto, y los bloques siguientes solo ven lo generado. Que esto empeore la calidad de la salida es `[hipótesis]` (no medido). Nuestro harness lo reproduce a propósito por paridad con el código oficial. Abierto: ¿pasa con prompts reales (con chat template, que casi siempre superan 32 tokens)? ¿Vale la pena reportarlo a los autores?
  - 2026-10-20: ocurre con un prompt de chat real: `chat-es-medium` (con chat template) tiene `n_prompt = 32` y el harness y el oficial no hacen forward de prefill. [medido: [[2026-10-20-ciro-harness-gpu-parity]], n = 1 prompt, fp16, greedy] Sigue sin medirse el efecto sobre la calidad `[hipótesis]`.
- **Primer token de cada bloque.** En [[fast-dllm-v2]] sale por argmax del forward de commit, fuera del planner; en la rama con cache de Dream sobre [[fast-dllm-v1]] se fuerza la primera posición del bloque. ¿Se trata como parte del planner o se fija?
- **Régimen y EOS en los full-diffusion.** [[llada-8b]] Instruct con pure diffusion tiende a EOS (los autores ponen la confianza de EOS en cero según el paper); ¿bloque 32 (semi-AR) o ventana completa? [[dream-7b]]: el default `alg=origin` es aleatorio y con temperatura 0 el Instruct se degrada (issues #56 y #84); los scripts oficiales usan `entropy` y temperatura 0.1. Qué `alg`, temperatura y tratamiento de la cola de EOS se usan es una decisión pendiente.
- **Entorno.** Los pins de transformers de los autores no coinciden (4.38.2 a 4.57.0); `modeling.py` de Fast-dLLM v2 importa `flex_attention` y `einops` al cargar; LLaDA-8B tiene un segfault reportado en Windows con transformers 5 o superior (#133). ¿Un entorno compartido o uno por modelo? [[ADR-0010-model-handling]] decide un solo entorno si se puede; los pins concretos están sin verificar (sección siguiente).
- **Transferencia proxy a grande.** ¿Los hallazgos de Fast-dLLM v2 1.5B valen en el 7B, y los de Qwen3-0.6B-mdlm en Dream y LLaDA? Es `[hipótesis]`; no hay proxy con el tokenizer de LLaDA.
- ~~**Qwen3-mdlm con bloque único: relleno de `<|endoftext|>` de derecha a izquierda deja respuestas cortísimas; ¿se resuelve con `block_size` 32/64?** En una traza (n = 1, fp16, top-k, `block_size = max_new_tokens = 64`) 58 de 64 forwards revelaron `<|endoftext|>` desde el final del canvas y quedaron 6 para el contenido `[medido]`; la causa (relleno aprendido) y el efecto de `block_size` son `[hipótesis]`. Ver [[2026-10-20-ciro-qwen3-mdlm-gpu-parity]].~~
  - 2026-10-20, respondida: la causa de las respuestas cortas es el bloque único; con bloques semi-AR (`block_size` 32, receta del `chat.py` de los autores) y el mismo NFE (128) el contenido medio pasa de 10.0 a 110.8 tokens y los `<|endoftext|>` de 116.0 a 15.2 [medido: sampler oficial, n = 4 prompts, fp16, greedy]. `run.py` usa bloque 32 por defecto. Que el relleno venga del padding entrenado sigue siendo `[hipótesis]`, y la calidad de las respuestas largas no está medida. Ver [[2026-10-20-ciro-qwen3-mdlm-blocks]].
- **Modelos opcionales.** [[llada-moe-7b-a1b]]: ¿dInfer más vLLM (Linux o WSL2) o un loop propio sobre HF sin cache?; ¿la variante Instruct-TD cambia la calibración de la confianza? [[sdar]]: ¿una copia parcheada sin flash-attn es numéricamente equivalente?; ¿qué carga `AutoTokenizer` para el id 151669?

## Manejo de modelos, GPU y cómputo (notas de 2026-10-17, borradores sin revisión humana)

Salen de [[2026-10-17-model-handling]], [[2026-10-17-cloud-gpu-options]] y [[2026-10-17-compute-accounting]], y de [[ADR-0010-model-handling]]. Se deduplicaron las que aparecían en más de una. Marcadas con quién debe actuar cuando se sabe.

- **Verificar el pin set.** Propuesta provisional: `transformers==4.57.6` (guarda `<5`) y `torch==2.9.1` con wheel `cu128`, Python 3.11. Solo se probó en CPU, en miniatura y con pesos aleatorios `[medido ad hoc]`. Falta: pesos reales con `output_loading_info=True`, paridad numérica contra el entorno de los autores, `torch.cuda.get_arch_list()` y un forward real en Turing (sm_75, que `2.9.1+cu128` lo incluya no está medido) y en la 4090 (sm_89), que LLaDA cargue en Windows con 4.57.x, y si hace falta `accelerate`. Se corre como experimento, no ad hoc.
- **Licencia del código de LLaDA.** Resuelta por [[ADR-0011-load-pinned-remote-code]]: LLaDA se carga con código remoto fijado y no se copia al repo, así que ya no bloquea. Solo reaparece si hay que vendorearlo (`ML-GSAI/LLaDA` no tiene LICENSE; los pesos son MIT).
- **Grouping restrictivo bajo `top-k`.** Si `one-per-word`, `word-serial` o `word-gated` dejan menos de k posiciones elegibles, ¿se completa k con otras posiciones (NFE fijo, cambia el planner) o se revela menos (el NFE pasa a depender del planner)? Decide si "calidad a igual `steps`" es una comparación justa; hay que resolverlo antes de la Etapa 2. Relacionado con `random-paced` bajo umbral, más arriba. `[hipótesis]` ([[2026-10-17-compute-accounting]], fila 2).
- **Política de parada en EOS.** Si el loop deja de contar forwards tras el EOS, el NFE baja y depende del texto incluso con `top-k`; también cambia tokens por segundo y tokens por forward según se cuente hasta el primer EOS. Fijarla en el protocolo.
- **Qué es una "palabra" para normalizar por palabra** (palabras por forward en español): separación por espacios, signos, contracciones. Ver también la estrategia de frontera de palabra, más arriba.
- **`generate()` de Fast-dLLM v2 no excluye `mask_id` del argmax.** Con pesos aleatorios el `while True` no terminaba `[medido ad hoc]`; nuestro loop debe poner `-inf` al logit del token de máscara antes de elegir (como ya se anota para [[sdar]] en [[models-comparison]]). Con pesos reales no se probó.
- **Chequeos del servidor de la 4090** (nadie los corrió; ver [[runbook-gpu-4090]]): versión de driver (decide `cu128` o `cu130`; cu128 pide >= 570.26), salida a internet (HF, PyPI, `download.pytorch.org`, descarga de Python de uv), disco, cuota y número de GPU. Quien tenga acceso los corre y corrige el runbook.
- **Convención de reservas de la 4090.** Calendario, mensaje, archivo o lock en el servidor, cola de jobs, issue o nota. **Decisión del equipo.** Lo mismo para una caché de HF compartida de solo lectura frente a `HF_HOME` por persona (la decisión vigente es por persona).
- ~~**Cuota de GPU con créditos educativos de GCP.** Tenemos 4 × 50 USD de créditos de la materia. ¿Google aprueba 1 L4 (g2-standard-4, us-central1, ~0.71 USD/h on-demand según terceros) en un billing account educativo? Hay reportes de rechazos automáticos en cuentas con grant educativo (foros, sin declaración oficial). Cada integrante pide la cuota en su proyecto; si todos son rechazados, se descarta GCP. **Todo el equipo.** Ver [[2026-10-22-gcp-education-credits-gpu]].~~
  - 2026-10-22, respondida para una cuenta: a Ciro le aprobaron `GPUS_ALL_REGIONS` = 1 el mismo día; las regionales de L4 en us-central1 ya venían en 1 [medido: n = 1 cuenta]. Falta confirmar en las otras tres. Ver [[2026-10-22-gcp-education-credits-gpu]].
- **Fallback de GPU en la nube e impuestos.** Qué proveedor usar cuando la 4090 no está (la nota ordena opciones; la más comparable es alquilar una 4090) y qué factor de impuestos aplica a pagos en USD con tarjeta argentina (los blogs se contradicen sobre la percepción). **Decisión del equipo, con consulta al banco o a un contador.** Precios y cuotas de la nota son del 2026-10-17 y de terceros en buena parte.

- **Trace viewer: tokens de contenido.** `content_tokens` (tabla del comparador) excluye solo `manifest.model.stop_ids` y no `<|endoftext|>` (151643); en las 5 corridas medidas no apareció [medido: n = 5 corridas, 207 tokens]. Decidir si se excluye. **Ciro.** ([[2026-10-21-ciro-trace-viewer-stage1]])
- **Trace viewer: descarga del tokenizer.** Para abrir trazas viejas la API carga el tokenizer y, si falta en la caché de HF, lo descarga. ¿Se permite o se fuerza `local_files_only`? **Ciro.** ([[2026-10-21-ciro-trace-viewer-stage1]])
- **Corridas top-k-schedule de 64 pasos con 5 tokens.** Las tres corridas `qwen3-0.6b-mdlm` con 64 pasos tienen 5 tokens de salida (NFE/token 12,8), contra 97 de la de 128 pasos [medido: n = 5 corridas locales de Ciro]. ¿Parada temprana en el stop token por el calendario de 64 pasos, o un bug? Mirar `stopped_by` y el canvas en el viewer. ([[2026-10-21-ciro-trace-viewer-stage1]])

## Modelos grandes en el harness (2026-10-25)

Salen de [[2026-10-24-large-model-adapters]] y [[2026-10-25-ciro-gcp-l4-large-model-adapters]].

- **Dream y `top_k=50`.** El sampler oficial, llamado como en el README, trunca a 50 tokens incluso con temperatura 0 (default heredado de la config con transformers 4.57.6). ¿Lo quisieron así los autores? ¿Qué `top_k` usa su harness de evaluación? Afecta qué es "la receta oficial" al comparar planners con Dream.
- **Dream puede muestrear `<|mask|>`?** El oficial lo reescribe y sigue; el harness falla con error. No pasó en los 14 casos de paridad ni en 2 smokes; no se contó.
- **Memoria pico real** de los tres modelos en la L4 (con prompt + 256-512): no se copió de los tests.
- **Qué temperatura usar para comparar planners con Dream.** La receta oficial muestrea (T 0,1); con T 0 el Instruct se degrada según los autores (issues #56 y #84). Muestrear agrega varianza entre semillas: ¿cuántas semillas por prompt?
- **Viewer y Dream:** la vista con puntaje y "muestreado" solo la vio Ciro; sin capturas ni revisión del equipo.

## Datos a re-medir

- Cifras de fertility (49,1 % / 5,4 %; 1,771 / 1,461): vienen de [[ref-main-idea]]; re-medir con nuestro pipeline ([[fertility]]).

## Métrica broken_words y visor de benchmarks (2026-10-26)

- **Repetición de frases no cuenta como duplicado.** En el smoke, `qwen3-0.6b-mdlm` con 128 pasos repite la oración "La fotosíntesis se produce con la luz de la natur…" muchas veces en es-hw-001 y la celda marca 0 dup, porque `dup` solo cuenta una palabra igual a la anterior [medido: 1 prompt, visto en la vista de prompt]. ¿Agregar una medida de repetición de n-gramas como secundaria de H-001?
- **`aggregate` solo no tiene la guarda de achique.** `report` y `run` se niegan a pisar `results/` con menos corridas locales; `aggregate` a mano no. Sin decidir si debe tenerla.
- **Textos en español del visor de benchmarks** (avisos, leyendas, cómo leer el forest plot): escritos por agentes, sin revisión humana.

## Baselines autoregresivos (2026-10-27)

Salen de [[2026-10-27-ar-baselines-harness]] (estado de cada pregunta en su última sección) y de la implementación en `cv/feat-ar-baselines`. Lo que tiene fecha 2026-10-28 o 2026-10-31 se verificó (ver las sub-viñetas); el resto no se corrió con pesos reales. Sin revisión humana.

- **No hay contraste pareado AR contra dLLM.** Un grupo pareado es un modelo, así que la celda AR queda sola y sale `no_reference` [medido: prueba con un modelo AR chico, `test_ar_spec_plan_score_aggregate`]. Falta decidir cómo se compara un AR con un dLLM (misma semilla, mismo set de prompts, otro grupo) y escribir ese diseño. El experimento `h001-ar-smoke` tampoco está escrito.
- **No hay velocidad justa de dLLM.** El camino sin trazas para dLLM (`timed=False` en el loop único) no está construido. `scripts/speed_ar.py` mide solo AR, y el `wall_s` del loop de trazas no sirve como velocidad. Sin esto no hay comparación de reloj AR contra dLLM.
- **Dream con Qwen2.5-7B-Instruct.** Dream sale de Qwen2.5-7B base, reportado por el blog de HKUNLP y el paper (§5.2) citados en la nota de research [hipótesis hasta cotejar a mano; ver `2026-10-27-ar-baselines-harness` §1]. El par es un AR post-entrenado de la misma familia y tamaño, no el origen. Decidir cómo se nombra en el paper y cotejar a mano las tres frases marcadas (*).
- **LLaDA no tiene AR propio.** LLaDA se entrena desde cero. Su comparador es Llama-3-8B-Instruct, con otro tokenizer (vocab del modelo 126464 contra 128256). El 126464 de LLaDA es [medido: `config.json` en la revisión fijada]; el 128256 de Llama salió del espejo NousResearch [fuente: espejo, no verificado en el repo oficial `meta-llama` a la revisión fijada; su `config.json` no está en la caché]. Solo es comparable el OOV a nivel palabra; los tokens por forward y las piezas no.
  - 2026-10-31: el 128256 de Llama se midió en el `config.json` de `meta-llama` a `8afb486c` `[medido]`. Siguen sin medirse en esa revisión el vocab base, los merges y los tokens agregados de Llama (solo del espejo).
- **Llama-3-8B-Instruct: stop ids y template (resuelto el 2026-10-31, ver abajo).** El acceso está aprobado (según Ciro, 2026-10-27). Los stop ids `[128009, 128001]` y `own-template` en `configs/models.yaml` se verificaron contra la revisión fijada (ver la sub-viñeta). No hay pesos descargados.
  - 2026-10-31: verificado `[medido]`: `[128009, 128001]` es el mismo conjunto que el `generation_config` (en otro orden), el template no agrega system por defecto, y `test_llama_prompt_own_template` pasa 10 de 10 con el tokenizer en caché (`test_ar_prompt_parity.py`).
- **Smoke y paridad AR: corridos en la laptop el 2026-10-28; L4 pendiente.** `tests/gpu/test_parity_ar_gpu.py` y el smoke en la laptop (ver `runbook-ar-baselines`) estaban pendientes el 2026-10-27.
  - 2026-10-28: el smoke de Qwen3-0.6B y Qwen2.5-1.5B-Instruct corrió en la laptop, y `test_parity_ar_gpu.py` pasó 3 de 3 funciones `[medido]`. Los números de velocidad AR son solo de la laptop (Qwen3-0.6B, batch 1 a 8); no hay de L4 ni de 7B/8B. Ver [[2026-10-28-ar-laptop-smoke]].
- **AR sin chequeo de contexto.** El perfil AR no tiene `check_context`: el prompt más `max_new_tokens` no se compara con el contexto del modelo. Aceptable para Qwen (contexto grande) `[hipótesis: no medido con prompts largos]`.
- **Prompt del AR en la ruta `dllm-ids`.** El manifest registra `prompt.system: null` aunque el template del dLLM inyecte un system por defecto (Qwen2.5). El AR lee ese system. Ver ARCHITECTURE, "AR in trace/0".
- **Nombre del planner AR.** `top-k` con k = 1 más `paradigm: autoregressive` es el default del plan. Ciro lo preguntó y no hay respuesta registrada.
- **Script de velocidad: entorno incompleto.** No se registran `vram_gib` ni `gpu_exclusive` (la 4090 es compartida, así que la contención cambia el reloj). Además, el script repite el loop de `run_ladder` en vez de llamarlo. Ninguna corrida en L4 todavía; decidir la máquina para los números de reloj.
  - 2026-10-28: corrido en la laptop (`qwen3-0.6b-ar`, batch 1 a 8; ver [[2026-10-28-ar-laptop-smoke]]). El JSON de velocidad sigue sin `vram_gib` ni `gpu_exclusive`.

## Checkpoint 2, brazos E3b (2026-11-14)

- **Identidad de tokens entre VMs.** `co-reveal` k = 2 corrió en la VM de Ciro y los brazos en la de Franco (mismo driver, torch, CUDA y transformers; Python 3.11.17 vs 3.11.18). No se midió si `co-reveal` da los mismos tokens en las dos VMs; sin eso, parte de cada diferencia brazo − `co-reveal` del gráfico 32 puede ser la máquina `[hipótesis]`. Ver [[2026-11-14-checkpoint2-arm-plots]].
  - 2026-11-21 (Ciro): el replicado PARD MGSM del checkpoint 4 dio 400/400 ítems idénticos contra el checkpoint 3, pero los dos corrieron en `fs-l4`, así que es identidad **en la misma máquina**, no entre VMs. Sigue abierta. Lo señaló el worker en `checkpoint-4/RESULT.md` (sección Failures), sin revisión humana. Ver [[2026-11-21-ciro-checkpoint4-run]].
- **`steps_total` de T3b.1.** La tabla 38 usa `nfe_decode` como cantidad de pasos de decodificación; confirmar con Ciro.
- **`one-per-word` con dos piezas en el mismo forward.** 115 de 40.806 palabras multi-token (es) y 5 de 3.654 (en) de la salida final tienen dos piezas reveladas juntas [medido: `checkpoint-2/plots/data/checks.md`]. La explicación probable (R3 sobre tokens predichos vs palabra final) no se verificó.

## Checkpoint 4, auditoría (2026-11-20)

De [[2026-11-20-audit-checkpoint4]]. Ninguna tiene respuesta.

- **Celdas por confianza debajo de lo publicado.** En MGSM inglés, k = 1 da 76,5 y threshold τ = 0,9 da 73,0 `[medido: results/planner-vs-model/existing_data.txt]`; el paper de PARD reporta 83,6 y 82,5 en GSM8K para los samplers por confianza, y 83,8 para PARD, contra nuestro 83,5 `[fuente: 2607.24306 Tabla 1, p. 7]`. Otros ítems, cap y prompts. Ya estaba planteada en [[2026-11-18-planner-vs-model-test]].
- **Cuánto paraleliza PARD en FLORES+.** Sin dato hasta que corra checkpoint 4. Con threshold τ = 0,9 son 1,18 (es) y 1,32 (en) tokens por forward `[medido: results/planner-vs-model/audit_recompute.txt, sección 1]`.
  - 2026-11-21: el checkpoint 4 ya corrió PARD τ = 0,9 en FLORES+; `summary.csv` da 1,231 kept tokens por forward que revela (es y en juntos) [medido por el worker: `results/cp4-dllm-flores/summary.csv`, sin revisión humana]. El dato por idioma está en `items.csv`, para `scripts/checkpoint4.py`.
- **¿L2R es el techo de las reglas de prefijo?** Hipótesis en inglés y en español; ningún paper leído lo mide en español.
- **¿El tamaño de batch tiene un efecto sistemático?** En el piloto, batch 16 da más accuracy que batch 1 en las cuatro celdas, con n de 47 a 49 `[medido: existing_data.txt, "Noise floor"]`. Puede ser ruido.

## Checkpoint 4, análisis (2026-11-21)

De [[2026-11-21-checkpoint4-analysis]] y del PDF `reports/checkpoint_4/checkpoint-4-analisis.pdf`. Ninguna tiene respuesta y nadie revisó los números.

- **El puntaje de FLORES+ castiga un preámbulo.** En FLORES+ español, 15,9 % de las salidas de L2R y de PARD (7,8 % con k = 1 y threshold, 2,1 % con Qwen) abren con «Claro, aquí tienes la traducción…:», salto de línea, y la traducción después. `flores_cut` puntúa solo la primera línea, o sea el preámbulo [medido: `checkpoint-4/analysis/flores/preambles.csv`, con una heurística: primera línea que termina en «:» y texto después].
  - Sin los pares con preámbulo en alguna celda (718 de 962), Q1 y Q2 casi no cambian. En cambio, G(L2R) en FLORES+ pasa de +4,05 a −0,32 chrF++ [−1,03; +0,42], y k = 1 − L2R en español pasa de +2,05 a −0,91 [medido: `checkpoint-4/analysis/flores/contrasts.csv`].
  - Los resultados de FLORES+ de los checkpoints 1 a 3 usan el mismo puntaje y no se revisaron.
  - ¿Hay que cambiar el corte (tomar la línea de la traducción) y recalcular? Es un cambio de spec y se decide en equipo.
- **¿Por qué decodificar de izquierda a derecha escribe el doble de preámbulos que el orden por confianza, con los mismos pesos?** `[hipótesis: el orden por confianza fija primero tokens de contenido]`, sin verificar.
- **Con threshold-prefix no se puede controlar la confianza en la primera divergencia.** Todo token co-revelado pasó τ = 0,9 por construcción, así que la predicción de «fragilidad» de la §8 solo se puede mirar por cuántos ítems divergen [medido: mínimo 0,902 en `checkpoint-4/analysis/mechanism/items.csv`].
- **Las palabras rotas de más de PARD aparecen sobre todo fuera de las palabras con piezas co-reveladas.** En FLORES+ español, solo 79 de 184 palabras rotas de PARD tienen dos piezas propias reveladas juntas [medido: `checkpoint-4/analysis/mechanism/coreveal_breaks.csv`, sin la exclusión de IFEval]. ¿Las demás vienen de que las salidas siguen caminos distintos después de la primera divergencia? Sin verificar.
- **2026-11-22: re-puntuar FLORES+ con la línea de la traducción** elimina el déficit extra del español frente a Qwen en k = 1, threshold, L2R y PARD, pero no en co-reveal con k ≥ 2 [medido: `checkpoint-4/analysis/flores/rescored_contrasts.csv`, sin revisión humana]. ¿Se adopta como puntaje oficial? Es un cambio de spec.
- **El estilo de Fast-dLLM v2 en español** (preámbulos, despedidas, notas al final) choca con tres puntajes: la primera línea de FLORES+, `no_comma` y `end_checker` de IFEval, y el último número de MGSM (efecto chico ahí) [medido]. ¿De dónde sale ese estilo, si los datos de adaptación casi no tienen español [medido: 0 de 1.600]? Sin verificar.

## Proyecto de ingeniería (servidor con agentes)

De [[2026-11-25-dllm-agent-server]]. Ninguna tiene respuesta.

- ¿El equipo acepta [[ADR-0015-interactive-server-and-agent-tools]]? Bloquea el código de la fase 1.
- ¿Qué pide la materia (entregables, fecha, criterios de evaluación)?
- ¿El modelo del agente (candidato: Qwen2.5-7B-Instruct) entra en la 4090 junto al servidor de dLLMs (Fast-dLLM v2 1.5B)? Sin medir. Decidido el 2026-11-25: sin API paga.
- ¿Qué batch entra con Fast-dLLM v2 1.5B en la 4090 compartida? `[hipótesis: entra con más margen que el 7B]`, sin medir.
- Fase 4 ([[2026-11-25-agent-loop-local-model]]): ¿elige bien las tools Qwen2.5-7B-Instruct, o el 1.5B? Se mide con `scripts/agent.py eval` en GPU (lo corre un humano; los pesos hay que bajarlos con aprobación). `[hipótesis: peor que un modelo de frontera]`
- Fase 5 ([[2026-11-26-simulated-users]]): ¿el modelo de personas (Qwen2.5-1.5B-Instruct) entra en la 4090 junto a Fast-dLLM v2? ¿Cuántos turnos sostiene una persona antes de repetirse o salirse del rol? `[hipótesis: pocos]`, sin medir. Se mide con `scripts/personas.py run` en GPU (lo corre un humano).
- Fase 2 ([[2026-11-26-chat-and-agent-pages]]): ¿la lista de conceptos de `api/concepts.py` coincide con el programa de la materia? La escribimos a partir del spec, sin el programa. `[hipótesis: cubre lo central]`
- Fase 2: la página de chat solo se probó en CPU, con un backend falso y sin ejecutar el JavaScript en un navegador. Falta probarla con un modelo real (en GPU, lo corre un humano).
- Seguimiento del spec ([[2026-11-27-engineering-spec-followups]]): el revelado en vivo quedó descartado porque pedía tocar los loops de decodificación (Franco, 2026-11-27: no se modifica el proyecto de investigación); la página anima el replay. ¿El equipo quiere alguna vez un gancho de observación en los loops? Lo decidiría el equipo de investigación. El JavaScript de la animación y del panel de aprobaciones no corrió en un navegador real. ¿Hace falta una compuerta de aprobación también para las personas?
- Next.js 16.4.2: `pnpm build` avisó de una vulnerabilidad de seguridad conocida (2026-11-26). Actualizar es un cambio de dependencia: lo decide el equipo.
- Fase 4: ¿la cuota de 3 generaciones sin aprobación es la correcta? La propuso Claude; Franco la aprobó en el plan, sin uso real todavía.
- Presupuesto de GPU del MCP y del agente (2026-12-05, [[2026-12-05-mcp-real-model]]): la primera generación se cobra la carga del modelo (69 s con el 1.5B en la laptop) porque el servidor carga diferido. ¿Se descuenta la carga, o se carga el modelo al arrancar `serve.py`? Sin decidir.
- Marcas de fallas de la demo ([[2026-12-04-reply-failure-flags]]): ¿cuántos falsos positivos tienen los detectores (palabras rotas, idioma, bucles) sobre las respuestas de s004? Sin anotación humana no se sabe; si se van a citar porcentajes en la presentación, haría falta una planilla ciega (opción C).

## Experimento Nemotron (smoke del 2026-11-28)

De [[2026-11-28-nemotron-smoke]]. Ninguna tiene respuesta; nada tiene revisión humana.

- **Extractor de MGSM para Nemotron.** El scorer de los checkpoints (lm-eval `flexible-extract`) toma `$$` del LaTeX final como respuesta y da 0,05-0,37 donde los extractores de la tarea 9 dan 0,79-0,92 `[medido]`. ¿Qué extractor se usa en A y B? ¿Hay que etiquetar también salidas de Nemotron en la planilla ciega (hoy solo Qwen y Fast-dLLM v2)? Bloquea el lanzamiento de A.
- **FLORES+ en→es a 128 tokens.** El 48-68 % de las filas del smoke llega al tope (es→en: 14 %) `[medido, n = 50]`. ¿Alcanza 128 para el español con Nemotron, o es preámbulo o repetición? `[hipótesis: sin mirar las salidas]`
- **Swahili a 512 tokens.** El 66 % de las filas AR llega al tope `[medido, n = 50]`. ¿Repetición o razonamiento largo? Afecta los cortes por largo (T4) del experimento B.
- **Techo en inglés.** AR 0,96 en MGSM en (n = 50, extractor leniente) `[medido]`. ¿Afecta la comparación es/en del experimento A?
- **Paridad de GPU del refactor de `ARAdapter`** (afecta a los baselines AR del experimento 1): `tests/gpu/test_parity_ar_gpu.py` usa Qwen 0.6B y 1.5B, que no están en la VM; bajar el 1.5B (~3 GB) necesita OK. Hasta ahora, solo verificado en CPU.
- **Lock de GPU de `job.sh`** (Codex): la reserva termina antes que el job y no ve los resultados de otro checkout en la misma VM. Solo importa con jobs lanzados desde dos checkouts a la vez. ¿Se arregla antes de lanzar el worker de Nemotron?
- **Criterio de padding en bf16** (Codex no está de acuerdo con el criterio en fp32 que se eligió): ¿alcanza la prueba en fp32 más el acuerdo contra el control al mismo B, o se quiere un criterio explícito en bf16?

## Experimento Nemotron, checkpoints 1 y 2 (2026-11-28/29)

De [[2026-11-28-nemotron-checkpoint1-report]], [[2026-11-29-nemotron-checkpoint2-report]] y [[2026-12-01-training-data-nemotron-fastdllm]]. Nada tiene revisión humana.

- **Qué pasó con las preguntas del smoke** (sección anterior; no se editó):
  - el extractor de MGSM se decidió (`final_answer`, Ciro, 2026-11-28);
  - el tope de FLORES+ en→es se explica por una etiqueta que Nemotron repite del prompt más una explicación final `[medido]`;
  - en suajili, el 55-62 % de las salidas llega al tope de 512 tokens con mucha repetición `[medido]`.
- **Puntaje de FLORES+.** El corte oficial (OD-74) puntúa la etiqueta «**Spanish sentence:**». El extractor de `reports/experiment_2_nemotron/checkpoint_1/flores_extract.py` acierta en 110 de 115 salidas de una muestra etiquetada por un agente, contra 65 del corte oficial `[medido]`. ¿Pasa a ser el puntaje del proyecto, lo que implica re-puntuar los checkpoints 1 a 4, o se cambia el prompt? Lo decide Ciro.
- **Telugu.** Nemotron corta sus salidas en telugu: mediana de ~20 tokens y más de la mitad sin respuesta `[medido]`. ¿Es el modelo, el prompt nativo o cómo se arma el prompt? Sin investigar.
- **Extractores sin validar contra etiquetas humanas:** el de MGSM (`final_answer`), sobre todo en escrituras no latinas, y el de FLORES+.
- **P1 y P2 no se pueden decidir con n = 200:** AR − L2R da [−5,0; 4,5] en es; la pérdida es − en con k = 4 da 6,0 [−1,5; 13,5] `[medido, cálculo exploratorio]`.
- **Mezcla de datos de NLD por etapa:** no está publicada, ni en el paper ni en la receta de Megatron-Bridge.
- ~~**Acceso a `nvidia/Nemotron-CC-v2`**~~: concedido el 2026-12-02. El conteo por idioma de Translated-Diverse-QA está en [[2026-12-01-training-data-nemotron-fastdllm]] («Conteo por idioma»). Sigue abierta la mezcla real de NLD por etapa.

## Fine-tuning de Nemotron 3B en español (diseño del 2026-12-01)

De [[2026-12-01-nemotron-spanish-finetune-research]] y [[2026-12-01-nemotron-spanish-finetune-design]]. Nada tiene revisión humana.

- **El LoRA publicado por NVIDIA** (`linear_spec_lora`, r 128 en `o_proj`). ¿Con qué datos y cuántos pasos se entrenó? No está en el paper `[medido: búsqueda en la extracción del PDF]`.
- **El modo AR con el adapter cargado.** Por construcción, con el adapter apagado en las pasadas causales, el modo AR no cambia `[hipótesis]`. NVIDIA no lo midió. El test X1 del diseño lo verifica.
- **Prompts de matemática en español.** `Danielbrdz/gsm8k-ES` conserva la respuesta final (`#### N`), pero tiene filas mal formadas, con preguntas de hasta 26.910 caracteres `[medido: viewer de HF]`. El chequeo contra MGSM pasa a ser por identidad de origen (diseño §4).
- **Mix-FT (2611.02666)**, "Train the Sampler You Run", lo encontró Codex. Es el trabajo más cercano a entrenar para el sampler. Solo se leyó el abstract; hay que leerlo antes de implementar M2.
- **Versión de transformers para entrenar.** La inferencia corre con 4.57.6; la config remota declara 5.0.0. Sin probar.
- **Tokens necesarios.** ¿Cuántos tokens de entrenamiento hacen falta para mover los tokens por forward de un 3B? Ningún paper lo reporta para este tamaño; E7 lo mide.
- **Resueltas el 2026-12-01 (Ciro):**
  - δ = 5 pp, con lectura sobre todo cualitativa;
  - una sola semilla por brazo;
  - ADR del cambio de alcance: [[ADR-0016-training-in-scope]], propuesto.
- **GPUs de la facultad para S2 y S3.** Las notas de tpf-vision registran una sola máquina: `labo-s004-12`, con una RTX 4090 compartida y corte diario a las 07:00 (detalle en el §9 del diseño). ¿Hay otras? No están registradas la versión de CUDA ni la de torch del laboratorio.

## Fine-tuning de Nemotron 3B en español (implementación del 2026-12-03)

De [[2026-12-03-ciro-nemotron-finetune-implementation]] (PR #38). Todo se probó solo en CPU, y nada tiene revisión humana. Cada pregunta indica la etapa antes de la cual la decide Ciro.

- ~~**Antes del congelamiento de S2: alineación de GSM8K-es.**~~ Resuelta (Ciro, 2026-12-03): `ordered`, la del piloto; ver [[2026-12-03-ft-es-smoke]]. `gsm8k-ES` no está alineado por índice con `openai/gsm8k`: solo 5.577 de 7.473 filas comparten la respuesta en el mismo índice `[medido, 2026-12-02]`. Se alinea por contenido (misma respuesta y mismo multiconjunto de números, uno a uno).
  - Con `--alignment ordered` (por defecto) quedan 6.587 filas, 562 de ellas resueltas por desempate. Pero el 2,1 % de los pares desempatados falla la razón de largos, contra el 0,2 % de los estrictos, así que algunos `gsm-<idx>` pueden nombrar a un problema hermano `[hipótesis]`.
  - `strict` deja ~6,0 k filas.
  - El origen en el train de GSM8K, y por lo tanto la disjunción con MGSM, vale en los dos modos.
  - La regla de números se basa en la forma del número, no en el idioma; si lee mal, descarta la fila.
- ~~**Antes de la generación completa: salidas sin línea de 5 palabras o más.**~~ Resuelta (Ciro, 2026-12-03): la regla se queda; en el piloto fueron 6 de 1300 `[medido: [[2026-12-03-ft-es-smoke]]]`. La regla `not_spanish` también queda estricta (coincide con `language_fidelity@1`), y las respuestas de matemática en inglés (15 % en el piloto) se siguen descartando, sin pedir español en el prompt.
- **Antes de S1:**
  - ~~**Clipping.** Hoy no hay gradient clipping ni log de la norma del gradiente.~~ Resuelta (Ciro, 2026-12-03): se recorta a norma L2 1,0 por defecto y se loguea la norma previa al recorte; ver [[2026-12-03-ciro-nemotron-finetune-implementation]].
  - ~~**`weight_decay` = 0,0 y lr 0 en la primera actualización** (convención de warmup de HF).~~ Resuelta (Ciro, 2026-12-03): se aceptan los dos; ver [[2026-12-03-ciro-nemotron-finetune-implementation]].
  - ~~**Tolerancias de los tests GPU.**~~ Medidas en S1 ([[2026-12-03-ft-es-smoke]]): las del mismo camino dieron 0,0, los movimientos 0,69-14,7 y el índice del maestro 1,0 / 0,0, así que esas quedan. El bloque parcial de X4 falló en bf16 (2,625 > 2,5) y dio 2,2e-4 en fp32. Ciro (2026-12-03) decidió juzgarlo en fp32 con 1e-2 y registrar bf16 sin juzgarlo. Está implementado en `cv/exp-ft-es-s1`, pero **falta correrlo en GPU antes de S4**.
- **Después de S1 (Ciro, 2026-12-03):** LR 5e-5 para S3, como dio la regla, sin agregarle margen de ruido a posteriori. El clip se queda en 1,0: actúa en todas las actualizaciones (norma ~3-4), pero la regla del LR se validó con él.
- ~~**Antes del congelamiento de S2: tope de generación.**~~ Resuelta (Ciro, 2026-12-03): se queda en 512. Con 512 se corta el 42 % de las respuestas generales del piloto, que son respuestas buenas `[medido: [[2026-12-03-ft-es-smoke]]]`. A 960 se recupera la mitad, a un costo de ~10-15 L4-h más `[hipótesis: proyección del probe]`.
- ~~**Antes de etiquetar la auditoría previa al entrenamiento:** comando de puntaje y umbral.~~ Resuelta (Ciro, 2026-12-04): `ft_data.py audit-score`, y frena el congelamiento si más del 10 % de las aceptadas etiquetadas son falsos aceptados (más de 5 de 50); ver [[2026-12-04-ft-es-data]]. La hoja **no se etiqueta** (Ciro, 2026-12-04): la reemplaza un chequeo automático entre extractores (19 de 4.949 aceptadas sospechosas para `lenient_answer`, 0,38 %), y el congelamiento se mantiene ([[2026-12-04-ft-es-data]] §5). Sigue abierto: `final_answer` no está validado contra etiquetas humanas, ni para los datos ni para el puntaje de S4.
- ~~**Después de S3: qué hacer con M1.**~~ Resuelta (Ciro, 2026-12-04): queda como control, sin reentrenar; S4 decide. El resto del punto sigue abierto como lectura: **las dos ramas quedan `diverged`** por la regla de S1 (`val_fixed` final 1,0996 en M1 y 1,1062 en M2, contra 1,0942 de M0), y `val_fixed` no baja aunque la pérdida de máscaras al azar de train baja por época `[medido: [[2026-12-04-ft-es-training]]]`: ¿el adapter ajusta los ejemplos de train sin generalizar? `[hipótesis]`. Lo distinguiría medir los checkpoints sobre una muestra de train con máscaras fijas. ¿M1 sirve como control tal como está, o se reentrena a un LR más bajo (rompe la comparación a igual LR)? Lo que lo distinguiría: el desglose de `val_fixed` por fracción enmascarada (~15-20 min de GPU, script por escribir) y S4. Decide Ciro.
- **Ruido de `val_fixed` entre corridas** (otra semilla, 256 ejemplos): no se midió, así que diferencias de ~0,005-0,01 no se pueden leer.
- ~~**Predicciones de §7 del preregistro.**~~ Resuelta (Ciro, 2026-12-04): no se escriben; queda registrado en §7, y solo cuentan como predicciones las Pr1-Pr7 de Claude Code.
- **Calidad de la regla `not_spanish`:** no se midió su tasa de falsos positivos; tiene casos con LaTeX y con títulos en inglés `[medido: ejemplos en [[2026-12-03-ft-es-smoke]]]`.
- **Antes de S3: cambiar `micro_batch` al retomar.** El trainer lo rechaza, aunque el gradiente no depende de cómo se parta la actualización `[medido: test de invariancia en CPU]`. ¿Se permite?
- **Antes de S4: tamaño de la auditoría.** Con 20 concordantes y prior Dirichlet ½, el Q2 corregido por humanos casi nunca puede dar "dentro del margen": ~±0,08 solo por ese estrato con n ≈ 200 `[hipótesis: aritmética del revisor]`. Hay que decidir `n_concordant` (~90 lo bajaría a ~±0,02 `[hipótesis]`) o el prior.
- **`conf_scale` en bf16.** `s · logits` se redondea a bf16 antes del softmax, y no está medido cuánto mueve la confianza de D2 `[hipótesis]`.
- **Mix-FT (2611.02666).** M2 quedó implementado como dice el diseño, sin leer el paper completo. ¿Cambia algo de M2 antes de S3?
- ~~**Topes de presupuesto por checkpoint del worker.**~~ Resuelta (Ciro, 2026-12-04): 6,0 / 2,5 / 2,5 L4-h, en `specs/ft_es_experiment/worker/prompt.md`. `argmax-compare --n-blocks all` no tiene costo medido.
- **Huellas de los adapters.** No hay un script que las calcule; el README indica llamar a `adapter_fingerprint` a mano. Las de S3 están en [[2026-12-04-ft-es-training]] §5 y no se pasaron todavía a `configs/models.yaml` ni al preregistro §2: se pasan cuando la auditoría deje congelar los datos.
- **NaN en el chequeo bf16 de X4** (recheck de Codex): resuelta (Ciro, 2026-12-04), sigue haciendo fallar el test.
- **Después de S4 (checkpoints 1 y 2, 2026-12-05): el modelo con adapter es más lento en reloj.** M2 sube los tokens por forward un 36 % en MGSM-es pero tarda 23 % más que M0 (una medición, B = 32) `[medido: [[2026-12-05-ft-es-eval]]]`. ¿Cuánto se recupera con el adapter en bf16, un LoRA fusionado, pesos fusionados para las pasadas bidireccionales, `torch.compile`, LoRA solo en atención o batches sin padding? Diagnóstico y opciones en [[2026-12-05-ft-es-lora-forward-cost]]. Plan ordenado y costeado, con la crítica de Codex, en [[2026-12-05-ft-es-speed-plan]] (aprobado por Ciro el 2026-12-05; fases 1 y 2 medidas en la L4 el 2026-12-06; reporte `reports/experiment_3_ft_es/speed_options/ft-es-velocidad.pdf`): medido: con pesos fusionados M2 tarda 0,86 de M0 con `keep`, 0,85 con compactación y 0,79 a B = 1 (con PEFT fp32: 1,24, 1,11 y 1,48), sin cambios de aciertos, tokens por forward ni NFE fuera del ruido `[medido: sin revisión humana]`. Sigue abierto: si los tiempos reportados del método y el checkpoint 3 usan pesos fusionados y compactación (decide Ciro).
- **Timing a batch 1 o chico:** no se midió. Sin padding y con menos tokens por forward, M2 podría ser más rápido que M0 `[hipótesis]`.
- **Validar los extractores:** con `flexible-extract`, M0 saca 27 % en MGSM-es contra 83,5 % con `final_answer` `[medido: checkpoint 1]`; el extractor de traducciones de FLORES+ tampoco tiene validación humana.
- **Checkpoint 3 (E2, barrido de τ):** lanzado el 2026-12-09 en `cv-l4` (proyecto de Baltasar) sin el worker, más M0 a τ 0,6 y 0,55; ver [[2026-12-09-paper-gap-runs-plan]].

## Corridas de los huecos del paper (2026-12-09)

De [[2026-12-09-ciro-paper-gap-runs-launch]] y [[2026-12-09-paper-gap-runs-plan]]. Nada tiene revisión humana.

- **Facturación desactivada** en `dllm-planners` (Ciro) y `dllms-planners-franco` (Franco) `[medido: gcloud billing, 2026-12-09]`. `dllm-research-l4` y `fs-l4`, con sus pesos, corridas y el worktree de ft-es, quedan inaccesibles. ¿Se reactiva, o se da por perdido lo que no esté en la laptop? Hay que avisar a Franco.
- ~~**¿Dan las tres VMs los mismos tokens?**~~ Sí en las 5 celdas probadas: 400/400, 400/400 y 3 × 200/200 `[medido: results/paper-gaps/RESULT.md]`. Para otros planners y para IFEval es hipótesis.
- **H5** (validar `final_answer` con una hoja ciega) y **H7** (si las réplicas alcanzan o hace falta una corrida dedicada): a conversar con Ciro.
- ~~**Traer los resultados de `cv-l4`.**~~ Hecho: se copiaron antes del apagado gracias a un proceso que retuvo la GPU. Sigue abierto si se borra la VM (el disco cobra).
- **Respuestas en ruso de Fast-dLLM v2 a k = 1:** 36 de 200 no tienen palabras puntuadas; según el subagente están en inglés, y ninguna herramienta lo verificó. ¿Se reporta C_ru de v2 con una sensibilidad sin esos ítems (exploratoria)?
- **Cuánto de C_L explica la mezcla de palabras** depende de la referencia (0,25-0,29 contra 0,91-0,98 en v2). ¿Cuál se usa en el paper, o se reportan las dos?

## Demo de la AI Fest (2026-12-12)

- **¿Por qué PARD casi no paraleliza en prosa?** En 50 prompts de prosa en español (`es-handwritten-v1`, borrador de agente), PARD τ = 0,9 revela 1,12 tokens por forward en M0 y 1,17 en M2, contra 2,2-3,0 en MGSM; la mediana del NFE de M2 sobre el de M0 es 0,975 `[medido: results/demo-aifest-es/, corridas de la demo, n = 50, B = 1]`. ¿La confianza de Nemotron rara vez pasa 0,9 en texto abierto, o es un efecto del dominio del fine-tuning (MGSM)? `[hipótesis]`. Sin revisión humana.
- **Velocidad en prosa:** el timing de M0, M1 y M2 mergeados sobre los primeros 25 prompts quedó crudo, sin reporte: `speed_report.py` solo puntúa MGSM. Falta un modo sin MGSM.
