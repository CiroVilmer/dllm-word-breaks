---
type: research
status: draft
created: 2026-11-18
updated: 2026-11-20
author: ciro
written_by: claude-code
tags: [research, issue-27, planner-vs-model, hypothesis-test, experiment-design, pard, power]
stage: 2
related: ["[[2026-11-17-professor-audio-planner-vs-model]]", "[[2026-11-18-ciro-issue27-planner-vs-model]]", "[[2026-11-15-checkpoint3-plots]]", "[[2026-11-02-contrast-statistics]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# Test "modelo vs planner": qué responde la data existente y qué celda falta (issue #27)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribe ANTES de cualquier spec o corrida. **Ningún humano revisó esta nota.** Los números `[medido]` salen de un análisis exploratorio de los `items.csv` existentes (`results/planner-vs-model/existing_data.py`, salida en `existing_data.txt`), sin corrida nueva.
>
> Las decisiones de diseño las tomó Ciro el 2026-11-18 (sección "Decisiones"). El diseño completo está en el preregistro `specs/comparison_experiment/checkpoint-4/preregistration.md`. Esta nota guarda la evidencia y el razonamiento detrás.

## Pregunta

¿Cambia el planner la calidad del output más allá del modelo, y cuánto del déficit del español es modelo y cuánto planner? Hay tres encuadres y los trato como hipótesis, no como respuesta:

- **El profesor** (audio, [[2026-11-17-professor-audio-planner-vs-model]]): un test o descomposición estadística "modelo vs planner"; si el efecto del planner supera un umbral mínimo (dice "dos, tres puntos"), avanzar con el planner; si es cero, redirigir. Su hipótesis central: el dLLM se fine-tuneó más en inglés.
- **Issue #27** (escrito por el agente de Juan, sin verificar): decodificar Fast-dLLM v2 izquierda→derecha de a un token como referencia "sin planner" con los mismos pesos, y leer PARD − referencia, es − en.
- **Ciro / el proyecto**: la fertilidad del español hace que el planner pese más en español.

## Notas, código y datos consultados

- Issue #27 y #26 (`gh issue view`); transcripción del profesor; `reports/experiment_1/` (números ya publicados); `results/comparison-final/checkpoint-3/tables/{pard_vs_threshold,table39}.md`; `checkpoint-{1,3}/COST.md`.
- `src/dllm_planners/decoding/planners/count.py` (`ThresholdPrefix`, L266-311); `analysis/contrasts.py` (márgenes 5 pp / 2 chrF++, etiquetas, Holm, SDE); `trace/schema.py` (`StepRow`); `spec-final/spec.md` §2 (potencia), §4 Q2.8, §17.
- `items.csv` locales (gitignored) de cp0, cp1, cp2 y cp3. Pareo por `pair` (mismo ítem en es y en).

## Fuentes externas

| Fuente | URL | Qué aporta |
|---|---|---|
| Fast-dLLM v2 (2509.26328v1), PDF local | https://arxiv.org/abs/2509.26328 | Base Qwen2.5-Instruct (§3.2, p.4); datos: subset del post-training de LLaMA-Nemotron (§4.1 p.6, App. A.1); control AR emparejado "Qwen2.5-7B-Nemo-FT" solo como fila de Table 1 (p.7); atención bidireccional dentro del bloque y causal entre bloques en inferencia (§3.3 p.5, App. A.2 p.14); token shift i−1 → i (§3.2, sección de entrenamiento); su Table 1 usa threshold 1 ("parallel decoding disabled", App. A.4) |
| PARD (2607.24306v1), PDF local | https://arxiv.org/abs/2607.24306 | Definición de PARD, `>` estricto y fallback al más izquierdo (§4 p.5); sampler "AR" = más izquierdo, un token por paso (§3.1, §5.2); Table 1 (p.7) Fast-dLLM v2 7B, inglés: AR 84,3 / PARD 83,8 / Sequential Confidence 83,6 / Confidence Parallel 82,5 en GSM8K; IFEval 62,5 / 62,1 / 60,1 / 62,1; "pure AR achieves the best accuracy on all three models" (§5.2 p.8). Sin idiomas fuera del inglés |
| Dataset card LLaMA-Nemotron post-training v1.1 | https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset | No declara idiomas; por muestras: math 22,1 M, code 10,1 M, science 0,7 M, IF 56 k, chat 40 k, safety 31 k |
| HF API, org `Efficient-Large-Model` | https://huggingface.co/api/models?author=Efficient-Large-Model&search=Fast | Publica `Fast_dLLM_v2_1.5B` y `_7B`; no aparece ningún `Qwen2.5-*-Nemo-FT` (búsqueda global "Nemo-FT" tampoco) |

Las lecturas de los dos papers las hizo el subagente `paper-researcher` sobre los PDFs locales con citas de página; yo no releí cada página. `[fuente: ...]` abajo significa "según esa lectura".

## Qué ya responde la data existente

Todo `[medido]`, Fast-dLLM v2 7B a batch 16, paired bootstrap sobre pares (10.000, seed 0), McNemar exacto para 0/1. FLORES+ en chrF++ medio por oración (no el corpus chrF++ de los reportes). "Agrupado" = MGSM + IFEval, 691 pares, remuestreo dentro de cada benchmark.

**1. El planner cambia la calidad con los pesos fijos.** La hipótesis nula "el planner no afecta la calidad" ya está rechazada:

- Misma corrida, misma VM (checkpoint 1): co-reveal k = 1 − threshold τ = 0,9 en MGSM es +9,5 pp [3,0; 16,0], McNemar p = 0,005; en +3,5 [0,0; 7,5]. Agrupado es +4,1 [1,3; 6,7]. FLORES+ es +0,55 chrF++ [0,41; 0,72].
- Entre corridas (PARD de checkpoint 3 contra threshold de checkpoint 1): MGSM es +11,5 [3,5; 19,5], p = 0,006; en +10,5 [5,0; 16,5], p = 0,0005. Agrupado es +6,1 [2,6; 9,6], en +4,1 [1,2; 7,0].
- En MGSM la cota inferior supera el umbral de 2-3 pp del profesor. En IFEval y FLORES+ el efecto entre planners razonables es chico (IFEval PARD − τ es +3,9 [0,2; 7,5], en +1,4 [−2,0; 4,9]).

**2. La interacción planner × idioma existe para el paralelismo en orden de confianza, pero no se detecta en el punto de operación de PARD.**

- Más paralelismo cuesta más en español en FLORES+, con relación dosis-respuesta. DiD (es − en) de τ − k1: −0,42 chrF++ [−0,64; −0,20]; k2 − k1: −1,42 [−2,46; −0,37]; k4 − k1: −6,2 [−7,4; −5,1]. En MGSM k4 − k1 da −14,5 pp [−25,5; −4,0], con mucho truncamiento a k = 4 en español (93 de 200 contra 26 en inglés). En IFEval no aparece (k4 − k1 +2,4, signo opuesto, n.s.).
- En el punto de operación de PARD la DiD agrupada es −1,0 pp [−5,6; +3,5] contra k = 1 y +2,0 [−2,6; +6,5] contra τ. Con un SDE agrupado de ~6,5 pp, efectos de hasta ~6 pp no quedan excluidos.

**3. El exceso de déficit del español frente a Qwen ya está a un token por paso.** Defino G(X) = (en − es)_X − (en − es)_Qwen AR:

| | MGSM | IFEval | Agrupado | FLORES+ (chrF++) |
|---|---|---|---|---|
| G(PARD) | +16,5 [8,5; 24,5] | +5,7 [−0,4; 11,6] | +8,8 [3,9; 13,8] | sin celda PARD |
| G(co-reveal k = 1) | +11,5 [3,0; 20,0] | +6,3 [0,4; 12,2] | +7,8 [2,8; 12,7] | +2,1 [0,8; 3,3] |

La mayor parte del exceso de PARD sigue presente cuando se revela un token por paso, así que no viene del paralelismo [medido, salvo por el ruido entre VMs]. Con las celdas actuales no se puede separar si ese resto es orden (confianza dentro del sub-bloque de 8) o pesos: para eso sirve la celda de #27.

**4. Piso de ruido.** Mismo planner (co-reveal k = 1), mismos ítems (piloto MGSM), batch 1 contra batch 16: la corrección cambia en 12 de 49 ítems en español (24,5 %) y 6 de 47 en inglés (12,8 %). Eso es del mismo orden que la discordancia entre PARD y k = 1 en los ítems principales (27 % es, 14 % en).

- Un ítem suelto no dice nada; las medias siguen siendo testeables con tests pareados.
- El español es ~2 veces más frágil a cualquier perturbación numérica. Es una explicación rival de la fertilidad para cualquier "el español pierde más" (ver Preguntas abiertas) [hipótesis].

**5. Procedencia de los contrastes entre checkpoints.**

- El código de `decoding/` y `models/` no cambia entre los SHA de checkpoint 1 (`6276f062`, `b5d93648`) y checkpoint 3 (`c1f400ed`) [medido: `git diff --stat` vacío].
- Las filas de checkpoint 1 tienen `git_dirty = true`, con contenido desconocido, y corrieron en otra VM. No medimos si dos VMs dan los mismos tokens.

## Verificaciones de lo que asume #27

- `threshold-prefix` con τ = 1,0 revela siempre el candidato de más a la izquierda. Una probabilidad nunca es `> 1.0`, así que la rama del fallback (`forced_leftmost`) corre en cada paso [medido: código, `count.py` L302-307; 10 tests pasan]. `bench.py plan` acepta la spec con τ = 1,0 ("no problems") [medido: spec de prueba en el scratchpad, sin commitear]. Su estimación de 10 h es una constante de fallback y no sirve.
- **No es decodificación AR.** En inferencia la posición atiende bidireccionalmente a todo su bloque, incluidas las máscaras a la derecha [fuente: 2509.26328 §3.3 p.5, App. A.2 p.14]. La semántica exacta bajo el sub-block cache no está verificada: el paper llama "approximate" al DualCache [fuente: 2509.26328 intro p.2]. Es el sampler que el paper de PARD llama "AR" [fuente: 2607.24306 §3.1, §5.2]. Lo llamo **L2R** (izquierda→derecha, un token por paso). Es un planner más, no la ausencia de planner.
- "El control AR emparejado no está publicado": el paper no dice que se publique [fuente: 2509.26328, no encontrado] y HF no lo lista [medido: búsqueda del API, 2026-11-18]. Lo segundo es ausencia en una búsqueda, no prueba.
- "Fast-dLLM v2 = Qwen2.5-Instruct fine-tuneado con datos de LLaMA-Nemotron": correcto [fuente: 2509.26328 §3.2, §4.1]. Que ese fine-tuning sea "más en inglés" (el profesor) no está declarado ni en el paper ni en el dataset card [fuente: ambos, no encontrado]. Es plausible: el card es mayormente math y code [hipótesis].
- La "tabla por paso" que pide #27 ya existe en la traza v0. `StepRow` guarda, por paso y por candidato del sub-bloque activo, `cand`, `conf`, `entropy`, `top_ids`/`top_p`, `chosen` y `tok` [medido: `trace/schema.py`]. Que la ruta batched de `threshold-prefix` escriba esos pasos lo supongo porque es la ruta planner, no la vectorizada [hipótesis: verificar en un run de PARD]. El bloque completo de 32 (no solo el sub-bloque) sería un cambio de schema y es asunto de #26, no de este test.

## Estimandos

Con los pesos fijos (Fast-dLLM v2 7B), puntaje acc por benchmark e idioma L ∈ {es, en}:

1. **Margen de PARD (headroom)**: H_L = acc_L(L2R) − acc_L(PARD). Es la calidad que el paralelismo de PARD deja sobre la mesa con el orden izquierda→derecha fijo. Acota lo que puede ganar en calidad cualquier regla de prefijo (la búsqueda de #26), si L2R es el techo de esa familia [hipótesis, apoyada en inglés por 2607.24306 §5.2].
2. **Margen específico del español**: I = H_es − H_en. Es −D, donde D es la DiD que propone #27.
3. **Descomposición frente a Qwen AR** (telescópica, depende de la referencia elegida):
   G(PARD) = [G(PARD) − G(L2R)] + G(L2R) = I + G(L2R).
   - I es la parte "planner" del exceso de déficit del español.
   - G(L2R) es la parte "modelo", leída como "los pesos decodificados de la forma más parecida a AR". Incluye datos de fine-tuning, objetivo de difusión y contexto de máscaras. Sin el control AR emparejado no se separa más.
   - La proporción I / G(PARD) se puede reportar con su CI. Es inestable si G(PARD) está cerca de 0, y no lo está en MGSM.
4. **Secundario, 2×2 orden × paralelismo**: orden {confianza en el sub-bloque, izquierda→derecha} × paralelismo {un token por paso, adaptativo τ = 0,9}. Celdas: k = 1 (tenemos), threshold τ = 0,9 (tenemos), PARD (tenemos), L2R (falta). Da el efecto del orden a un token por paso (L2R − k1), el del paralelismo en cada orden y su interacción, cada uno × idioma.

## Decisiones (Ciro, 2026-11-18)

El diseño completo está en `specs/comparison_experiment/checkpoint-4/preregistration.md`, en inglés. Las predicciones están en `predictions.md`, en la misma carpeta. Resumen:

1. **Preguntas primarias**: el margen en español (L2R − PARD, en español) y la interacción (margen en español − margen en inglés).
   - La descomposición planner/modelo se reporta, pero no se testea.
   - Secundaria: palabras rotas cada 100 palabras, con los mismos contrastes. Si la accuracy no muestra margen pero las palabras rotas sí, el objetivo pasa a ser un planner contra palabras rotas.
   - Fidelidad de idioma: descriptiva. Gramática: opcional.
2. **Referencia**: L2R = `threshold-prefix` con τ = 1,0, con settings idénticos a checkpoint 3. Antes de confiar en los números, un test unitario y un chequeo de la traza. Continuaciones condicionales: el modo causal de los mismos pesos y Nemotron Q2.8.
3. **Benchmarks**: MGSM, IFEval y FLORES+. Se descartó MMLU-ProX-Lite.
4. **Umbrales**:
   - Relevancia: 2 pp en accuracy, 1 chrF++ en FLORES+.
   - Equivalencia (δ): 5 pp, 1 chrF++ y 0,25 palabras rotas cada 100.
   - Categorías: relevante, presente, menor que δ, al revés, inconcluso. Precedencia effect-first.
5. **Quién decide** (revisada después de ver las predicciones):
   - La existencia del efecto la decide FLORES+.
   - IFEval y MGSM acotan su tamaño en accuracy: IC 95 %, más el agregado de los dos.
   - Palabras rotas: también se deciden en FLORES+, con δ 0,25. En MGSM e IFEval quedan descriptivas.
   - Potencia: se calcula con el proxy de una misma corrida, k = 1 − τ 0,9 de checkpoint 1. Mínimos detectables: MGSM 9,0 / 10,6 pp, IFEval 3,9 / 5,1 pp, FLORES+ 0,35 / 0,39 chrF++ [medido: `existing_data.txt`, sección "Same-run proxy"].
   - Motivo del cambio: con la regla "2 de 3", las predicciones daban entre 76 y 87 % de "inconcluso".
6. **Controles**:
   - PARD en FLORES+, que hoy falta.
   - Una réplica de PARD en MGSM, en el mismo job que L2R.
   - PARD de nuevo en IFEval solo si la réplica no reproduce el 100 % de los tokens de checkpoint 3.
   - Sin réplicas de k = 1 ni de τ.
7. **Ejecución**: checkpoint 4 del worker existente, con un preregistro propio. El worker no asigna etiquetas: el análisis lo corren humanos con un script preregistrado. VM: probablemente la de Franco.
8. **Predicciones**: hechas por agentes (tres subagentes y una síntesis) y confirmadas por Ciro, incluidas las probabilidades derivadas para FLORES+. El equipo decidió no sumar predicciones propias: no tiene el expertise para hacerlas.
9. **Mecanismo**: preregistrados la primera divergencia entre PARD y L2R (principal) y una regresión por ítem (secundaria). El código va después de la corrida. **En discusión**: Ciro todavía no está convencido.

Costo: ~5,1 L4-horas, ~7,0 con la re-corrida condicional [hipótesis, desde tiempos medidos].

## Evaluación del diseño de #27

**Lo que está bien:**

- La celda L2R es barata y es la que falta. Completa el 2×2 y separa orden de pesos en el resto del déficit, lo que la data existente no puede (punto 3).
- `threshold-prefix` τ = 1,0 hace lo que el issue dice.
- La premisa "comparar contra Qwen mezcla difusión, datos y decodificación" es correcta (spec-final §17).

**Lo que no se sostiene:**

1. **Potencia.** Solo MGSM, con n = 200. El mínimo detectable para la interacción es ~10,6 pp con el proxy de una misma corrida, y ~13 pp con el proxy entre corridas. #27 predice 5-7 pp, y su potencia queda entre 0,19 y 0,51 [medido: `existing_data.txt`].
2. **La regla "PARD pierde lo mismo en ambos → el planner ya está bien".** Mira solo I. Con H_es = H_en = 5 pp, PARD deja 5 pp en los dos idiomas y el planner no "está bien". Además, sin un test de equivalencia, un I no significativo es ausencia de evidencia.
3. **"Lo que queda es el modelo".** G(L2R) incluye el contexto de máscaras y el objetivo de difusión, no solo los datos de fine-tuning. Para la rama "entrenar" del issue esto no alcanza; hace falta el control emparejado o Q2.8 (ver alternativas).
4. **"Pierde más en español → problema del planner ligado a la fertilidad".** Un I > 0 es compatible con fertilidad, pero también con "el español tiene menos confianza y es más frágil a cualquier perturbación" (punto 4 de la data existente). Atribuirlo a la fertilidad pide un análisis de mecanismo (ver Preguntas abiertas).
5. **Comparaciones entre checkpoints.** PARD es de checkpoint 3 (VM de Franco) y L2R se correría en otra sesión, sin token identity medida. Se resuelve con una réplica en el mismo job.
6. **Su propia predicción implica "mayormente modelo".** Con L2R ≈ 70 es y ≈ 84 en: G(L2R) = (84 − 70) − 3,5 = 10,5 de los 16,5 pp de G(PARD) en MGSM, ~64 % [aritmética sobre la predicción del issue].

## Alternativas

| Opción | GPU (L4-h) | Qué puede atribuir | Qué no |
|---|---|---|---|
| A. Solo data existente (esta nota) | 0 | Efecto del planner con pesos fijos (sí, > 2 pp en MGSM); interacción del paralelismo en orden de confianza (FLORES+); déficit del español persistente a un token por paso | Orden vs pesos en ese resto; margen de PARD |
| B. #27 tal cual: L2R en MGSM (+ IFEval si alcanza) | 0,5-3,7 | Descriptivo de H e I en MGSM | Decidir I (SDE ~11-13 pp); equivalencia |
| **C. Recomendada**: L2R en MGSM + IFEval + FLORES+, PARD en FLORES+, réplica de PARD en MGSM en el mismo job | ~5,0 (5,9 con réplicas de k1 y τ en MGSM) | Q1-Q3 con Holm en 3 benchmarks; FLORES+ decide a ±2 chrF++; MGSM + IFEval agrupado a ~5 pp por idioma; control negativo y token identity entre VMs | Umbral de 2 pp en accuracy; pesos vs objetivo de difusión |
| D. Nemotron-Labs-Diffusion-8B, modo AR vs modo difusión con los mismos pesos (Q2.8 de spec-final) | gate + descarga de 17 GB + adapter (pide transformers ≥ 5; el repo fija 4.57.6) | Separa paradigma de entrenamiento con pesos fijos, con un AR de verdad como referencia | Es otro modelo; costo de ingeniería; gate sin correr (OD-4) |
| E. Likelihood teacher-forced (NLL de referencias o de las salidas de Qwen bajo Fast-dLLM v2 en modo L2R, contra Qwen) | bajo, pero requiere código nuevo | Competencia del modelo por idioma sin ningún planner | No mide calidad de generación |
| F. Entrenar el control emparejado (Qwen + mismos datos, AR y difusión) | muy alto | Lo que #27 propone como rama "entrenar" | Fuera del alcance de este test |

Recomiendo **C**. Es la opción más chica que puede decidir algo en "la mayoría de los datasets", y su costo es ~2 % del presupuesto (50,25 L4-h usadas de ~270, checkpoint-3 COST.md). Si hay que recortar, el mínimo que decide algo es MGSM + FLORES+ (~1,8 L4-h): FLORES+ decide y MGSM queda descriptivo. D es la mejor atribución de "paradigma" pero no es mínima. La dejo como pregunta abierta para el equipo.

**Elegida:** C, con cambios (ver "Decisiones"):
- La existencia del efecto la decide FLORES+.
- IFEval y MGSM acotan el tamaño en accuracy.
- PARD de nuevo en IFEval queda condicional al resultado de la réplica.

## Preguntas abiertas

- **Rama de Franco** (`fs/docs-planner-broken-words-spec`, commits del 2026-11-18 a las 09:04 y 09:21 ART): un spec paralelo para #27. No apareció en el chequeo de drift inicial porque el grep fue demasiado estrecho.
  - Un subagente lo comparó con el nuestro, y Ciro adoptó seis puntos: proxies de potencia de una misma corrida, palabras rotas decididas en FLORES+, largo y truncamiento, alcance de la tabla por paso de #27, las dos etiquetas con los desvíos listados, y no usar `paired.csv`.
  - No se adoptaron su barrido de τ, su regla de k fijo más a la izquierda ni su GLMM.
  - Su análisis de mecanismo sigue en discusión.
- **FLORES+ paraleliza poco:** τ = 0,9 revela 1,15 (es) y 1,29 (en) tokens por forward [medido: `cells.csv`]. Si PARD hace lo mismo, los efectos en FLORES+ subestiman los de salidas largas [hipótesis]. Es el benchmark que decide, así que esto acota lo que se puede concluir.
- **Análisis de mecanismo**: Ciro no está convencido de la primera divergencia. Queda en discusión.
- **Token identity entre VMs**, y qué efecto tuvo el `git_dirty` de checkpoint 1: lo mide la réplica.
- **¿L2R es el techo de las reglas de prefijo en español?** En inglés lo es según 2607.24306 §5.2; en español no se sabe.
  - Comentario de la auditoría, 2026-11-20 ([[2026-11-20-audit-checkpoint4]], H4): §5.2 dice que AR es el mejor en promedio, no en cada benchmark; en la Tabla 1 PARD le gana en MBPP Base con Fast-dLLM v2 (69,6 contra 69,3) `[fuente: 2607.24306 Tabla 1, p. 7]`. En inglés también es una hipótesis.
- **Discrepancia con el paper de PARD**: en inglés, nuestro PARD − k1 en MGSM da +7,0 pp [2,0; 12,0], y el paper da PARD − Sequential Confidence = +0,2 en GSM8K. ¿Es por el setup, por el benchmark o por ruido entre VMs?
- **Composición de idiomas de LLaMA-Nemotron**, y qué subset usó Fast-dLLM v2. La hipótesis central del profesor depende de esto y no está documentada.
- **Validación del detector de palabras rotas** (tabla 36): sin ella, la rama "planner contra palabras rotas" no puede decidir nada.

## Pendiente de revisión humana

Todas las conclusiones de esta nota y del preregistro: el análisis exploratorio, la lectura de los papers (la hizo un subagente), los proxies de potencia, la proyección de costo y el argumento de la primera divergencia.
