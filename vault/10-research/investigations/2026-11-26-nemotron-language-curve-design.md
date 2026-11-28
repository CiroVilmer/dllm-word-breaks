---
type: research
status: active
created: 2026-11-26
updated: 2026-11-27
author: ciro
written_by: claude-code
tags: [research, design, nemotron, fast-dllm-v2, multilingual, mgsm, flores, word-breaks, planner-vs-model, stage-2]
stage: 2
related: ["[[2026-11-25-nemotron-next-steps]]", "[[nemotron-labs-diffusion-paper]]", "[[fast-dllm-v2-paper]]", "[[2026-11-21-checkpoint4-analysis]]", "[[2026-11-02-comparison-models]]"]
---

# Diseño: Nemotron 3B, control en español e inglés y curva por idioma

> Diseño acordado con Ciro entre el 2026-11-26 y el 2026-11-27. Lo escribió Claude Code. **Ciro aprobó la versión 4 el 2026-11-27 («me parece bien, vamos con este experimento»).** Las afirmaciones marcadas `[hipótesis]` y los números de smokes siguen sin revisión humana. Plan de implementación: `docs/plans/2026-11-27-nemotron-experiment.md`.
>
> - «Propuesta» marca lo que propuso Claude Code.
> - Etiquetas de evidencia: `[medido]`, `[fuente]`, `[hipótesis]`.
> - Versión 3: sin k = 1, sin IFEval en el núcleo, curva solo en MGSM, PARD en la curva como extra de velocidad, palabras rotas por idioma, pruebas de padding en el smoke.
> - Versión 4 (2026-11-27): IFEval descartado; la curva solo con Nemotron {modo AR, PARD}, con L2R condicionado al resultado de A; costo recortado.

## 1. Por qué

El experimento 1 (checkpoints 0 a 4, Fast-dLLM v2 7B, español e inglés) dejó tres resultados:
1. **El paralelismo es el costo principal y le pega más al español.** De k = 1 a k = 4, MGSM en español conserva el 20 % del puntaje y en inglés el 54 %; FLORES+, 68 % contra 84 % `[medido: checkpoint 1, cuadro 11; cocientes sin IC]`. Las palabras rotas suben 7,75 cada 100 más en español `[medido: tabla 37; métrica sin validar]`.
2. **Con el mismo k, el agrupamiento mueve las palabras rotas, no el puntaje** `[medido: checkpoint 2]`.
3. **El déficit del español es del modelo, no del planner:** L2R ≈ PARD `[medido: checkpoint 4]`.

Fast-dLLM v2 se adaptó con 1,31 B tokens, en inglés y solo con pérdida de difusión. Nemotron-Labs-Diffusion es un modelo más actual, que parte de una base más fuerte (Ministral 3) y tiene otra receta `[fuente: 2607.05722 §2, §5]`:
- unos 345 B tokens con pérdida de difusión, conservando la pérdida AR;
- fuentes que incluyen español;
- un modo AR sobre los mismos pesos.

**Qué queremos ver** (decidido: Ciro):
- cómo se comporta en español un modelo de difusión más actual y entrenado con más datos;
- si la fragilidad del español que vimos en Fast-dLLM v2 (en puntaje, paralelismo y palabras rotas) aparece también ahí;
- en la curva por idioma, la versión observacional de la «cuenta aproximada» del profesor: cómo cambian los puntajes según cuánto vio el modelo cada idioma.

## 2. Objetivos, no-objetivos y anti-objetivos

**Objetivos:**
- G1: experimento A, el control en español e inglés.
- G2: experimento B, la curva por idioma en MGSM.

**No-objetivos:**
- Entrenar.
- Una scaling law.
- Planners nuevos.
- Corregir el scorer del checkpoint 4.
- Nemotron 8B y 14B (el 8B, como mucho, como robustez opcional).
- FLORES+ en la curva (decidido: Ciro: demasiados datos y tiempo).
- IFEval (decidido: Ciro, 2026-11-27: descartado).
- Fast-dLLM v2 y Qwen en la curva (decidido: Ciro, 2026-11-27). Fast-dLLM v2 tendría x = 0 en todos los idiomas no ingleses, así que aporta un solo punto, no una curva, y su costo ya se conoce. Queda abierto el paso 1 del §7 del checkpoint 4 (si la caída de Fast-dLLM v2 es solo del español o de todo lo que no es inglés), que se puede correr aparte más adelante.

**Anti-objetivos:**
- Afirmar causalidad del volumen de datos con datos observacionales.
- Comparar puntajes de pipelines distintos.
- Tratar los niveles de datos como conteos de tokens.
- Correr antes de fijar el extractor, los benchmarks y las predicciones.
- Usar padding sin haber pasado las pruebas del §6, E2.

## 3. Experimento A: control en español e inglés

**Modelo:** Nemotron-Labs-Diffusion-3B (rev. `0d51902d…`).

**Celdas:** {modo AR, L2R, PARD τ = 0,9, top-k k = 2 con co-reveal, top-k k = 4 con co-reveal} × {es, en} × {MGSM, FLORES+}, con los mismos ítems del experimento 1: 200 pares de MGSM y 962 de FLORES+ (en→es y es→en).

| Decodificador | Qué responde | Celda de Fast-dLLM v2 ya medida |
|---|---|---|
| Modo AR | El ancla sobre los mismos pesos (§3.1) | Qwen2.5-7B AR (checkpoint 3), que es otra clase de ancla |
| L2R (`threshold-prefix` τ = 1,0) | Difusión sin paralelismo contra el modo AR | L2R (checkpoint 4) |
| PARD τ = 0,9 | El mejor planner de Fast-dLLM v2: puntaje y velocidad adaptativa en español contra inglés | PARD (checkpoints 3 y 4) |
| top-k k = 2 | Paralelismo fijo intermedio; comparable con los brazos del checkpoint 2 | k = 2 (checkpoint 1) |
| top-k k = 4 | ¿El paralelismo agresivo le pega más al español? | k = 4 (checkpoint 1) |

- **Sin k = 1** (decidido: Ciro: redundante con L2R). Por eso la tabla 37 (k = 1 → k = 4) no se replica exacta. El contraste equivalente es L2R → k = 4, que Fast-dLLM v2 también tiene (L2R del checkpoint 4 y k = 4 del checkpoint 1, de otra VM; la identidad de tokens entre VMs no está medida). Ojo: L2R y top-k difieren también en el orden (izquierda a derecha contra confianza).
- **Diferencia de ventana:** el k de Nemotron elige entre las 31 posiciones del bloque y el de Fast-dLLM v2 entre las 8 del sub-bloque. Mismos tokens por paso, otra ventana.
- **Métricas por celda,** crudas y con IC95: puntaje (exact match en MGSM, chrF++ de corpus en FLORES+), palabras rotas cada 100 palabras (es/en, `broken_words@2`, la de los checkpoints), tokens por forward, forwards por palabra, NFE y cortes por largo.
- **No corre nada nuevo de Fast-dLLM v2:** sus celdas ya existen sobre los mismos ítems.

### 3.1 El ancla AR de Nemotron

- **Cómo se decodifica.** Son los mismos pesos, decodificados de forma causal: `ar_generate` usa atención causal, caché KV, un token por forward y la misma cabeza de salida (`diffusion_head`) que la difusión `[fuente: modeling L534-623, L575]`.
- **Cómo se entrenó.** En la etapa 2 (300 B) y en el SFT (45 B), cada paso calcula en el mismo forward dos pérdidas: la AR, sobre una copia limpia del texto con atención estrictamente causal, y la de difusión, sobre la copia con máscaras. L = L_AR + 0,3·L_diff, con los mismos datos y los mismos pasos `[fuente: 2607.05722 §2.1-2.2, Ec. 3; §5.1-5.2]`.
- **Qué aísla.** Modo AR contra difusión de Nemotron cambia solo la forma de decodificar. Qwen contra Fast-dLLM v2 mezcla tres cosas: el objetivo de difusión, los datos de ajuste (LLaMA-Nemotron) y la decodificación. Para la pregunta «planner y decodificación contra modelo», el ancla de Nemotron es más limpia.
- **Qué no aísla.**
  - Qué le hizo la conversión a la base Ministral 3: Ministral3-3B-Instruct tiene otro post-training, así que tampoco está pareado.
  - Tampoco es un AR «puro». En el 8B instruct, entrenar con la pérdida de difusión movió el modo AR (promedio +0,43, IFEval −3,01) `[fuente: Tabla 3]`. Además la pérdida AR pesa más (1 contra 0,3).
- **Consecuencia para las tablas:** la brecha Qwen → Fast-dLLM v2 y la brecha AR → difusión de Nemotron miden cosas distintas. En los gráficos van lado a lado; en las tablas derivadas se nombran distinto.

## 4. Benchmarks del experimento A (por qué MGSM y FLORES+, y no IFEval)

| Benchmark | Qué mostró el experimento 1 | Palabras rotas | Costo de una celda L2R a B = 16 con Fast-dLLM v2 `[medido: checkpoint 4, COST.md]` | Veredicto |
|---|---|---|---|---|
| MGSM | El déficit más claro del español (Qwen 75,5 contra L2R 64,5) y el paralelismo más dañino (k = 4: conserva el 20 % contra el 54 %) | Medibles (k = 2: 3,56 cada 100 en español, checkpoint 2) | 1.480 s, 400 muestras | **Sí.** Riesgo de techo: Juan reporta 94 en inglés sobre 50 pares; lo revisa el smoke |
| FLORES+ | El único efecto del planner detectado en el checkpoint 4 (L2R le gana a PARD por 0,40 chrF++ en español) y el efecto del paralelismo que más depende del idioma (k = 4: 30,8 contra 44,5) | La mejor prosa para medirlas: L2R 0,34, PARD 0,81 y τ 0,9 2,46 cada 100 en español | 1.551 s, 1.924 muestras | **Sí.** Ojo: los preámbulos («Claro, aquí tienes…») afectan el puntaje |
| IFEval | La caída del español está mezclada con el formato (despedidas contra `no_comma` y `end_checker`) y con una traducción hecha por una sola persona; 28 pares quedan afuera de palabras rotas | Las más altas (k = 2: 9,81 cada 100 en español, sin la exclusión) | 9.610 s, 982 muestras: unas 3 veces MGSM y FLORES+ juntos | **Afuera del núcleo** (propuesta). Opcional reducido (AR, L2R y PARD) si sobra presupuesto |

## 5. Experimento B: curva por idioma (solo MGSM)

**Idiomas:** los 11 de MGSM (bn, de, en, es, fr, ja, ru, sw, te, th, zh), con los mismos 200 problemas en cada uno y el prompt CoT nativo (`mgsm_native_cot_<lang>`, como el español y el inglés del experimento 1).

**Celdas** (decidido: Ciro, 2026-11-27; propuesta para el reemplazo de L2R):
- Núcleo: Nemotron 3B {modo AR, PARD τ = 0,9} en los 9 idiomas nuevos. Español e inglés salen del experimento A.
- **PARD en lugar de L2R** (propuesta), por tres motivos:
  - es el punto de operación real;
  - es el único decodificador cuya velocidad cambia por idioma, que es lo que Ciro quería ver;
  - las palabras rotas salen de revelar piezas juntas: con L2R, que revela de a una, casi no hay co-reveal que medir.
- **L2R en la curva solo si el experimento A muestra que, en Nemotron, PARD se aparta de L2R en español o en inglés** (intervalo pareado de la diferencia de puntaje que no incluye 0 en MGSM). Si PARD ≈ L2R, como pasó en Fast-dLLM v2, PARD representa bien la calidad de la difusión en ese modelo.
- Las celdas medidas de Fast-dLLM v2 y Qwen en español e inglés aparecen en los gráficos solo como marcas de referencia; no se corre nada nuevo de ellos.

**Eje x:** niveles de datos en las fuentes de NVIDIA posteriores a Ministral 3.
- Nivel 2: de, es, fr, ja, zh.
- Nivel 1: ru, th.
- Nivel 0: bn, sw, te.
- El inglés va como referencia.
- Después: la proporción estimada por muestreo de los datasets de Nano 2, que necesita aceptar el gating de `nvidia/Nemotron-CC-v2`.

**Métricas por celda:** las mismas del experimento A, más el costo en tokens del problema en cada idioma relativo al inglés, para cada tokenizer (ver abajo).

**Palabras rotas por idioma** (decidido: Ciro: medirlas para comparar con el experimento 1). Hoy `broken_words@2` existe solo para español e inglés (`LANGS = ("es", "en")`) y además saltea las palabras con letras fuera del alfabeto latino. Recursos por idioma `[medido: consulta del 2026-11-27 a wordfreq 3.x instalado y a LibreOffice/dictionaries @ 4f1df64b]`:

| Idioma | Hunspell | wordfreq | Espacios entre palabras | Factible |
|---|---|---|---|---|
| es, en | sí | sí | sí | ya existe |
| de, fr, ru | sí | sí | sí | sí, extendiendo la métrica |
| bn | no: `bn_BD.aff` no carga en spylls 0.1.7 (implementación, 2026-11-27) | sí | sí | con un léxico más débil (solo wordfreq) |
| sw, te | sí | no | sí | con un léxico más débil (solo Hunspell) |
| th | sí | no | **no** | no: la definición de palabra (`\p{L}+`) no aplica |
| ja, zh | no | sí | **no** | no |

- Resultado: palabras rotas en 8 de 11 idiomas. Las extensiones quedan sin validar, igual que el español, que espera las etiquetas de la tabla 36.
- Trabajo: extender `LANGS` y los diccionarios, y levantar la exclusión de escrituras no latinas para el idioma que se evalúa.

**Gráfico extra de velocidad contra fertilidad** (decidido: Ciro):
- x: el costo en tokens de cada idioma, es decir, los tokens del enunciado de MGSM en ese idioma divididos por los del mismo enunciado en inglés, para cada tokenizer. Sirve para los 11 idiomas porque MGSM es texto paralelo.
- y: tokens por forward de PARD.
- Un punto por idioma y por modelo.
- No usamos tokens por palabra porque no se define en ja, zh y th.

## 6. Etapas

**E0. Adapter de Nemotron** (código, sin GPU).
- Revisión fijada en `configs/models.yaml`.
- El planner ve el bloque de 32 sin sub-bloques; la posición 0 la fija el pase causal, fuera del planner, y la traza la registra como forzada.
- NFE contado en el loop: denoising más un commit por bloque más el prefill.
- Modo AR, restaurando `diffusion_lm` después de cada modo.
- Batch con padding a la izquierda: máscara de padding en la rama de difusión y en la causal, y posiciones por fila. Con padding a la izquierda todos los prompts terminan en la misma posición y los bloques quedan alineados, como en el código oficial. Plan B: agrupar por largo exacto (batch medio de 3,9 en MGSM `[medido]`).
- Tests en CPU con un modelo diminuto de pesos aleatorios, incluida una prueba de padding.

**E0b. Benchmarks y métricas** (código, sin GPU):
- MGSM en los 11 idiomas en `scripts/build_benchmarks.py`, con los mismos ids de par.
- `broken_words@2` para de, fr, ru, bn, sw y te.
- El costo en tokens por idioma.

**E1. Evaluación del extractor** (sin GPU). Etiquetar a mano una muestra de salidas de MGSM y medir la tasa de error del extractor oficial, del laxo de #30 y de uno de respuesta final. Elegir priorizando la compatibilidad con los checkpoints (decidido: Ciro). Antecedente: el oficial toma el último número y eso castiga a Qwen `[medido: smoke 2026-11-25 §8.1, heurísticas sin validar]`.

**E2. Smoke en la VM** (un agente en la L4, decidido: Ciro; GPU con OK de Ciro).
1. **Carga.** Con transformers 4.57.6 o, si falla, con un entorno aparte solo para Nemotron (decidido: Ciro).
2. **Paridad a B = 1.** Nuestro loop contra el `generate` remoto (τ = 0,9) y contra `ar_generate`, con identidad de tokens.
3. **Pruebas de padding** (decidido: Ciro, «testeemos esto bien»). El padding puede romper resultados de tres formas: tokens de relleno que entran en la atención, posiciones RoPE corridas, y diferencias numéricas propias del batch que cambian empates. Esta última ya existe sin padding: en el experimento 1, solo 4 de 48 ítems en español dieron los mismos tokens a B = 16 que a B = 1 `[medido: chequeo d]`. Pruebas:
   - **Padding artificial:** el mismo prompt solo, con y sin N tokens de relleno a la izquierda, a B = 1. Los logits de las posiciones reales tienen que coincidir dentro de la tolerancia de bf16. Prueba directa de que la máscara funciona.
   - **Padding contra largo exacto, al mismo B:** las mismas filas objetivo dentro de un batch agrupado por largo (sin padding) y dentro de un batch mezclado con padding. Se compara la identidad de tokens de cada fila contra B = 1 y el primer punto de divergencia. El padding se acepta solo si no es peor que el agrupado.
   - **Calidad:** padding a B grande contra B = 1, sobre unos 100 ítems de MGSM en español e inglés. Diferencia de puntaje pareada, dentro del ruido.
   - Lo mismo para el modo AR.
   - **Regla de decisión:** si falla el padding artificial, o el padding queda peor que el agrupado, se usa el agrupado por largo exacto.
4. **Batch máximo y memoria** a 512 tokens nuevos (B = 16, 32 y 64).
5. **Saturación:** unos 50 ítems por celda, modo AR y k = 2, en MGSM (español, inglés y un idioma del nivel 0) y en FLORES+ (español e inglés). Informe para confirmar los benchmarks.

**Resultado del smoke (2026-11-28, Claude Code; sin revisión humana)** `[medido: [[2026-11-28-nemotron-smoke]]]`:
- Paridad: modo AR 32/32 idéntico a `ar_generate`; difusión 30/32 idéntica a `generate` en bf16 y 4/4 en fp32; batched B = 1 32/32 en los dos modos.
- Padding: la máscara funciona (fp32, |Δlogit| ≤ 3e-4); en bf16 el ruido de kernel ya es del mismo orden que el efecto del padding, así que el criterio se tomó en fp32.
- Memoria: B = 16, 32 y 64 entran a 512 tokens. El batch no acelera PARD (2,35 / 2,43 / 3,13 s por muestra); AR sí hasta B = 32 (1,83 / 1,67 / 1,67).
- Calidad padded B = 32 vs B = 1: diferencias pareadas con IC95 que incluye 0. Acuerdo al mismo B: padded 15/32 contra control 13/32 (PARD) y 17 contra 17 (AR).
- **Propuesta (decide Ciro):** padded, B = 32 en todas las celdas.
- **Decisiones de Ciro (2026-11-28, después del smoke):** padded con B = 32; extractor de MGSM = `final_answer` (`scoring/extractors.py`) como puntaje principal de T1 y T6, con flexible-extract como columna secundaria, y las celdas de referencia de Fast-dLLM v2 y Qwen re-puntuadas igual; FLORES+ queda en 128 tokens (si los cortes en→es importan, se vuelve a correr a 256); topes de 5,5 L4-horas (A) y 8,5 (B), unas 2,4 veces lo estimado; el worker corre en `fs-l4` desde un solo checkout.
- **Hallazgo:** el scorer de MGSM de los checkpoints (flexible-extract) subestima a Nemotron porque toma `$$` del LaTeX final como respuesta (en 0,05-0,13 contra 0,89-0,92 con los extractores de E1). La elección del extractor (E1) pasa a ser obligatoria antes de A.
- Saturación: techo en inglés (AR 0,96 en MGSM con el extractor leniente, n = 50); en swahili el 66 % de las filas AR llega a 512 tokens.

**E3. Experimento A** (worker). **E4. Experimento B** (worker). **E5. Análisis** (sin GPU).

**Worker** (decidido: Ciro, 2026-11-27): un experimento nuevo con las mismas reglas que el experimento 1, no un checkpoint 5.
- `run.sh` y `job.sh` se parametrizan, no se copian.
- Prompt propio en `specs/nemotron_experiment/worker/`.
- Checkpoint 1 = experimento A y checkpoint 2 = experimento B, con aprobación humana entre los dos.
- Resultados en `results/nemotron/`.
- El smoke (E2) corre fuera del worker, a cargo de un agente en la VM.

## 7. Salidas

**Tablas** (valores crudos por celda, con IC95):
- T1: puntajes.
- T2: velocidad (tokens por forward, forwards por palabra, NFE).
- T3: palabras rotas.
- T4: cortes por largo.
- T5: costo en tokens por idioma y tokenizer.
- T6 (la única con restas): diferencias pareadas por ítem con IC95, con nombres distintos para «AR → difusión, mismos pesos» y «Qwen → Fast-dLLM v2».

**Gráficos** (crudos, modelos lado a lado):
- **A1:** puntajes en español e inglés por celda (Nemotron, Fast-dLLM v2 y Qwen), por benchmark, en el estilo del teaser del experimento 1.
- **A2:** puntaje contra forwards por token, por idioma: la frontera calidad/costo con los puntos de los dos modelos.
- **A3:** palabras rotas en español e inglés por decodificador (L2R, PARD, k = 2, k = 4), Nemotron contra Fast-dLLM v2.
- **B1 (principal):** puntaje de MGSM por idioma, ordenado por nivel de datos, con dos series de Nemotron (modo AR y PARD). Fast-dLLM v2 y Qwen aparecen en español e inglés como marcas de referencia.
- **B2:** palabras rotas de PARD por idioma (los 8 posibles), con Fast-dLLM v2 PARD en español e inglés como referencia.
- **B3:** tokens por forward de PARD contra el costo en tokens de cada idioma, un punto por idioma.

## 8. Predicciones, escritas antes de correr

Todas son `[hipótesis]`, sobre puntajes crudos; los contrastes se leen en T6. Se congelan antes de E3.

- **P1.** En Nemotron 3B, el modo AR y L2R quedan a menos de 3 pp entre sí, en español y en inglés, en MGSM.
- **P2.** En Nemotron 3B, k = 4 pierde contra L2R en los dos idiomas, y la pérdida del español no es mayor que la del inglés. En Fast-dLLM v2 sí lo fue (MGSM, L2R → k = 4: 64,5 → 12,0 en español y 83,0 → 41,5 en inglés `[medido: checkpoints 1 y 4, otra VM]`).
- **P3.** En Nemotron, las palabras rotas en español con k = 4 quedan por debajo de las de Fast-dLLM v2 con k = 4: su tokenizer parte menos el español (20 % de palabras en varios tokens contra 33 % `[medido: smoke de fertilidad 2026-11-25]`).
- **P4.** En la curva, PARD de Nemotron queda más lejos de su modo AR en el nivel 0 (bn, sw, te) que en el nivel 2 (de, es, fr, ja, zh).
- **P5.** Los tokens por forward de PARD de Nemotron bajan a medida que sube el costo en tokens del idioma.

## 9. Restricciones y qué queda a criterio de quien implementa

**Restricciones:**
- `AGENTS.md`: research-first, etiquetas de evidencia, NFE contado en el loop y manifest por corrida.
- Pedir OK antes de bajar los pesos del 3B (7,76 GB) y antes de cada job de GPU.
- Todo corre en VMs L4.

**A criterio de quien implementa:** la estructura de archivos, la implementación del padding, los nombres de los specs, los tests unitarios y el formato del informe de E2.

## 10. Issue #30 (solo si suma)

#30 analiza la brecha de velocidad del español con planners simulados desde logs. El núcleo de este diseño no depende de él. Con trazas de E3 y E4 que guarden `top_ids`/`top_p` de todas las máscaras del bloque, se pueden sumar después, en CPU, las curvas h(S) por idioma o el techo del planner oráculo.

## 11. Costo estimado

Es `[hipótesis]`. Se parte de los segundos por muestra medidos con Fast-dLLM v2 7B a B = 16 (checkpoint 4):
- MGSM: L2R 3,7 s, PARD 2,8 s;
- FLORES+: L2R 0,81 s;
- modo AR: unos 2 s por muestra de MGSM (supuesto).

Se aplica un factor f de 0,3 a 1 para el 3B con batch más grande, y ×1,3 en los idiomas con más tokens por problema. **E2 mide el tiempo real por muestra y con eso se recalcula antes de lanzar A y B.**

| Parte | L4-horas |
|---|---|
| E2: smoke, paridad, padding, batch máximo y saturación | ~1 |
| A: 5 decodificadores × MGSM (400 muestras) y FLORES+ (1.924) | ~0,8–2,7 |
| B: modo AR y PARD × 9 idiomas nuevos × 200 problemas | ~0,9–3,1 |
| B condicional: L2R en los 9 idiomas, solo si PARD ≠ L2R en A | (+0,7–2,4) |
| **Total** | **~2,7–6,8** (antes, 9,5–16) |

Más ingeniería (E0, E0b) y etiquetado (E1).
