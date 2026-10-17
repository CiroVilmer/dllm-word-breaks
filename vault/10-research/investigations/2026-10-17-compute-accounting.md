---
type: research
status: draft
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [research, compute, nfe, metrics, kv-cache]
stage: 2
related: ["[[nfe]]", "[[count-rule]]", "[[grouping-rule]]", "[[planner]]", "[[open-questions]]", "[[fast-dllm-v1]]", "[[fast-dllm-v2]]", "[[llada-8b]]", "[[dream-7b]]", "[[ADR-0001-planner-naming]]", "[[ADR-0004-research-before-doing]]", "[[ADR-0007-claims-and-evidence]]"]
---

# Cómo contar y comparar cómputo entre planners (NFE, tokens procesados, FLOPs, reloj)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Ninguna conclusión fue revisada por un humano todavía: no debe alimentar decisiones ni el paper antes de esa revisión ([[ADR-0007-claims-and-evidence]]). No hay ningún `[medido]`: no se corrió nada.

## Cómo leer las etiquetas

- `[fuente: paper, § / tabla / figura, p.N]` = lo leí yo en el PDF del paper (texto extraído con `pdftotext`; las tablas dudosas las verifiqué renderizando la página). **`p.N` es el índice de página del PDF**, no la numeración impresa. Versiones leídas: LLaDA arXiv 2502.09992 v3, Fast-dLLM v1 2505.22618 v3, Fast-dLLM v2 2509.26328 v1, DUS 2506.19037 v5, CaRE 2607.24763 v1, dLLM-Cache 2506.06295, dInfer 2510.08666, Peng et al. 2510.18480 v3, Gwak et al. 2607.12829 v1, Li et al. 2509.11252 v3.
- `según <nota del vault>, sin cotejar` = lo dice una nota del vault (lectura estática de código u otro paper) que yo no volví a verificar.
- `[derivado]` = cuenta mía a partir de números leídos; los insumos están a la vista.
- `[hipótesis]` = razonamiento nuestro, no medido ni leído.

## Pregunta

Qué métrica(s) de cómputo usar en la Etapa 2 para comparar planners "a cómputo real igualado", dado que (a) el NFE puede estar fijado por los hiperparámetros y no depender del planner, y (b) con KV cache un forward pass no cuesta lo mismo que otro. No se decide acá: se ordenan opciones y se da una recomendación rotulada.

## Notas del vault y código existente consultados

- Notas leídas: [[nfe]], [[count-rule]], [[grouping-rule]], [[planner]], [[fast-dllm-v1]], [[llada-8b]], [[fast-dllm-v2]], [[dream-7b]], [[open-questions]], `AGENTS.md` (convenciones de investigación: "Count NFE in the single decode loop, never by formula. With KV cache also report wall-clock / FLOP-weighted cost"), `ARCHITECTURE.md` (invariantes del loop y del trace).
- Búsqueda en el repo: no hay todavía código de `metrics/` ni de `trace/` (solo está planeado en `ARCHITECTURE.md`); no hay nada que reutilizar.
- Búsquedas web: 5 consultas (effective NFE / FLOPs / cache / benchmark estandarizado). **No encontré ningún paper que defina un "NFE efectivo" para dLLMs con cache**; lo más cercano son las contabilidades de FLOPs de dLLM-Cache, Peng et al. y Li et al. (abajo) y la descomposición de latencia de Gwak et al. Es un negativo de 5 búsquedas, no una prueba de que no exista.

## El problema, por régimen

Un planner = [[count-rule]] x [[grouping-rule]] ([[ADR-0001-planner-naming]]). El loop de decodificación (no la red) decide cuántas posiciones se revelan por forward. Por eso LLaDA puede correrse con regla `threshold`: Fast-dLLM v1 lo hace con LLaDA, LLaDA-1.5 y Dream, y la regla es un procedimiento del loop `[fuente: Fast-dLLM v1, §3.3 y §4.1, p.5 y p.7]`. "Modificar LLaDA" = usar nuestro propio loop, que es la decisión ya tomada en `ARCHITECTURE.md` (un solo loop dueño del forward, del cache y del contador).

| # | Count rule / condición | ¿NFE fijo o depende del planner? | ¿Cuesta lo mismo cada forward? | Qué discrimina entre planners |
|---|---|---|---|---|
| 1 | `top-k`, el planner **siempre completa k**, sin cache, solo commit (sin remask) | Fijo por `steps` y `L`: N pasos de L/N tokens `[fuente: LLaDA, Fig. 5 (caption), p.26]`. No depende del planner | Sí (misma secuencia completa en cada forward) | Solo calidad |
| 2 | `top-k` + grouping que **restringe elegibilidad** (`one-per-word`, `word-serial`, `word-gated`) | `[hipótesis]` Depende de cómo se define el caso "hay menos de k elegibles": si se completa con otras posiciones, NFE fijo pero cambia el comportamiento del planner; si se revelan menos, NFE pasa a depender del planner | Sí | Calidad, y NFE si no se completa k |
| 3 | `top-k` **con remask** (no son nuestros planners) | No: "256 pasos" nominales dan entre 128 y 513 forwards reales `[fuente: CaRE, Tabla 3, p.4]` | Sí | NFE y calidad |
| 4 | `threshold` / `factor`, por bloque, sin cache | Adaptativo: depende de planner, texto, τ (o factor) `[fuente: Fast-dLLM v1, §3.3 y Fig. 5b, p.8]` | Sí | NFE y calidad |
| 5 | `threshold` / `factor` **con cache** (Prefix, Dual, sub-bloque) | Adaptativo | **No**: p. ej. 0,26 s / 0,14 s / 0,09 s por paso sin cache / PrefixCache / DualCache `[fuente: Fast-dLLM v1, Fig. 1c, p.2]` | NFE, calidad y costo por forward |
| 6 | `top-k` + cache | `[hipótesis]` Fijo (si el calendario de refresh del cache no depende del planner) | No | Calidad; el cache aproximado también cambia la calidad por sí mismo (Fast-dLLM v1 lo llama "approximate decoding", §3.2, p.4) |

Notas sobre la tabla:

- Fila 1: la premisa del líder del equipo se sostiene **solo** si el planner completa k en cada paso. El NFE *empírico* puede ser menor que el nominal incluso con k fijo: en DUS, la fórmula da NFE = (G/B)·log2 B `[fuente: DUS, §3.7, Ec. 12, p.6]` = 64 para G=256, B=16, pero la Tabla 12 (p.16) reporta NFE medido de 32,8-32,9 para esa configuración. La causa no está en el texto que leí (`[hipótesis]`: corte temprano en EOS). Refuerza la regla del proyecto de contar en el loop y no por fórmula.
- Fila 2 es la que más importa para este proyecto y **no está resuelta** (ver preguntas abiertas). `ARCHITECTURE.md` exige que `Planner.select` devuelva un subconjunto no vacío de posiciones enmascaradas, pero no dice nada sobre "exactamente k".
- Fila 3 vale como advertencia metodológica: el rango 128-513 de CaRE viene de estrategias de remask y de `steps > L` en `none` `[fuente: CaRE, §4.1, p.4]`; **no** es evidencia de que planners que solo hacen commit cambien el NFE. Los planners del proyecto no remascarean.
- Con grouping bajo `threshold` (fila 4), el costo de serializar piezas aparece como forwards extra y no como pérdida de calidad: `[hipótesis]` ya planteada en [[count-rule]]. Es decir: el mismo efecto del grouping rule se ve en calidad (régimen fijo) o en NFE (régimen adaptativo). Un único plano (cómputo, calidad) los unifica.

## Qué reporta cada paper y cómo

| Paper | Métrica(s) de velocidad/cómputo | Hardware y condiciones | Notas relevantes para nosotros |
|---|---|---|---|
| LLaDA (2502.09992) | Throughput en tokens/s, con barrido de `steps` N en {32, 64, 128, 256} para L=256, es decir 8, 4, 2, 1 tokens por forward `[fuente: Fig. 5 y caption, p.26; Ap. B.7, p.27]`. No define NFE ni FLOPs de inferencia (los FLOPs del texto son de entrenamiento) | A100-80GB, batch 1, bf16, sin KV cache `[fuente: Ap. B.7, p.27; sin "system-level optimizations such as KV cache", p.10]` | Es el régimen nativo: el eje x es `steps` (equivale a NFE) vía throughput. Memoria constante respecto de `steps` (p.27). Los valores de la Fig. 5 están dentro del gráfico; no los transcribo |
| Fast-dLLM v1 (2505.22618) | Throughput = "average number of output tokens generated per second ... until the end-of-sequence token" `[fuente: §4.1, p.7]`; speedup relativo (Tablas 1-2, §4.2, p.7-8); tokens por paso y latencia por paso (Fig. 1b-c, p.2); NFE/pasos contra umbral (Fig. 5, p.8; §4.2 "Dynamic Threshold vs Fixed", p.10); scaling con batch (Ap. C.5, p.19-20) | A100-80GB, batch 1 salvo C.5; `lm-eval` `[fuente: §4.1, p.7; Fig. 1, p.2]` | Tablas principales: tokens/s y speedup, sin columna de NFE. Fig. 1c: 0,26 / 0,14 / 0,09 s por paso y ~1024 / ~100 / ~140 / ~140 pasos, para gen 1024 y 8-shot (p.2). El refresh del cache al terminar un bloque "puede hacerse junto con el paso de decodificación" sin overhead (§3.2, p.4). Con batch mayor, PrefixCache pierde ventaja frente a un AR que pasa a compute-bound (§4.3, p.10; Ap. C.5, p.19-20). `factor` se define en §3.3 y se compara con `threshold` en Tabla 11 (Ap. C.2) |
| Fast-dLLM v2 (2509.26328) | Throughput tokens/s; speedup; sin NFE ni FLOPs (las palabras no aparecen en el texto extraído) `[fuente: §4.2, p.7; Fig. 1, p.1; Fig. 5, p.8]` | A100 (batch 1 y 4, Fig. 1) y A100/H100 con batch hasta 64 (Fig. 5) | Con umbral 0,9: 39,1 a 101,7 tokens/s (§4.2, p.7). El cache de sub-bloque da ganancia "negligible" con batch chico y "substantial" en régimen compute-bound, batch 32 (§4.3, Fig. 6, p.9): el valor del cache depende del batch |
| DUS (2506.19037) | NFE empírico y "relative NFE speedup" = NFE token-a-token / NFE del experimento; planners comparados a B y NFE igualados `[fuente: §4, p.7]`. Para planners adaptativos (EB, CB) grafica calidad contra NFE empírico (Fig. 2, p.8; Ap. B.9, p.15). Reloj en Ap. B.8 | RTX 6000 Ada, un solo GPU (Tabla 12, p.16) | NFE fijo por diseño: (G/B)·log2 B (§3.7, Ec. 12, p.6). El forward domina el costo por paso (~99 %) y el costo de selección del planner es despreciable: 2,6-3,1 x 10^-4 ms para DUS contra ~1,2 ms de calcular confianza (Tabla 10, p.14-15). Tabla 12 (p.16): NFE y ms por muestra `[derivado]` a 176-198 ms por NFE entre planners sin cache (rango +-6 % alrededor de ~188 ms), así que el reloj acompaña al NFE cuando no hay cache |
| CaRE (2607.24763) | NFE real contado automáticamente por generación; protocolo de 7 puntos, el 1.º es "Report actual NFE" (Tabla 1, p.3); calidad a NFE igualado (Tabla 4, p.4; Tabla 11, HumanEval, p.8) | LLaDA-8B-Base y Dream-7B-Base; sin cache | Justifica NFE sobre reloj: "hardware invariant", y "NFE differences translate to proportional latency differences on matched hardware" (Ap. C, p.14). Dice "Section A discusses limits of this approximation" (p.14) pero el Ap. A que leí no lo desarrolla. No trata KV cache ni `threshold`: la palabra "cache" no aparece en el texto. Evalúa estrategias de remask, no de commit |
| dLLM-Cache (2506.06295) | TPS y **FLOPs por token** (promedio) `[fuente: §4.1, p.5]`. Modelo analítico de FLOPs por forward y con cache `[fuente: Ap., Ecs. 8-10, p.14]`. Baseline "a FLOPs iguales" reduciendo `steps` (Fig. 5c, p.9) | RTX 4090 `[fuente: p.5]` | Tabla 1 (p.6): GSM8K LLaDA Base 7,32 a 23,19 TPS (3,17x) pero 16,12 a 3,21 TFLOPs (5,02x); en Math Instruct 1,31x TPS contra 1,30x FLOPs; en GPQA Instruct 5,26x TPS contra 8,08x FLOPs. El cociente FLOPs/TPS no es constante |
| dInfer (2510.08666) | TPF (tokens por forward, promedio sobre el dataset de T_i/F_i, con T_i = tokens antes del primer EOS) y TPS `[fuente: "Evaluation Metric", p.5]` | 8 x H800, batch 1 | Denuncia que la falta de protocolo estándar "leads to incomparable acceleration claims, such as reporting TPS under varying batch sizes or hardware" (intro, p.1). Define TPF explícitamente |
| Gwak et al. (2607.12829, survey) | Descomposición de latencia: Latency = suma sobre t de [G_t x C_fwd(L_in, B) + C_policy] + C_sys, con N_fwd = suma de G_t (§3, Ec. 1, p.3) | n/a | Recomienda reportar N_fwd y la distribución de pasos (percentiles), no solo la media, para políticas adaptativas (§4.1, p.3); advierte contra tratar T como proxy de velocidad, "ambiguous tokens/sec definitions" y cronometrar sin protocolo (warmup, sincronización) (§3, p.3) |
| Peng et al. (2510.18480) | Throughput = FLOPs/s dividido FLOPs/token; propone FLOPs por token como métrica estándar (§3, p.4; §5.2, p.9) | Benchmarks varios con barrido de batch | Dual cache y parallel decoding dan ganancia sobre todo con batch chico y se diluye al crecer el batch (resumen, p.1; §5.3) |
| Li et al. (2509.11252) | Reportan FLOPs por token (definición en p.11) y tokens/s | Código (HumanEval, MBPP) | Con KV cache, CodeLlama-7B baja de 7,66 x 10^12 a 4,63 x 10^10 FLOPs/token pero el throughput pasa de 18,1 a 40,0 tokens/s: "FLOPs/token alone may overestimate practical speedups under KV-cached decoding" (§4.4.1, p.30) |

Lo que **no** encontré en los papers leídos: una definición de NFE efectivo o ponderado por tokens procesados, y ningún paper de planners que reporte FLOPs con cache de forma comparable entre métodos. Los papers de aceleración (Fast-dLLM v1/v2) reportan reloj bajo un batch fijo; los de evaluación (CaRE, DUS) reportan NFE sin cache.

### Leído solo en resúmenes de búsqueda (no abrí el PDF)

Fast-dVLM (tokens por NFE), DiDi-Instruct (2509.25035), BlockBatch (2605.29233), EntropyCache (2603.18489), la encuesta IJCAI 2026 y "From Bits to Rounds" (2511.21103; de este último solo vi el abstract y la introducción, donde usa el número de rondas de decodificación como costo). `[hipótesis]` hasta leerlos.

## FLOPs por forward cuando solo se recomputa parte de la secuencia

- Aproximación estándar: un forward sobre S tokens cuesta unos 2·P·S FLOPs (P = parámetros que multiplican por token), más un término de atención que crece con el contexto. `[hipótesis]` (conocimiento general, no leído en una fuente primaria en esta sesión).
- Contraste con una fuente: dLLM-Cache da el costo de un forward completo sobre n tokens como T·(8nd² + 4n²d + 6ndm) por paso, con T capas, d dimensión oculta, m dimensión intermedia del FFN (SwiGLU) `[fuente: dLLM-Cache, Ap., Ec. 8, p.14]`. Los términos lineales (8nd² y 6ndm) son 2·(parámetros por capa)·n, de acuerdo con 2·P·S, y 4n²d es la atención. Para recomputar solo r tokens con contexto n, el costo es T·(8rd² + 4rnd + 6rdm) `[fuente: Ec. 10, p.14]`.
- `[hipótesis]` Para nuestro trace: FLOPs de un forward = suma sobre capas de 8·q·d² + 4·q·n·d + 6·q·d·m (+ lm_head), con q = tokens cuyas Q/K/V se recomputan y n = largo de contexto atendido. Si q se loguea por forward, los FLOPs se derivan offline y no hace falta contarlos en el loop.
- Salvedades de la Ec. 8 (observaciones nuestras, `[hipótesis]`): asume atención multi-head completa (con GQA, los términos K/V bajan; revisar `n_kv_heads` en el config de cada modelo), omite el `lm_head` (el vocabulario de LLaDA tiene más de 126 000 entradas, así que puede no ser despreciable: calcularlo con el config) y no sabemos de antemano si cada adaptador calcula logits para todas las posiciones o solo las enmascaradas.
- Los FLOPs ignoran el tráfico de memoria: con cache, un forward chico lee KV de todo el contexto. El dato de Li et al. (165x menos FLOPs/token contra 2,2x de throughput, p.30), el de Fast-dLLM v2 (cache casi inútil con batch 1, p.9) y la descomposición FLOPs/s sobre FLOPs/token de Peng et al. (p.9) apuntan a que con cache ni NFE ni FLOPs predicen bien el tiempo. `[hipótesis]` como conclusión general; los datos sueltos son `[fuente]`.

## Pitfalls del reloj

- Depende del hardware, del tamaño de batch, de los kernels y de la implementación `[fuente: CaRE, Ap. C, p.14; dInfer, p.1; Gwak et al., §3, p.3]`.
- El beneficio del cache cambia con el batch: sin ganancia con batch chico, ganancia clara con batch 32 `[fuente: Fast-dLLM v2, §4.3, p.9]`; con batch mayor el AR gana terreno `[fuente: Fast-dLLM v1, §4.3, p.10]`.
- En este proyecto la RTX 4090 es compartida entre cuatro personas (`AGENTS.md`). `[hipótesis]` El reloj solo es comparable entre corridas hechas en turnos con GPU exclusiva, o registrando la utilización de la GPU en cada corrida.
- Definición de "tokens generados": dInfer cuenta los tokens antes del primer EOS (p.5); Fast-dLLM v1 mide hasta EOS (§4.1, p.7). Hay que fijarla en el protocolo porque cambia tanto TPS como TPF.

## Métricas candidatas para nosotros

| Métrica | Qué es | Pros | Contras | Régimen donde sirve |
|---|---|---|---|---|
| **NFE real** | Forwards contados en el loop | Hardware-invariante `[fuente: CaRE, p.14]`; es lo que el loop controla; ya exigido por `AGENTS.md` | Con cache mezcla forwards de costo muy distinto; no discrimina en filas 1 y 6 | Filas 1-4 (sin cache) como métrica de cómputo; filas 5-6 solo como complemento |
| **NFE ponderado por tokens procesados** | Suma de q_i / S_ref sobre forwards (S_ref = secuencia completa), "forwards completos equivalentes" `[hipótesis]` | Barato, derivado del trace, interpretable en la misma unidad que NFE | Ignora el término de atención (cuadrático en n) y el tráfico de memoria | Con cache (filas 5-6) |
| **FLOPs estimados** | Fórmula tipo Ec. 8/10 aplicada a q y n logueados | Cuenta atención y proyecciones; comparable entre modelos | Requiere config (d, m, capas, GQA, lm_head); sigue sin reflejar el tráfico de memoria | Con cache, comparaciones entre modelos |
| **Reloj en hardware fijo** | Segundos por muestra, batch 1, con sincronización CUDA | Es lo que "siente" el usuario | Depende de hardware, batch, kernels y de la contención de la GPU compartida | Complemento; solo en turnos exclusivos |
| **Tokens por forward (TPF)** | Tokens de salida / forwards `[fuente: dInfer, p.5]` | Resume el paralelismo en un número; en top-k es k | Es NFE disfrazado: con L fijo, TPF = L/NFE; depende de la fertility | Todos; reportar por palabra en el análisis es-en |
| **Palabras por forward** | Palabras de salida / forwards `[hipótesis]` | Quita la fertility del denominador, clave para comparar español e inglés | Definir "palabra" (separación por espacios) y su efecto sobre la comparación | Comparaciones entre idiomas |

## Cómo comparar planners

### Régimen de NFE fijo (filas 1 y 6)

`[hipótesis]` salvo donde se indica.

- Barrer `steps` N en una grilla (p. ej. L/8, L/4, L/2, L: 8, 4, 2, 1 tokens por forward, como en LLaDA, Fig. 5, p.26). Para cada planner, calidad contra N con intervalos sobre prompts y semillas. Es el mismo formato que LLaDA (Fig. 5) y DUS (Fig. 3, p.15: acierto contra speedup para B en {8, 16, 32, 64}).
- Comparación a igual `steps` = comparación a igual NFE, pero **solo si** se cumple que el planner completa k (si no, graficar contra NFE real) y que no hay cache. Además se debe medir el overhead de selección del planner: en DUS es despreciable para planners de posición/confianza (Tabla 10, p.14-15); para reglas de grouping con lookups de palabra habría que medirlo, no asumirlo.
- La lectura "eficiente" es horizontal: planner A a N/2 pasos alcanza la calidad de B a N pasos. A igual N solo se ve calidad.
- Controlar la estocasticidad (temperatura): en CaRE la temperatura explica la mayor parte de la varianza de MAUVE (eta² = 0,91, §4.3, p.5) y los tamaños de efecto entre estrategias son menores que un cambio de temperatura; con 3 semillas. Es evidencia sobre MAUVE y remask, no sobre nuestros planners; pero justifica fijar temperatura y reportar semillas.

### Régimen adaptativo (filas 4 y 5)

- Barrer τ (y factor) por planner; cada planner tiene su propia grilla porque el mismo τ no da el mismo NFE entre planners ni entre idiomas `[hipótesis]`.
- Graficar calidad contra NFE medio (sin cache) o contra costo ponderado / FLOPs estimados (con cache), y dibujar la frontera de Pareto. Es lo que hacen Fast-dLLM v1 (Fig. 5, p.8: umbral contra baseline de 2/4/8 tokens por paso fijos), DUS (Ap. B.9, p.15: EB y CB barridos contra NFE empírico) y dLLM-Cache (Fig. 5c, p.9: baseline "a FLOPs iguales" bajando `steps`).
- Poner la curva `top-k` (régimen nativo) en el mismo plano como baseline de pasos fijos. El plano común (cómputo, calidad) es lo que permite comparar entre regímenes.
- Reportar la distribución del NFE por muestra (percentiles), no solo la media `[fuente: Gwak et al., §4.1, p.3]`, y comparar a cómputo igualado por interpolación entre puntos de la frontera o eligiendo τ por planner para alcanzar un NFE objetivo calibrado en un conjunto de desarrollo.
- `[hipótesis]` En este régimen el costo de un grouping rule serializado aparece como forwards extra. Comparar solo a igual τ penalizaría o favorecería injustamente; hay que comparar a igual cómputo.

### Con cache

- `[hipótesis]` Tratar el cache como un factor experimental aparte: correr primero sin cache (donde NFE es una medida fiel del cómputo), y luego repetir con cache para ver si el ranking de planners se mantiene. El cache de Fast-dLLM es aproximado y cambia p_θ (v1, §3.2, p.4), así que cache y planner pueden interactuar en calidad.
- La contabilidad con cache debe distinguir el rol de cada forward (prefill, refresh, cacheado, commit). Fast-dLLM v1 hace que el forward de refresh sea también un paso de decodificación (§3.2, p.4); según [[fast-dllm-v2]], sin cotejar, v2 hace un forward de commit aparte por bloque. Si no se loguea el rol, dos implementaciones con el mismo NFE no son comparables.

## Implicancias para el esquema del trace

`[hipótesis]` Propuesta de campos nuevos por forward, en línea con "contar en el loop, nunca por fórmula" y con la regla de `ARCHITECTURE.md` de que el esquema es versionado y solo se agregan campos:

| Campo | Para qué |
|---|---|
| `forward_idx`, `block_idx`, `step_in_block` | ordenar y agrupar forwards |
| `cache_role` (`none`, `prefill`, `refresh`, `cached`, `commit`) y `doubles_as_decode_step` | distinguir costos y no contar dos veces |
| `q_tokens` (tokens cuyas Q/K/V se calculan) y `n_ctx` (contexto atendido) | derivar FLOPs y NFE ponderado offline |
| `n_logits_positions` | calcular el lm_head |
| `batch_size`, `cfg_multiplier` | CFG duplica el batch en una sola llamada según [[llada-8b]], sin cotejar |
| `n_revealed`, `n_eligible`, `n_masked_remaining` | detectar pasos donde un grouping rule no pudo completar k (fila 2) y pasos de 0 reveals (según [[llada-8b]], pasa con `steps_por_bloque > block_length`) |
| `t_forward_ms`, `t_select_ms` con sincronización CUDA | reloj y overhead del planner |
| por corrida (manifest): GPU, dtype, implementación de atención, versiones, utilización de la GPU, política de parada en EOS | reproducibilidad del reloj en una GPU compartida |

Además, el resumen por muestra debe guardar `words_out` y `tokens_out` (antes del primer EOS) para poder normalizar por palabra.

## Recomendación (no es una decisión)

`[hipótesis]` Propuesta para discutir con el equipo:

1. **Eje de cómputo primario: NFE real contado en el loop**, siempre, en todos los regímenes.
2. **Loguear siempre `q_tokens` y `n_ctx` por forward** y reportar un NFE ponderado por tokens procesados y FLOPs estimados cada vez que haya cache; usarlos como eje x en lugar de NFE crudo cuando `cache != none`.
3. **Reloj como complemento**, con batch 1, sincronización CUDA y solo en turnos de GPU exclusiva (o con utilización registrada).
4. **Comparar planners siempre en el plano (cómputo, calidad)** con frontera de Pareto: curva de `steps` para `top-k`, barrido de τ/factor para `threshold`, ambas en el mismo gráfico; reportar distribución de NFE y no solo la media.
5. **Empezar sin cache**, y tratar el cache como un segundo experimento.
6. **Normalizar por palabra** en las comparaciones es-en (TPF por palabra).
7. **Resolver antes la fila 2** (qué hace un grouping restrictivo bajo `top-k`) porque decide si "calidad a igual `steps`" es una comparación justa.

## Preguntas abiertas

- Fila 2: bajo `top-k`, un grouping que restringe elegibilidad ¿completa k con otras posiciones o revela menos? Cada opción cambia qué mide el barrido de `steps`. Está relacionada con el placebo `random-paced` bajo threshold ya listado en [[open-questions]]. Candidata a agregarse allí.
- ¿Se cuenta el forward de commit y el prefill de [[fast-dllm-v2]] en el NFE ponderado? Hoy es una pregunta abierta en [[open-questions]].
- ¿Cuál es S_ref del NFE ponderado: la secuencia completa o el tamaño del bloque?
- Revisar `n_kv_heads`, vocabulario y tamaño del FFN en los configs de LLaDA, Dream y Fast-dLLM v2 antes de fijar la fórmula de FLOPs; verificar si cada adaptador calcula logits para todas las posiciones.
- Política de parada en EOS: si el loop deja de cobrar forwards tras el EOS, NFE baja y depende del texto incluso con `top-k`. Debe fijarse en el protocolo.
- ¿Cuánto cambia la calidad por el cache aproximado, por separado del planner? Hace falta un control "sin cache" para cada afirmación de cómputo igualado con cache.
- El pointer de CaRE a "Section A" (límites de la aproximación NFE ~ latencia) no tiene contenido en el texto leído: ¿está en una versión posterior o en el repositorio?
- Las cifras de Shah et al. (2026) citadas en [[nfe]] ya tienen contraparte leída en el paper original (CaRE, Tabla 3 y §4.1, p.4: 128 a 513 forwards con 256 pasos nominales). La etiqueta "de segunda mano" de [[nfe]] se puede actualizar, con la salvedad de que corresponde a estrategias de remask y no a planners de solo commit. No edito [[nfe]] desde esta nota.
- Qué se considera "palabra" para palabras por forward en español (separación por espacios, signos, contracciones).
