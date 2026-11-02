---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, statistics, analysis]
stage: 2
related: ["[[2026-11-02-comparison-metrics]]", "[[2026-10-31-experiment-spec-research]]", "[[ADR-0007-claims-and-evidence]]"]
---

# Estadística de los contrastes del experimento de comparación

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Escrita ANTES del código (`src/dllm_planners/analysis/contrasts.py`) y actualizada al final con lo medido en los tests. Nada de esto lo revisó un humano todavía.

## Pregunta

Cómo calcular, con funciones puras y testeadas, los contrastes del experimento de comparación (issue #14; `specs/comparison_experiment/decisions/01`, `02` §3, `05`): bootstrap pareado sobre ítems con 10.000 remuestreos, IC 95% y 90%, métricas de corpus (chrF++, IFEval instruction-level) recalculadas en cada remuestreo, contrastes dLLM − AR, interacción es−en, caída de E3a respecto de k = 1 y su diferencia en diferencias, brazo − `co-reveal` de E3b, razones (forward passes, tiempo), etiquetas yes / no / reverse / inconclusive, Holm sobre modelo × benchmark, manejo de las 2 seeds de Dream y efecto mínimo detectable a partir del piloto de 50 ítems.

## Notas del vault y código existente consultados

- `AGENTS.md`, `ARCHITECTURE.md` (bullet de `analysis/`; la regla que prohibía parear dLLM con AR la sacó Ciro en el commit 9a5a844), `tests/README.md`, `vault/_meta/conventions.md`.
- `specs/comparison_experiment/decisions/01-experiments-and-questions.md` (todas las preguntas y sus direcciones), `02-metrics.md` §1.1 y §3, `03-models.md` (Dream: 2 seeds por ítem, la misma seed por ítem en todas las celdas), `04-benchmarks.md` (FLORES devtest completo, 1012 oraciones, ambas direcciones), `05-plots-and-tables.md` (T2.1, T3a.1, T3a.3, F3b.1).
- Código: `analysis/aggregate.py` (`bootstrap_replicates`: bootstrap por prompt, stdlib `random.Random(0)`, 2.000 remuestreos, IC percentil con interpolación lineal), `analysis/paired.py` (contraste pareado H-001 contra la celda de referencia), `analysis/report.py`. Son solo stdlib. No hay nada para contrastes entre celdas arbitrarias, métricas de corpus, Holm, equivalencia ni SDE. No se tocan.

## Fuentes externas (leídas por quien escribe)

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Koehn (2004), "Statistical Significance Tests for Machine Translation Evaluation", EMNLP | https://aclanthology.org/W04-3250.pdf | §5: IC por bootstrap remuestreando oraciones del test set y recalculando BLEU de corpus; descartar el 2,5% superior e inferior (de 1000 remuestreos, del 26º al 975º). §6: bootstrap pareado: en cada test set virtual se calcula la métrica para los dos sistemas; si uno gana el 95% de las veces, se concluye con 95% de significancia. Cita a Efron & Tibshirani (1994). |
| sacrebleu 2.6.0, `sacrebleu/significance.py` y `sacrebleu/metrics/chrf.py` (paquete instalado) | https://github.com/mjpost/sacrebleu/blob/v2.6.0/sacrebleu/significance.py | `_paired_bs_test`: `rng = np.random.default_rng(seed)`, `idxs = rng.choice(n, size=(n_samples, n), replace=True)` una sola vez, compartido por baseline y sistema; score de cada remuestreo = `_compute_score_from_stats(stats[idx].sum(0))`. `estimate_ci`: media de los scores y semiancho entre los índices `n//40` y `n - n//40 - 1` (no es un IC percentil centrado). p-valor: `(#{|d*| - mean|d*| > |d|} + 1)/(B + 1)` (test de |diferencia| centrada, otra hipótesis). Semilla por defecto `SACREBLEU_SEED=12345`. chrF: estadísticos por oración = 3 por orden ([hyp, ref, match]), orden = char_order + word_order = 6 + 2 = 8 en chrF++, o sea 24 números; `_compute_f_score` con `eps_smoothing=False` (default) promedia precisión y recall solo sobre los órdenes efectivos. |
| Miller (2024), "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations", arXiv 2411.00640v1 | https://arxiv.org/html/2411.00640v1 | §3.1: muestrear K respuestas por pregunta y promediar; Var(ŝ) = (Var(x) + E[σ²_i]/K)/n; juntar las K·n respuestas como independientes es inconsistente. §4.2 Eq. 7: SE pareado sobre las diferencias por pregunta, recomendado "wherever practicable". §5 Eq. 10: efecto mínimo detectable δ = (z_{α/2} + z_β)·sqrt((ω² + σ²_A/K_A + σ²_B/K_B)/n). §2.1: el bootstrap es innecesario salvo con un estimador o un esquema de muestreo complicado (acá lo es: chrF de corpus, razones agrupadas). |
| Lakens (2017), "Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses", Soc. Psychol. Personal. Sci. (texto completo de Europe PMC, PMC5502906) | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5502906/fullTextXML | "Testing for Equivalence": TOST (Schuirmann, 1987), cotas según el efecto mínimo de interés; "A 90% confidence interval (CI; 1 − 2α) is used instead of a 95% CI (1 − α) because two one-sided tests (each with an α of 5%) are performed". Cuatro resultados posibles al combinar NHST y equivalencia: equivalente y no distinto de cero; distinto y no equivalente; distinto y equivalente; indeterminado. |
| Holm (1979), "A simple sequentially rejective multiple test procedure", Scand. J. Statist. 6(2):65-70 | https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method | Leído en Wikipedia, NO en el paper. Procedimiento step-down; p ajustado del i-ésimo ordenado = max_{j≤i} min(1, (m − j + 1)·p_(j)). Ejemplo: p = (0,01; 0,04; 0,03; 0,005) → ajustados (0,03; 0,06; 0,06; 0,02); se rechazan H1 y H4. |
| Saravanan et al. (2020), "Application of the hierarchical bootstrap to multi-level data in neuroscience" (PMC7906290) | https://pmc.ncbi.nlm.nih.gov/articles/PMC7906290/ | NO se pudo abrir (captcha de PMC, bioRxiv 403). [no verificado]: no se usa como fuente. |
| Efron & Tibshirani (1994), "An Introduction to the Bootstrap" | — | No leído. Solo citado a través de Koehn (2004). [no verificado] |

## Qué existe

- El bootstrap de `aggregate.py` es stdlib, 2.000 remuestreos, por prompt, para una sola celda o un par celda/referencia. Replicarlo con 10.000 remuestreos sobre 1012 oraciones × 24 estadísticos × 4 celdas en Python puro tarda minutos [hipótesis: no medido en Python puro]. Se construye un motor nuevo en numpy.
- sacrebleu tiene un bootstrap pareado propio, pero solo para dos sistemas sobre las mismas oraciones y con su propio p-valor; no cubre la interacción es−en (cuatro celdas), ni IFEval, ni razones, ni Holm, ni equivalencia. Se reutilizan sus estadísticos por oración de chrF++ y se reproduce su fórmula de F-score vectorizada (y se verifica contra `_compute_f_score`).
- numpy está en el grupo `dev` y llega por el grupo `scoring` (lm-eval/sacrebleu); no está en `[project] dependencies`. El módulo lo importa dentro de las funciones para que `import dllm_planners.analysis` siga funcionando sin numpy. Moverlo a `[project]` es una decisión del humano.

## Enfoque elegido

1. **Un solo motor.** Cada celda (por ejemplo `("dllm", "es")`) es una matriz `n_ítems × d` de estadísticos aditivos por ítem, alineada a una lista común de ids ordenados: `[score]` para medias, `[num, den]` para razones agrupadas (IFEval instruction-level, palabras rotas por 100 palabras), los 24 estadísticos de chrF++, `[log x]` para razones. Cada remuestreo es un vector de conteos `w`; el agregado de una celda es `w @ S` y la métrica de la celda se calcula sobre ese agregado (corpus-level: se recalcula en cada remuestreo, como pide `02` §3 y como hace Koehn §5). El contraste es una combinación lineal de métricas de celda con pesos ±1. Todas las celdas usan el mismo `w`: eso es lo que hace pareado al bootstrap, y en la interacción es−en hace que el es y el en de un mismo par se muevan juntos por construcción (unidad = id del par).
2. **Índices.** `np.random.default_rng(seed).choice(n, size=(B, n), replace=True)`, el mismo sorteo que sacrebleu, generado en bloques. Con la misma semilla el score por remuestreo coincide con el de sacrebleu (test exacto).
3. **Ítems faltantes.** En modo pareado se usa la intersección de ids de todas las celdas del contraste; los ids descartados se informan por celda (`dropped`). `strict=True` levanta error. Motivo: un ítem que falta en un brazo suele ser una corrida parcial; descartarlo en silencio puede sesgar [hipótesis], así que siempre queda contado.
4. **Escala de las razones.** Media por ítem de log(x) en cada celda; el contraste dLLM − AR es la media de log(x_dLLM / x_AR) por ítem, o sea el log de la razón de medias geométricas. Margen 10% = ±log(1,1), simétrico en escala log: razón en [1/1,1; 1,1] = [0,909; 1,1]. Motivo: la razón por ítem es pareada e invariante a la escala, y el log hace simétricos "el doble" y "la mitad" [hipótesis: elección nuestra; la alternativa es razón de medias, que pesa más a los ítems largos].
5. **p-valor.** Bilateral por inversión del percentil: p = min(1, 2·min(1 + #{θ* ≤ 0}, 1 + #{θ* ≥ 0})/(B + 1)). Con esa definición p < 0,05 coincide con "el IC percentil del 95% excluye 0", salvo la interpolación de cuantiles [hipótesis: definición nuestra, probada en tests; no es el p-valor de sacrebleu].
6. **Etiquetas.** Con dirección predicha explícita por pregunta:
   - "yes": el IC 95% está entero del lado predicho de 0;
   - "reverse": el IC 95% excluye 0 del otro lado;
   - "no": el IC 90% está dentro de ±δ (TOST, Lakens 2017);
   - "inconclusive": ninguna de las anteriores.
   Si "yes" (o "reverse") y "no" valen a la vez (el caso "distinto y equivalente" de Lakens), gana "yes"/"reverse", que es la regla literal de `01`; el resultado lleva además los flags `significant` y `equivalent`, para que el caso "efecto real pero menor que δ" quede a la vista. Se guardan una etiqueta cruda (del IC) y una etiqueta Holm (yes/reverse exigen además p Holm < 0,05). Holm no cubre la llamada de equivalencia ("no").
7. **No inferioridad.** El guard de Q3b.1 ("sin bajar el score más allá del margen") es un test unilateral: cota inferior del IC 90% > −δ. Q3a.5 ("pérdida dentro del margen") es la misma regla con el signo opuesto: cota superior < δ.
8. **Seeds.** Por defecto se promedian las seeds por ítem antes de remuestrear (Miller §3.1); para chrF se promedian los vectores de estadísticos, que son aditivos. Opción `seeds="resample"`: además se remuestrean las seeds dentro de cada ítem elegido (bootstrap en dos etapas) [hipótesis: se espera que sea algo más conservador; fuente no verificada].
9. **SDE.** Miller Eq. 10 en forma pareada: SDE = (z_{1−α/2} + z_{1−β})·SD(d_i)/√n, con d_i la diferencia (o DiD) por ítem del piloto. Para chrF de corpus no hay d_i: se usa el SE bootstrap del piloto escalado por √(n_piloto/n). Se reporta también el peor caso Holm (α/m) y, para "no", el margen mínimo con el que un efecto real nulo saldría "no" con la potencia dada: (z_{1−α} + z_{1−β/2})·SE. Supuestos: normalidad aproximada del estimador, varianza por ítem del piloto igual a la del conjunto completo; con 50 ítems la varianza estimada es ruidosa.

Direcciones de "yes" codificadas (contra `01`): Q2.1 y Q2.8 DiD < 0; Q2.2 log(es/en) > 0; Q2.3 log(t_dLLM/t_AR) < 0 y la interacción es−en del log > 0; Q2.9 DiD de los log de la razón de tiempos > 0; Q3a.1 con caída = score_k − score_{k=1}, DiD es−en < 0; Q3a.2 DiD > 0; Q3a.5 pérdida > 0 (la regla útil es la de no inferioridad); Q3b.1 brazo − `co-reveal` < 0 en palabras rotas, guard de no inferioridad en score; Q3b.2 `one-per-word` − control < 0; Q3b.3 DiD es−en < 0.

## Resultados de los tests (simulación, no experimento)

Todo esto es simulación sobre datos sintéticos (`tests/unit/test_contrasts.py`), no resultados del experimento. Corrido el 2026-11-02 en la laptop de Ciro (CPU), rama `cv/feat-contrast-stats`.

- **Cobertura** [medido: simulación, `test_simulation_ci_coverage`]: diferencia pareada de medias normales, n = 100, verdadero 0,3, 200 repeticiones × 500 remuestreos: el IC 95% cubrió el 95,0% de las veces y el IC 90% el 89,0%.
- **Tasas de etiquetas** [medido: simulación, `test_simulation_label_rates`]: scores 0/1 correlacionados, n = 250, δ = 5 pp, 150 repeticiones × 400 remuestreos. Efecto real nulo: yes 4, reverse 5, no 52, inconclusive 89 (yes + reverse = 6,0%; "no" 34,7%, contra 36,1% que predice la aproximación normal con SE medio 0,024). Efecto de −15 pp: yes 150/150. Efecto de +15 pp: reverse 150/150. Lectura [hipótesis]: con 250 ítems binarios y δ = 5 pp, un efecto nulo real sale "no" solo un tercio de las veces; la mayoría queda "inconclusive". Va en la misma línea que la cuenta del revisor en `01` (Q2.1: con 250 ítems de MGSM solo se detectan brechas de unos 7-15 puntos), que también es `[hipótesis]`.
- **Potencia en el SDE** [medido: simulación, `test_sde_simulated_power`]: piloto de 50 unidades (SD estimado 1,107, verdadero 1,0), n = 200: SDE = 0,219; con ese efecto real el IC 95% excluyó 0 en 87,5% de 120 repeticiones (80% nominal; el exceso viene de que el piloto sobreestimó el SD, el ruido esperable con 50 ítems).
- **Pareado vs no pareado** [medido: simulación]: con dificultad de ítem compartida (SD 2) y diferencia real 0,3, el IC pareado excluye 0 y mide menos de un cuarto del no pareado, que incluye 0.
- **Interacción es−en**: si cada par tiene la misma brecha en es y en, todos los réplicas del bootstrap valen 0 (es y en se sortean juntos); al permutar los ids de en, el IC se abre a más de 0,3.
- **chrF++ contra sacrebleu** [medido: test exacto]: con la semilla 12345 los scores por remuestreo coinciden con los de `sacrebleu.significance._bootstrap_resample` hasta ~1e-7 relativo (sacrebleu usa float32), y por lo tanto las diferencias pareadas y su `estimate_ci`; el F-score vectorizado coincide con `CHRF._compute_f_score` en 300 vectores aleatorios (incluidos ceros) a 1e-12; el punto coincide con `corpus_score`.
- **Tiempo** [medido: laptop de Ciro, CPU, numpy 2.4.6, 10.000 remuestreos, semilla 12345; script descartable, no está en el repo: estadísticos chrF sintéticos `rng.integers(5, 60, (1012, 24))` con match ≤ min(hyp, ref), `default_rng(0)`, 4 celdas, `bootstrap_contrast(rows, difference(...) o interaction(...), chrf_metric())`; MGSM: valores 0/1 con p = 0,6, `mean_metric()`]: FLORES 1012 oraciones × 24 estadísticos, diferencia de 2 celdas 0,21 s, interacción de 4 celdas 0,35 s; MGSM 250 ítems, 2 celdas 0,04 s, 4 celdas 0,08 s; con `seeds="resample"` (2 seeds) 0,11 s.

## Preguntas abiertas

- ¿numpy pasa a `[project] dependencies`? (decisión del humano).
- ¿Gana "yes" o "no" cuando el IC 95% excluye 0 y el IC 90% cae dentro de ±δ? Elegido: "yes" (regla literal), con los flags a la vista.
- ¿Las etiquetas de decisión usan el IC crudo o el p de Holm? Se devuelven las dos.
- Regret de Q3a.5: el planner elegido por inglés y por español sale de un argmax; acá se fija antes del bootstrap (no se re-elige en cada remuestreo), lo que ignora la incertidumbre de selección.
- ¿FLORES+ en→es y es→en comparten ids de oración? FLORES es multi-paralelo [hipótesis: no verificado sobre `openlanguagedata/flores_plus`, que pide acceso].
- La opción de remuestrear seeds no tiene fuente leída.
- Con n = 250 ítems binarios y δ = 5 pp, un efecto nulo real sale "no" ~35% de las veces (simulación de arriba): la regla de `01` §6 "Q3a.1 y Q3a.2 ambos No → E3b pierde motivación" casi nunca se va a cumplir en MGSM.
- Q3a.1 usa la caída absoluta (pp); F3a.1 y T3a.3 hablan de score relativo al k = 1 de cada idioma. Una razón de métricas de celda no es una combinación lineal y el motor actual no la expresa.
- No cubierto: "forward passes para llegar al 90/95/98% del k = 1" (T3a.3) es interpolación de curvas, no un contraste bootstrap; combinar la etiqueta de Q3b.1 con su guard queda a cargo de quien llama.
