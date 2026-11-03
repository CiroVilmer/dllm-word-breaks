---
type: log
status: active
created: 2026-11-02
updated: 2026-11-03
author: ciro
written_by: claude-code
tags: [log, harness, experiment-spec, issue-14, issue-12, scoring, datasets, broken-words, statistics, cost, ar-generate, language-metrics]
stage: both
branch: "cv/docs-harness-log"
prompt: "[[2026-11-03-ciro-harness-wave2]]"
related: ["[[2026-11-02-harness-readiness-audit]]", "[[2026-11-02-ar-quality-output-path]]", "[[2026-11-02-lm-eval-replay]]", "[[2026-11-02-bench-topk-eos-suppress]]", "[[2026-11-02-analytic-forward-cost]]", "[[2026-11-02-benchmark-datasets]]", "[[2026-11-02-broken-words-v2]]", "[[2026-11-02-contrast-statistics]]", "[[2026-11-02-ar-generate-quality-path]]", "[[2026-11-02-results-rows]]", "[[2026-11-02-language-fidelity-grammar]]"]
---

# 2026-11-02 Harness para el experimento de comparación: primera tanda

> Sesión del 2026-11-02 al 2026-11-03. Arrancó desde el prompt [[2026-11-02-ciro-harness-comparison-experiment]] (consumido); deja el prompt de relevo [[2026-11-03-ciro-harness-wave2]]. El trabajo lo hicieron subagentes en worktrees separados, cada paquete con nota de investigación, TDD, revisión independiente y corrección. **Ningún humano revisó el código ni las conclusiones de esta sesión.**

## Objetivo de la sesión

Dejar el harness listo para correr y medir el experimento de comparación (dLLM vs AR, planners, es vs en) según `specs/comparison_experiment/decisions/01-05`, empezando por lo que necesita el piloto (todo en CPU, sin GPU).

## Qué se hizo

- Verificación de inputs (decisiones, auditoría y prompt en `main`) y re-chequeo de la auditoría [[2026-11-02-harness-readiness-audit]] contra el código: sus afirmaciones principales se sostienen.
- Línea base: `uv run pytest` en `main` 5646036: 1512 passed, 1 skipped, 84 deselected [medido: laptop, CPU].
- Siete paquetes, cada uno implementado, revisado por un subagente independiente y corregido:
  - **Task 1, investigación:** de dónde salen las salidas AR de calidad, [[2026-11-02-ar-quality-output-path]]. El subagente recomendó nuestro loop; Ciro dudó y el orquestador cambió la recomendación a HF `generate` (batch 1, con nuestro `GenerationConfig`, mismos ids de prompt y de stop, corte en el primer EOS), con el loop como chequeo. Ciro eligió HF `generate` con barrido de batch (Task 9).
  - **Task 2, scoring:** replay de lm-eval 0.4.13 sobre nuestras salidas, [[2026-11-02-lm-eval-replay]]. Funciona en MGSM, IFEval (en) y MMLU-ProX-Lite [medido: CPU, salidas inventadas]. La revisión encontró que `datasets` puede ignorar la revisión fijada sin conexión; ahora se verifica contra la caché y se rechaza [medido por el orquestador: prueba offline con SHA falso da `RevisionMismatchError`].
  - **Task 3, spec del bench:** rate `topk` y `eos_suppress` por grupo, [[2026-11-02-bench-topk-eos-suppress]]. Los `cell_id` de h001 no cambian [medido].
  - **Task 4, costo analítico:** FLOPs, bytes e intensidad aritmética por forward y por muestra desde `steps.jsonl`, [[2026-11-02-analytic-forward-cost]]. Coincide exacto con `FlopCounterMode` en modelos chicos y en el código remoto real de LLaDA, Dream, Qwen3-MDLM y Fast-dLLM v2 bajo SDPA MATH [medido: CPU].
  - **Task 5, datasets:** MGSM 0/8-shot, IFEval/IFEval_es, MMLU-ProX-Lite y FLORES+ en el layout decidido, [[2026-11-02-benchmark-datasets]]. La revisión comparó todos los ítems contra las fuentes fijadas sin errores [medido]. Ningún prompt desborda el contexto de ningún modelo [medido: tokenizers].
  - **Task 6, `broken_words@2`:** es + en con Hunspell (spylls), [[2026-11-02-broken-words-v2]]. Opt-in; v1 sin cambios.
  - **Task 7, estadística:** `analysis/contrasts.py`, [[2026-11-02-contrast-statistics]]. Los tests ahora detectan errores de signo (mutaciones verificadas por el orquestador).
- Integración: la rama A (nota AR + Tasks 3 y 4 + docs) entró a `main` por fast-forward (`d4fe4f4`); la rama B (Tasks 2, 5, 6, 7 + docs, incluye `AGENTS.md`) es el PR #17.
- Segunda tanda (2026-11-02/03), mismo proceso (nota, TDD, revisión independiente, corrección):
  - **Task 8, IFEval_es:** spaCy 3.8.18 con `es_core_news_sm`, `xx_sent_ud_sm` y `ca_core_news_sm` 3.8.0, e `iso639-lang` 2.6.3; `ifeval_es` se puntúa y coincide con el `process_results` de lm-eval en documentos reales [medido: CPU]. Va en el PR #17.
  - **Task 9, salidas AR con HF `generate`:** diseño aprobado por Ciro, [[2026-11-02-ar-generate-quality-path]]; `engine: hf-generate` con cualquier lista de batches, replay a través de `decode()`, celdas derivadas para el par Dream, `scripts/ar_gate.py compare`. `generate` + replay da los mismos tokens que el loop a batch 1 y en batch [medido: CPU fp32, modelos chicos; nada dice de bf16 en la L4]. Revisada, corregida (gate rechaza corridas parciales, celdas sin memoria marcadas, reanudación con `limit` a batch 1) y en el PR #21.
  - **Task 10, filas por ítem:** `items/0` (111 columnas), `bench.py rows`, chrF++ de FLORES+ con corte en el primer salto de línea, test de punta a punta en CPU, [[2026-11-02-results-rows]]. Reconciliada con el borrador `spec-claude/results-schema.md`, todavía no con `spec-final/results-schema.md`.
  - **Task 11, fidelidad y gramática:** `language_fidelity@1` (LCB con fastText lid.176, verificado contra el `compute_metrics.py` de LCB) y `grammar@1` (LanguageTool 6.8, nunca corrió acá: no hay Java), [[2026-11-02-language-fidelity-grammar]].
  - Las Tasks 10 y 11 son el PR #19, apilado sobre el #17.

## Decisiones

- Rama de Franco `fs/exp-fertility`: no se toma en cuenta (Ciro).
- FLORES+: Ciro tiene acceso.
- Layout de datasets: uno por benchmark x condición de prompt, con los dos idiomas, ids `<bench>-<lang>-<NNNN>` y clave `pair` (Ciro, con la recomendación del agente).
- La regla de `ARCHITECTURE.md:74` contra parear dLLM con AR la borró Ciro (commit 9a5a844).
- Nombres de los controles de E3b: `no-adjacent-pair` (`NoAdjacentPair`) y `one-per-word-shifted` (`OnePerWordShifted`) (delegado por Ciro al agente).
- Commits locales en las ramas de cada paquete: aprobado por Ciro; push y merge solo cuando él lo pida.
- FLORES+ no se commitea: sus términos piden no re-hostearlo donde lo levanten crawlers (`datasets/gated/`, gitignored).
- Merge: fast-forward de la rama A a `main`; la rama B va por PR (Ciro).
- Dependencias aprobadas por Ciro, además de las del 2026-11-02: langdetect, immutabledict y nltk (extra `lm-eval[ifeval]`), numpy en tiempo de ejecución, y spaCy + `es_core_news_sm` + `xx_sent_ud_sm` + `python-iso639` para IFEval_es.
- Datasets del benchmark: se commitean como están (~9,2 MB de JSONL) (Ciro).
- Salidas AR de calidad: HF `generate`, con barrido de batch (Ciro). Nuestro loop queda como chequeo.
- IFEval_es: `iso639-lang` 2.6.3 en lugar de `python-iso639` (el nombre aprobado antes era el equivocado) y el modelo catalán `ca_core_news_sm` (Ciro).
- Diseño del camino AR con `generate` aprobado como está; el par Dream se deriva de la corrida del par Fast-dLLM "por ahora"; el harness acepta cualquier lista de batches y una celda sin memoria queda registrada; regla de aceptación de batch > 1 por discordancia de tokens + McNemar, con margen fijado antes del gate (Ciro).
- fastText: `fasttext-wheel` 0.9.2 aprobado (Ciro).
- Gramática: conjunto de categorías por idioma como lectura principal (es = GRAMMAR + AGREEMENT_NOUNS + AGREEMENT_VERBS + CONFUSIONS + CONFUSIONS2; en = GRAMMAR + CONFUSED_WORDS) y el literal como secundaria (Ciro). Enmienda `02-metrics.md` §1.2.
- Fidelidad: sin el corte `\nQ:` de LCB en la lectura principal; la lectura `lcb` lo mantiene (Ciro).

## Hallazgos

- Qwen2.5-7B es el AR de dos pares (Fast-dLLM v2 y Dream) y correría dos veces, unas 17 L4-horas duplicadas [hipótesis: aritmética].
- lm-eval probablemente hereda `repetition_penalty` 1.05 del `generation_config.json` de Qwen en greedy; nuestro harness lo apaga [hipótesis: no se corrió].
- Una respuesta incorrecta seguida de una "Pregunta: …" inventada saca 1 en `flexible-extract` (toma el último número) [medido: CPU]. El corte por `until` de lm-eval importa como sensibilidad.
- El prefill de Fast-dLLM v2 calcula los logits de todas las posiciones del prompt (~209 GFLOP de LM head, solo se usa la última) [fuente: código remoto, vía subagente].
- Con 250 ítems de MGSM y δ = 5 pp, un efecto real nulo sale "no" solo ~35 % de las veces [medido: simulación]; la regla de `01` §6 "Q3a.1 y Q3a.2 No → E3b pierde motivación" casi nunca se dispara en MGSM.
- La regla decidida de rescate por wordfreq (Zipf ≥ τ) deja pasar como "en léxico" cerca de la mitad de truncaciones sintéticas: es 198/397, en 151/410 a τ = 1,5 [medido: una semilla, `scripts/broken_words_probes.py`]. Distinto entre idiomas: puede sesgar Q3a.2.
- Hunspell marca imperativos con enclíticos ("Explícalo") como no-palabras; "Pónganselo" sale como empalme [medido].
- IFEval_es necesitaba además el modelo catalán de spaCy (lm-eval importa las instrucciones catalanas siempre) e `iso639-lang`, no `python-iso639` [medido]. Ya se puntúa (Task 8).
- Dos instrucciones de IFEval (claves 1122 y 1129, `letter_frequency` con un carácter que no es letra) lm-eval las evalúa contra una letra aleatoria, también en inglés [medido]. Los checkers de es y en cuentan palabras distinto (spaCy vs nltk, `<=` vs `<`) [fuente: código de lm-eval].
- Qwen2.5-7B recibe ids de prompt idénticos en los dos pares (Fast-dLLM v2 y Dream) en los 9590 ítems [medido: tokenizers]; la salida del par Dream se deriva exacta de la del par Fast-dLLM.
- 62 de 1082 ítems de IFEval piden responder en otro idioma; la fidelidad los cuenta como fallas salvo que se excluyan [medido].
- LanguageTool 6.8 no tiene categoría CONFUSED_WORDS en español; la concordancia está en AGREEMENT_* [medido: archivos de reglas].
- `02-metrics.md` §4 dice que el replay responde "los prompts exactos que renderiza lm-eval"; el diseño real empareja por id de documento (para la sesión del spec).

## Archivos y ramas tocados

- Worktrees (desde `main` 9a5a844): `../dllm-planners-harness` (rama `cv/integrate-ff`), `../dllm-planners-wt-integrate` (`cv/integrate-pr`), y uno por paquete: `wt-bench` (`cv/feat-bench-topk-eos`), `wt-cost` (`cv/feat-analytic-cost`), `wt-lmeval` (`cv/feat-lmeval-replay`), `wt-data` (`cv/feat-benchmark-datasets`), `wt-words` (`cv/feat-broken-words-v2`), `wt-stats` (`cv/feat-contrast-stats`).
- Ramas por paquete (SHA final): Task 3 `423beab`; Task 4 `4ebd756`; Task 2 `adadd58`; Task 5 `11a71aa`; Task 6 `9b081b0`; Task 7 `a567dd4` (5, 6 y 7 rebaseadas sobre `adadd58`).
- Rama A `cv/integrate-ff`: f237451 (nota AR), Tasks 3 y 4, docs `bea64d7`. Rama B `cv/integrate-pr`: A + Tasks 2, 5, 7, 6 + docs `3fc1c08`.
- `main`: `d4fe4f4` (rama A). PR #17 `cv/feat-scoring-datasets-metrics` (Tasks 2, 5, 6, 7, 8 + docs). PR #19 `cv/feat-results-rows-language` (Tasks 10 y 11 + docs, base: el PR #17). PR #21 `cv/feat-ar-generate-quality` (Task 9 + docs, base: el PR #17). Los PRs #19 y #21 editan las mismas líneas de `tests/README.md` y `ARCHITECTURE.md`: el segundo en mergearse necesita rebase de docs.
- Worktrees de la segunda tanda: `wt-integrate` (rama del PR #17), `wt-rows` (PR #19), `wt-lang` (`cv/feat-language-metrics`), `wt-argen` (Task 9).

## Problemas / bloqueos

- Límite de uso de la API: cortó cuatro subagentes a mitad de camino; se retomaron sin pérdida.
- La copia del `.env` a un worktree nuevo quedó bloqueada por una regla de permisos.
- Decisiones de Ciro pendientes: ver "Próximos pasos".

## Próximos pasos

- **Revisión humana:** PR #17, PR #19 y PR #21. Las notas de investigación enlazadas acá viven en esas ramas hasta el merge.
- **Para Ciro (mapas compartidos):** enlazar las notas nuevas en `vault/50-maps/stage-2-efficient-planners.md` y pasar las preguntas abiertas de cada nota a `vault/50-maps/open-questions.md`.
- **Ciro decide antes del piloto:** si el piloto queda apartado (los archivos `-pilot`/`-main` ya existen); MGSM 8-shot en un turno (implementado) o multi-turn; descripción de MMLU-ProX en el mensaje del usuario (implementado) o `system`; prompt de FLORES+; corte `until` como sensibilidad; margen del gate AR (propuesto 0,03); qué hacer con una celda AR que se quedó sin memoria a mitad (hoy: se marca); si `items.csv` se commitea (OD-58).
- **Ciro decide antes de usar las métricas:** la regla de rescate por wordfreq; enclíticos; duplicados entre oraciones; es_UY; la regla de `$…$` inline en fidelidad; Q3a.1 absoluta o relativa; mínimo de 20 ítems; "yes" sobre "no"; etiqueta cruda o Holm; definiciones de TPF y de palabra en las filas.
- **Para la sesión del spec:** enmiendas a `02-metrics.md` (§1.2 gramática por idioma y lecturas de fidelidad; §4 dependencias de IFEval_es; el replay empareja por id de documento, no por prompt renderizado). `spec-final` lista `logits_eos_inf` como trabajo del bench; esta sesión lo dejó fuera porque solo lo usa HumanEval.
- **Necesita a un humano (GPU):** el gate AR en la L4 (Task 9; ~16 L4-horas [hipótesis]) con el runbook de la Task 9; la prueba en GPU de Nemotron (17 GB).
- **Necesita a un humano (etiquetas):** validación de palabras rotas en es (0 de 50) y en (sin planilla todavía).
- **Siguientes paquetes**, en el orden de `spec-final/spec.md` §10: reconciliar `items/0` con `spec-final/results-schema.md`; cablear fidelidad y gramática en las filas; métricas de exposición (co-commit por forward, cruce de bordes de bloque) para E3a-1; E0 (fertilidad por tokenizer y la definición de palabra, OD-24); modo de tiempo (WP-F, cambia `decode()`: preguntar) y batch dLLM (WP-D); interfaz del planner (WP-A, PR) y los planners nuevos; adapter de Nemotron (WP-C); scripts de plots y tablas.
- **Runbook de la L4 (WP-M):** `uv sync` instala ahora el grupo `scoring` (lm-eval, spaCy y sus modelos desde GitHub, fastText, LanguageTool); hacen falta Java 17, los diccionarios Hunspell, `lid.176`, LanguageTool, `punkt_tab` de nltk y el build de FLORES+ con token.
