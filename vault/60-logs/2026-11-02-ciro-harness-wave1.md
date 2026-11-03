---
type: log
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [log, harness, experiment-spec, issue-14, issue-12, scoring, datasets, broken-words, statistics, cost]
stage: both
branch: "cv/integrate-ff"
prompt: "[[2026-11-02-ciro-harness-comparison-experiment]]"
related: ["[[2026-11-02-harness-readiness-audit]]", "[[2026-11-02-ar-quality-output-path]]", "[[2026-11-02-lm-eval-replay]]", "[[2026-11-02-bench-topk-eos-suppress]]", "[[2026-11-02-analytic-forward-cost]]", "[[2026-11-02-benchmark-datasets]]", "[[2026-11-02-broken-words-v2]]", "[[2026-11-02-contrast-statistics]]"]
---

# 2026-11-02 Harness para el experimento de comparación: primera tanda

> Sesión en curso (log en borrador, se completa al cierre). Arrancó desde el prompt [[2026-11-02-ciro-harness-comparison-experiment]]. El trabajo lo hicieron subagentes en worktrees separados, cada paquete con nota de investigación, TDD, revisión independiente y corrección. **Ningún humano revisó el código ni las conclusiones de esta sesión.**

## Objetivo de la sesión

Dejar el harness listo para correr y medir el experimento de comparación (dLLM vs AR, planners, es vs en) según `specs/comparison_experiment/decisions/01-05`, empezando por lo que necesita el piloto (todo en CPU, sin GPU).

## Qué se hizo

- Verificación de inputs (decisiones, auditoría y prompt en `main`) y re-chequeo de la auditoría [[2026-11-02-harness-readiness-audit]] contra el código: sus afirmaciones principales se sostienen.
- Línea base: `uv run pytest` en `main` 5646036: 1512 passed, 1 skipped, 84 deselected [medido: laptop, CPU].
- Siete paquetes, cada uno implementado, revisado por un subagente independiente y corregido:
  - **Task 1, investigación:** de dónde salen las salidas AR de calidad, [[2026-11-02-ar-quality-output-path]]. El subagente recomendó nuestro loop; Ciro dudó y el orquestador cambió la recomendación a HF `generate` (batch 1, con nuestro `GenerationConfig`, mismos ids de prompt y de stop, corte en el primer EOS), con el loop como chequeo. Pendiente de Ciro.
  - **Task 2, scoring:** replay de lm-eval 0.4.13 sobre nuestras salidas, [[2026-11-02-lm-eval-replay]]. Funciona en MGSM, IFEval (en) y MMLU-ProX-Lite [medido: CPU, salidas inventadas]. La revisión encontró que `datasets` puede ignorar la revisión fijada sin conexión; ahora se verifica contra la caché y se rechaza [medido por el orquestador: prueba offline con SHA falso da `RevisionMismatchError`].
  - **Task 3, spec del bench:** rate `topk` y `eos_suppress` por grupo, [[2026-11-02-bench-topk-eos-suppress]]. Los `cell_id` de h001 no cambian [medido].
  - **Task 4, costo analítico:** FLOPs, bytes e intensidad aritmética por forward y por muestra desde `steps.jsonl`, [[2026-11-02-analytic-forward-cost]]. Coincide exacto con `FlopCounterMode` en modelos chicos y en el código remoto real de LLaDA, Dream, Qwen3-MDLM y Fast-dLLM v2 bajo SDPA MATH [medido: CPU].
  - **Task 5, datasets:** MGSM 0/8-shot, IFEval/IFEval_es, MMLU-ProX-Lite y FLORES+ en el layout decidido, [[2026-11-02-benchmark-datasets]]. La revisión comparó todos los ítems contra las fuentes fijadas sin errores [medido]. Ningún prompt desborda el contexto de ningún modelo [medido: tokenizers].
  - **Task 6, `broken_words@2`:** es + en con Hunspell (spylls), [[2026-11-02-broken-words-v2]]. Opt-in; v1 sin cambios.
  - **Task 7, estadística:** `analysis/contrasts.py`, [[2026-11-02-contrast-statistics]]. Los tests ahora detectan errores de signo (mutaciones verificadas por el orquestador).
- Integración local, sin push: rama A `cv/integrate-ff` (nota AR + Tasks 3 y 4 + docs) y rama B `cv/integrate-pr` (A + Tasks 2, 5, 6, 7 + docs, incluye `AGENTS.md`).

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

## Hallazgos

- Qwen2.5-7B es el AR de dos pares (Fast-dLLM v2 y Dream) y correría dos veces, unas 17 L4-horas duplicadas [hipótesis: aritmética].
- lm-eval probablemente hereda `repetition_penalty` 1.05 del `generation_config.json` de Qwen en greedy; nuestro harness lo apaga [hipótesis: no se corrió].
- Una respuesta incorrecta seguida de una "Pregunta: …" inventada saca 1 en `flexible-extract` (toma el último número) [medido: CPU]. El corte por `until` de lm-eval importa como sensibilidad.
- El prefill de Fast-dLLM v2 calcula los logits de todas las posiciones del prompt (~209 GFLOP de LM head, solo se usa la última) [fuente: código remoto, vía subagente].
- Con 250 ítems de MGSM y δ = 5 pp, un efecto real nulo sale "no" solo ~35 % de las veces [medido: simulación]; la regla de `01` §6 "Q3a.1 y Q3a.2 No → E3b pierde motivación" casi nunca se dispara en MGSM.
- La regla decidida de rescate por wordfreq (Zipf ≥ τ) deja pasar como "en léxico" cerca de la mitad de truncaciones sintéticas: es 198/397, en 151/410 a τ = 1,5 [medido: una semilla, `scripts/broken_words_probes.py`]. Distinto entre idiomas: puede sesgar Q3a.2.
- Hunspell marca imperativos con enclíticos ("Explícalo") como no-palabras; "Pónganselo" sale como empalme [medido].
- IFEval_es no se puede puntuar sin spaCy, `es_core_news_sm`, `xx_sent_ud_sm` y `python-iso639`; las dos últimas no están aprobadas.
- `02-metrics.md` §4 dice que el replay responde "los prompts exactos que renderiza lm-eval"; el diseño real empareja por id de documento (para la sesión del spec).

## Archivos y ramas tocados

- Worktrees (desde `main` 9a5a844): `../dllm-planners-harness` (rama `cv/integrate-ff`), `../dllm-planners-wt-integrate` (`cv/integrate-pr`), y uno por paquete: `wt-bench` (`cv/feat-bench-topk-eos`), `wt-cost` (`cv/feat-analytic-cost`), `wt-lmeval` (`cv/feat-lmeval-replay`), `wt-data` (`cv/feat-benchmark-datasets`), `wt-words` (`cv/feat-broken-words-v2`), `wt-stats` (`cv/feat-contrast-stats`).
- Ramas por paquete (SHA final): Task 3 `423beab`; Task 4 `4ebd756`; Task 2 `adadd58`; Task 5 `11a71aa`; Task 6 `9b081b0`; Task 7 `a567dd4` (5, 6 y 7 rebaseadas sobre `adadd58`).
- Rama A `cv/integrate-ff`: f237451 (nota AR), Tasks 3 y 4, docs `bea64d7`. Rama B `cv/integrate-pr`: A + Tasks 2, 5, 7, 6 + docs `3fc1c08`.
- PR: ninguno todavía. El scoring (WP-H) va por PR según el prompt de la sesión, y `AGENTS.md` solo se edita por PR.

## Problemas / bloqueos

- Límite de uso de la API: cortó cuatro subagentes a mitad de camino; se retomaron sin pérdida.
- La copia del `.env` a un worktree nuevo quedó bloqueada por una regla de permisos.
- Decisiones de Ciro pendientes: ver "Próximos pasos".

## Próximos pasos

- **Ciro decide antes del merge de B:** dependencias no aprobadas una por una (langdetect, immutabledict y nltk vía `lm-eval[ifeval]`; numpy en tiempo de ejecución para `contrasts.py`); los ~9,2 MB de JSONL commiteados (o splits como listas de ids); si se aprueban las dependencias de IFEval_es.
- **Ciro decide antes del piloto:** de dónde salen las salidas AR de calidad y con qué configuración de generación; la corrida doble de Qwen2.5-7B; si el piloto queda apartado; MGSM 8-shot en un turno (implementado) o multi-turn; descripción de MMLU-ProX en el mensaje del usuario (implementado) o `system`; prompt de FLORES+; corte `until` como sensibilidad.
- **Ciro decide antes de usar las métricas:** la regla de rescate por wordfreq; enclíticos; duplicados entre oraciones; es_UY; Q3a.1 absoluta o relativa; mínimo de 20 ítems; "yes" sobre "no"; etiqueta cruda o Holm.
- **Necesita a un humano (GPU):** paridad AR loop vs `generate` en Qwen2.5-7B y Llama-3-8B en la L4; la prueba en GPU de Nemotron (17 GB).
- **Necesita a un humano (etiquetas):** validación de palabras rotas en es (0 de 50) y en (sin planilla todavía).
- **Siguiente paquete propuesto:** emisor de filas por ítem detrás de una lista de columnas versionada (WP-L, reconciliar con `results-schema.md` de la sesión del spec) y un smoke test de punta a punta en CPU (dataset → `result.json` → `score_results` → filas → `contrasts`); chrF++ de FLORES+ con el corte en el primer salto de línea; E0 (fertilidad) sobre las referencias de FLORES+.
- Actualizar el runbook de la L4: `uv sync` instala ahora el grupo `scoring`; hacen falta los diccionarios Hunspell, `punkt_tab` de nltk y el build de FLORES+ con token.
