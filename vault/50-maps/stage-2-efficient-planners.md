---
type: map
status: active
created: 2026-10-17
updated: 2026-12-09
author: ciro
written_by: claude-code
tags: [stage-2, moc]
stage: 2
related: ["[[project-overview]]", "[[stage-1-investigation]]", "[[open-questions]]", "[[models-comparison]]", "[[ADR-0008-model-set]]", "[[ADR-0010-model-handling]]", "[[2026-10-17-compute-accounting]]", "[[2026-10-17-cloud-gpu-options]]", "[[runbook-gpu-4090]]"]
---

# Etapa 2: planners eficientes

> MOC. Dueño: Ciro. Se actualiza por PR.

## Qué cubre

Comparar planners en velocidad, calidad (proficiencia) y robustez a cómputo real igualado, y diseñar un planner mejor. Frontera de Pareto calidad vs forward passes reales, barriendo τ / k, modos de cache y tamaño de bloque; probablemente en el régimen de Fast-dLLM (bloques, umbral, PrefixCache / DualCache). Preguntas P1-P3 en [[ref-extension-fastdllm]] (§4).

## Conceptos base

[[count-rule]], [[grouping-rule]], [[nfe]], [[planner]], [[glossary]].

## Decisiones que condicionan esta etapa

[[ADR-0001-planner-naming]], [[ADR-0002-repo-and-environment]], [[ADR-0010-model-handling]] (código vendoreado, entorno, dtype; la 4090 por SSH, ver [[runbook-gpu-4090]]).

## Cómputo y métricas

[[2026-10-17-compute-accounting]] (borrador sin revisión humana, solo lectura de papers): ordena regímenes (`top-k`, `threshold`, con y sin cache), compara NFE real, NFE ponderado, FLOPs, reloj y tokens por forward, y recomienda comparar en el plano (cómputo, calidad). Todo `[hipótesis]` hasta que lo revise el equipo. Si la 4090 no está, ver [[2026-10-17-cloud-gpu-options]].

## Modelos de la Etapa 2

Notas de modelo (borradores sin revisión humana; selección propuesta en [[ADR-0008-model-set]]). Tabla y trampas transversales: [[models-comparison]]. Método base del régimen (bloques, umbral, cache): [[fast-dllm-v1]].

- Comparaciones de planners en la 4090, bf16 (o fp16 consistente) sin cuantizar: [[fast-dllm-v2]] 7B, [[llada-8b]] y [[dream-7b]]. Lo transferible es el ranking de planners, no los speedups absolutos.
- Mismos pesos en AR y en difusión: [[nemotron-labs-diffusion-3b]]. Experimento aprobado por Ciro (diseño v4, [[2026-11-26-nemotron-language-curve-design]]); smoke en la L4 del 2026-11-28 en [[2026-11-28-nemotron-smoke]] (propuesta de batching y hallazgo sobre el extractor de MGSM; sin revisión humana). Experimentos A y B corridos por el worker el 2026-11-28/29: reportes en [[2026-11-28-nemotron-checkpoint1-report]] y [[2026-11-29-nemotron-checkpoint2-report]] (PDFs en `reports/nemotron_checkpoint_{1,2}/`); datos de entrenamiento de Nemotron y Fast-dLLM v2 en [[2026-12-01-training-data-nemotron-fastdllm]]. Sin revisión humana.
- Fine-tuning de Nemotron 3B en español (2026-12-01, posible experimento de cierre; cambio de alcance: el proyecto era solo inferencia). La investigación (herramientas, pérdidas, datos, olvido) está en [[2026-12-01-nemotron-spanish-finetune-research]]. El diseño, borrador pendiente de aprobación de Ciro, está en [[2026-12-01-nemotron-spanish-finetune-design]]: auto-destilación desde el modo AR, pérdida estándar contra pérdida alineada con PARD y LoRA solo en las pasadas bidireccionales. Sin revisión humana. Smoke S1 en la L4 del 2026-12-03 en [[2026-12-03-ft-es-smoke]]: datos piloto, tests de GPU, memoria, retome, regla del LR (5e-5) y probe del tope de generación (se queda en 512); sin revisión humana. Datos completos (S2) en [[2026-12-04-ft-es-data]], entrenamiento de M1 y M2 (S3) en [[2026-12-04-ft-es-training]] y evaluación de los checkpoints 1 y 2 (S4) en [[2026-12-05-ft-es-eval]]: M2 sube los tokens por forward un 36 % en MGSM-es con los mismos aciertos, pero es más lento en reloj; el costo del adapter por forward está en [[2026-12-05-ft-es-lora-forward-cost]]. Las opciones para hacerlo más rápido, ordenadas y costeadas, con la crítica de Codex y el plan de medición aprobado por Ciro (2026-12-05), están en [[2026-12-05-ft-es-speed-plan]]; fases 1 y 2 medidas en la L4 el 2026-12-06 y reporte en `reports/experiment_3_ft_es/speed_options/ft-es-velocidad.pdf` (con pesos fusionados M2 es 14 % más rápido que M0 con el protocolo de hoy y 21 % a B = 1); código en la rama `cv/perf-ft-es-speed`, sin mergear. Sin revisión humana.
- Corridas que cierran los huecos del paper (2026-12-09): análisis fijado antes de correr en `specs/paper_gaps/preregistration.md`, investigación en [[2026-12-09-paper-gap-runs]] y plan en [[2026-12-09-paper-gap-runs-plan]]. Son réplicas entre VMs (H2, H3), las palabras rotas en cinco idiomas en Fast-dLLM v2 y Nemotron (H4) y el barrido de τ de ft-es (checkpoint 3). Lanzadas el 2026-12-09 en una VM nueva del proyecto de Baltasar. Sin revisión humana.
- Dev proxies: [[fast-dllm-v2]] 1.5B (a su 7B) y [[qwen3-0.6b-mdlm]] (a Dream y LLaDA, solo mecánica). Las GPU locales Turing (fp16) son para desarrollo, no para números de comparación.
- Opcionales para chequear robustez del ranking: [[sdar]] (otra receta de block diffusion; flash-attn, Ampere o superior) y [[llada-moe-7b-a1b]] (otro tokenizer y MoE; solo 4090).
- Cada modelo trae un planner incorporado distinto (threshold, `top-k` fijo o aleatorio) y su propio punto de enganche; la tabla los lista. El plan es un loop propio con contador de NFE, no el `generate` de cada modelo.

## Se va a enlazar acá (todavía no existe)

- Notas de papers de los planners publicados, con su mapeo a familias verificado.
- Definición de la métrica de cómputo con cache (opciones en [[2026-10-17-compute-accounting]]) y del placebo `random-paced` (ver [[open-questions]]).
- Experimentos de comparación a cómputo igualado y análisis de robustez.
- Diseño y evaluación de `word-gated`.

## Spec del experimento de comparación (issue #14)

Decisiones en `specs/comparison_experiment/decisions/` (2026-11-02). Investigación: [[2026-10-31-experiment-spec-research]], [[2026-11-02-comparison-metrics]], [[2026-11-02-comparison-models]], [[2026-11-02-harness-readiness-audit]]. Sesiones siguientes: [[2026-11-02-ciro-harness-comparison-experiment]], [[2026-11-02-ciro-comparison-spec-plan]]. Log: [[2026-11-02-ciro-comparison-experiment-spec]]. Borradores sin revisión humana.

Checkpoint 2 (brazos E3b a k = 2, 2026-11-13/14): resultados en `results/comparison-final/checkpoint-2/`, gráficos y tablas renderizados después de la corrida según [[2026-11-14-checkpoint2-arm-plots]]; log [[2026-11-14-franco-checkpoint2-results]]. Descriptivo, sin revisión humana.

Checkpoint 4 (issue #27, planner vs modelo): diseño en `specs/comparison_experiment/checkpoint-4/preregistration.md`, investigación previa [[2026-11-18-planner-vs-model-test]], auditoría independiente antes del lanzamiento [[2026-11-20-audit-checkpoint4]] (revisión de la preregistración en su §13). Corrió el 2026-11-21 en `fs-l4` ([[2026-11-21-ciro-checkpoint4-run]]). Análisis pregunta por pregunta y mecanismo exploratorio en [[2026-11-21-checkpoint4-analysis]], con un PDF en `reports/checkpoint_4/checkpoint-4-analisis.pdf`. Sin revisión humana.
