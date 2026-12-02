---
type: log
status: active
created: 2026-12-02
updated: 2026-12-02
author: ciro
written_by: claude-code
tags: [log, nemotron, fine-tuning, lora, self-distillation, pard, design, plan, codex-review]
stage: 2
branch: "cv/docs-nemotron-finetune-design"
prompt: "[[2026-12-02-ciro-nemotron-finetune-implementation]]"
related: ["[[2026-12-01-nemotron-spanish-finetune-design]]", "[[2026-12-01-nemotron-spanish-finetune-research]]", "[[ADR-0016-training-in-scope]]", "[[2026-12-01-ciro-nemotron-language-finetune-design]]", "[[2026-12-01-ciro-nemotron-runs-and-reports]]"]
---

# 2026-12-02 Diseño y plan del fine-tuning de Nemotron 3B en español

> Sesión del 2026-12-01 y 2026-12-02 con Claude Code. Partió del prompt [[2026-12-01-ciro-nemotron-language-finetune-design]], que queda consumido. Ciro no compartió la propuesta del profesor que esperaba ese prompt: la idea vino de Ciro y Juan. Investigación, diseño y plan; no hubo jobs de GPU.

## Objetivo de la sesión

Investigar a fondo cómo hacer fine-tuning de Nemotron-Labs-Diffusion-3B (NLD) para un idioma y un planner, y diseñar el experimento de cierre:
- qué trae el modelo para entrenar;
- qué pérdidas convienen para difusión;
- qué datos hay;
- cuánto cuesta;
- qué hay que construir.

Después, escribir el plan de implementación.

## Qué se hizo

- **Investigación con 7 subagentes**, más lecturas y verificaciones de Claude Code: entrenamiento para decodificar en paralelo, entrenamiento alineado con el planner, adaptación a idiomas, olvido con pocos datos, herramientas, datos en español y las GPUs del laboratorio (desde el vault de tpf-vision). Nota: [[2026-12-01-nemotron-spanish-finetune-research]].
- **Diseño** acordado y aprobado por Ciro: [[2026-12-01-nemotron-spanish-finetune-design]].
  - Lo revisó un subagente como si tuviera que construirlo.
  - Lo revisó Codex (GPT-6.2-Astra, esfuerzo alto) tres veces: el diseño solo, y después el plan y el diseño juntos con un rechequeo.
- **ADR propuesto:** [[ADR-0016-training-in-scope]], con el acuerdo de Ciro.
- **Plan de implementación:** `docs/plans/2026-12-02-nemotron-spanish-finetune.md`, con 12 tareas de código probadas en CPU y las etapas S1-S6, que se corren a mano.
- **Notas actualizadas:**
  - [[nemotron-labs-diffusion-paper]] (el LoRA de auto-especulación);
  - [[open-questions]] (una sección nueva);
  - [[stage-2-efficient-planners]];
  - [[project-overview]] (el ADR propuesto).

## Decisiones

Todas de Ciro, salvo donde se indica.

- **Español solamente**, sin brazos entrenados en inglés: el 2×2 es mucho cómputo para lo que agrega.
- **Auto-destilación desde el modo AR**, que era la idea de Ciro y Juan.
- **Núcleo 1×2:** M1 (pérdida estándar de NLD) contra M2 (pérdida alineada con PARD), más M0.
- **Resultados de cada brazo lado a lado,** con una columna de diferencia, nunca como "efecto = X − Y". Quedó en la memoria de Claude.
- **LoRA solo en las pasadas bidireccionales,** así que el modo AR no cambia.
- **Agregados que entran:**
  - E3 (MGSM-en);
  - E7 (curva de aprendizaje);
  - D2 (diagnóstico de escala de la confianza);
  - E5 (FLORES+ en→es a 256 tokens, con el extractor `flores_extract`), como extra;
  - E2 (barrido de τ), como extra después de E5.
- **Agregados que no entran:**
  - E1: medir el modo AR, reemplazado por un test de identidad;
  - E4: el umbral común;
  - E6: el LoRA de NVIDIA, que difiere de M2 en rango, módulos, objetivo y datos;
  - T1-T4.
- **Una sola semilla por brazo** (no hay tiempo), y **δ = 5 pp**, con lectura sobre todo cualitativa.
- **Cómo se corre:** el entrenamiento con scripts asistidos por una sesión de Claude; la evaluación con un worker nuevo, `ft-es`, que tiene 3 checkpoints, cada uno con su propio OK.
- **`peft` aprobado como dependencia.** Ciro aprueba el diseño solo, sin Juan.
- **ADR-0016** propuesto, por el cambio de alcance: de solo inferencia a entrenar.
- **Propuestas de Claude Code que Ciro aceptó con el diseño:**
  - LoRA de rango 32 en las 7 lineales;
  - la pérdida de M2 copiada de NVIDIA (LK-hybrid + CE, prefijo acertado + 1) con ρ = 0,5;
  - la regla del LR fijada de antemano;
  - los datos: `gsm8k-ES` más 5.000 prompts de Bactrian-X.
- **Implementación:** con desarrollo por subagentes, en una sesión nueva.

## Hallazgos

- **El "modo LoRA" de NLD.** Es `linear_spec_lora`, en el repo de HF: rango 128 en `o_proj`, entrenado contra el modo AR sobre el prefijo aceptado más uno. Sube 14,4 % los tokens por forward en el 3B, en auto-especulación `[fuente: 2607.05722 §3.3, Tabla 6]`. El código de entrenamiento no está publicado.
- **El código de HF de NLD trae la pérdida conjunta,** y no trae LoRA `[medido: lectura del código]`. Ningún entrenador externo hace lo que necesitamos `[fuente vía subagente]`.
- **Nadie entrenó para un planner de prefijo como PARD, ni en otro idioma** `[fuente vía subagente: 2607.24306, Limitations]`. El trabajo más cercano es Mix-FT (2611.02666), que encontró Codex `[fuente: abstract]`.
- **En NLD, la brecha de velocidad del español es sobre todo de tokenización:** 2,29 contra 2,43 tokens por forward, y 1,32 contra 1,01 forwards por palabra `[medido: checkpoint 1]`.
- **Problemas que encontraron las revisiones de Codex,** verificados y corregidos en el diseño y el plan:
  - el checkpointing estándar de transformers descarta la caché al entrenar;
  - la atención de NLD en difusión concatena la caché sin máscara, así que hay riesgo de fuga;
  - el relleno con EOS revelaría el largo de la respuesta;
  - δ estaba en la escala equivocada;
  - la reducción de la pérdida dependía de cómo se partían los micro-batches;
  - la identidad del adapter no estaba en la celda del bench.
- **La máquina del laboratorio** es una sola RTX 4090 compartida (`labo-s004-12`), con corte a las 07:00 los días hábiles `[fuente vía subagente: vault de tpf-vision]`.

**Sin revisión humana:** todo el contenido de las notas de investigación y diseño marcado `[hipótesis]` o `[fuente vía subagente]`, las estimaciones de costo y memoria, y las predicciones Pr1-Pr7.

## Archivos y ramas tocados

- **Rama:** `cv/docs-nemotron-finetune-design`, creada desde `cv/docs-nemotron-runs-wrapup` (`eee7e4a`, que no está en `main` ni subido). No se subió.
- **Archivos:**
  - `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-{research,design}.md`
  - `vault/40-decisions/ADR-0016-training-in-scope.md`
  - `docs/plans/2026-12-02-nemotron-spanish-finetune.md`
  - los mapas y notas listados arriba.
- **Commits:** el del cierre de esta sesión.
- **PR:** ninguno.

## Problemas / bloqueos

- **El acceso a `nvidia/Nemotron-CC-v2` sigue pendiente.** No bloquea nada.
- **Las GPUs de la facultad:** las notas registran una sola máquina. Hay que confirmar si existen otras.
- **El costo de entrenamiento no está medido.** Lo mide S1.
- **Las ramas:** este trabajo vive sobre una rama de docs que no está en `main`. Ver los próximos pasos.

## Próximos pasos

- Ciro decide si se mergea esta rama (y `cv/docs-nemotron-runs-wrapup`) a `main` antes de empezar la implementación.
- Implementar el plan con subagentes en una sesión nueva: [[2026-12-02-ciro-nemotron-finetune-implementation]].
- Después del código: S1 (smoke y piloto), con OK antes de cada job de GPU.
