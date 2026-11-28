---
type: log
status: active
created: 2026-11-28
updated: 2026-11-28
author: ciro
written_by: claude-code
tags: [log, nemotron, issue-30, design, implementation, multilingual, stage-2]
stage: 2
branch: "cv/feat-nemotron-experiment"
prompt: "[[2026-11-28-ciro-nemotron-smoke]]"
related: ["[[2026-11-25-ciro-nemotron-next-steps]]", "[[2026-11-25-nemotron-next-steps]]", "[[2026-11-26-nemotron-language-curve-design]]", "[[nemotron-labs-diffusion-paper]]"]
---

# 2026-11-28 Nemotron: investigación, diseño del experimento e implementación (sesión del 25 al 28)

> Sesión que consumió [[2026-11-25-ciro-nemotron-next-steps]]. Duró del 2026-11-25 al 2026-11-28. Nada de lo que sigue tiene revisión humana, salvo las decisiones marcadas como de Ciro.

## Objetivo de la sesión

Abrir la rama de Nemotron después del checkpoint 4. Los pasos fueron:
1. Investigar Nemotron-Labs-Diffusion.
2. Resumir el issue #30.
3. Diseñar un experimento que sume al paper.
4. Implementarlo hasta dejarlo listo para el smoke en la VM.

## Qué se hizo

**Investigación** (nota [[2026-11-25-nemotron-next-steps]], nota del paper [[nemotron-labs-diffusion-paper]]):
- Tabla de diferencias declaradas entre Fast-dLLM v2 y Nemotron.
- Resumen de #30.
- Lectura del código remoto, con números de línea.

**Smokes sin GPU** (`[medido: smoke, sin revisión humana]`):
- Fertilidad del tokenizer de Nemotron: 20 % de palabras multi-token en español, contra 33 % con Qwen.
- PARD simulado desde las trazas L2R contra PARD medido: coinciden dentro de 0,3 % en MGSM y FLORES+.
- Curvas h(S): el español queda por debajo del inglés en todos los bins.
- Re-puntuación de MGSM con tres extractores. El scorer oficial toma el último número y castiga a Qwen: 79,0 → 89,5 en inglés con una heurística de respuesta final.
- Costo en tokens por idioma con los dos tokenizers. Ejemplo: telugu cuesta 6,25 veces el inglés con Qwen y 2,07 con Nemotron.

**Diseño:** cuatro versiones con Ciro hasta la v4, aprobada el 2026-11-27 ([[2026-11-26-nemotron-language-curve-design]]).
- Experimento A: Nemotron 3B × {modo AR, L2R, PARD, k = 2, k = 4} × es/en × {MGSM, FLORES+}.
- Experimento B: MGSM en 11 idiomas × {modo AR, PARD}, con L2R condicional.

**Plan de implementación:** `docs/plans/2026-11-27-nemotron-experiment.md`, 12 tareas en 5 olas. Se ejecuta con subagent-driven-development, con worktrees en paralelo y revisión por tarea. Ledger: `.superpowers/sdd/2026-11-27-nemotron-experiment/progress.md` (local, git-ignored).

**Tareas mergeadas en la rama, todas revisadas:**
- 1: registro, loader y bloques alineados al prompt;
- 2: adapter de difusión B = 1, con paridad contra `generate` en un modelo diminuto;
- 3: adapter del modo AR B = 1, con paridad contra `ar_generate`;
- 6: MGSM en 11 idiomas (`mgsm11-cot-0shot`);
- 7: `broken_words@2` en de, fr, ru, bn, sw y te;
- 8: costo en tokens;
- 9: extractores y planilla ciega;
- 11a: worker parametrizado por experimento, prompt y preregistro;
- 12: tablas y figuras.

**Tarea 4** (batch con padding): implementada y revisada, sin fugas de padding. Tiene la ronda 1 de arreglos hecha (`5971023`), con la re-revisión pendiente.

**Planilla ciega de extractores** exportada a `runs/extractor-eval/2026-11-27/`: 120 salidas de Qwen y Fast-dLLM v2 PARD, es/en. Está en una carpeta ignorada por git.

## Decisiones

- Nemotron 3B en lugar del 8B (Ciro): la regla de modelos grandes es autoimpuesta y acá no aplica.
- Métricas crudas por celda; las diferencias van solo en tablas aparte (Ciro).
- Control con k = 2 y k = 4, sin k = 1, porque es redundante con L2R (Ciro).
- Sin IFEval, porque es caro y la caída del español está mezclada con el formato (Ciro).
- La curva va solo en MGSM: FLORES+ es demasiado costoso (Ciro).
- La curva va solo con Nemotron. Fast-dLLM v2 tendría x = 0 en todos los idiomas y aporta poco (Ciro).
- PARD en lugar de L2R en la curva, con L2R condicionado a lo que muestre A (propuesta aceptada).
- Batch con padding a la izquierda y máscara propia, con agrupado por largo exacto como plan B. Se prueba en el smoke (Ciro).
- Worker: un experimento nuevo con las mismas reglas, no un checkpoint 5 (Ciro).
- Bengalí se puntúa solo con wordfreq: `bn_BD.aff` no carga en spylls 0.1.7.
- No se toca el scorer del checkpoint 4 por ahora (Ciro).
- Permisos para la sesión siguiente (Ciro, 2026-11-28): push de la rama, bajar los pesos del 3B y el smoke en GPU en la VM. Abrir el PR no está autorizado.

## Hallazgos

- Nemotron 3B carga y genera en transformers 4.57.6, en CPU con pesos aleatorios diminutos `[medido: Task 1]`. Falta probarlo con pesos reales.
- La rama de difusión del código remoto ignora `attention_mask`. El escalado de atención que depende de la posición absoluta vale 1 por debajo de 16.384 posiciones `[fuente: config + modeling_ministral.py L104-106]`.
- No encontramos ningún paper que evalúe dLLMs en español u otro idioma no inglés, ni curvas de calidad contra tokens de conversión `[fuente: búsquedas acotadas; «no encontrado» no es «no existe»]`.

## Archivos y ramas tocados

- **Rama:** `cv/feat-nemotron-experiment` @ 269b1e0, 30 commits sobre `origin/main` 94a3317, sin push. La de docs `cv/docs-nemotron-handoff` quedó contenida en esta.
- **Commits principales:**
  - docs: 9127269, 783396d;
  - merges de tareas: 6b5ae67, 0c8dcbf, dca4a7e, e992c90, 09fc605, 49cfb9b, 3a7688e, 75f46aa, 269b1e0.
- **Sin PR.**

## Problemas / bloqueos

- Las tareas 5, 10 y 11b siguen sin implementar.
- **Pendiente humano:** etiquetar la planilla de extractores, completar los `HUMAN-FILL` y `TO-CONFIRM`, y aprobar el smoke.
- **Sin revisión humana:** todo el código, la nota de investigación, los smokes y el preregistro.

## Próximos pasos

Ver [[2026-11-28-ciro-nemotron-smoke]]:
1. Cerrar la tarea 4.
2. Implementar las tareas 5, 11b y 10.
3. Verificaciones del lead.
4. Push, y el smoke y la paridad en la VM.
