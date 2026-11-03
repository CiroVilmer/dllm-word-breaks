---
type: log
status: active
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [log, experiment-spec, issue-14, one-shot, preregistration, review]
stage: both
branch: "cv/docs-comparison-spec"
prompt: "[[2026-11-02-ciro-comparison-spec-final]]"
related: ["[[2026-11-02-ciro-comparison-spec-plan]]", "[[2026-11-02-ciro-comparison-experiment-spec]]", "[[2026-11-02-comparison-models]]", "[[2026-11-02-harness-readiness-audit]]", "[[2026-11-02-ciro-harness-comparison-experiment]]"]
---

# 2026-11-02 Spec del experimento de comparación: one-shot y revisión

> Sesión que consumió el prompt [[2026-11-02-ciro-comparison-spec-plan]]. Se trabajó en un worktree aparte (`C:\Users\cirov\OneDrive\Documentos\GitHub\dllm-planners-spec`), porque la sesión del harness ([[2026-11-02-ciro-harness-comparison-experiment]]) usa la carpeta original.

## Objetivo de la sesión

Producir el spec de medición que pide el issue #14, con el proceso que pidió Juan: un one-shot con `claude -p`, con prompt, config y traza commiteados. Después, revisarlo y dejar lista la versión final.

## Qué se hizo

- **Modo de trabajo:** Ciro eligió la opción (c), one-shot y después revisión interactiva en `spec-final/`.
- **Puntos de las decisiones cerrados antes de congelar** (detalle en "Decisiones"):
  - E2 sin puntos de un token por paso;
  - Q2.2 acotada a los modelos con umbral;
  - el efecto mínimo detectable por benchmark con su n real;
  - Dream con tiempo a batch 1;
  - gramática como métrica secundaria;
  - k = 1 en E3a;
  - confirmación de `04` §8.
- **Investigación:** dos subagentes `paper-researcher` buscaron la config recomendada de LLaDA y Dream en full diffusion, y los puntos de velocidad de Fast-dLLM v2 y Nemotron. Los hallazgos están en [[2026-11-02-comparison-models]] §6.
- **`run.sh` endurecido:**
  - solo settings del proyecto (`--setting-sources project`) y sin MCP (`--strict-mcp-config`);
  - `--allowedTools` explícito;
  - modo `--dry-run`, guardas, y `run-env.txt`;
  - una regla, fijada antes de correr, sobre qué fallos son del lado nuestro y cuáles del modelo.
- **Dry run:** pasó sin denegaciones. Todavía cargan el CLAUDE.md global, el índice de la memoria y el email [medido: sesión `82126b09`].
- **One-shot:**
  - **Intento 1** (`13e3bcad`): se cortó por el límite de 5 horas del plan (429), a los 44 turnos y sin archivos. Es del lado nuestro según la regla, así que se repitió.
  - **Intento 2** (`41010b09`): completó los 7 archivos en 85 turnos y 35 minutos, con 3 denegaciones de permiso, ninguna fatal [medido: `specs/comparison_experiment/run.json`].
  - Los dos intentos usaron el mismo commit congelado (`ea75b8c`).
- **Trazas:** se redactaron con `redact_trace.py` (saca el CLAUDE.md global, los emails y lo que parezca una key) y se verificó que no quedara nada. Están commiteadas en `trace-claude/` y `attempts/`.
- **Revisión:** tres revisores independientes (cobertura, estadística, evidencia) consolidados en `specs/comparison_experiment/reviews/2026-11-02-spec-claude-review.md`.
- **Erratas** en `decisions/01`: dInfer, Uno, PARD, Fayyaz y el conteo de citas de LLaDA.

## Decisiones

- **Opción (c)** para escribir el spec: cumple los entregables de Juan y deja una revisión humana.
- **Configuración de la corrida:** settings del proyecto, sin MCP y con `--allowedTools`, por recomendación del agente. Motivos: privacidad de la traza, reproducibilidad, paridad con Codex y no tener el hook de superpowers. Reemplaza la "config normal" decidida antes ese mismo día.
- **E2:** Fast-dLLM v2 y Nemotron corren solo con τ = 0,9, sin segundo punto. Ciro: es lo que recomiendan y usan los papers. En E2 no hay puntos de un token por paso.
- **LLaDA y Dream:** full diffusion a 2 y 4 tokens por paso. La regla de Q2.2 vale solo para los modelos con umbral, porque en full diffusion los forwards por ítem son fijos.
- **E3a mantiene k = 1** después de ver las opciones. La submuestra de 100 ítems queda como opción de recorte.
- **D1:** Dream mantiene el barrido de batch (`04` §7). Corrige el "solo batch 1" que había escrito el agente.
- **D2:** "No" sigue siendo "IC 90 % dentro de ±δ". El ajuste de Holm se reporta solo como sensibilidad.
- **D3:** el guard de Q3b.1 tiene tres resultados: pasa, daño demostrado o no se sabe.
- **D4:** en Q3a.4 el mejor planner se fija una sola vez, con todos los datos, y se usa una prueba de intersección-unión.
- **D5:** el preregistro y los umbrales de los gates se congelan **antes** del piloto.
- **D6:** los motores optimizados siguen fuera de alcance, con el motivo corregido.
- **Motor del AR:** HF `generate` con KV cache, SDPA, bf16 y greedy, más nuestro loop como control (Q2.7). Ciro lo confirmó.
- **Recortes de presupuesto:** se discuten después de cerrar el spec y de taguear a Juan. Mientras tanto no se agregan corridas.

## Hallazgos

- **PDFs:** en la máquina de Ciro, Read abre un PDF entero pero falla con rangos de páginas, porque falta `pdftoppm`. `pdftotext` funciona [medido: 2026-11-02].
- **Lo que dice el spec-writer** (sin revisar):
  - el alcance decidido cuesta unas 710–760 horas de L4, contra 260–280 disponibles [hipótesis: constantes de `plan.py`];
  - MMLU-ProX con n = 588 no alcanza para decidir Q2.1 con Holm;
  - MGSM no alcanza para los contrastes de exactitud de E3a.
- **Lo que encontraron los revisores** (sin revisión humana):
  - las reglas de decisión tienen etiquetas que se solapan;
  - el `row_id` del CSV no distingue repeticiones ni semillas;
  - falta una columna de motor AR;
  - hay cuatro plots que dependen de las trazas;
  - hay datos mal citados que venían de nuestras decisiones;
  - la mayoría de los números de papers y de los hechos del repo están bien.
- **Fast-dLLM v2:** los puntajes de su Tabla 1 son con umbral 1, así que no se comparan directamente con nuestro τ = 0,9 [fuente: 2509.26328 §4.1, App. A.4].

**Sin revisión humana:** el spec completo, la revisión consolidada, las notas de los subagentes y las cifras de costo.

## Archivos y ramas tocados

- **Rama:** `cv/docs-comparison-spec`, en el worktree `dllm-planners-spec`. Sin push.
- **Commits:**
  - `8255e97`: decisiones y `run.sh`;
  - `ea75b8c`: commit congelado;
  - `b47d1dd`: spec, trazas y README;
  - `890485e`: revisión y erratas.
  - En la carpeta original, `19e0641` en `cv/docs-experiment-spec` (ajuste de Obsidian).
- **PR:** ninguno. `results-schema.md` es un contrato compartido, así que necesita PR cuando pase a `spec-final/`.

## Problemas / bloqueos

- **Límite de uso del plan:** el one-shot y los revisores lo consumen, y el intento 1 se cortó por eso.
- **GitHub MCP:** no conecta (401). Para taguear a Juan hay que usar `gh`.
- **Nemotron:** sin prueba en GPU. FLORES+ sin acceso. Sin etiquetas humanas de palabras rotas.

## Próximos pasos

1. **`spec-final/`:** aplicar la revisión con D1–D6, y registrar cada cambio en su `deviation-log.md`. Prompt: [[2026-11-02-ciro-comparison-spec-final]].
2. **Re-revisar `spec-final/`** con revisores independientes.
3. **Abrir un issue o comentario** que tagueé a Juan con el spec. Después, discutir los recortes de presupuesto.
4. **PR** para `results-schema.md`, por ser contrato compartido.

## Continuación en la misma sesión: `spec-final/`

Ciro decidió seguir en esta sesión en lugar de pasar al prompt de relevo, así que ese prompt queda consumido por este mismo log.

- **Fase 1, propuestas.** Cinco subagentes, uno por archivo o par de archivos, investigaron los hallazgos de la revisión y escribieron propuestas sin editar el spec (`specs/comparison_experiment/reviews/2026-11-02-proposals/`).
- **Decisiones.** Ciro aprobó las 23 recomendaciones (`01-ciro-decisions.md`).
  - **Ítem 16, corregido después de aprobarlo:** los valores de LLaDA 1,771 / 1,073 no son medidos; los reporta `ref-main-idea`, sin re-medir.
  - **Ítem 7:** Ciro confirmó leerlo como α = 0,025 / (K − 1).
- **Fase 2.** Los mismos subagentes aplicaron las propuestas en `spec-final/`, y cada cambio quedó en el registro de revisión de `spec-final/deviation-log.md`.
- **Re-revisión.** Un revisor independiente dio "listo después de arreglos de texto". Se aplicaron todos.
- **Erratas** en `decisions/01`, `03` y `04`:
  - el par que compara Peng;
  - la adyacencia en DUS y SetCommit;
  - el origen de los tokens por palabra de LLaDA;
  - el valor de Math 42,2 de la Tabla 8 de LLaDA, que no se pudo confirmar.
- **Estimación de cómputo.** Otra sesión hizo [[2026-11-02-comparison-compute-estimate]]: 615 h centrales, con 6 corridas de la L4 de una muestra cada una. Choca con las 725–778 h de `spec-final` (constantes de `plan.py`, sin medir). Por decisión de Ciro no se toca ahora: lo habla con Juan.
- **Commits:** `473cd5a` (`spec-final/`) y el commit de cierre de esta continuación (Q3a.4 confirmado, log y prompt).

**Próximos pasos:**
1. Push de la rama.
2. Ciro publica en el #14 el comentario que taguea a Juan.
3. PR, porque `results-schema.md` es un contrato compartido.
4. Charla de cómputo y recortes con Juan.
