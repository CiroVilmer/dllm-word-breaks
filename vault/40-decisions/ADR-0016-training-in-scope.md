---
type: decision
status: proposed
created: 2026-12-01
updated: 2026-12-01
author: ciro
written_by: claude-code
tags: [adr, scope, training, lora, nemotron, dependencies]
stage: 2
supersedes: ""
related: ["[[2026-12-01-nemotron-spanish-finetune-design]]", "[[2026-12-01-nemotron-spanish-finetune-research]]", "[[project-overview]]", "[[ADR-0004-research-before-doing]]", "[[ADR-0007-claims-and-evidence]]"]
---

# ADR-0016: El proyecto suma entrenamiento con LoRA (fine-tuning de Nemotron-Labs-Diffusion-3B)

> Un ADR `accepted` no se edita. Si cambia la decisión, se crea un ADR nuevo con `supersedes` y el viejo pasa a `superseded`.

## Contexto

Hasta ahora el proyecto fue solo inferencia: [[project-overview]], sección Hardware, dice «Solo inferencia, sin entrenamiento». Los experimentos 1 y 2 dejaron dos resultados:

- En Fast-dLLM v2, el déficit del español viene del modelo y no del planner.
- En Nemotron-Labs-Diffusion-3B, la difusión rinde como su modo AR en todos los idiomas, y la brecha que queda en español es de velocidad.

`[medido: checkpoint 4; checkpoints 1 y 2 de Nemotron; sin revisión humana]`

El experimento de cierre propuesto entrena el modelo: [[2026-12-01-nemotron-spanish-finetune-design]], auto-destilación en español con dos pérdidas. Eso cambia el alcance para todo el equipo:
- código de entrenamiento en el repo;
- una dependencia nueva (`peft`);
- GPUs nuevas: las de la facultad, además de la L4 de GCP y la 4090;
- adapters que el harness tiene que saber cargar.

## Opciones consideradas

1. **Seguir solo con inferencia.** El cierre sería un planner nuevo o más idiomas con Fast-dLLM v2.
   - A favor: no cambia nada del repo.
   - En contra: no puede responder si entrenar para el planner en un idioma mejora la velocidad. Esa es la pregunta que dejaron abiertos el issue #27 y los checkpoints de Nemotron.
2. **Entrenamiento acotado a LoRA sobre modelos que ya medimos**, con la evaluación en el harness de siempre.
   - A favor: entra en 24 GB, cuesta pocas horas de GPU y reutiliza toda la evaluación.
   - En contra: suma código y una dependencia que hay que mantener.
3. **Fine-tuning completo o preentrenamiento continuado.**
   - En contra: no entra en una GPU de 24 GB `[hipótesis: aritmética de memoria en [[2026-12-01-nemotron-spanish-finetune-research]] §4]`, y el costo supera el presupuesto.

## Decisión

Opción 2 (Ciro, 2026-12-01).

- **Qué se entrena:** solo adapters LoRA, con `peft`, sobre modelos del registro. Los pesos base no se modifican ni se suben al repo. Los adapters, como los pesos, no se commitean.
- **Dónde:** el entrenamiento puede correr en la L4, en la 4090 o en las GPUs de la facultad. La evaluación que va a resultados corre en la L4, como hasta ahora.
- **Manifest:** cada entrenamiento y cada generación de datos escribe uno, igual que una corrida: SHA de git, hashes de los datos, semilla, config, versiones y máquina.
- **Carga en el harness:** por un campo `adapter` del registro de modelos, con la ruta, el sha256 y el alcance. Es un cambio de un contrato compartido, así que va por PR.
- **Se mantienen las reglas de siempre:**
  - research-first ([[ADR-0004-research-before-doing]]);
  - etiquetas de evidencia ([[ADR-0007-claims-and-evidence]]);
  - pedir OK antes de jobs largos de GPU y de descargas de más de 2 GB.

## Consecuencias

- [[project-overview]] y `ARCHITECTURE.md` tienen que decir que el proyecto también entrena adapters LoRA.
- `peft` entra en `uv.lock`. Si el entrenamiento necesita otra versión de transformers, se usa un entorno aparte solo para entrenar, y la evaluación sigue en el entorno del repo.
- Un número que sale de un modelo con adapter se reporta con el hash del adapter y el paso del checkpoint.
- Queda pendiente: con qué GPUs de la facultad se entrena y cómo se accede.

## Estado

`proposed`, 2026-12-01. Ciro aprobó escribirlo durante el diseño del fine-tuning; falta la revisión del equipo.
