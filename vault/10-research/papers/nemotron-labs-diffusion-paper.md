---
type: paper
status: draft
created: 2026-11-25
updated: 2026-11-25
author: ciro
written_by: claude-code
tags: [paper, nemotron, block-diffusion, self-speculation, ar-diffusion]
stage: both
source: "https://arxiv.org/abs/2607.05722"
arxiv_id: "2607.05722v1"
verified_against_pdf: false
related: ["[[2026-11-25-nemotron-next-steps]]", "[[2026-11-02-comparison-models]]", "[[fast-dllm-v2-paper]]"]
---

# Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding

> Borrador del subagente `paper-researcher` (2026-11-25), recortado. Leyó el texto completo extraído con pymupdf (21 páginas). Lo marcado [verificado] lo cotejó Claude Code en ese texto. Las tablas son texto aplanado, así que las columnas se asignaron por coherencia con la prosa y no mirando la página. Las figuras no se leyeron. Sin revisión humana.

## Referencia

Fu et al. (NVIDIA), arXiv 2607.05722 v1, 7 de julio de 2026, la única versión. Pesos en HF: 3B, 8B y 14B, en versiones base, instruct y VLM. PDF local: `literature/pdfs/2607.05722-nemotron-labs-diffusion.pdf`.

## Lo que importa para el proyecto

**Un modelo, tres modos sobre los mismos pesos** (§3):
- **AR.**
- **Difusión por bloques.** Usa el umbral de confianza de Fast-dLLM v1 [16]. La caché KV se refresca al cerrar cada bloque.
- **Auto-especulación.** La difusión escribe un borrador, el modo AR lo verifica y se acepta el prefijo más largo que coincide más un token. Las variantes lineal y cuadrática están en §3.3–3.4.

**Partida y receta** [verificado]:
- Parte de la base de Ministral3-8B (§2.3). Para la familia, §5.1 dice «we start from the pretrained Ministral3 [21] base models», sin nombrar la base del 3B.
- Etapa 1: 1 T tokens solo AR. Etapa 2: 300 B tokens de AR más difusión, con α = 0,3, sobre «the pretraining dataset in [22]».
- SFT de 45 B tokens de «the SFT dataset of [24]», con la misma pérdida conjunta (§5.1–5.2), en 256 H100.
- [22] es Nemotron Nano 2 (arXiv 2508.14444) y [24] es Nemotron 3 Super (arXiv 2604.12374) [verificado en la bibliografía].

**Objetivo** [verificado]:
- L = L_AR + α·L_diff (Ec. 3).
- Atención dual-stream: la vista ruidosa es bidireccional dentro del bloque y causal entre bloques; la vista limpia es estrictamente causal (§2.2).
- En la ablación (Tabla 1, 25 B tokens), la pérdida AR es la mejora individual más grande del modo difusión (+7,48) y el entrenamiento en dos etapas suma +5,74 (§2.3).

**Idiomas:**
- El paper no dice nada sobre los idiomas de los datos, ni sobre el tokenizer [verificado: búsqueda de «Spanish», «multilingual», «tokeniz» en el texto].
- Sus fuentes sí tienen español. El pretraining de Nano 2 cubre 15 idiomas e incluye GSM8K traducido. El SFT de Super traduce a 6 idiomas [verificado en el HTML de arXiv de 2508.14444 y 2604.12374]. Qué subconjunto usó Nemotron-Labs-Diffusion no está dicho.

**Control con los mismos datos** (Tabla 3, §2.4) [verificado]:
- Es el 8B entrenado con y sin la pérdida de difusión, con los mismos tokens, evaluado en modo AR.
- El promedio AR se mantiene: +0,14 en el base y +0,43 en el instruct.
- En el instruct, IFEval cae 3,01 y HumanEval 2,44. Ese modelo «AR only» no está liberado.

**Resultados (reportados por NVIDIA, no reproducidos)** [verificado en las Tablas 5 y 7]:
- 8B instruct, promedio de 10 tareas: modo AR 63,61 y difusión 63,18, con 2,57 tokens por forward. IFEval 68,65 contra 68,32.
- 3B instruct: modo AR 55,50 y difusión 52,90, con 1,91 tokens por forward. IFEval 69,39 contra 68,93; GSM8K 87,87 contra 88,40.
- 14B: modo AR 67,46 y difusión 66,51, con 2,74 tokens por forward.
- El umbral y el bloque de esas tablas no están declarados. El único τ explícito es 0,9, en el VLM (Tabla 9).
- No hay MGSM ni benchmarks en español.

**Margen para planners (Tabla 4, §4.2):**
- El techo oráculo (SOL), con bloque 32, es 7,60 en promedio y 11,26 en la categoría «multilingual» de SPEED-Bench, que no dice qué idiomas incluye.
- El umbral de confianza llega a alrededor de 3 tokens por forward con accuracy comparable. El paper dice que hay «substantial headroom for better-designed samplers».
- El sampler entrenado (App. A) mueve la frontera: «1.3x TPF» o «+10.6% accuracy». Viene de una figura y no está verificado.

**Cómputo:**
- Mide TPF (tokens por forward).
- No dice si el forward de refresco de la caché al cerrar el bloque entra en el TPF de la Tabla 5.
- La auto-especulación lineal hace 2 forwards por ciclo. Es ambiguo si el 5,99 de la Tabla 5 ya divide por dos. No verificado.

**LoRA del borrador de auto-especulación** (§3.3, Tabla 6) [verificado por Claude Code el 2026-12-01 en el texto extraído y en el repo de HF]:
- **Configuración.** LoRA solo en `o_proj`, con rango 128 y α = 512. Está prendido en el borrador bidireccional y apagado en el prefill y la verificación causales, «leaving the AR pathway unchanged».
- **Pérdida.** LK-hybrid más CE contra el modo AR congelado (temperatura 3, top-200), sobre el prefijo aceptado más la primera posición rechazada.
- **Efecto.** +14,4 % de TPF en el 3B, +32,5 % en el 8B y +27,6 % en el 14B, en auto-especulación lineal.
- **Lo publicado.** El adapter está en el repo de HF (`linear_spec_lora/`); el código de entrenamiento no.
- **Lo que no dice el paper.** No da los datos ni los pasos del entrenamiento del LoRA.

Es la plantilla de la pérdida alineada con PARD de [[2026-12-01-nemotron-spanish-finetune-design]].

## Relación con Fast-dLLM v2

- Lo cita como trabajo previo de conversión AR → bloques ([13], §7), con autores en común.
- No lo compara en ninguna tabla.
- Las diferencias de receta están en [[2026-11-25-nemotron-next-steps]] §3.

## Verificación

- [x] Mecanismo y receta (§2, §3, §5), sobre el texto extraído.
- [~] Números de las Tablas 3, 5 y 7: texto aplanado, columnas asignadas por coherencia.
- [ ] Figuras 1, 7, 8 y 9.
- [x] Ausencia de idiomas y de tokenizer en el texto.

Verificó: Claude Code, 2026-11-25. Sin revisión humana.
