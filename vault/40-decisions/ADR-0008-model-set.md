---
type: decision
status: proposed
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, models, hardware, evaluation]
stage: both
supersedes: ""
related: ["[[models-comparison]]", "[[fast-dllm-v2]]", "[[qwen3-0.6b-mdlm]]", "[[llada-8b]]", "[[dream-7b]]", "[[llada-moe-7b-a1b]]", "[[sdar]]", "[[fast-dllm-v1]]", "[[ADR-0001-planner-naming]]", "[[ADR-0002-repo-and-environment]]", "[[ADR-0006-vault-structure]]", "[[ADR-0007-claims-and-evidence]]", "[[ADR-0010-model-handling]]", "[[2026-10-17-model-handling]]", "[[open-questions]]"]
---

# ADR-0008: Conjunto de modelos

> **Propuesto, pendiente de revisión del equipo.** Lo redactó un agente a partir de seis notas de modelo que tampoco revisó ningún humano. No hay mediciones propias: toda cifra es `[fuente]` de esas notas, `[reportado]` por los autores o `[hipótesis]`. No es una decisión hasta que el equipo la acepte.

## Contexto

La Etapa 1 observa cómo revelan tokens los dLLMs en español frente a inglés y la Etapa 2 compara planners a cómputo real igualado ([[project-overview]]). Hace falta fijar qué modelos se usan, para qué, y bajo qué reglas se comparan planners. Las restricciones del proyecto: una sola RTX 4090 de 24 GB compartida por cuatro personas, GPU locales de desarrollo chicas (por ejemplo una RTX 2060 de 6 GB, arquitectura Turing, sin bf16 nativo) y solo inferencia.

Lo que dicen las notas de modelo ([[models-comparison]]) y condiciona la decisión:

- Solo [[fast-dllm-v2]] 1.5B y [[qwen3-0.6b-mdlm]] entran de forma plausible en 6 GB; los modelos de 7B-8B solo entran sin cuantizar en la 4090. `[hipótesis]` (aritmética sobre pesos, nada medido).
- Ningún modelo del set reporta datos ni benchmarks en español; la habilidad en español es desconocida en los seis `[fuente]`.
- Cada modelo trae su propio planner incorporado, y los defaults no coinciden entre sí (threshold, `top-k`, aleatorio) `[fuente]`.
- Los pins de transformers de los autores no coinciden entre modelos `[fuente]`.
- [[sdar]] exige flash-attn en su ruta HF (Ampere o superior) `[fuente]`; [[llada-moe-7b-a1b]] tiene tokenizer propio y su ruta rápida exige vLLM `[fuente]`.

## Opciones consideradas

1. **Solo LLaDA-8B y Dream-7B** (los dos de [[ref-extension-fastdllm]]). Simple, pero sin ningún modelo que corra en las GPU de desarrollo: todo el debug del harness caería sobre la 4090 compartida.
2. **LLaDA-8B, Dream-7B y Fast-dLLM v2 (1.5B y 7B), más un proxy full-diffusion chico, y dos opcionales.** Cubre los dos paradigmas (full y block diffusion), da proxies chicos para desarrollar en 6 GB y deja dos modelos opcionales para chequear que el ranking de planners no depende de un solo modelo. Costo: más entornos y más notas que mantener.
3. **Sumar todo lo que existe** (LLaDA 1.5, variantes TD, SDAR 8B y 30B, etc.). Más cobertura, sin capacidad de GPU ni de revisión para sostenerlo.

## Decisión (propuesta)

Opción 2.

**Modelos de desarrollo (proxies chicos)**

- **Fast-dLLM v2 1.5B**, proxy principal en régimen de bloques (threshold, ventana de 8, cache exacto entre bloques). Contraparte grande: Fast-dLLM v2 7B, con el mismo código, tokenizer y `generate()`; que lo aprendido con el chico se traslade al grande es `[hipótesis]`.
- **Qwen3-0.6B-mdlm**, proxy de debug de la mecánica full-diffusion (máscara bidireccional, commit irreversible, ventana de largo fijo, trazas de revelado). No representa la calidad de los grandes. Comparte vocabulario con [[dream-7b]] y no con [[llada-8b]] `[fuente]`.

**Modelos grandes (4090)**

- **Fast-dLLM v2 7B**, **LLaDA-8B-Instruct** y **Dream-7B-Instruct**.
- **Opcional: LLaDA-MoE-7B-A1B-Instruct**, para ver si un efecto de agrupamiento por palabra aparece con otro tokenizer y con MoE. Solo en la 4090; no hay proxy chico; la ruta de HF no tiene cache y la rápida (dInfer) necesita vLLM.
- **Opcional: SDAR (1.7B / 4B-Chat)**, chequeo de robustez del ranking en una segunda receta de block diffusion. Solo Ampere o superior por flash-attn (o con una copia parcheada del modelo, versionada con su hash); prioridad baja.

**Reglas**

1. **Comparaciones de planners solo sin cuantizar.** En la 4090: bf16, o fp16 usado de forma consistente. Nunca dtypes mezclados entre las corridas que se comparan (el dtype va al manifest de cada run).
2. **Las GPU locales Turing corren fp16 y se usan solo para desarrollo y análisis cualitativo**, nunca para números que entran en una comparación. Que fp16 sea estable en cada modelo no está verificado `[no verificado]`.
3. **Lo transferible entre modelos y entre GPU es el ranking de planners, no los speedups absolutos.** Los tokens por segundo y el NFE absolutos dependen del modelo, del cache, del dtype y de la GPU; solo se comparan planners dentro de un mismo modelo, dtype y GPU. Si el ranking se sostiene en otro modelo es una pregunta empírica de la Etapa 2.
4. **Cada modelo se carga con su clase vendoreada** en `src/dllm_planners/models/vendor/<model>/` (ver [[ADR-0010-model-handling]]): los pesos vienen de HF y el código es nuestra copia, **sin `trust_remote_code` en tiempo de ejecución**. Nunca por un loader genérico, y el planner se evalúa en un loop propio que cuenta NFE (AGENTS.md), no en el `generate` incorporado.
5. **Fijar la revisión de los pesos de HF y el commit de código de origen de la copia vendoreada**: la primera en `from_pretrained(..., revision=...)`, el segundo en el `README` de vendor; ambos, junto con el sha256 de los archivos, en el manifest de cada run.
6. **LLaDA: la licencia del código no está confirmada, así que vendorearlo queda bloqueado.** Los pesos son MIT, pero `ML-GSAI/LLaDA` no tiene archivo LICENSE y los `.py` no traen encabezado de licencia `[fuente: README de LLaDA, sección LICENSE, y API de GitHub, según [[2026-10-17-model-handling]], sin cotejar]`. Hasta que una persona obtenga o aclare una licencia con los autores (pregunta en [[open-questions]]), no se copia código de LLaDA al repo.
7. **SDAR es el único modelo que no entra en el entorno compartido**: exige flash-attn (import duro, Ampere o superior) o una copia parcheada cuya equivalencia numérica no está verificada `[hipótesis]` ([[2026-10-17-model-handling]]). Los demás modelos del set comparten un solo entorno (pins provisionales en esa nota).

**Revisiones fijadas** (SHA de la API de HF al 2026-10-17, tomados de las notas; el modelo que no está en uso se marca)

| Modelo | HF id | SHA |
|---|---|---|
| Fast-dLLM v2 1.5B | `Efficient-Large-Model/Fast_dLLM_v2_1.5B` | `25093b6f63300adfd57f72145083c8a528fe4f16` |
| Fast-dLLM v2 7B | `Efficient-Large-Model/Fast_dLLM_v2_7B` | `0661abf5f9f0ee338970d091052a26c8efa51974` |
| Qwen3-0.6B-mdlm | `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1` | `c8d24a3f4adaeef46881b450e1bf7d1005203bd7` |
| LLaDA-8B Instruct | `GSAI-ML/LLaDA-8B-Instruct` | `08b83a6feb34df1a6011b80c3c00c7563e963b07` |
| LLaDA-8B Base (no se usa por defecto) | `GSAI-ML/LLaDA-8B-Base` | `0f2787f2d87eac5eed8a087d5ecd24277e6255b2` |
| Dream Instruct | `Dream-org/Dream-v0-Instruct-7B` | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` |
| Dream Base (no se usa por defecto) | `Dream-org/Dream-v0-Base-7B` | `6572adb5535263e4d1a337b56942ba48b6dee2a9` |
| LLaDA-MoE Instruct (opcional) | `inclusionAI/LLaDA-MoE-7B-A1B-Instruct` | `783d3467f108d28ac0a78d3e41af16ab05cabd8d` |
| SDAR 1.7B-Chat (opcional) | `JetLM/SDAR-1.7B-Chat` | `14fcc4b796f05b9a11aa565b2353199af757d079` |
| SDAR 4B-Chat (opcional; el `main` es el archivo de entrenamiento, ver [[sdar]]) | `JetLM/SDAR-4B-Chat` | `56bca3c8d927410589a86e7996ee281b6764fa37` |

Otras variantes que existen y no se usan: Qwen3-0.6B-bd3lm (`60f77bba67ba94231c16f5fb29bc66c500b038f1`), LLaDA-MoE Base (`daccaf1ccbf263a427bc9ac2a23b0b004fb275bf`) y Instruct-TD (`b38560399ec5580e2f0bd275ae10cfdaa880be18`; se espera, sin verificar, que cambie la calibración de la confianza).

Commits de código leídos: `NVlabs/Fast-dLLM` `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b` (v1 y v2); `ML-GSAI/LLaDA` `9182493720ed723ef8031210d85959364e51cbe0`; `HKUNLP/Dream` `31f94a60d187e3fd481fee3bbc2c732eb94a879c`; `ZHZisZZ/dllm` `ca176752fbceec49c6b4777a2c18ae88e4eb10ed`; `JetAstra/SDAR` `4c2749ba103448f45520e8411533710a1e66574d`; `inclusionAI/dInfer` `1ffeb961cd258bede74fcf5ca8a416ae6d57b18f`.

## Consecuencias

- El debug del harness corre en las GPU locales con los dos proxies chicos y la 4090 queda para corridas que cuentan. Que la mecánica del proxy sea representativa de los grandes es `[hipótesis]`.
- Los pins de transformers de los autores van de 4.38.2 a 4.57.0 y no coinciden (ver [[models-comparison]]). [[ADR-0010-model-handling]] decide un solo entorno si se puede; en lo probado solo SDAR queda afuera (regla 7). Los pins concretos siguen sin verificar ([[open-questions]]).
- Español: ningún modelo del set tiene evidencia de habilidad en español, así que antes de sacar conclusiones de Etapa 1 hay que verificar con generaciones que cada modelo responde en español (pendiente en [[open-questions]]).
- Hay que decidir y documentar cómo tratar el primer token de cada bloque de Fast-dLLM v2 (sale fuera del planner), cómo segmentar palabras con offsets de caracteres, y cómo contar NFE con el forward de commit; todo en [[open-questions]].
- Esta decisión agrega la subcarpeta `10-research/models/` a la estructura de [[ADR-0006-vault-structure]] sin reemplazarlo; el ADR-0006 sigue `accepted` y no se edita.
- Qué refutaría la propuesta: que fp16 en Turing no sea estable en el proxy principal (el debug local pasaría a CPU o a la 4090), que el ranking de planners no se traslade del proxy al modelo grande, o que algún modelo grande no corra con el entorno compartido.

## Estado

`proposed`, 2026-10-17. Pendiente de revisión del equipo; hasta entonces las notas de modelo y este ADR son borradores no revisados por un humano.
