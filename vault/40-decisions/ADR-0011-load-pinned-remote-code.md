---
type: decision
status: accepted
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, models, vendoring, licenses]
stage: both
supersedes: "[[ADR-0010-model-handling]]"
related: ["[[ADR-0010-model-handling]]", "[[ADR-0008-model-set]]", "[[2026-10-17-model-handling]]", "[[fast-dllm-v2]]", "[[qwen3-0.6b-mdlm]]", "[[open-questions]]"]
---

# ADR-0011: Cargar el código de los modelos con `trust_remote_code` fijado a la revisión

> Un ADR `accepted` no se edita. Este ADR reemplaza **solo la regla de vendoring** de [[ADR-0010-model-handling]] (decisión 1). Las demás decisiones de ADR-0010 siguen vigentes, por eso ADR-0010 no pasa a `superseded`. La decisión la tomó el team lead; el texto lo redactó un agente y ningún otro humano lo revisó.

## Contexto

[[ADR-0010-model-handling]] decidió copiar el código de cada modelo al repo y no usar `trust_remote_code`. El costo es mantener las copias (licencias, integridad, parches) y, en el caso de LLaDA, un riesgo de licencia abierto. Nuestro harness usa su propio loop de decodificación y llama a `model(...).logits`, por lo que el `generate()` de los autores no se usa y la mayoría de los archivos de modeling no necesitan cambios.

## Opciones consideradas

1. **Vendorear todo** (ADR-0010). Permite instrumentar y parchear; mantenimiento alto y LLaDA bloqueado por licencia.
2. **Cargar con `trust_remote_code=True` fijado al SHA de la revisión, y vendorear solo lo que haya que parchear.** Sin copias que mantener; se ejecuta código remoto, pero inmutable porque el SHA está fijado.

## Decisión

1. **Por defecto**, cada modelo se carga con `trust_remote_code=True` **fijado al SHA de revisión** del registry (`configs/models.yaml`). El código de los autores se usa tal cual, sin copias.
2. **Se vendorea un modelo** en `src/dllm_planners/models/vendor/<model>/` **solo cuando haya que parchearlo** (por ejemplo, el primer token por bloque de Fast-dLLM v2, o arreglos para Windows y Turing). La copia conserva su licencia (los candidatos son Apache-2.0 o MIT; los pesos de LLaDA están etiquetados MIT en su repo de HF; es lectura de etiquetas, no asesoramiento legal).
3. Usar y descargar pesos open-source no requiere un paso de licencia adicional.
4. Todo lo demás de ADR-0010 se mantiene: un solo entorno, registry único, reglas de dtype, 4090 por SSH más adelante.

## Consecuencias

- Se ejecuta código de los repos de HF en nuestra máquina; mitigación: el SHA fijado hace que el código no cambie sin un cambio en el registry. Revisar el diff de modeling al cambiar un SHA.
- **LLaDA deja de estar bloqueado por licencia**: se carga por código remoto fijado y no se copia código al repo. Si algún día hay que parchearlo, vendorearlo vuelve a plantear la pregunta de licencia.
- Los tokenizers propios (Dream, SDAR) también se cargan por código remoto fijado.
- Siguen pendientes las verificaciones de ADR-0010: claves de pesos sin cargar (`output_loading_info=True`) y paridad numérica `[hipótesis]`.
- Qué refutaría la decisión: que casi todos los modelos terminen necesitando parches (entonces vendorear por defecto sería más simple).

## Estado

`accepted`, 2026-10-17 (team lead). Reemplaza parcialmente a [[ADR-0010-model-handling]] (solo la regla de vendoring).
