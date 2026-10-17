---
type: decision
status: accepted
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, models, environment, vendoring, gpu]
stage: both
supersedes: ""
related: ["[[2026-10-17-model-handling]]", "[[runbook-gpu-4090]]", "[[ADR-0002-repo-and-environment]]", "[[ADR-0008-model-set]]", "[[ADR-0004-research-before-doing]]", "[[ADR-0007-claims-and-evidence]]", "[[models-comparison]]", "[[open-questions]]"]
---

# ADR-0010: Manejo de modelos (vendoring, entorno, GPU remota)

> Las cuatro decisiones de abajo las tomó el team lead; este texto lo redactó un agente y ningún otro humano lo revisó. **El ADR no fija números de versión**: un ADR `accepted` no se edita ([[ADR-0007-claims-and-evidence]], AGENTS.md), y las versiones de transformers y torch todavía no se verificaron corriendo. Los números provisionales viven en la nota de investigación [[2026-10-17-model-handling]] (que sí se actualiza) y, cuando se verifiquen, en `pyproject.toml` y `uv.lock`. Si una de las decisiones cambia, se escribe un ADR nuevo.

## Contexto

[[ADR-0008-model-set]] (aún `proposed`) fija el conjunto de modelos y asume que cada uno se carga "por su propio camino" con `trust_remote_code`. Hace falta instrumentar el código de los modelos (confianzas, conteo de NFE, el primer token por bloque de Fast-dLLM v2 que sale fuera del planner), no ejecutar código remoto, y poder parchear problemas de Windows y de Turing. Además, los pins de transformers de los autores no coinciden entre sí y [[ADR-0002-repo-and-environment]] no resolvió torch ni transformers. Ese ADR describe la 4090 como parte de un flujo en Windows; la máquina real es un servidor compartido de la universidad al que se entra por SSH.

## Opciones consideradas

1. **Cargar cada modelo con `trust_remote_code=True` a la revisión fijada** (lo supuesto en ADR-0008). Menos mantenimiento; ejecuta código remoto, no se puede instrumentar sin copiarlo igual, y cada modelo trae sus pines.
2. **Vendorear el código de cada modelo** en el repo y cargar los pesos de HF con nuestra copia. Más mantenimiento (licencias, parches, integridad); permite instrumentar, no ejecuta código remoto y permite parchear.
3. **Un entorno por modelo** desde el principio. Evita conflictos de versiones; multiplica los entornos y los locks.
4. **Un solo entorno** (un transformers y un torch). Simple de operar; puede no alcanzar para todos.

## Decisión

1. **Vendorear el código de los modelos.** Se copian los archivos de modeling, configuración y generación de cada modelo a `src/dllm_planners/models/vendor/<model>/`, con su archivo de licencia y el origen (repo, commit de código y revisión de pesos de HF). Los pesos se cargan de HF con nuestra copia; en tiempo de ejecución no se usa `trust_remote_code`. Motivo: hay que instrumentar los modelos y no se quiere código remoto.
2. **Un solo entorno si se puede.** Un `transformers` y un `torch` fijados en un único `uv.lock` que sirvan a todos los modelos. Solo si los pines entran en conflicto de verdad se pasa a grupos de dependencias de uv por modelo.
3. **La RTX 4090 se usa por SSH** (servidor Ubuntu 24.04.5 compartido de la universidad). Las máquinas de desarrollo son Windows con GPU Turing (por ejemplo RTX 2060 de 6 GB, sin bf16).
4. **Defaults operativos:**
   - Un registry único `configs/models.yaml` con, por modelo: `hf_id`, revisión fijada (SHA), `mask_id`, loader, dtype por defecto y enlace a su nota de modelo.
   - `HF_HOME` por persona, definido en `.env` y fuera de OneDrive.
   - dtype automático (bf16 si el hardware lo soporta, si no fp16), registrado en el manifest de cada corrida; **nunca se comparan corridas con dtypes distintos**.
   - Cuantización solo para pruebas de humo, nunca para comparaciones.
   - Un `scripts/check_env.py` (a construir más adelante).

## Consecuencias

- Hay que mantener las copias: un `README` de vendor con origen, commit, sha256 upstream y parches locales; marcado visible de los archivos modificados; los hooks de formato (`ruff-format`, `end-of-file-fixer`, `trailing-whitespace`) y `ruff` deben excluir el directorio vendor para no alterar los bytes; tests que comprueben que la copia coincide con el upstream salvo los parches documentados. Detalle y propuestas en [[2026-10-17-model-handling]].
- Hay que respetar las licencias de lo que se copia (Apache-2.0: copia de la licencia, avisos de copyright, aviso de cambios en archivos modificados; MIT: aviso de copyright y de permiso). **La licencia del código de LLaDA no está confirmada** (el repo no trae LICENSE; el MIT declarado es de los pesos). Hasta que una persona lo resuelva, vendorear LLaDA es un riesgo abierto; ver [[open-questions]].
- "Sin `trust_remote_code`" incluye los tokenizers: Dream y SDAR traen clases de tokenizer propias que también hay que vendorear o reemplazar por una clase estándar. Pendiente.
- Cargar con una clase propia puede dejar claves de pesos sin cargar sin dar error si no se mira: el loader debe usar `output_loading_info=True` y fallar ante cualquier clave faltante o inesperada.
- Vendorear no evita los problemas del cargador de transformers (por ejemplo el segfault de LLaDA con transformers 5 o superior, issue #133 de LLaDA): el cargador sigue siendo el de la versión instalada.
- Las máquinas con Turing quedan para desarrollo y análisis cualitativo; los números que entran en comparaciones salen de la 4090 ([[ADR-0008-model-set]], regla de dtype).
- **Entorno por modelo:** en lo probado no hay conflicto entre LLaDA, Dream, Fast-dLLM v2, Qwen3-mdlm y LLaDA-MoE; SDAR es la excepción posible (necesita flash-attn o una copia parcheada) y es opcional. Ver la nota de investigación.
- Elegir la wheel CUDA de torch depende del driver del servidor, que no conocemos: el primer paso del runbook es mirar `nvidia-smi` ([[runbook-gpu-4090]]).
- Lanzar un job largo en la 4090 sigue requiriendo avisar antes, como pide AGENTS.md.

## Relación con otros ADR

- **Complementa [[ADR-0002-repo-and-environment]]** (que sigue `accepted` y no se edita): sus decisiones de `uv`, Python 3.11, SDPA y YAML plano siguen en pie; esta decisión aclara que la 4090 es remota por SSH y no una máquina de trabajo en Windows, y define cómo se resuelven torch y transformers.
- **Choca con las reglas 4 y 5 de [[ADR-0008-model-set]]** (cargar cada modelo con su `trust_remote_code` y fijar revisión "de pesos y de código" con ese mecanismo). ADR-0008 sigue `proposed`, así que **hay que editarlo antes de aceptarlo**: la regla 4 pasa a "cada modelo se carga con su clase vendoreada" y la regla 5 a "se fija la revisión de pesos de HF y el commit de código de origen de la copia". Lo demás de ADR-0008 (modelos, SHAs, dtype, no comparar cuantizado) no cambia.

## Pines propuestos (no son parte de la decisión)

Provisorio y sin verificar con pesos reales ni CUDA. Ver la tabla con confianza, qué falta correr y las alternativas en [[2026-10-17-model-handling]]. Resumen de la dirección: un `transformers` de la serie 4.x tardía con guarda `<5`, un `torch` de una versión que exista como wheel CUDA para Windows y para Linux en `cp311`, y SDAR fuera del conjunto compartido salvo que se mantenga una copia parcheada.

## Estado

`accepted`, 2026-10-17 (las cuatro decisiones; tomadas por el team lead). Los pines quedan `proposed` en la nota de investigación hasta verificarse corriendo.
