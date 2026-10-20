---
type: log
status: draft
created: 2026-10-19
updated: 2026-10-19
author: ciro
written_by: claude-code
tags: [log, fast-dllm-v2, dtype, threshold]
stage: 1
branch: "cv/feat-local-env"
prompt: ""
related: ["[[fast-dllm-v2]]", "[[open-questions]]", "[[H-001-co-reveal-broken-words]]", "[[count-rule]]", "[[nfe]]"]
---

# 2026-10-19 Primeras corridas de Fast-dLLM v2 1.5B (threshold y dtype)

> Conclusiones sin revisión humana. Las corridas las hizo Ciro a mano en su PC; el texto de esta nota lo redactó un agente a partir de lo que Ciro reportó. Nada de esto alimenta decisiones ni el paper todavía.

## Objetivo de la sesión

Primeras observaciones manuales de [[fast-dllm-v2]] 1.5B en la RTX 2060: si responde en español, cómo cambia el comportamiento con `threshold` y si fp16 (el único dtype nativo en Turing) degrada la salida respecto de bf16.

## Setup

- Hardware: RTX 2060 6 GB (Turing, compute 7.5, sin bf16 nativo), Windows, torch 2.9.1+cu128, transformers 4.57.6.
- Modelo: `Efficient-Large-Model/Fast_dLLM_v2_1.5B` @ `25093b6f63300adfd57f72145083c8a528fe4f16`, `generate()` oficial de su `modeling.py`. Greedy (`temperature=0`), `block_size=32`, `small_block_size=8`, `use_block_cache=False`, `max_new_tokens=256`, chat template aplicado.
- Prompt en español: "¿Por qué el cielo es azul? Respondeme en español". Prompt en inglés (solo primera corrida): "how can i create a plot with matplotlib of a sinusoidal ecuation".
- Scripts: descartables, fuera del repo, sin commitear. Uno de generación y uno de diagnóstico que envuelve `model.forward` para contar forwards (NFE) y la cantidad de máscaras en el input de cada forward. "Tokens revelados por forward" = caída de la cantidad de máscaras entre forwards consecutivos; el histograma es aproximado.
- n = 1 prompt por idioma, una sola corrida por celda, decoding greedy.

## Resultados

### Primera corrida (fp16, threshold 0.9)

- Español: 95 tokens en 4.49 s, pico de VRAM 2.92 GiB. [medido: corrida manual 2026-10-19, n=1]
- Inglés: 256 tokens (tope) en 7.04 s, 2.92 GiB; respuesta fluida con código correcto, con una inconsistencia menor (llama `sin(x)` al coseno). [medido: corrida manual 2026-10-19, n=1]

### Diagnóstico (prompt en español)

NFE/tok = NFE total / tokens nuevos (calculado a partir de esas dos columnas). "Sin máscara" = forwards cuyo input ya no tenía máscaras. Histograma = {tokens revelados en un forward: cantidad de forwards}.

| dtype | threshold | NFE total | Forwards sin máscara | Histograma | Tokens nuevos | NFE/tok | Texto vs th=1.0 |
|-------|-----------|-----------|----------------------|------------|---------------|---------|-----------------|
| fp16 | 1.0 | 96 | 3 | {1: 90} | 95 | 1.01 | (base) |
| fp16 | 0.9 | 93 | 3 | {1: 85, 2: 1, 3: 1} | 95 | 0.98 | idéntico |
| fp16 | 0.7 | 141 | 5 | {1: 116, 2: 12, 3: 2, 4: 1} | 159 | 0.89 | distinto |
| fp16 | 0.5 | 115 | 5 | {1: 75, 2: 26, 3: 4} | 149 | 0.77 | distinto |
| bf16 | 1.0 | 186 | 6 | {1: 174} | 185 | 1.01 | (base) |
| bf16 | 0.9 | 168 | 6 | {1: 144, 2: 10, 3: 2} | 181 | 0.93 | distinto |
| bf16 | 0.7 | 122 | 5 | {1: 98, 2: 11, 3: 3} | 139 | 0.88 | distinto |
| bf16 | 0.5 | 127 | 6 | {1: 84, 2: 25, 3: 5, 4: 1} | 167 | 0.76 | distinto |

Todo [medido: diagnóstico manual 2026-10-19, n=1 prompt, greedy]. bf16 corrió emulado en Turing; la velocidad no se midió. "Distinto" se compara contra th=1.0 del mismo dtype.

### Extractos (primeros ~300 caracteres, textuales)

- fp16 th=1.0 (= th=0.9): "El cielo es azul porque de la absorción de rayos de ultraviolet en la atmósfera. La luz azazul se divide en los colores cuando se reflectedce en el cielo. Los rayos de ultraviolet se absorben por la atmósfera, lo que les permite a los rayos de azazul a refarse y versearse en el cielo. Por lo, el cie"
- fp16 th=0.7: "El cielo es azul porque de la absorción de de partículas de rayos en el atmosfera. El principito azul de la luz es absorbido por los partículas de rayos azavioleta, lo que les da el color azul al el cielo. Sin embargo, en la parte superior de la atmfera, hay más cantidad de partículas de rayos rojos"
- fp16 th=0.5: "El color azaz del ci cielo es un misterioso y complejo que se ha investigado por muchos años. Se cree una una de las principales explicaciones es que la color azul se originido a la absorción de rayos az en el atmósfer. El cielo está llenado de partícul de polvo y nubes, que absoracen y refuerzan lo"
- bf16 th=1.0: "El cielo es azul debido a la absorción de rayos azules en la atmósfera. La tierra está envada en vapor de agua, que absorce los rayos azules de la luz solar. Esto les da un color azul al cielo. Sin embargo, en la parte superior de la atmósfera, el vapor de agua se disa, lo que le da un cielo más ama"
- bf16 th=0.9: mismos primeros 300 caracteres que bf16 th=1.0 (el texto completo difiere).
- bf16 th=0.7: "El color del cielo es azul debido a la absorción de de partícul en la atmósfera. En principled, la luz solar se divide en los colores cuando pasa a la atmósfera. Sin embargo, la absorción del azul por las partícul en el cielo la hacea más visible que los colores. Por ejemplo,, el azul se apcece en e"
- bf16 th=0.5: "El color del cielo es azul debido a la absorción de de partícul en el atmósfer. En la parte superior del el atmósfer, hay una cantidad de partículas de vapor de nubes y polvo en el espacio. Estas partículas absorben la luz (azul y violet) de la sun, lo que en el cielo se ve como azazul. Sin embargo,"

## Corrida descartada

Una corrida pensada como bf16 corrió en fp16 porque el script de scratch ignoraba el argumento de dtype (imprimió `dtype=float16`, reprodujo el texto fp16, 95 tokens en 4.24 s). Se descarta como evidencia de bf16; el script se corrigió. Las filas bf16 de la tabla son posteriores a la corrección.

## Interpretación

- Cambiar `threshold` cambia el comportamiento. En fp16 con 0.9 casi no hubo co-reveal (2 pasos multi-token), lo que explica el texto idéntico y el tiempo parecido a th=1.0. [medido: diagnóstico manual, n=1]
- El NFE total no es comparable entre corridas con distinto largo de salida: fp16 th=0.7 tuvo más NFE que th=1.0 porque generó 159 tokens contra 95. Por eso se reporta NFE/tok (ver [[nfe]]). [medido: ídem]
- [hipótesis] fp16 degrada la calidad de este modelo respecto de bf16. A th=1.0, sin reveal paralelo, fp16 muestra "azazul", "reflectedce", "ultraviolet"; bf16 es mucho más limpio pero aún tiene "envada", "absorce", "disa". n = 1 prompt: hacen falta más prompts y una métrica cuantitativa. Si se confirma, fp16 en Turing no es un proxy fiel de bf16 en la 4090 y las mediciones de calidad deben ser bf16. La conclusión previa "el modelo chico no sabe español" fue prematura: parte era fp16. Lo refutaría que, sobre más prompts, una métrica de calidad no distinga fp16 de bf16.
- [hipótesis] Con threshold más bajo hay más reveals multi-token y más palabras rotas: truncaciones ("partícul", "atmósfer"), duplicaciones ("de de", "del el", "una una") y reaparece "azazul". Es consistente con la pregunta del proyecto (piezas de una misma palabra reveladas en el mismo paso de forma inconsistente, ver [[count-rule]]), pero todavía no es atribuible: un threshold más bajo también compromete tokens sueltos menos confiables. Atribuir requiere telemetría por token (en qué paso se reveló cada token, con cuáles otros, y si eran piezas de la misma palabra). Es un requisito para el esquema de trace del harness. Ver [[H-001-co-reveal-broken-words]].
- [no verificado] Que bf16 emulado en Turing sea numéricamente equivalente a bf16 nativo de la 4090: no se comparó.
- Límites: greedy, un prompt, salidas truncadas a 256 tokens nuevos, histograma aproximado.

## Archivos y ramas tocados

- Rama: `cv/feat-local-env`.
- Commits: este log, [[open-questions]], [[H-001-co-reveal-broken-words]] y una línea en [[fast-dllm-v2]] (§8, dtype).
- PR: ninguno todavía.
- Nota: `configs/models.yaml` tiene `default_dtype: auto` para este modelo (bf16 si la GPU lo soporta, si no fp16); en la 2060 resuelve a fp16. No se tocó (solo documentación).

## Problemas / bloqueos

- Los scripts de scratch no están en el repo y no hubo manifest: las corridas no son reproducibles desde un commit. Son observaciones manuales, no un experimento de `30-experiments/`.

## Pendiente

- Medir la velocidad de bf16 (emulado) en la 2060.
- Repetir con más prompts (español e inglés) y una métrica cuantitativa de calidad.
- Telemetría por token desde el harness (paso de reveal, co-reveals, pertenencia a la misma palabra).
- Revisión humana de las interpretaciones.

## Actualización 2026-10-19: velocidad bf16 en la 2060

`[medido]` Generación con threshold=1.0, mismo prompt, script corregido (imprime `dtype=torch.bfloat16`):

| dtype | tokens | tiempo | s/token | NFE (del diagnóstico) | s/forward aprox. |
|---|---|---|---|---|---|
| fp16 | 95 | 4.24 s | 0.045 | 96 | 0.044 |
| bf16 (emulado, Turing) | 185 | 20.35 s | 0.110 | 186 | 0.109 |

- bf16 es ~2.5× más lento por forward que fp16 en la 2060 `[medido]`, n=1, sin warmup separado (el primer forward incluye overhead de inicialización, así que el ratio es aproximado).
- El texto bf16 coincide con el del diagnóstico bf16: con temperature=0 la salida es reproducible entre corridas `[medido]`.
- Pico de VRAM igual en ambos dtypes (2.92 GiB) `[medido]`.
- Aun en bf16 el contenido es físicamente incorrecto (atribuye el color a "absorción de rayos azules", no a dispersión de Rayleigh, e inventa variaciones por estación) `[medido]` sobre esta salida. La calidad en español mejora con bf16 pero el conocimiento del 1.5B sigue siendo débil `[hipótesis]`.
