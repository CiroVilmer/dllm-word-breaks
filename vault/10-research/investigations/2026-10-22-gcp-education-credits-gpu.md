---
type: research
status: draft
created: 2026-10-22
updated: 2026-10-22
author: ciro
written_by: claude-code
tags: [research, compute, gpu, cloud, budget, gcp]
stage: both
related: ["[[2026-10-17-cloud-gpu-options]]", "[[models-comparison]]", "[[runbook-gpu-4090]]", "[[open-questions]]", "[[ADR-0010-model-handling]]", "[[runbook-gcp-l4]]"]
---

# Créditos educativos de Google Cloud para GPUs en Compute Engine

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Sin revisión humana: no debe alimentar decisiones ni el paper antes de esa revisión ([[ADR-0007-claims-and-evidence]]). Completa la fila "Hyperscalers" de [[2026-10-17-cloud-gpu-options]], que no relevó GCP.

## Pregunta

¿Podemos usar los créditos educativos de Google Cloud de la materia (50 USD por persona, 4 cuentas = 200 USD) para alquilar GPUs en Compute Engine y correr nuestro harness con un modelo grande (7-8B en bf16), tanto para probar como para benchmarks de comparación de planners? ¿Cómo funciona el sistema y cómo cobra?

## Cómo leer esta nota

- Todo se consultó el **2026-10-22** con búsquedas web y lecturas de páginas resumidas por una herramienta. **Nadie abrió una cuenta, canjeó un cupón ni pidió cuota.** No hay ningún `[medido]`.
- Las tablas de precios de las páginas oficiales de Google cargan por JavaScript y no se pudieron leer; los precios vienen de un agregador (holori) y de un snippet de búsqueda de la página oficial. Marcados `(terceros)`.

## Notas del vault y código existente consultados

- [[2026-10-17-cloud-gpu-options]] (alternativas, tabla de VRAM por modelo), [[models-comparison]] (fila "¿Entra?", Turing sin bf16, issue #131 de LLaDA).
- No se buscó código: la pregunta es de infraestructura externa. El harness no necesita cambios para correr en una VM Linux `[hipótesis]`.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Education grants (oficial) | https://docs.cloud.google.com/billing/docs/how-to/edu-grants | Cupón por mail institucional; un billing account por curso; vencen al año del canje; free tier no consume créditos |
| Higher-ed FAQ (oficial) | https://support.google.com/google-cloud-higher-ed/answer/10322773?hl=en | Sin tarjeta; hasta 50 USD por estudiante; el cupón no se mueve pero el billing account puede financiar proyectos de otra cuenta; al agotarse, VMs se detienen y el storage se borra a los 30 días |
| Cuotas de Compute Engine (oficial) | https://docs.cloud.google.com/compute/resource-usage | Cuota global de GPU para cuentas nuevas; pedir cuota por modelo y región más `GPUs (all regions)`; cambiar el billing account resetea las cuotas; cuota preemptible aparte |
| GPU regions and zones (oficial) | https://docs.cloud.google.com/compute/docs/gpus/gpu-regions-zones | L4 (G2) y A100 40 GB en us-central1-a/b/c; São Paulo solo T4 y G4 |
| GPUs en Compute Engine (oficial) | https://docs.cloud.google.com/compute/docs/gpus | En G2/A2 la GPU viene incluida en la máquina; T4 se adjunta a N1; T4 y P4 sin soporte desde 2027-08-01 |
| Spot VMs (oficial) | https://docs.cloud.google.com/compute/docs/instances/spot | Preemptible en cualquier momento; aviso configurable (recomiendan 120 s); sin cobro de VM en TERMINATED; el disco se sigue cobrando |
| Precios de GPU (oficial, solo texto) | https://cloud.google.com/compute/gpus-pricing | Por segundo, mínimo 1 minuto |
| Accelerator-optimized pricing (oficial, snippet) | https://cloud.google.com/products/compute/pricing/accelerator-optimized?hl=en | G2 con 1 L4: 0.706832276 USD/h |
| Holori (terceros, actualizado 2026-10-22) | https://calculator.holori.com/gcp/vm/g2-standard-4 | Precios por máquina en us-central1 (on-demand, spot, CUD) |
| gcloud-compute.com (terceros) | https://gcloud-compute.com/pd-balanced.html | pd-balanced ~0.10 USD/GB-mes en Iowa |
| Foro: grant académico bloqueado (2026-07) | https://discuss.google.dev/t/blocked-by-automated-gpu-quota-denials-on-academic-research-grant/377219 | Pedido de 1 a 2 L4 rechazado automáticamente; derivado a Sales sin respuesta |
| Foro: estudiante bloqueado (2025-09) | https://discuss.google.dev/t/a-students-detailed-2-day-journey-blocked-on-gpu-quota-despite-id-verification-case-on-request/263629 | Pedido de 0 a 1 T4 bloqueado ("contact our Sales Team") pese a cuenta paga y verificación |
| Foro: GPUS_ALL_REGIONS en 0 | https://discuss.google.dev/t/unable-to-increase-gpu-quota-gpus-all-regions-stuck-at-0-console-and-cli-both-rejected/338502 | Consola solo permite "between 0 and 0" |
| Tutorial GCP CS329S (Stanford) | https://github.com/stanford-cs329s/gcp-tutorials | Pedidos de cuota tardan de minutos a una semana |

## Qué dicen las fuentes

### Créditos `[fuente: edu-grants, higher-ed FAQ]`

- Se canjean con el mail institucional; **no piden tarjeta** (si la piden, es el Free Trial, que no permite pedir cuota).
- Cada curso crea un **billing account propio**. El cupón no se transfiere, pero ese billing account puede financiar proyectos de otra cuenta (se puede dar acceso por IAM a los compañeros).
- **No se pueden juntar los 4 × 50 USD en un solo billing account.** Un proyecto se vincula a un billing account a la vez, y **cambiar el billing account de un proyecto resetea sus cuotas a los valores por defecto** `[fuente: resource-usage]`.
- Vencen al año del canje (el FAQ dice 12 meses desde el inicio del curso; no coinciden exactamente).
- Al agotarse: las VMs se detienen y el storage (discos) se borra a los 30 días. Sin tarjeta no hay cargo extra. Más crédito: el docente lo pide a CloudEduGrants@google.com.

### Cuota de GPU (el riesgo principal)

- **Actualización 2026-10-22, resultado:** en el proyecto `dllm-planners` de Ciro (billing account educativo), `GPUS_ALL_REGIONS` estaba en 0 y las cuotas regionales `NVIDIA L4 GPUs` y `Preemptible NVIDIA L4 GPUs` en `us-central1` ya estaban en 1 por defecto. Se pidió `GPUS_ALL_REGIONS` = 1 desde la consola (Cuotas → filtrar → Editar cuotas) y **se aprobó por mail el mismo día** [medido: n = 1 cuenta]. No sabemos si a las otras tres cuentas les pasa lo mismo. Todavía no se creó ninguna VM.

- Las cuentas nuevas tienen una cuota global de GPU `[fuente: resource-usage]`; en la práctica arranca en 0 según los foros `(terceros)`. Hay que pedir `GPUs (all regions)` y la cuota del modelo en la región.
- Hay reportes recientes de **rechazos automáticos** en cuentas con grant educativo y en cuentas nuevas, derivados a Sales sin resolución (foros, 2025-09 y 2026-07). No hay declaración oficial de que las cuentas educativas se rechacen siempre. `[hipótesis]` que nos pase a nosotros; se resuelve pidiendo.

### Qué GPU y dónde

- **L4 24 GB (G2)**: cc 8.9 (Ada, igual que la 4090), bf16 nativo, misma VRAM que la 4090. Entran Dream-7B, LLaDA-8B y Fast-dLLM v2 7B sin cuantizar según la aritmética de [[models-comparison]] `[hipótesis]`.
- Región: **us-central1** (zonas a, b, c tienen G2). São Paulo no tiene L4 ni A100 `[fuente: gpu-regions-zones]`.
- A100 40 GB: demasiado cara para el presupuesto (tabla abajo).

### Cómo cobra

- Por segundo con mínimo de 1 minuto, solo mientras la VM corre (vCPU + RAM + GPU) `[fuente: gpus-pricing]`.
- El disco se cobra siempre, con la VM apagada también `[fuente: spot, (terceros)]`.
- IP externa ~0.005 USD/h, ingreso gratis (bajar pesos de HF no cuesta), egreso ~0.12 USD/GB: `[no verificado]` (la página oficial de red no cargó; valores conocidos, a confirmar).

| Máquina (us-central1) | GPU | On-demand | Spot |
|---|---|---|---|
| g2-standard-4 (4 vCPU, 16 GB) | 1×L4 | 0.707 USD/h (coincide con snippet oficial) | 0.33-0.65 USD/h (terceros, discrepan) |
| g2-standard-8 (8 vCPU, 32 GB) | 1×L4 | 0.854 USD/h (terceros) | ~0.74 USD/h (terceros) |
| a2-highgpu-1g (12 vCPU, 85 GB) | 1×A100 40 GB | 3.67 USD/h (terceros) | ~3.38 USD/h (terceros) |

Rendimiento del presupuesto `[hipótesis]`, aritmética: 50 USD / 0.707 USD/h ≈ 70 h; restando un disco pd-balanced de 100 GB (~10 USD/mes) quedan ~65-70 h de L4 on-demand por persona, ~270 h entre los cuatro (en 4 proyectos separados).

## Qué existe

No hay que construir nada en el repo. Sirve el flujo de siempre (`uv sync`, `scripts/download_models.py`, `scripts/check_env.py --forward`, `scripts/run.py`) en una VM Linux con drivers NVIDIA (por ejemplo una imagen Deep Learning VM) `[hipótesis]`: no probado.

## Enfoque elegido (recomendación `[hipótesis]`; sin revisión humana)

Uso previsto según Ciro: pruebas con modelos grandes y benchmarks de comparación de planners cuando la 4090 no alcance o no esté.

1. **Primero, desbloquear la cuota.** Cada integrante canjea su cupón, crea un proyecto y pide cuota chica: 1 `NVIDIA_L4` en us-central1 + `GPUs (all regions)` = 1, y también `PREEMPTIBLE_NVIDIA_L4_GPUS` = 1. Si todos son rechazados, se descarta GCP y se vuelve a [[2026-10-17-cloud-gpu-options]] (RunPod 4090).
2. **Un proyecto por persona**, sin pasar proyectos de un billing account a otro (resetea cuotas).
3. **Benchmarks: comparar solo dentro del mismo hardware.** NFE y calidad en L4 bf16 deberían ser comparables con la 4090 bf16 `[hipótesis]`; el reloj no (hardware distinto). Una comparación de planners debe correr entera en una misma GPU. Antes de mezclar resultados de L4 y 4090, una corrida de referencia en ambas (mismo prompt, seed, revisión) para medir si tokens y NFE coinciden (ver issue #131 de LLaDA en [[models-comparison]]). Cada run ya registra versiones en el manifest; conviene registrar también el modelo de GPU.
4. **Spot** para corridas cortas y reanudables (preemptible en cualquier momento, aviso de 120 s configurable); on-demand para corridas que no se pueden cortar.
5. **Higiene de costos:** alertas de presupuesto por billing account, apagar la VM al terminar, borrar discos que no se usan, no reservar IP estática.

## Preguntas abiertas

- ~~¿Nos aprueban la cuota de 1 L4 con un billing account educativo?~~ Aprobada en la cuenta de Ciro (n = 1), ver arriba. Falta confirmar en las otras tres.
- ¿Precio real de Spot de g2-standard-4 hoy? Verificar en la consola.
- ¿Precios oficiales de IP externa, disco y egreso? Verificar en la calculadora.
- ¿Coinciden tokens y NFE entre la 4090 y una L4 en bf16 con el mismo código? Requiere una corrida de referencia.
- ¿Los créditos vencen al año del canje o a los 12 meses del inicio del curso? Las dos páginas oficiales no coinciden.

## Runbook

Pasos de consola, VM y entorno: [[runbook-gcp-l4]].
