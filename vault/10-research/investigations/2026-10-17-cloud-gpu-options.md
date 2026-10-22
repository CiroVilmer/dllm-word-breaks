---
type: research
status: draft
created: 2026-10-17
updated: 2026-10-22
author: ciro
written_by: claude-code
tags: [research, compute, gpu, cloud, budget]
stage: both
related: ["[[models-comparison]]", "[[ADR-0008-model-set]]", "[[open-questions]]", "[[project-overview]]", "[[2026-10-22-gcp-education-credits-gpu]]"]
---

# Opciones de GPU en la nube cuando la RTX 4090 de la universidad no está

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Nadie del equipo la revisó todavía: no debe alimentar decisiones ni el paper antes de esa revisión ([[ADR-0007-claims-and-evidence]]).

## Pregunta

Cuando la RTX 4090 (24 GB, bf16) compartida no está disponible, qué GPU en la nube o en notebooks puede usar un equipo de 4 estudiantes en Argentina para experimentos de dLLM solo de inferencia, y a qué precio.

## Cómo leer las etiquetas y qué tan firme es esto

- Fecha de consulta de todo lo "visto": **2026-10-17**. Las consultas fueron búsquedas web y lecturas de páginas resumidas por una herramienta; **no abrí ninguna cuenta ni probé ninguna GPU**. No hay ningún `[medido]` en esta nota.
- `[fuente: URL]` = lo dice esa página (oficial o de terceros, indicado). Cuando la fuente es un blog agregador y no la página del proveedor, lo marco `(terceros)`. Los precios de terceros en esta categoría discrepan entre sí por 20-50 %; tomar los números como orden de magnitud.
- `[hipótesis]` = aritmética o inferencia sin ejecutar. `[no verificado]` = no se pudo abrir la fuente o las fuentes se contradicen.
- Las páginas oficiales de Kaggle (docs) y de Colab (signup) devolvieron solo el título al leerlas; Lightning (`/pricing`, `/on-demand-gpus`) devolvió HTTP 503. Por eso Kaggle, Colab y Lightning dependen de terceros. Modal, RunPod y Lambda sí se leyeron en la página del proveedor.

## Notas del vault y código existente consultados

- Notas leídas: `AGENTS.md` ("Claims and evidence"), `vault/_meta/frontmatter.md`, `vault/_meta/templates/research.md`, `vault/50-maps/models-comparison.md` (VRAM por modelo, fila "¿Entra?" y fila "flash-attn").
- No se buscó código del repo: la pregunta es de infraestructura externa.

## Qué exige cada modelo (de [[models-comparison]], todo `[hipótesis]` allí: aritmética sobre pesos, nada medido)

| Modelo | Pesos (bf16) | Requisito extra |
|--------|--------------|-----------------|
| Fast-dLLM v2 1.5B | ~3.09 GB | ninguno (SDPA) |
| Qwen3-0.6B-mdlm | ~1.2-1.5 GB | ninguno |
| Dream-7B / Fast-dLLM v2 7B | ~15.23 GB | ninguno |
| LLaDA-8B | ~16.03 GB (el paper reporta 17-19 GB en A100) | ninguno |
| LLaDA-MoE-7B-A1B | ~14.71 GB | HF sin cache; holgura 1-2 GB en 24 GB |
| SDAR 1.7B / 4B | 4.06 / 8.82 GB | **flash-attn (import duro, Ampere o superior)** |

Consecuencia `[hipótesis]`: un modelo de ~15-16 GB de pesos **no entra con holgura en 16 GB** (T4, P100: ~15 GiB utilizables, y faltan activaciones y KV). Necesita 24 GB o más.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Modal, precios (oficial, leída 2026-10-17) | https://modal.com/pricing | Precio por segundo de L4, A10, L40S, A100, H100; plan Starter con 30 USD/mes gratis; programa académico |
| RunPod, precios (oficial, leída 2026-10-17) | https://www.runpod.io/pricing | Tabla por hora; ver advertencia de discrepancia abajo |
| Lambda, precios (oficial, leída 2026-10-17) | https://lambda.ai/pricing | A10, A100 40GB, H100, GH200, B200 por hora (sin impuestos) |
| Colab, FAQ (oficial, leída 2026-10-17) | https://research.google.com/colaboratory/faq.html | Sesión máx. 12 h (Pro+ hasta 24 h con unidades); GPUs "varían"; Colab Pro for Education cerrado a nuevos |
| Colab, tarifas medidas por terceros (blog, actualizado 2026-03; medido 2026-03-10) | http://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/ | 1 unidad = 0.10 USD en Pay As You Go; unidades/hora por GPU |
| Colab, planes (terceros) | https://www.thundercompute.com/blog/colab-alternatives-for-cheap-deep-learning-in-2025 | Pro 9.99 USD/mes (100 u), Pro+ 49.99 USD/mes (600 u; otra fuente dice 500) |
| Estado de ofertas gratis (terceros, "status as of 21 Sep 2026") | https://gpuperhour.com/blog/free-cloud-gpus-and-credits | Kaggle, Colab, Lightning, Paperspace, Modal, Student Pack, SageMaker Studio Lab cerrado |
| Kaggle, cuota y sesión (terceros) | https://aimultiple.com/free-cloud-gpu y https://www.geeksforgeeks.org/machine-learning/how-to-use-gpu-in-kaggle/ | ~30 h/sem de GPU, sesión 12 h, P100 o 2xT4 |
| Kaggle, L4x4 solo en competencia (Kaggle) | https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/overview/upgraded-accelerators | L4 solo para notebooks de esa competencia; no es oferta general |
| Lightning, free plan (terceros) | https://www.usagepricing.com/tools/pricing-calculator/lightning-ai | ~15 créditos/mes; 1 Studio 4 h de reinicio |
| Paperspace/DO (terceros) | https://agentdeals.dev/vendor/paperspace | Free: M4000 8 GB, 6 h máx.; Pro 8 USD/mes, Growth 39 USD/mes |
| Vast.ai (terceros, varios) | https://www.spheron.network/blog/gpu-cloud-pricing-comparison-runpod-vs-vastai-2026/ | Rangos de mercado, no tarifa fija |
| GitHub Student Pack (terceros) | https://aistudentdiscount.com/digitalocean-github-student-developer-pack-credits/ | Crédito de DigitalOcean terminó 2026-08-01; Azure 100 USD se mantiene |
| NVIDIA Academic Grant (oficial citado vía búsqueda) | https://www.nvidia.com/en-us/industries/higher-education-research/academic-grant-program/ | "No acepta nuevas solicitudes" |
| TPU Research Cloud (oficial) | https://sites.research.google/trc/about/ | TPUs gratis a investigadores aceptados; PyTorch listado |
| AWS Educate (oficial) | https://aws.amazon.com/blogs/aws/aws-educate-credits-training-content-and-collaboration-for-students-educators/ | Desde feb 2023 sin grants a instituciones/educadores |
| Impuestos AR, dólar tarjeta (terceros) | https://askmonarca.com/guias/percepciones-exterior | Percepción 30 % (RG 5617); contradicciones sobre 2026 |

## Tabla comparativa

Capacidad bf16: compute capability >= 8.0 (T4 = 7.5 no, P100 = 6.0 no; L4 = 8.9, A10 = 8.6, A100 = 8.0, H100 = 9.0 sí; RTX 4090 = 8.9). Precios en USD/hora **sin impuestos**, visto 2026-10-17 salvo indicación.

"Entra sin cuantizar" usa la aritmética de la sección anterior `[hipótesis]`. "Comparable con la 4090" = misma dtype bf16 y mismo código, por lo que **NFE y calidad deberían ser comparables** `[hipótesis]`; **el reloj nunca lo es** (hardware distinto), salvo que el hardware sea una 4090.

| Proveedor | GPU | VRAM | bf16 | Costo o cuota | Límites | Modelos que entran | Comparable con 4090 |
|-----------|-----|------|------|---------------|---------|--------------------|---------------------|
| Kaggle (gratis) | P100 | 16 GB | no | gratis; cuota ~30 h/sem de GPU `[fuente: terceros]` (Kaggle docs no la publican; se ve en la cuenta) | sesión 12 h (terceros); internet apagado por defecto, se activa con verificación por teléfono (terceros) | 1.5B, 0.6B. 7-8B no (hipótesis). SDAR no (sin Ampere) | no (fp16 o fp32; sin bf16) |
| Kaggle (gratis) | 2xT4 | 2 x 16 GB separados | no (Turing) | gratis; misma cuota; un blog dice que 2xT4 gasta 2 h de cuota por hora de reloj `[no verificado]` | idem; dos memorias separadas, no un dispositivo de 32 GB (terceros) | 1.5B, 0.6B. 7-8B solo repartidos entre las dos GPU con `device_map` `[hipótesis]` (cambia el código y el reloj; el repo asume una GPU) | no (fp16) |
| Colab free | T4 usual, no garantizada | 16 GB | no | gratis, sin cuota publicada `[fuente: oficial dice que "varían"]` | sesión hasta 12 h según disponibilidad; idle timeouts sin valor publicado | 1.5B, 0.6B | no |
| Colab Pay As You Go | T4 | 16 GB | no | 1.19 u/h = ~0.12 USD/h (medido por tercero 2026-03-10) | 0.10 USD/unidad; 100 u = 10 USD | 1.5B, 0.6B | no |
| Colab Pay As You Go | L4 | 24 GB | sí | 1.71 u/h = ~0.17 USD/h (idem) | disponibilidad variable | todos salvo margen justo en LLaDA-8B y MoE `[hipótesis]`; SDAR sí (Ada) | sí (NFE y calidad) |
| Colab Pay As You Go | A100 40 GB | 40 GB | sí | 5.40 u/h = ~0.54 USD/h (idem) | idem | todos | sí (NFE y calidad) |
| Colab Pay As You Go | A100 80 GB | 80 GB | sí | 7.52 u/h = ~0.75 USD/h (idem) | idem | todos | sí (NFE y calidad) |
| Colab | G4 (RTX PRO 6000 Blackwell) | ~96 GB | sí | 8.71 u/h = ~0.87 USD/h (idem) | Blackwell (cc 12.0): compatibilidad con `flash-attn` `[no verificado]` | todos los de SDPA | sí en NFE/calidad `[hipótesis]` |
| Colab | H100 | 80 GB | sí | tasa en unidades no publicada ni medida `[no verificado]` | "Ultra" lo incluiría según secundarios `[no verificado]` | todos | sí |
| Colab Pro / Pro+ | mismas GPUs | - | - | Pro 9.99 USD/mes (100 u), Pro+ 49.99 USD/mes (600 u o 500) (terceros) | Pro+ hasta 24 h de ejecución continua con unidades (oficial); Pro for Education cerrado a nuevos | - | - |
| Lightning AI free | T4, L4, A10G, L40S listadas como opciones gratis (terceros) | 16-48 GB | L4/A10G/L40S sí | ~15 créditos/mes `[no verificado]`: hay cifras de ~22 h de T4, de ~8 h de A10G y de "80 h interrumpibles" | un Studio activo; reinicio a las 4 h; 50 GB persistentes (terceros); páginas oficiales caídas (503) | con L4/A10G: 7-8B sí (24 GB); L40S 48 GB sí | sí si toca L4/A10G/L40S |
| Paperspace (DO) free | Quadro M4000 | 8 GB | no | gratis | 6 h máx.; capacidad real no probada (terceros) | solo 0.6B (justo) | no |
| Modal Starter | L4 | 24 GB | sí | 0.000222 USD/s = ~0.80 USD/h (oficial) | 30 USD/mes gratis por workspace = ~37 h de L4 por mes `[hipótesis]` (30/0.80); créditos no se acumulan; 10 GPU concurrentes | todos salvo margen justo | sí (NFE y calidad) |
| Modal | A10 | 24 GB | sí | ~1.10 USD/h (oficial, derivado) | idem | idem | sí |
| Modal | L40S | 48 GB | sí | ~1.95 USD/h (oficial, derivado) | idem | todos | sí |
| Modal | A100 40 / 80 GB | 40 / 80 GB | sí | ~2.10 / ~2.50 USD/h (oficial, derivado) | idem | todos | sí |
| Modal | H100 | 80 GB | sí | ~3.95 USD/h (oficial, derivado) | idem | todos | sí |
| RunPod Community | **RTX 4090** | 24 GB | sí | 0.34 USD/h (página oficial vía datos estructurados; terceros coinciden) | hosts de terceros; disponibilidad variable | **todos los de la 4090** | **mismo hardware: NFE, calidad y reloj comparables** `[hipótesis]` (clock/thermals/PCIe y host pueden diferir) |
| RunPod Secure | RTX 4090 | 24 GB | sí | 0.89 USD/h (tabla visible de la página). Terceros dicen 0.69: discrepancia `[no verificado]` | datacenter propio | idem | idem |
| RunPod | L4 | 24 GB | sí | 0.44 (Community) / 0.59 (Secure) | - | todos salvo margen justo | sí (NFE y calidad) |
| RunPod | A40 / RTX A6000 | 48 GB | sí | 0.35-0.59 / 0.33-0.59 | - | todos | sí (NFE y calidad) |
| RunPod | L40S | 48 GB | sí | 0.79 / 1.09 | - | todos | sí (NFE y calidad) |
| RunPod | A100 PCIe / SXM 80 GB | 80 GB | sí | 1.19 / 1.39 (Community); 1.79 (Secure) | - | todos | sí (NFE y calidad) |
| RunPod | H100 PCIe / SXM | 80 GB | sí | 1.99 / 2.69 (Community); 2.89 / 3.99 (Secure) | - | todos | sí (NFE y calidad) |
| Vast.ai | RTX 4090 | 24 GB | sí | ~0.14-0.71 USD/h según host y tipo (terceros, rangos de 2026, muy dispersos) | mercado de hosts; interrumpibles más baratas; verificar fiabilidad del host | todos los de la 4090 | mismo hardware (como RunPod) |
| Vast.ai | A100 80 GB | 80 GB | sí | ~0.40-1.45 USD/h (terceros) | idem | todos | sí (NFE y calidad) |
| Lambda | A10 | 24 GB | sí | 1.29 USD/h (oficial) | sin impuestos; disponibilidad por región | todos salvo margen justo | sí (NFE y calidad) |
| Lambda | A100 40 GB | 40 GB | sí | 1.99 USD/h (oficial) | idem | todos | sí (NFE y calidad) |
| Lambda | H100 PCIe / SXM | 80 GB | sí | 3.29 / 4.29 USD/h (oficial) | idem | todos | sí (NFE y calidad) |
| Lambda | GH200 | 96 GB | sí | 2.29 USD/h (oficial) | CPU ARM (aarch64): wheels de PyTorch/`flash-attn` pueden faltar `[no verificado]` | todos los de SDPA | `[no verificado]` |
| Hyperscalers (GCP, AWS, Azure) | varias | - | - | no relevado en precio; ver sección de créditos. GCP con créditos educativos: ver [[2026-10-22-gcp-education-credits-gpu]] | cuota de GPU no habilitada por defecto en cuentas nuevas (terceros) | - | - |

Advertencia sobre RunPod: la tabla visible de la página oficial coincide con Secure Cloud (4090 a 0.89); los valores de Community vienen de datos estructurados de la misma página. Otro tercero cita 0.74 para la 4090 en octubre de 2026. Confirmar en la consola antes de presupuestar.

## Notas por proveedor

### Kaggle
- GPU solo para cuentas verificadas por teléfono (terceros). Hardware general: P100 o 2xT4; no vi evidencia de otra GPU para uso general en 2026 (la L4x4 y las RTX 6000 vistas son de competencias específicas, y esas últimas sin internet). `[fuente: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/697944]`
- Internet: apagado por defecto; la descarga desde Hugging Face requiere activarlo (terceros). Alternativa: subir los pesos como Kaggle Dataset (limite de tamaño no verificado). `[no verificado]`
- Almacenamiento persistente: salida de `/kaggle/working` con límite ~20 GB por sesión (una guía de Ultralytics); `/kaggle/input` es solo lectura. `[no verificado]`
- Uso para nosotros: solo desarrollo y humo con Fast-dLLM v2 1.5B y Qwen3-0.6B-mdlm en **fp16**. Con T4/P100 los umbrales de confianza pueden no cruzar igual que en bf16 ([[models-comparison]], "Turing no tiene bf16" `[fuente]` + `[hipótesis]`). Si alguna vez se intenta bf16 en T4, puede emularse lento o fallar según la operación `[hipótesis]`.

### Google Colab
- Free: T4 sin garantía; sesión hasta 12 h; sin cuota publicada (oficial). Colab Pro for Education cerrado a nuevos (oficial).
- Pay As You Go: 0.10 USD por unidad (medido por tercero). Las unidades por hora de cada GPU son medidas de un solo blog en California el 2026-03-10; pueden haber cambiado (más de 7 meses). `[no verificado]` para hoy.
- L4 a ~0.17 USD/h y A100 40GB a ~0.54 USD/h serían las opciones bf16 más baratas del relevamiento **si los números siguen vigentes y si hay disponibilidad**. Disponibilidad no garantizada incluso pagando (terceros).
- Tarjeta desde Argentina: no encontré confirmación de si Colab paid está disponible con tarjeta argentina. `[no verificado]` (el FAQ solo dice que depende del país).

### Lightning AI Studios
- Las cifras del tier gratis son contradictorias entre terceros (22 h de T4 vs "80 h interrumpibles"). La fuente más reciente consultada (2026-09-21) solo confirma 1 Studio, reinicio a las 4 h y 50 GB, y dice que el monto de créditos no está confirmado. Tratarlo como "algunas decenas de horas de GPU chica por mes".

### Paperspace / DigitalOcean
- El crédito de 200 USD de DigitalOcean en el Student Pack dejó de existir el 2026-08-01 (terceros); el free tier de Paperspace es una Quadro M4000 de 8 GB (terceros, verificado 2026-07-13). **No sirve** para modelos de 7-8B. Descartado.

### RunPod, Vast.ai
- Son la única vía para alquilar la **misma RTX 4090**: comparabilidad de reloj incluida (con la salvedad de host y térmicas). Precio por hora de 4090 Community 0.34 USD/h (oficial). Vast.ai tiene rangos muy dispersos; el mercado es de hosts de terceros.
- RunPod: bono de referido de 5-500 USD a usuarios nuevos que carguen al menos 10 USD (terceros). `[no verificado]`

### Modal
- Serverless por segundo, no es notebook: hay que empaquetar el entorno (imagen con transformers y los pesos en un Volume). Costo de ingeniería no trivial `[hipótesis]`; ventaja: se paga solo por segundo ejecutado.
- Programa académico: "hasta 10,000 USD" para estudiantes de posgrado, laboratorios e investigadores por solicitud (oficial: https://modal.com/pricing, enlace "/academics"; la página de solicitud no se abrió). No sé si un equipo de grado califica. `[no verificado]`

### Lambda
- Precios oficiales leídos. Mejor para corridas largas con una máquina entera; sin free tier.

### Créditos y programas académicos
- **GitHub Student Developer Pack**: Azure 100 USD para estudiantes mayores de 18 (terceros). No encontré confirmación de que Azure for Students permita GPUs (cuota de GPU suele pedirse aparte) `[no verificado]`. Camber ofrece 5 h de GPU (terceros). DigitalOcean salió.
- **Google Cloud**: 300 USD de prueba a 90 días; las pruebas gratis no permiten agregar GPUs (terceros). La cuota de GPU hay que solicitarla y puede demorar de minutos a una semana (terceros).
- **AWS**: AWS Educate ya no otorga créditos a instituciones/educadores desde feb 2023 (oficial); las cuentas "starter" no incluyen familias G (terceros). AWS Activate es para startups.
- **NVIDIA Academic Grant Program**: oficial, "no acepta nuevas solicitudes" (visto vía búsqueda 2026-10-17). Además requiere docente investigador. No aplica a un equipo de estudiantes.
- **Google TPU Research Cloud**: TPUs gratis a investigadores aprobados (oficial), pero **irrelevante para nosotros**: nuestro código es PyTorch/HF (código de modelos vendoreado, ver [[ADR-0010-model-handling]]), modelos de terceros que asumen CUDA/SDPA, y habría que portar a XLA o JAX. No lo recomiendo. `[hipótesis]` sobre el esfuerzo de portado; el repo de TRC en GitHub está archivado desde 2026-04-19 (resultado de búsqueda).
- **Hugging Face ZeroGPU**: 5 min/día en cuenta gratis, solo Spaces con Gradio (terceros). No sirve para correr experimentos.

### Pago desde Argentina (solo lo que se encontró fácil)
- Terceros reportan que desde enero de 2026 ya no existe el impuesto PAIS, y que sigue una **percepción del 30 %** (RG 5617) sobre consumos en moneda extranjera pagados en pesos, además de **IVA 21 %** (RG 4240) a servicios digitales del exterior que cobren los bancos. Otras fuentes dicen que la percepción se eliminó el 2026-01-02; **se contradicen** `[no verificado]`. Se dice que si se cancela el resumen directamente en dólares no corresponde la percepción, y que la percepción de 30 % es recuperable si no se paga Ganancias.
- Es información de blogs, no de ARCA. Consultar el banco y un contador. En la estimación de abajo se deja un factor de impuestos `t` sin valor.
- No encontré cómo pagan RunPod, Modal o Lambda desde Argentina (tarjeta internacional vs. cripto). `[no verificado]`

## Qué existe (reutilizar vs construir)

No hay que construir nada. Lo que sí hace falta: un script de entorno reproducible (`uv sync` + descarga de pesos fijados por `revision=`) que corra igual en una VM alquilada que en la 4090, para no inventar un camino por proveedor.

## Enfoque elegido (recomendación `[hipótesis]`; sin revisión humana)

### (a) Desarrollo y pruebas de humo gratis

1. **Kaggle (2xT4 o P100, fp16)** o **Colab free (T4)** para: Fast-dLLM v2 1.5B y Qwen3-0.6B-mdlm. Sirve para depurar el loop de decodificación, el contador de NFE y el formato de trazas, **no para resultados que se reporten** (fp16, no bf16).
2. **Lightning free** si el monto real de créditos alcanza; interesante porque la L4/A10G de 24 GB sí corre bf16 y modelos de 7-8B. `[no verificado]` qué GPU se asigna.
3. **Modal Starter** (30 USD/mes por workspace): ~37 h de L4 por mes según la aritmética 30/0.80. Útil para corridas bf16 cortas y para validar que un modelo de 7-8B carga en 24 GB, con el costo de armar la imagen.
4. No esperar usar los modelos de 7-8B en P100/T4 gratis.

### (b) Fallback pagado bf16 para benchmarks finales

- **Para comparabilidad máxima con la 4090**: alquilar una **RTX 4090 en RunPod Community (0.34 USD/h) o Secure (0.89 USD/h según la tabla visible)**. Mismo cc 8.9, misma VRAM, mismo dtype: NFE, calidad y reloj deberían ser comparables `[hipótesis]` (host, CPU, PCIe y térmicas pueden cambiar el reloj; medir una corrida de referencia en ambas).
- **Si hace falta más memoria o velocidad**: A100 80 GB en RunPod Community (1.19-1.39 USD/h) o Modal (~2.50 USD/h). H100 desde 1.99 USD/h (RunPod Community PCIe). Reloj no comparable con la 4090; NFE y calidad sí `[hipótesis]`.
- **SDAR** (flash-attn): L4, A10, A100, H100, 4090 sirven; evitar T4/P100. En Blackwell (G4 de Colab) `[no verificado]`.

**Fórmula de costo** (no se inventan horas; las horas las define el plan experimental):

```
costo_total_usd = sum_i ( horas_i x precio_hora_i ) x (1 + t)
```

- `horas_i`: horas reales de GPU de la corrida `i` (calentamiento, descarga de pesos y tiempo ocioso incluidos).
- `precio_hora_i`: de la tabla (verificar en el momento de alquilar).
- `t`: factor de impuestos del medio de pago (IVA, percepción, recargos del banco); **valor a confirmar** con el banco y un contador. Se suma `t = 0` solo para una cota inferior.
- Para Colab: `horas x unidades_por_hora x 0.10` (con las unidades por hora de la última medición `[no verificado]`).
- Para Modal: `segundos x precio_por_segundo`, con los primeros 30 USD/mes cubiertos por el plan Starter (por workspace).
- Conviene reservar costos fijos: volumen de almacenamiento de los pesos (RunPod y Modal los cobran aparte; tarifa no relevada), y repetir corridas si el host es interrumpible.

### (c) Cosas a verificar probando (todas `[no verificado]` hoy)

1. Kaggle: la cuota real visible en la cuenta, si 2xT4 gasta doble, si bf16 se emula o falla en T4, y si un modelo de ~15 GB corre con `device_map` entre las dos T4.
2. Colab: qué GPU asigna el free tier hoy; las unidades por hora vigentes de L4, A100 y H100; si la tarjeta argentina permite comprar Pay As You Go.
3. Lightning: cuántos créditos gratis da hoy y qué GPUs asigna el tier gratis (las páginas oficiales devolvieron 503).
4. RunPod: precio real de la 4090 en la consola (0.34 vs 0.69 vs 0.89 vs 0.74 según fuente) y qué medio de pago acepta desde Argentina, incluyendo el depósito mínimo.
5. Modal: si el programa académico (hasta 10,000 USD) admite estudiantes de grado o solo posgrado.
6. Una corrida de referencia (mismo prompt, semilla, `revision=`) en la 4090 y en una GPU alquilada, para medir si NFE y salida coinciden y cuánto cambia el reloj. Esta sería la primera evidencia `[medido]` de comparabilidad (hay un reporte de logits distintos entre dos GPU con el mismo código, issue #131 de LLaDA, citado en [[models-comparison]]).
7. Que `flash-attn` instale en la GPU alquilada antes de contar con SDAR.
8. Impuestos en la tarjeta: el consumo real (IVA, percepción) en el primer cobro.

## Preguntas abiertas

- ¿Qué factor `t` real aplica a pagos en USD con la tarjeta de cada integrante? (Candidata a [[open-questions]].)
- ¿Cuántas horas de GPU alternativa necesita el plan de Etapa 2? Depende del diseño experimental, que aún no está cerrado; no se estima acá.
- ¿Conviene un único entorno reproducible para 4090 + RunPod, o uno por modelo (pins de transformers distintos, ver [[models-comparison]])? — *Resuelto por [[ADR-0010-model-handling]]: un único entorno; SDAR es la excepción.*
- ¿Hay precio sostenido o solo promocional en la 4090 de RunPod Community? Los precios cambian; reverificar antes de gastar.
