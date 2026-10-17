---
type: paper
status: draft
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [paper, dllm, fast-dllm, inference, kv-cache, threshold, factor, planner]
stage: both
source: "Wu et al. (2025): Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding. https://arxiv.org/abs/2505.22618"
arxiv_id: "2505.22618"
verified_against_pdf: false
related: ["[[planner]]", "[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[ref-dllm-resumen]]", "[[ref-extension-fastdllm]]", "[[llada-8b]]", "[[dream-7b]]", "[[fast-dllm-v2]]", "[[models-comparison]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[glossary]]"]
---

# Fast-dLLM v1: aceleración sin entrenamiento de dLLMs (KV cache por bloques + decodificación por umbral)

> Ninguna conclusión de esta nota fue revisada por un humano. Todo lo que dice del código sale de lectura estática: no se corrió nada, así que no hay ningún `[medido]`. Fast-dLLM v1 no es un modelo: es un método de inferencia que se aplica a LLaDA y a Dream (el "v2" es otra cosa, un modelo: [[fast-dllm-v2]]; ver también [[ref-dllm-resumen]]).

## Referencia

- Chengyue Wu, Hao Zhang, Shuchen Xue, Zhijian Liu, Shizhe Diao, Ligeng Zhu, Ping Luo, Song Han, Enze Xie (HKU, NVIDIA, MIT, investigador independiente). arXiv:2505.22618, v1 del 2025-05-28; se leyó **v3 (2025-07-03)**. cs.CL. Venue de publicación: no figura en el arXiv leído `[no verificado]`. Licencia del paper: CC BY-NC-ND 4.0 (pie del HTML de arXiv).
- Código: https://github.com/NVlabs/Fast-dLLM, subcarpeta `v1/` (`v1/llada`, `v1/dream`), `main` @ `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b` (2026-05-30), leído el 2026-10-17. Licencia Apache-2.0 (archivo `LICENSE`). Los números de línea de esta nota son de ese commit; el código cambió desde el paper (ver Trampas 8).
- Se aplica a LLaDA-8B-Instruct, LLaDA-1.5, Dream-v0-Base-7B y LLaDA-V (§4.1). `[fuente: paper §4.1 p.7; eval.md de llada y dream]`
- Rutas del código en esta nota: `generate.py`, `eval_llada.py`, `model/modeling_llada.py` son de `v1/llada/`; `eval.py`, `model/generation_utils.py`, `model/generation_utils_block.py`, `model/modeling_dream.py` son de `v1/dream/`.

## Mecanismo

Dos piezas independientes, que se combinan (Algoritmo 1, p.6 del PDF):

1. **KV cache aproximado por bloques** (§3.2). Se decodifica por bloques de izquierda a derecha (semi-autoregresivo). Antes de cada bloque se calcula y guarda el KV de la secuencia; durante el bloque se reutiliza; al terminarlo se recalcula para todos los tokens, no solo los nuevos. Es aproximado porque la atención es bidireccional. Justificación del paper: la similitud coseno de los KV entre pasos adyacentes dentro de un bloque queda cerca de 1 (Fig. 3, mapas de calor sobre LLaDA-Instruct; los valores no están tabulados). **PrefixCache** guarda el prefijo (prompt + bloques terminados); **DualCache** guarda además el sufijo, que bajo decodificación por bloques es todo `[MASK]`. `[fuente: paper §3.2 p.4-5, Fig. 2-3]`
2. **Decodificación paralela consciente de la confianza** (§3.3). En cada paso se calcula $c^i=\max_x p_\theta(x^i\mid\cdot)$ para cada posición enmascarada del bloque actual; se revelan todas las que tienen $c^i\ge\tau$, y siempre la de mayor confianza para garantizar progreso. Variante **factor**: se ordenan las confianzas y se revelan las $n$ mejores, con $n$ = el mayor tal que $(n+1)(1-c^{(n)})<f$. `[fuente: paper §3.3 p.5-6, Alg. 1 líneas 9-14]`

Count rule y grouping rule (nombres de [[ADR-0001-planner-naming]], provisional):

- Count rule: `threshold` (τ por defecto 0,9) y `factor`. Los baselines del paper son tokens fijos por paso (2, 4, 8 en Fig. 5), es decir `top-k`. `[fuente: paper §4.1, Fig. 5]`
- Grouping rule: el método no tiene noción de palabra; la elegibilidad es por posición y solo dentro del bloque actual (Alg. 1, línea 9: $i\in[s,e)$). El único material "de palabras" del paper es el ejemplo de §2.2 ("high card" / "high house", inglés). Mapeo a `co-reveal` (con threshold: el baseline del proyecto): `[hipótesis]`, consistente con el glosario y con el código (no hay lógica de palabra en `get_transfer_index`), pero el mapeo de planners publicados a familias sigue sin verificarse ([[open-questions]]).

## Inferencia (código `v1/llada/generate.py`)

### Los tres loops

Los tres devuelven `(x, nfe)`, con firma `(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0., remasking='low_confidence', mask_id=126336, threshold=None, factor=None)`. Todos exigen `gen_length % block_length == 0` y `steps % num_blocks == 0`, y usan `steps_per_block = steps // num_blocks`. `[fuente: generate.py L86, L132, L211; L103-107]`

| | `generate` (L86) | `generate_with_prefix_cache` (L132) | `generate_with_dual_cache` (L211) |
|---|---|---|---|
| Forward por paso | `model(x)` sobre toda la secuencia (L117) | primer paso del bloque: `model(x, use_cache=True)` completo (L164); luego `model(x[:, block_start:], past_key_values=...)`: bloque actual + todo el sufijo enmascarado (L192) | primer paso del bloque: `model(x, use_cache=True)` completo (L238); luego `model(x[:, s:e], past_key_values=..., replace_position=...)`: solo el bloque (L270) |
| Cache | ninguno | K/V recortados a `[:block_start]` (L175-181); no se reescribe durante el bloque | K/V de toda la secuencia; el modelo reescribe in situ las posiciones del bloque (`replace_position`, L243-244) |
| Fin del bloque | `while True` hasta que no quedan máscaras (L114, L125) | `while True` hasta que no quedan máscaras (L185-187) | `for i in range(1, steps_per_block)` (L266): **tope duro de pasos por bloque** |
| `nfe` | +1 por forward (L115) | +1 en el forward completo (L182) y +1 por forward cacheado (L188) | +1 en el forward completo (L240) y +1 por forward cacheado (L292) |

`[fuente: generate.py, líneas indicadas; lectura propia, no ejecutado]`

### Bloques, refresh y elegibilidad

- Solo es elegible el bloque actual: se pone a 0 el `mask_index` fuera de él (L118; L168 y L190; L249 y L275). Los bloques ya terminados no tienen máscaras (si el bloque se completó, ver Trampas 1).
- El **refresh del cache ocurre en cada frontera de bloque**: el primer paso de cada bloque es un forward completo (L164, L238) que renueva el cache y a la vez es el primer paso de decodificación del bloque (usa la regla normal sobre sus logits). Un mantenedor lo confirma en el issue #19: es para refrescar tras cada bloque y los tokens ya revelados no se vuelven a predecir. `[fuente: generate.py; issue #19, reportado en el issue]`
- Dentro del bloque, el cache del prefijo (y en DualCache el del sufijo) queda con los valores del inicio del bloque. Que esa aproximación sea inocua es lo que el paper afirma con Fig. 3 y Tablas 1-5; el costo en calidad por política de revelado no está estudiado. `[hipótesis]`

### Dónde se eligen las posiciones

| Función | Qué hace | Se llama desde |
|---|---|---|
| `get_transfer_index` (L298-377) | `threshold` (L334-349) o top-k por fila (L351-377) | L120, L170, L198, L253, L279 |
| `get_transfer_index_dynamic` (L379-420) | `factor` | L122, L172, L201, L257, L283 |

`[fuente: generate.py]` Detalle de `get_transfer_index`:

- Propuesta: `x0 = argmax(logits + ruido Gumbel)` (L314-315; con `temperature=0` no hay ruido). Confianza: probabilidad softmax de `x0` calculada en **float64** (L320-321). Con `remasking='random'` la confianza es uniforme (L322-323). Fuera de `mask_index` la confianza es el mínimo float (L327-331).
- Rama `threshold` (L334-349): `transfer_index = mask_index & (confidence >= threshold)`, más el argmax de confianza forzado (L340-344). Es `>=`, y el teorema usa `>` en su hipótesis (diferencia solo en el borde). Si hay `threshold`, la cuota `num_transfer_tokens` se ignora: los call sites le pasan `None` (L120, L170, L198, L252, L278).
- Rama top-k (L351-377): ordena por confianza y toma $k_b$ por fila; $k$ viene de `get_num_transfer_tokens` (L61-81): `base = block_masked // steps`, y el resto se reparte de a +1 en los primeros pasos.
- Si se pasan `threshold` y `factor`, gana `factor` (los call sites chequean `factor is None` primero, p. ej. L119).
- Mapeo a nuestro vocabulario `[hipótesis]`: top-k x `co-reveal`, threshold x `co-reveal`, factor x `co-reveal`.

**Punto de enganche para un planner propio** `[hipótesis de diseño]`: reemplazar el cuerpo de `get_transfer_index` respetando su contrato `(logits, temperature, remasking, mask_index, x, num_transfer_tokens, threshold) -> (x0, transfer_index_bool)`. Tres cosas a tener en cuenta: (a) los tensores llegan con distinto recorte según el loop: secuencia completa en `generate`, `x[:, block_start:]` en PrefixCache (tras el primer paso) y `x[:, s:e]` en DualCache (tras el primer paso), así que los índices de posición no son los mismos entre pasos de un mismo bloque; (b) para agrupar por palabra solo se conocen los tokens ya revelados en `x` y las propuestas `x0`; las posiciones aún enmascaradas no tienen frontera de palabra hasta que se proponen; (c) un planner por grupo necesita decidir a nivel de varias posiciones, y el contrato actual devuelve una máscara booleana, que alcanza.

### Regla `factor` en código (L379-420)

Para cada fila: $m$ = máscaras del bloque; `threshs[n-1] = 1 - factor/(n+1)`, con `threshs[0] = -1` (siempre al menos una); se ordenan las confianzas (L408) y se corta en el primer $n$ cuya confianza ordenada $c_{(n)}$ queda por debajo de su umbral (L410-412); `topk` con ese conteo (L417). Es la condición $(n+1)(1-c_{(n)})\le f$ (el paper escribe `<`, el código corta con `<` sobre la confianza, o sea acepta la igualdad). Con `factor=1` coincide con la condición del teorema. Hay una discrepancia con el pseudocódigo, ver Trampas 4. `[fuente: generate.py L379-420; paper Alg. 1 líneas 11-13]`

### Contador `nfe`

- LLaDA: `nfe` cuenta una unidad por llamada a `model(...)`, **sin distinguir** un forward completo de uno cacheado o de bloque (L115, L182/188, L240/292). `eval_llada.py` lo acumula solo con `show_speed=True` (L354, L366) y lo imprime (L392). `[fuente: generate.py; eval_llada.py]`
- Dream: `generation_utils_block.py` no tiene contador; `generation_utils.py` imprime `used steps: {steps}` (L499), y en la rama de umbral `steps` se incrementa (L461). Para contar NFE en Dream hay que envolver las llamadas a `self(...)`. `[fuente: generation_utils*.py]`
- Para el proyecto: contar en el loop propio (AGENTS.md) y reportar además un costo ponderado, porque un "NFE" de refresh cuesta mucho más que uno de DualCache. `[hipótesis]` Ver [[nfe]].

## Teorema del umbral

Cita textual de **Theorem 1 (Parallel Decoding under High Confidence)**, §3.3, p.6 del PDF v3 (cotejado contra la imagen del PDF). Notación previa (§3.3, p.5-6): $p_\theta(\cdot\mid E)$ es la PMF condicional que da el MDM dado $E$ (prompt $p_0$ más tokens ya generados); se predicen $n$ tokens en posiciones $i_1,\dots,i_n\notin E$; $\boldsymbol{X}=(X_{i_1},\dots,X_{i_n})$; $p(\boldsymbol{X}\mid E)$ es la PMF conjunta según el modelo; $p_j(X_{i_j}\mid E)$ la marginal; y la decodificación paralela usa el producto de marginales $q(\boldsymbol{X}\mid E)=\prod_{j=1}^{n}p_j(X_{i_j}\mid E)$.

> **Theorem 1** (Parallel Decoding under High Confidence). *Suppose there exists a specific sequence of tokens $\boldsymbol{x}^*=(x_{i_1},\dots,x_{i_n})$ such that for each $j\in\{1,\dots,n\}$, the model has high confidence in $x_{i_j}$: $p_j(X_{i_j}=x_{i_j}\mid E)>1-\epsilon$ for some small $\epsilon>0$. Then, the following results hold:*
>
> *1. Equivalence for Greedy Decoding: If $(n+1)\epsilon\le 1$ (i.e., $\epsilon\le\frac{1}{n+1}$), then*
> $$\operatorname{argmax}_{\boldsymbol z}\,p(\boldsymbol z\mid E)=\operatorname{argmax}_{\boldsymbol z}\,q(\boldsymbol z\mid E)=\boldsymbol x^*.\qquad(4)$$
> *This means that greedy parallel decoding (selecting $\operatorname{argmax}q$) yields the same result as greedy sequential decoding (selecting $\operatorname{argmax}p$). This bound is tight: if $\epsilon>\frac1{n+1}$, there exist distributions $p(\boldsymbol X\mid E)$ satisfying the high-confidence marginal assumption for which $\operatorname{argmax}_{\boldsymbol z}p(\boldsymbol z\mid E)\neq\operatorname{argmax}_{\boldsymbol z}q(\boldsymbol z\mid E)$.*
>
> *2. Distance and Divergence Bounds: Let $p(\cdot\mid E)$ and $q(\cdot\mid E)$ be denoted as $p$ and $q$ for brevity. $L_p$ Distance ($p\ge1$): For $n>1$, $D_p(p,q)<((n-1)^p+2n)^{1/p}\epsilon$. Specifically, for Total Variation Distance ($D_{TV}(p,q)=\frac12D_1(p,q)$): $D_{TV}(p,q)<\frac{3n-1}{2}\epsilon$. Forward KL Divergence: For $n>1$, $D_{\mathrm{KL}}(p\|q)<(n-1)\bigl(H_b(\epsilon)+\epsilon\ln(|\mathcal V|-1)\bigr)$, where $H_b(\epsilon)=-\epsilon\ln\epsilon-(1-\epsilon)\ln(1-\epsilon)$ is the binary entropy function, and $|\mathcal V|$ is the size of the vocabulary.*

`[fuente: paper §3.3 p.6, Teorema 1; demostración en Apéndice A, que termina en la p.14]`

Condiciones y alcance, tal como están en el paper:

- La hipótesis es sobre **una** secuencia $\boldsymbol x^*$ con las $n$ marginales por encima de $1-\epsilon$. La conclusión es sobre el argmax de la conjunta del modelo, no sobre la distribución de los datos ni sobre calidad. `[fuente: Teorema 1]`
- **Remark 1 (Apéndice A, p.14):** el teorema "relies on $p_\theta(X_{i_1},\dots,X_{i_n}\mid E)$ being a well-defined joint probability mass function"; "In practice, while MDM may not strictly satisfy this property, its behavior typically offers a close approximation. The theorem holds for an idealized $p_\theta$". Y la cota viene de un análisis de peor caso: "The condition identifies a threshold beyond which guarantees break down in the worst case, but practical performance can be more robust". `[fuente: App. A, Remark 1, p.14]`
- La demostración de la parte 1 usa Bonferroni y exige $1-n\epsilon\ge\epsilon$. El enunciado dice $(n+1)\epsilon\le1$ y el texto de la prueba dice "The theorem assumes $(n+1)\epsilon<1$": inconsistencia menor de $\le$ contra $<$. La estrechez (Paso 3) se construye con $\mathcal V=\{0,1\}$. `[fuente: App. A, Pasos 2-3]`
- Paso 4 de la demostración: $D_{\mathrm{KL}}(p\|q)=I(X_{i_1};\dots;X_{i_n}\mid E)$, la correlación total condicional de las posiciones reveladas. `[fuente: App. A, Paso 4, p.14]`

Qué se puede y qué no se puede derivar (aritmética y lectura nuestras):

- **Umbral y teorema.** La regla `threshold` revela $n=|\{i: c^i\ge\tau\}|$ posiciones; con $\epsilon:=1-\tau$ las hipótesis valen por posición (salvo el borde $\ge$ contra $>$), y la condición queda $(n+1)(1-\tau)\le1$, o sea $n\le\frac{1}{1-\tau}-1$. Eso da: $\tau=0{,}95\to19$; $0{,}9\to9$; $0{,}8\to4$; $0{,}7\to2$; $0{,}5\to1$. Estas cifras **no están en el paper**; coinciden con las del borrador [[ref-extension-fastdllm]] (§2: 9 con τ=0,9 y 2 con τ=0,7). `[hipótesis: derivado del teorema, aritmética propia]`
- La regla `threshold` **no impone** ese tope: con bloque de 32 puede revelar más de $n$ posiciones en un paso, y entonces el teorema no dice nada (no dice que falle). El paper reporta el promedio de tokens por paso (Fig. 5a: 3,25 con τ=0,9) pero no la distribución ni el máximo de $n$. `[fuente: Fig. 5, PDF p.8]` Quien sí impone la condición por construcción es `factor` (con $f=1$).
- El teorema es sobre greedy (argmax). No cubre muestreo con temperatura > 0 (el código usa `temperature=0` en la evaluación, `eval_llada.py` L341-348) ni el cache aproximado (que cambia el propio $p_\theta$). `[hipótesis: alcance del enunciado, no discutido en el paper]`
- Para español: el paper no trata subpalabras. Del teorema se sigue que revelar juntas piezas de una palabra con alta confianza es equivalente, en el sentido del argmax de la conjunta idealizada, a revelarlas en secuencia mientras valga la condición; el riesgo aparece con confianzas no altas o con $n$ grande. `[hipótesis: implicación nuestra, no medida]`

## Cómputo (nominal vs real)

- **Pasos/NFE nominales que reporta:** casi todo está en tokens/s; el NFE aparece en Fig. 5b (pasos de inferencia contra umbral) y en la Tabla 8 (un único ejemplo de GSM8K: NFE 9, 12 y 20 con τ=0,7, 0,8 y 0,9). Tokens por paso promedio en Fig. 5a (GSM8K 5-shot; el caption no nombra el modelo): 7,01 / 6,17 / 5,12 / 4,24 / 3,25 / 1,00 para τ=0,5 / 0,6 / 0,7 / 0,8 / 0,9 / 1,0 (etiquetas leídas de la figura). `[fuente: Tabla 8 p.15; Fig. 5 p.8]`
- **Forward passes reales:** el código los cuenta (`nfe`, ver arriba) pero el paper no los usa como métrica principal. El Alg. 1 define $T$ como pasos por bloque, tope que el código solo respeta en DualCache.
- **Cache usado:** el default declarado es PrefixCache con bloque 32 y τ=0,9 ("Unless otherwise specified", §4.1). Qué modo usan las columnas "+Cache" y "+Cache+Parallel" de las Tablas 1 y 2: **no especificado**. `[fuente: §4.1 p.7]`
- **Métrica de velocidad:** "average number of output tokens generated per second, calculated over the full sequence until the end-of-sequence token is reached" (§4.1), en una A100 80GB, batch 1 (Fig. 1: "single batch size and no inference speedup frameworks"), con `lm-eval`. En el código: tokens que no son EOS (id 126081) de la respuesta, dividido por el tiempo de reloj total de `generate_until` (L351-367, L388-392). `[fuente: paper §4.1; eval_llada.py]`
- El tokens/s mezcla cache, paralelismo y largo de respuesta; para igualar cómputo hay que medir NFE y costo por forward por separado. `[hipótesis]`

## Modelos y benchmarks (¿idioma?)

| Modelo | Benchmark | Idioma | Tabla / sección |
|--------|-----------|--------|-----------------|
| LLaDA-8B-Instruct | GSM8K 5-shot, MATH 4-shot, HumanEval 0-shot, MBPP 3-shot; gen 256 y 512 | no reportado | Tabla 1 |
| Dream-v0-Base-7B | los mismos cuatro | no reportado | Tabla 2 |
| LLaDA-Instruct | GSM8K 5-shot y 8-shot, gen 256/512/1024 | no reportado | Tablas 4-5 |
| LLaDA-1.5 | GSM8K, MATH | no reportado | Tabla 12 |
| LLaDA-V | MathVista, MathVerse | no reportado | Tablas 3, 9, 10 |

Ids de modelo: de `eval.md` de llada y dream, no del texto del paper. El paper no declara el idioma de ningún benchmark y no incluye evaluación en español ni multilingüe (se buscó "Spanish", "multilingual", "English" en el texto: solo aparece "two English words" en el ejemplo de §2.2). Que los prompts sean en inglés es `[hipótesis]`, no verificado en el paper.

## Resultados clave

Claims del paper, todos **reportados por los autores** (no reproducidos por nosotros). Baseline "LLaDA vanilla": según `eval.md` de llada es `block_length=32`, `steps=gen_length` (un token por paso), sin cache; el texto del paper leído no lo especifica. GPU: A100 80GB. `[fuente: paper §4.1; eval.md]`

| Claim | Modelo / tarea / largo | Config y baseline | Números | Fuente |
|---|---|---|---|---|
| Hasta **27,6x** | LLaDA, GSM8K 8-shot, gen 1024 | threshold + DualCache contra LLaDA vanilla | 19,3 contra 0,7 tok/s; acc 76,0 contra 77,3 | Tablas 4-5, PDF p.9 |
| Hasta **13,3x** solo paralelo | mismo | threshold sin cache | 9,3 tok/s; acc 78,0 | Tablas 4-5; §1 |
| **8,1x / 11,0x** | LLaDA, GSM8K 5-shot, gen 256 / 512 | "+Cache+Parallel", modo de cache no especificado | 54,4 contra 6,7 y 35,3 contra 3,2 tok/s; acc 78,5 contra 79,3 y 77,2 contra 77,5 | Tabla 1, p.7 |
| **5,3x / 5,6x** | Dream-Base, GSM8K 5-shot, gen 256 / 512 | "+Cache+Parallel" | 48,2 contra 9,1 y 42,9 contra 7,7 tok/s; acc 74,8 contra 75,0 y 74,0 contra 76,0 | Tabla 2, p.8 |
| Hasta **7,8x** | Dream-Base, MBPP 3-shot, gen 512 | "+Cache+Parallel" | 73,6 contra 9,4 tok/s; acc 55,2 contra 55,6 | Tabla 2 |
| Solo cache: 2x a 3,6x | varios | "+Cache" | texto de §4.2 | §4.2 p.8 |
| Factor contra threshold | LLaDA, GSM8K y MATH, 256/512 | factor (valor de $f$ no dado en el texto) | GSM8K 256: factor acc 77,5 a 78,5 tok/s (11,7x) contra threshold acc 78,5 a 54,4 tok/s (8,1x); el texto dice "1,4-1,5x" más throughput y 1 a 3 puntos menos de acc | Tabla 11 y C.2, p.17 |
| Threshold contra tokens fijos | GSM8K 5-shot | threshold contra k=2/4/8 | "consistently outperforms"; valores de acc solo en la figura | Fig. 5, p.8 |
| Bloque 32 como mejor trade-off | LLaDA, GSM8K | cache block size 4 a 256 | cualitativo | Fig. 4, §4.3 |

Notas sobre estos números `[fuente: tablas del PDF; lectura nuestra]`:

- "Paralelo solo": el texto de §4.2 dice "often pushing speedups to 4x-6x"; en las Tablas 1-2 la columna "+Parallel" va de 1,6x a 5,8x y solo 4 de 16 celdas llegan a 4x o más (LLaDA GSM8K 512: 5,8x; LLaDA MBPP: 4,1x y 5,1x; Dream MBPP 512: 4,0x).
- Inconsistencia interna: la Tabla 12 y el texto de C.3 dan 54,1 tok/s para LLaDA GSM8K 256 con Fast-dLLM; la Tabla 1 y el texto de C.2 dan 54,4.
- "Accuracy within 1-2 points" (§4.2): en la Tabla 2 las diferencias contra el backbone van de -2,0 (GSM8K 512) a +4,9 (HumanEval 256: 49,4 a 54,3).
- Los speedups de las Tablas 4-5 crecen con el largo de prefill y de generación (§4.3); en gen 256 DualCache (46,3 tok/s) queda por debajo de PrefixCache (49,2) en Tabla 5.
- Throughput contra batch (Apéndice C.5, Fig. 9): PrefixCache da hasta unos 5x en régimen compute-bound, pero con batch grande LLaMA lo supera. `[fuente: paper §4.3, C.5; figura no cotejada]`
- Sobre estos números hay reportes de terceros en issues, no verificados por nosotros: #63 (accuracy ~2 puntos menor al correr `eval_gsm8k.sh`), #15 (diferencias de 1-2 puntos y sensibilidad a la versión de CUDA), #49 (A800: 81,53 y 59,05 tok/s en HumanEval 256/512 contra 114,1 y 73,7 del paper), #46 (baseline MBPP 14,8 del paper contra 39,2 del paper de LLaDA; sin respuesta visible), #12 y #15 (en un commit anterior HumanEval contaba tokens del prompt; respuesta del mantenedor en #12: "It is a mistake"). `[reportado en issues; no verificado]` Efecto sobre las Tablas 1-2: `[hipótesis]`, no sabemos qué commit las generó.

## Trampas

1. **DualCache y `steps` (hipótesis de mecanismo por lectura de código).** En DualCache el bloque tiene como máximo `steps_per_block` forwards (1 completo + `steps_per_block - 1` en `for i in range(1, steps_per_block)`, L266); no hay `assert` ni aviso si el bloque queda con máscaras. En los otros dos loops (`while True`) `steps` solo cumple los `assert` de divisibilidad cuando hay `threshold` o `factor`. `eval.md` de llada usa `steps=${steps}` (= `length / block_length` = 8, o sea 1 paso por bloque con 8 bloques) en DualCache+Parallel, y `eval_gsm8k.sh` usa `steps=${length}`. Los issues #54 y #59 (abiertos) reportan salida sin sentido con `steps=${steps}` y salida razonable con `steps=${length}`, lo que cuadra con el mecanismo; en #54 un mantenedor afirma que con `steps=${steps}` obtiene resultados razonables, pero el comando que pega usa `steps=${length}`. Regla práctica: con DualCache, `steps >= gen_length`. `[fuente: generate.py L266; eval.md; eval_gsm8k.sh; issues #54 #59]` Qué queda en `x` si el bloque no se completa (tokens `[MASK]` hasta la decodificación): `[hipótesis]`, no se corrió.
2. **Dream y LLaDA no tienen la misma semántica de threshold.** Tabla abajo.
3. **Dream tiene tres caminos y `use_cache` elige entre ellos, aun con `alg=entropy`.** `eval.py` rebinda `diffusion_generate` y `_sample` desde `generation_utils.py` (sin cache) o `generation_utils_block.py` (con cache) según `use_cache` (L339-345). Por eso las columnas "Dream" y "+Cache" de la Tabla 2 difieren en algo más que el cache: el baseline no usa bloques y los modos con cache sí `[hipótesis]` (suponiendo que el paper corrió este código). En LLaDA, en cambio, el baseline ya es semi-AR con bloque 32. El issue #20 (cerrado) lo confirma: el mantenedor dice que con cache usan decodificación semi-autoregresiva por el cache por bloques y que "performance will be better with the block-wise decoding".
4. **`factor`: off-by-one respecto del pseudocódigo (L414-415).** Tras el `for` de L410-412, `if top_i == 0 or top_i == len(threshs)-1: top_i += 1` junta dos casos distintos: "ninguna posición falló" (`top_i` termina en `len-1`, y +1 es correcto) y "falló justo la última" (`top_i` también es `len-1`, pero +1 la incluye aunque incumple). Ejemplo a mano con $f=1$ y confianzas ordenadas $[0{,}9, 0{,}2]$: regla del paper, $n=1$ ($2\cdot0{,}1=0{,}2<1$ cumple; $3\cdot0{,}8=2{,}4\ge1$ no) revela 1; el código, con `threshs=[-1, 0,667]`, corta en `top_i=1=len-1`, suma 1 y revela 2. Con $m=3$ y $[0{,}99, 0{,}98, 0{,}50]$ revela 3 en vez de 2. Es decir, cuando solo la menos confiable del bloque incumple, el código la revela igual. `[fuente: generate.py L402-415; verificado con una transcripción del bucle a Python puro, no con el código original ni torch]` Si afectó la Tabla 11: `[hipótesis]`, desconocido. Además: usa un bucle Python por fila con `.item()` (sincroniza GPU), lo que puede afectar el throughput comparado de `factor` contra `threshold` `[hipótesis]`.
5. **Hace falta el modeling vendorizado.** `eval_llada.py` importa `LLaDAModelLM` de `model/modeling_llada.py` del repo (L37), que agrega `replace_position` (escritura in situ del cache, L732-752) y tiene comentado el `assert` de "KV cache no soportado" (L1384). Los loops con cache no funcionan con el `modeling_llada.py` que baja `trust_remote_code` del HF Hub `[hipótesis]`: [[llada-8b]] documenta que el del hub asserta que no hay KV cache. Dream igual: `model/modeling_dream.py` vendorizado con `dual_cache` y `replace_position`.
6. **Precisión.** LLaDA: `torch.bfloat16` fijo (`eval_llada.py` L102, `generate.py` main L428). Dream: `dtype="auto"`, y el `config.json` de Dream-v0-Base-7B declara bfloat16. La confianza en LLaDA se calcula en float64 (L320); según [[llada-8b]] el `generate.py` oficial la calcula en el dtype de los logits, y en Dream también ([[dream-7b]], `sample_tokens`, L88): qué posiciones cruzan τ puede depender de eso `[hipótesis]`. En fp16 (RTX 2060, Turing) la estabilidad no está verificada. `flash-attn` es opcional: `modeling_llada.py` lo importa en un `try` y cae a SDPA si falta el módulo (L615-621); si estuviera instalado pero la GPU no lo soportara, el fallback no se activa `[hipótesis]`. Memoria: `softmax` en float64 sobre los logits de toda la secuencia en el paso completo de cada bloque ocupa $L\cdot V\cdot8$ B por tensor (el cast a float64 y la salida); con $V=126464$ ($L=512$) son unos 0,5 GB cada uno `[hipótesis: aritmética, no medido]`.
7. **Versiones.** `v1/requirements.txt`: `transformers==4.49.0`, `lm_eval==0.4.8`, `accelerate==0.34.2`, `antlr4-python3-runtime==4.11`, `pydantic==2.10.6`, más `math_verify`, `sympy`, `hf_xet`, `gradio` sin pin; no pinea `torch`. El README de LLaDA pide `transformers==4.38.2` y el de Dream `transformers==4.46.2` con `torch==2.5.1`. Hay tres pines distintos; el de Fast-dLLM es el único pensado para los archivos vendorizados `[hipótesis]`. El `replace_position` de LLaDA lleva el comentario "a hack mitigation of an issue in transformers 4.39.x" (L1586). Reproducibilidad: en #15 un usuario reporta diferencias de 1-2 puntos y que la versión de CUDA cambia resultados `[reportado en issue]`.
8. **El código de hoy no es el del paper.** El repo cambió tras mayo de 2025 (issues #12, #15, #49 sobre conteo de tokens y velocidad). Antes de comparar contra las tablas, fijar el commit y anotarlo en el manifest de cada run.
9. **Harness y métrica.** (a) `eval_llada.py` suma `nfe` una vez por fila del batch en una rama (L366) y una vez por batch en otra (L354), y el default del constructor es `batch_size=32` (L55): el valor efectivo lo fija `--batch_size` de `lm-eval` y los `.sh` de LLaDA no lo pasan `[no verificado]`. (b) Con batch > 1 el harness arma un `attention_mask` de padding (L332) que los `generate*` nunca reciben, y `attention()` llama a la atención con `attn_mask=None`, así que el padding a izquierda quedaría sin enmascarar `[hipótesis]`; es compatible con el issue #39 (abierto), donde la accuracy cambia con el batch size (HumanEval 43,29 con 2 contra 42,07 con 4). (c) `temperature` está fijo en 0 en el harness; con `temperature>0`, `generate*` toma `x0` por Gumbel pero la confianza sigue siendo la probabilidad limpia del token muestreado (L314-321), fuera del alcance del teorema. (d) Con `remasking='random'` y `threshold` la confianza es aleatoria. (e) Issue #66 (abierto): con DualCache HumanEval da 0 salvo con la tarea `humaneval_instruct` `[reportado en issue]`.

Semántica de threshold, LLaDA contra Dream `[fuente: generate.py; generation_utils.py; generation_utils_block.py; eval.py; lectura propia, no ejecutado]`:

| | LLaDA `generate*` | Dream sin cache (`generation_utils.py`) | Dream con cache (`generation_utils_block.py`) |
|---|---|---|---|
| Bloques | `block_length` (los `.sh` usan 32) | **no hay**: secuencia entera | 32 por default (`kwargs.get`, L374); `eval.py` no lo pasa (no aparece en `eval.py`) y `eval.md` lo usa solo para calcular `steps` |
| Regla con `alg=confidence_threshold` | todas las del bloque con conf >= τ, más la mejor; sin tope | cuota por paso `masked/steps` (+ arrastre) sobre toda la secuencia; se descartan las < τ salvo la primera; los descartados pasan al paso siguiente (L448-462) | `topk` con k = máscaras del bloque; se descartan las < τ salvo la primera (L511-520); equivale a threshold sin tope |
| Rol de `steps` | solo tope por bloque en DualCache (L266) | fija la cuota; `assert masked % steps == 0` (L418); `steps += 1` al final si quedan descartados (L461) | irrelevante con threshold (`while True`, L471) |
| Primer paso del bloque | forward completo con la regla normal | no aplica | forward completo que **fuerza** la primera posición del bloque, `x[:, block_start] = x0[:, block_start]` (L456), sin mirar confianza |
| Logits | directos | corridos una posición: `cat([logits[:, :1], logits[:, :-1]])` (L426) | igual (L454, L494); por eso se fuerza la primera posición del bloque `[hipótesis]` |
| Batch | > 1 con reservas (Trampas 9) | 1 (`assert`, L419) | 1 (indexa `[0]`, L517-520) |
| Confianza | float64 (L320) | dtype de los logits (L88) | dtype de los logits (L88) |
| Orden del baseline | confianza máxima, `top-k` | `alg=entropy`: neg-entropía | cualquier `alg` distinto de `confidence_threshold` cae en neg-entropía (L532): `origin`, `maskgit_plus` y `topk_margin` colapsan a `entropy` |
| Contador de NFE | `nfe` devuelto | `used steps` impreso (L499) | ninguno |

## Relevancia para nuestro proyecto

- Define el régimen de Etapa 2: bloques, τ y modos de cache. [[ref-extension-fastdllm]] (§5) propone LLaDA-8B-Instruct y Dream-7B con Fast-dLLM, bloque 32, τ en {0,5; 0,7; 0,8; 0,9; 0,95} y sin cache / PrefixCache / DualCache; esta nota es la base técnica de ese diseño.
- Familia: count rule `threshold` (y `factor`) con grouping `co-reveal` como baseline `[hipótesis]`; los baselines de k fijo de Fig. 5 son `top-k` x `co-reveal`. No hay noción de palabra, así que un `word-serial` / `word-gated` se enchufa en `get_transfer_index` (ver Inferencia).
- Cotejo con documentos internos: el glosario dice que los detalles de `factor` "no están en nuestros documentos"; acá están (Mecanismo y `factor` en código). La cifra "9 posiciones con τ=0,9 y 2 con τ=0,7" de [[count-rule]] y [[ref-extension-fastdllm]] es consistente con el Teorema 1 por la aritmética de arriba, con la salvedad de que el teorema habla del argmax de una conjunta idealizada, no de calidad ni de costo de co-revelar.
- Qué podríamos observar `[hipótesis]`: en cada paso, $n$ (posiciones reveladas) contra el tope $\frac1{1-\tau}-1$, y qué fracción de pasos lo excede, en español y en inglés; si las piezas de una palabra entran juntas dentro del tope o lo rompen; NFE real por bloque y por modo de cache.
- Reutilizable: el contrato de `get_transfer_index`; los loops de PrefixCache y DualCache como referencia de cuándo se refresca el cache; el contador `nfe`. Para comparar planners a cómputo igualado hay que escribir un único loop propio y no usar los caminos de cada modelo, que no son equivalentes (tabla de arriba): coincide con la recomendación abierta en [[open-questions]] sobre el harness `[hipótesis]`.
- Límites: el paper no evalúa español ni idiomas de alta fertility; no hay evidencia sobre cómo se comporta la regla de umbral con subpalabras. Los speedups reportados son contra un baseline de un token por paso y con tokens/s, no contra otros planners ni a NFE igualado.

## No verificado y preguntas abiertas

- Qué commit del repo generó cada tabla del paper; qué modo de cache usan las Tablas 1-2; cuál es el baseline exacto (bloque, `steps`) en el texto del paper.
- Valor de $f$ en la Tabla 11 (el script usa `factor=1.0`, Fig. 8c marca un punto "Selected" sin valor en el texto); si los resultados de factor se vieron afectados por el off-by-one de Trampas 4.
- Si la columna "+Parallel" de Dream (Tabla 2) corrió por el camino global con cuota (sin bloques) del repo actual.
- Distribución y máximo de $n$ por paso con τ=0,9 (el paper solo da el promedio).
- Efecto de `>=` contra `>` en el umbral y de float64 contra bf16 en la confianza.
- Issue #52 (abierto): un perfil de DualCache+Parallel mostraría solo renovaciones del cache y ninguna reutilización con el comando de `eval_gsm8k.sh`; sin resolver, y no sabemos con qué `steps`.
- Cualquier cosa de "Trampas" marcada `[hipótesis]` o `[reportado en issue]`.
- Tabla 12, Fig. 4, Fig. 8, Fig. 9 y Apéndice C.5 no se cotejaron contra el PDF.
- Venue de publicación del paper.
- Nada del código se ejecutó. Las conclusiones no fueron revisadas por una persona.

## Verificación (qué se cotejó contra el PDF)

Texto completo leído desde el HTML de arXiv v3 (LaTeXML); las páginas del PDF v3 que se miraron como imagen: 6-10 y 14-18.

- [x] Mecanismo descrito: Teorema 1, Alg. 1 y definición de `factor` cotejados con p.6 del PDF; §3.2 solo desde el HTML.
- [x] Números de resultados: Tablas 1, 2, 3, 4, 5, 8, 9, 10 y 11, Fig. 5 (etiquetas) y Remark 1 cotejados con el PDF. **No** cotejados con el PDF: Tabla 12, Fig. 4 (valores), Fig. 7-9, Apéndice C.5.
- [x] Benchmarks e idiomas: el paper no declara idioma.
- [x] Qué mide la velocidad reportada: §4.1 y `eval_llada.py`.

`verified_against_pdf: false` porque el cotejo es parcial. Verificó: claude-code, 2026-10-17, sin revisión humana.

## Fuentes

- Paper: https://arxiv.org/abs/2505.22618 (v3), PDF https://arxiv.org/pdf/2505.22618v3, HTML https://arxiv.org/html/2505.22618
- Código: https://github.com/NVlabs/Fast-dLLM @ `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b`: `v1/README.md`, `v1/requirements.txt`, `v1/llada/{generate.py, eval_llada.py, eval.md, eval_gsm8k.sh, chat.py, model/modeling_llada.py}`, `v1/dream/{eval.py, eval.md, eval_gsm8k.sh, model/generation_utils.py, model/generation_utils_block.py, model/modeling_dream.py}`
- Modelos en HF (solo `config.json` y SHA de la API): https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct @ `08b83a6feb34df1a6011b80c3c00c7563e963b07` (vocab 126464, mask 126336, EOS/pad 126081); https://huggingface.co/Dream-org/Dream-v0-Base-7B @ `6572adb5535263e4d1a337b56942ba48b6dee2a9` (vocab 152064, mask 151666, `torch_dtype` bfloat16)
- READMEs para pines de versión: https://github.com/ML-GSAI/LLaDA (`transformers==4.38.2`), https://github.com/DreamLM/Dream (`transformers==4.46.2`, `torch==2.5.1`)
- Issues de NVlabs/Fast-dLLM leídos: #12, #15, #19, #20, #39, #46, #49, #52, #54, #59, #61, #63, #66 (https://github.com/NVlabs/Fast-dLLM/issues/<n>); son reportes de terceros, no verificados por nosotros.
- Notas del vault: [[llada-8b]], [[ref-dllm-resumen]], [[ref-extension-fastdllm]], [[count-rule]], [[nfe]], [[glossary]].
