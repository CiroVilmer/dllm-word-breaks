---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, bench, harness]
stage: 2
related: ["[[ADR-0004-research-before-doing]]", "[[2026-11-02-harness-readiness-audit]]", "[[2026-10-25-eval-bench-design]]"]
---

# Bench: rate `topk` y `eos_suppress` por grupo de celdas

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Escrita antes del código. Paquete chico (WP-E parcial de [[2026-11-02-harness-readiness-audit]]): sin `logits_eos_inf` ni clave de agrupamiento.

## Pregunta

Cómo agregar al formato de spec del bench (`configs/experiments/<exp>.yaml`) un rate de k tokens fijos por paso (`{kind: topk, k: [...]}`) y la supresión de confianza del EOS de LLaDA por grupo (`eos_suppress: true|false`), de forma aditiva y sin cambiar los `cell_id` ni los run ids de h001.

## Notas del vault y código existente consultados

- `specs/comparison_experiment/decisions/01-experiments-and-questions.md` (E3a-1: top-k con k ∈ {1, 2, 4, 8}) y `03-models.md` §2 y §4 (LLaDA: supresión del EOS por tarea, como EVAL.md: on para matemática, off para MMLU-ProX; el piloto decide IFEval/FLORES).
- [[2026-11-02-harness-readiness-audit]] filas "top-k con k fijo" y "LLaDA supresión del EOS por tarea": ambas "parcial", tamaño S.
- Código (en `main` @ 9a5a844):
  - `bench/spec.py`: `RATE_KEYS` (L51-55) con `threshold`, `steps_fraction`, `autoregressive`; `_slug` (L268-275); `_config` (L278-298); `make_cell_id` hashea `asdict(resolve_defaults(cfg))` salvo `OMIT_WHEN_DEFAULT = ("pairs_with",)` (L303, L325-345).
  - `runs/config.py`: `RunConfig.k` (L41) y `RunConfig.no_eos_suppress` (L48) ya existen; `no_eos_suppress` está en el hash del `cell_id` desde siempre (no está en `OMIT_WHEN_DEFAULT`), con valor `False` en todas las celdas de h001.
  - `validate_config` (config.py L62-127): rechaza `--k` en AR (L84-91), `--no-eos-suppress` en un modelo cuyo perfil no lo soporta (L101-102), pero **no** detecta "supresión on" pedida explícitamente en un modelo sin ella (es el default de `RunConfig`).
  - `runs/profiles.py`: `validate_dream` exige `--steps` (L155-164), así que rechaza `topk` con k; LLaDA (`supports_eos_suppress=True`, L322) pasa su flag al loader (`loader_kwargs`, L320), que construye el adapter con o sin `begin_suppress_ids` (`models/llada.py` L51, L68); `llada_regime` registra `begin_suppress_ids` en el manifest (L76-86).
  - `bench/plan.py`: `_cell_problems` (L287-307) y el chequeo de run ids duplicados (L323-325); `group_key` usa `loader_kwargs`, así que on/off de LLaDA ya son cargas distintas (L105-110); estimación de horas: `fallback_s_per_sample` (L247-251) y `unmeasured` sólo para AR (L340-348).
  - Aguas abajo: `metrics/broken_words.py` `_SLUG_RE` (L103) sólo reconoce `tau…|steps…|ar` para extraer el `tag` del slug; `decoding_fields` (L105-140) define el grupo del contraste pareado (`analysis/paired.py`) y no tiene campo de EOS: sólo el `tag` separa grupos.
  - `decoding/planners/count.py` `TopK.choose` (L27-31): `order[: self.k]`; con menos de k candidatos revela todos los que quedan, sin error ni registro del faltante. Los candidatos son las máscaras de la ventana actual (`decoding/loop.py` L211); en Fast-dLLM v2 la ventana es el sub-bloque de 8 (`decoding/windows.py` `AbsoluteAlignedBlocks`), y el primer sub-bloque puede incluir la cola del prompt.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| LLaDA EVAL.md (vía `03-models.md` §4, leído por un subagente, no por mí) | https://github.com/ML-GSAI/LLaDA/blob/main/EVAL.md | Supresión del EOS por tarea [fuente: 03-models.md §4, vía subagente; no verificado por mí] |

No hace falta más investigación externa: el paquete sólo expone en el spec opciones que el CLI ya tiene (`scripts/run.py --planner topk --k K`, `--no-eos-suppress`).

## Qué existe

Todo lo de decodificación existe; falta sólo el formato del spec, su validación en `plan` y el parseo del slug aguas abajo. Se reutiliza `RunConfig`, `validate_config` y los perfiles; no se toca ninguna regla de conteo.

## Enfoque elegido

1. **`rate: {kind: topk, k: [1, 2, 4, 8]}`** → `RunConfig(planner="topk", k=k)` (sin `steps`). k: lista no vacía de enteros >= 1. Slug `k<k>` (p. ej. `k4`): no puede chocar con `tau…`, `steps…` ni `ar` porque el prefijo de la parte de rate es distinto. La validez por modelo sale de `validate_config` y los perfiles (Dream lo rechaza por `validate_dream`; AR por el chequeo de rate kind de `plan`); ningún nombre de modelo en el parser. Se agrega `k\d+` a `_SLUG_RE` para que el `tag` siga leyéndose de un slug `k4-<tag>`.
2. **`eos_suppress: true|false`** por grupo → `RunConfig.no_eos_suppress = not eos_suppress`. Ausente = default de hoy (on en LLaDA): mismo `RunConfig`, mismo `cell_id`, mismo run id. `true` explícito da el mismo `cell_id` que ausente (es la misma decodificación). Sólo bool. `plan` rechaza la clave (true o false) en un modelo cuyo perfil no tiene `supports_eos_suppress`.
3. **Run ids distintos**: si la supresión efectiva es off, el slug lleva `-noeos` después de la parte de rate (y antes del `tag`): `steps128-noeos`, `k2-noeos-greedy`. Alternativa descartada: exigir `tag`. Motivo: `decoding_fields` sólo separa grupos del contraste pareado por el `tag` que `cell_tag` lee del slug; con `-noeos` en la posición del tag, una celda off y una on del mismo modelo quedan en grupos pareados distintos (cada uno con su referencia) sin depender de que el humano ponga un tag, y el run id dice qué se corrió. Como el `tag` que reporta `cell_tag` pasa a ser `noeos` o `noeos-<tag>`, un `tag` del usuario podría imitar el marcador. El chequeo de run ids duplicados de `plan` sólo lo detecta si los dos grupos tienen el mismo rate: con rates distintos (p. ej. `steps_fraction: [1]` con `eos_suppress: false` y `topk: [2]` con `tag: noeos`) no hay choque de run id, y la celda con supresión on se parearía contra la referencia off sin aviso (lo encontró la revisión independiente del commit 19d42c7). Por eso `load_spec` rechaza un `tag` igual a `noeos` o que empiece con `noeos-` (reservado).
4. **Salida de `plan`**: en las filas de modelos con `supports_eos_suppress`, después del run id: `eos_suppress=on (default)`, `eos_suppress=on` o `eos_suppress=off`, para que un default silencioso se vea.
5. **Horas**: las celdas dLLM sin historia usan `fallback` (constantes `[hipótesis]`, por diseño, plan.py L11-15), no `unmeasured`; no se cambia. `fallback_s_per_sample` usa `steps or max_new_tokens`, así que un k=8 se estimaría como k=1; se escala por `ceil(max_new_tokens / k)` [hipótesis: forwards ≈ max_new/k; en v2 con k que no divide 8 hay más].

## Preguntas abiertas

- `reference_kind` (`metrics/broken_words.py` L68-99) no toma top-k k=1 como referencia: un barrido E3a sólo-topk queda `no_reference` en `paired.csv`; en v2 un grupo topk sin tag se parea contra la celda `tau1.0` si está en el mismo spec. Decidir si k=1 es la referencia de E3a.
- TopK con menos de k candidatos revela los que quedan y no registra el faltante; E3b ("si hay menos elegibles, se reporta el faltante") necesita ese registro.
- En v2 un k > 8 equivale a k = 8 (la ventana es el sub-bloque); en LLaDA con bloque 32, k > 32 equivale a 32. Resuelto tras la revisión: `plan` lo rechaza leyendo `window_size` del `regime` del perfil (v2: 8; Qwen3 MDLM y LLaDA: el bloque efectivo; Dream: el canvas, aunque Dream ya rechaza `topk`).
- `logits_eos_inf` (HumanEval) queda fuera de este paquete.
