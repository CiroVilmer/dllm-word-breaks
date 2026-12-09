# ruff: noqa: E501
"""Builds the Spanish PDF of the ft-es speed report (phase 1 and phase 2). Run from the repository root
after derive.py and figures.py:

    uv run --no-project --with reportlab --with pillow python reports/experiment_3_ft_es/speed_options/build_pdf.py

Every printed number comes from one of four registered helpers that check_numbers.py replays:
- V / CI: a cell of a CSV (data/*.csv of this folder, or a results file of the speed plan);
- RAT / DIF: a ratio or a difference of two cells of the same file (the difference is signed);
- LIT: a literal that must occur in a named file (manifest, plan note, spec);
- SES: a fact of the VM sessions that no file holds (printed with its source; check_numbers lists them
  as not verifiable).
Design constants (items, batches, configurations, passes, resamples, repeats) are cells of data/design.csv.
Layout from reports/experiment_1/pdfkit.py. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "reports" / "experiment_1"))

import pdfkit  # noqa: E402

pdfkit.HEADER = "Experimento 3 (ft-es) · velocidad del modelo con adapter: fase 1 y fase 2 · sin revisión humana"

from pdfkit import TEXT_W, Doc, box, btable, bullets, figure, heading, para  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import KeepTogether, PageBreak, Spacer  # noqa: E402

PDF = HERE / "ft-es-velocidad.pdf"
SD = "reports/experiment_3_ft_es/speed_options/data"
FG = "reports/experiment_3_ft_es/speed_options/figures"
P2B32 = "results/ft-es/speed/phase2-b32"
P2B1 = "results/ft-es/speed/phase2-b1"
FWD = "results/ft-es/speed/fwd-bench"
CP1T = "results/ft-es/checkpoint-1/tables/timing/timing.csv"
SPEC = "configs/experiments/ft-es-c1-mgsm-es.yaml"
PLAN = "vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md"
EVAL = "vault/30-experiments/2026-12-05-ft-es-eval.md"
PSP = f"{SD}/phase2_speed.csv"
FM = f"{SD}/fwd_memory.csv"
HL = f"{SD}/headline.csv"
PVM = f"{SD}/projection_vs_measured.csv"
DEC = f"{SD}/phase2_decomposition.csv"
FT = f"{SD}/fwd_timing.csv"
FP = f"{SD}/fwd_profile.csv"
FPT = f"{SD}/fwd_profile_total.csv"
RS = f"{SD}/row_slots_policy.csv"
MS = f"{SD}/merge_precision_summary.csv"
VAL = f"{SD}/validation.csv"
DS = f"{SD}/design.csv"
CP1FT = f"{SD}/forward_times.csv"
CP1RS = f"{SD}/row_slots.csv"
M = "<i>[medido]</i>"
H = "<i>[hipótesis]</i>"
X = "<i>[medido; cociente o diferencia calculados en data/]</i>"
MINUS = "−"

N_VRAM = '"vram_gib": 22.03'
N_NEAR = '"near_tau": 0.02'
N_MAXTOK = '"max_new_tokens": 512'
V0, V1, V2 = "M0", "PEFT fp32 (hoy)", "PEFT bf16"
V3, V4 = "fusionado en el lugar", "pesos fusionados"

# ---------------------------------------------------------------- number registry
REG: list[dict] = []
_cache: dict[str, list[dict]] = {}


def rows(rel: str) -> list[dict]:
    if rel not in _cache:
        with open(ROOT / rel, encoding="utf-8", newline="") as fh:
            _cache[rel] = list(csv.DictReader(fh))
    return _cache[rel]


def pick(rel: str, sel: dict) -> dict:
    hit = [r for r in rows(rel) if all(r[k] == v for k, v in sel.items())]
    if len(hit) != 1:
        raise SystemExit(f"{rel}: {len(hit)} rows match {sel}")
    return hit[0]


def es(x: float, d: int) -> str:
    """Spanish number: decimal comma, thousands dot, true minus sign; no negative zero."""
    if abs(round(x, d)) == 0:
        x = 0.0
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", MINUS)


def fmt(x: float | str, kind: str) -> str:
    """Kinds: str; int; fN (N decimals); pcN (100 x); relN (100 (x - 1)); arelN (|100 (x - 1)|);
    invN (1 / x). A trailing "s" adds an explicit sign (+ for positive values)."""
    if kind == "str":
        return str(x)
    v = float(x)
    signed = kind.endswith("s")
    k = kind[:-1] if signed else kind
    if k == "int":
        v, d = round(v), 0
    elif k.startswith("arel"):
        v, d = abs(100 * (v - 1)), int(k[4:])
    elif k.startswith("rel"):
        v, d = 100 * (v - 1), int(k[3:])
    elif k.startswith("pc"):
        v, d = 100 * v, int(k[2:])
    elif k.startswith("inv"):
        v, d = 1 / v, int(k[3:])
    elif k.startswith("f"):
        d = int(k[1:])
    else:
        raise ValueError(kind)
    s = es(v, d)
    if signed and not s.startswith(MINUS) and s.strip("0,") != "":
        s = "+" + s
    return s


def V(rel: str, col: str, kind: str, **sel) -> str:
    raw = pick(rel, sel)[col]
    if raw == "":
        raise SystemExit(f"{rel} {col} {sel}: empty cell")
    s = fmt(raw if kind == "str" else float(raw), kind)
    REG.append({"type": "csv", "src": rel, "sel": sel, "col": col, "kind": kind, "text": s})
    return s


def CI(rel: str, cols: tuple[str, str, str], kind: str, **sel) -> str:
    v, lo, hi = (V(rel, c, kind, **sel) for c in cols)
    return f"{v} [{lo}; {hi}]"


def RAT(rel: str, col: str, kind: str, num: dict, den: dict) -> str:
    a, b = float(pick(rel, num)[col]), float(pick(rel, den)[col])
    s = fmt(a / b, kind)
    REG.append(
        {"type": "ratio", "src": rel, "col": col, "num": num, "den": den, "kind": kind, "text": s}
    )
    return s


def DIF(rel: str, col: str, kind: str, a: dict, b: dict) -> str:
    """a - b, signed (kind should end in s)."""
    x, y = float(pick(rel, a)[col]), float(pick(rel, b)[col])
    s = fmt(x - y, kind)
    REG.append({"type": "diff", "src": rel, "col": col, "a": a, "b": b, "kind": kind, "text": s})
    return s


def LIT(rel: str, needle: str, printed: str) -> str:
    text = (ROOT / rel).read_text(encoding="utf-8")
    if needle not in text:
        raise SystemExit(f"{rel}: literal not found: {needle!r}")
    REG.append({"type": "lit", "src": rel, "needle": needle, "text": printed})
    return printed


def SES(printed: str, source: str) -> str:
    REG.append({"type": "ses", "source": source, "text": printed})
    return printed


def tau() -> str:
    return LIT(SPEC, "PARD tau 0.9", "0,9")


def SPV(B: int, variant: str, policy: str, col: str, kind: str) -> str:
    return V(PSP, col, kind, B=str(B), variant=variant, policy=policy)


def SPR(B: int, variant: str, policy: str, kind: str) -> str:
    return V(PSP, "ratio_same_mean", kind, B=str(B), variant=variant, policy=policy)


# ---------------------------------------------------------------- layout helpers
ST: list = []
_pending: list = []


def sec(text, num_, level=1, newpage=True):
    while _pending:
        ST.append(_pending.pop(0))
    if level == 1 and newpage and ST:
        ST.append(PageBreak())
    _pending.append(heading(text, level, num_))


def _push(flowables):
    if _pending:
        first, *rest = flowables
        inner = first._content if isinstance(first, KeepTogether) else [first]
        ST.append(KeepTogether([*_pending, *inner]))
        _pending.clear()
        ST.extend(rest)
    else:
        ST.extend(flowables)


def g(text):
    return str(text).replace("→", "<font name='Mono'>→</font>")


def P(text, style="body"):
    _push([para(g(text), style)])


def BUL(items):
    _push(bullets([g(t) for t in items]))


def BOX(title, paragraphs):
    _push([box(g(title), [g(t) for t in paragraphs])])


def mono(s, size=8.0):
    return f"<font name='Mono' size='{size}'>{escape(str(s))}</font>"


def src_line(sources):
    files = ", ".join(mono(s, 6.9) for s in sources)
    return f"<font color='#555555' size='7.4'>Fuente: {files}</font>"


def TAB(header, body, widths, caption, sources, note="", **kw):
    caption = caption[:1].upper() + caption[1:]
    cap = f"{g(caption)}<br/>{src_line(sources)}" if sources else g(caption)
    _push(
        btable(
            [g(h) for h in header],
            [[g(c) for c in r] for r in body],
            widths,
            cap,
            g(note),
            {},
            **kw,
        )
    )


def FIG(rel, caption, note="", sources=None, width=TEXT_W, max_h=None):
    caption = caption[:1].upper() + caption[1:]
    cap = f"{g(caption)}<br/>{src_line(sources or [rel])}"
    _push(figure(ROOT / rel, cap, g(note), {}, width=width, max_h=max_h))


def W(*fr):
    return [f * TEXT_W for f in fr]


# ---------------------------------------------------------------- front matter
def cover():
    ST.append(Spacer(1, 22))
    ST.append(
        para(
            "Experimento 3 (ft-es): velocidad del modelo con adapter LoRA, fase 1 y fase 2", "title"
        )
    )
    # the measurement day: the phase 1 run's start (the reader's own manifest is rewritten on rerun)
    day = LIT(
        "results/ft-es/speed/fwd-bench/manifest.json", '"started_at": "2026-12-06T', "2026-12-06"
    )
    ST.append(
        para(
            f"M0 (Nemotron-Labs-Diffusion-3B sin adapter) frente a M2 (el mismo modelo con el adapter de PARD) · MGSM-es, PARD τ = {tau()} · medido el {day} en una L4",
            "subtitle",
        )
    )
    ST.append(Spacer(1, 8))
    BOX(
        "Sin revisión humana. Cómo leer este documento",
        [
            "<b>Sin revisión humana.</b> Ningún número ni lectura de este documento lo revisó una persona. Lo corrió Claude Code por SSH en la L4 con el OK de Ciro, y lo redactó Claude Code.",
            f"Etiquetas: {M} lo midió el experimento en la L4; {X} es un cociente o una diferencia de dos celdas medidas (la tabla de data/ que lo calcula tiene la fórmula); {H} es una proyección o una interpretación sin medir; <i>[fuente: …]</i> viene de un documento leído. Los datos de las sesiones de la VM (horas, precio) no están en ningún archivo: se citan como operaciones de la VM, log de la sesión.",
        ],
    )


# ---------------------------------------------------------------- 1. resumen
HEADLINE_ROWS = [
    (V1, 32, "keep", "con el adapter de hoy, protocolo preregistrado (B = 32, keep)"),
    (V1, 32, "compactación", "B = 32, compactación"),
    (V1, 1, "keep", "B = 1"),
    (V3, 32, "keep", "B = 32, keep"),
    (V3, 32, "compactación", "B = 32, compactación"),
    (V3, 1, "keep", "B = 1"),
    (V4, 32, "keep", "B = 32, keep"),
    (V4, 32, "compactación", "B = 32, compactación"),
    (V4, 1, "keep", "B = 1"),
]


def s_resumen():
    sec("Resumen", "1", newpage=False)
    P(
        f"<b>Qué se midió.</b> M2 es el modelo base M0 con un adapter LoRA de rango 32 entrenado para el planner PARD. Este reporte mide cuánto tarda M2 en decodificar MGSM-es ({V(f'{SD}/design.csv', 'value', 'int', key='itens_b32')} ítems, PARD τ = {tau()}) frente a M0, con cuatro formas de calcular la parte LoRA del forward y tres políticas para las filas del batch. La fase 1 mide el costo de un forward (microbenchmark con estados reales de PARD). La fase 2 decodifica todo el conjunto con cada configuración, dos pasadas por configuración, y compara el tiempo, los forwards y la calidad. Las alternativas se explican en la sección 3.",
        "body0",
    )
    _tabla_tiempo_total()
    P(
        f"<b>Lo principal.</b> Con el adapter de hoy (PEFT fp32) M2 tarda {SPR(32, V1, 'keep', 'f2')} veces lo que M0 con el protocolo de hoy (B = 32, keep): {SPR(32, V1, 'keep', 'rel1s')} %. Con los pesos fusionados M2 tarda {SPR(32, V4, 'keep', 'f2')} veces M0 (keep) y {SPR(32, V4, 'compactación', 'f2')} veces M0 con compactación; es decir, es más rápido que M0 con el mismo protocolo {M}. Fusionar en el lugar, en cambio, queda casi a la par de M0 ({SPR(32, V3, 'keep', 'f2')} con keep). A B = 1 los pesos fusionados ganan {SPR(1, V4, 'keep', 'arel1')} % de tiempo ({SPR(1, V4, 'keep', 'f2')} de M0) y el adapter de hoy pierde {SPR(1, V1, 'keep', 'arel1')} % ({SPR(1, V1, 'keep', 'f2')}) {M}.",
        "body0",
    )
    P(
        f"<b>Dónde está el tiempo.</b> En el protocolo de hoy, las filas ociosas en el bloque ocupan {V(CP1RS, 'idle_in_block', 'pc1', model='M0')} % y las terminadas {V(CP1RS, 'finished', 'pc1', model='M0')} % de los lugares fila × forward de M0 {M}: el batch espera a su fila más lenta. Compactar las filas activas, sin tocar el adapter, baja M0 a {SPV(32, V0, 'compactación', 'ratio_today_mean', 'f2')} de su protocolo de hoy {M}. M2 hace menos forwards por batch ({V(DEC, 'batch_forwards', 'int', B='32', variant=V1, policy='keep')} frente a {V(DEC, 'batch_forwards', 'int', B='32', variant=V0, policy='keep')} de M0), pero cada forward con el adapter de hoy cuesta más (secciones 2 y 5) {M}.",
        "body0",
    )
    P(
        f"<b>Calidad (control).</b> Ninguna configuración movió los aciertos, los tokens por forward ni los NFE más allá del ruido de n = {V(f'{SD}/design.csv', 'value', 'int', key='itens_b32')} (sección 6). Pero las salidas cambian: con los pesos fusionados {V(PAIRS, 'identical_outputs_share', 'pc1', rule='variant', **{'pass': '1', 'label_a': 'M2 merged-bf16 all/keep', 'label_b': 'M2 peft-fp32 all/keep'})} % de los ítems dan la misma respuesta que con el adapter de hoy. PEFT bf16 solo tiene una proyección de la fase 1 {H}.",
        "body0",
    )
    cap = "tiempo de M2 frente a M0 con la misma política, por alternativa y régimen (B = 32 y B = 1). Diferencia = (tiempo de M2 / tiempo de M0 − 1) × 100; «× más rápido» o «× más lento» es la razón de tiempos leída en el sentido en que se lee cada caso."
    body = []
    for variant, B, pol, label in HEADLINE_ROWS:
        h = pick(HL, {"alternative": variant, "B": str(B), "policy": pol})
        if h["ratio_same"] == "":
            body.append([variant, label, "no medido", "—", "—", "—"])
            continue
        r = float(h["ratio_same"])
        ratio = V(HL, "ratio_same", "f2", alternative=variant, B=str(B), policy=pol)
        diff = V(HL, "ratio_same", "rel1s", alternative=variant, B=str(B), policy=pol) + " %"
        if r > 1:
            veces_txt = (
                V(HL, "ratio_same", "f2", alternative=variant, B=str(B), policy=pol)
                + " × más lento"
            )
        else:
            veces_txt = (
                V(HL, "ratio_same", "inv2", alternative=variant, B=str(B), policy=pol)
                + " × más rápido"
            )
        today = (
            "—"
            if h["ratio_today"] == ""
            else V(HL, "ratio_today", "f2", alternative=variant, B=str(B), policy=pol)
        )
        basis = "medido" if h["basis"] == "medido" else "proyección (hipótesis)"
        body.append([variant, label, ratio, diff, veces_txt, today + "  ·  " + basis])
    TAB(
        [
            "Alternativa",
            "Régimen",
            "Tiempo / M0 (misma política)",
            "Diferencia (%)",
            "Veces",
            "Tiempo / M0 de hoy (B = 32, keep) · base",
        ],
        body,
        W(0.17, 0.2, 0.13, 0.11, 0.17, 0.22),
        cap,
        [f"{SD}/headline.csv"],
        note=f"Tiempo / M0 de hoy: M0 con keep a B = 32 es la línea de base del protocolo preregistrado ({SPV(32, V0, 'keep', 'total_s_mean', 'f0')} s por {V(f'{SD}/design.csv', 'value', 'int', key='itens_b32')} ítems en esta corrida). Pesos fusionados y fusionado en el lugar: medidos en la fase 2 con dos pasadas; PEFT bf16: solo la proyección de la fase 1, sin medir de punta a punta.",
        font=7.6,
    )
    FIG(
        f"{FG}/fig-relacion.png",
        "Tiempo de M2 frente a M0 con la misma política. Cada alternativa tiene su color y su marca; el rombo hueco es la proyección.",
        "Menos = más rápido que M0. Las etiquetas son el cociente de la tabla de arriba.",
        [f"{SD}/headline.csv"],
        width=W(0.9)[0],
        max_h=8.2 * cm,
    )


def _tabla_tiempo_total():
    """The at-a-glance table Ciro asked for (2026-12-06): total time of M0 and of M2 with merged
    weights, side by side, then where the gain comes from, then the explanations."""
    Q32 = f"{P2B32}/quality.csv"
    rows_ = [
        ("B = 32, protocolo de hoy (keep)", 32, "keep", "keep"),
        ("B = 32, los dos con compactación", 32, "compactación", "compactación"),
        ("B = 1 (una pregunta por vez)", 1, "keep", "keep"),
    ]
    body = []
    for label, B, pol, _ in rows_:
        body.append(
            [
                f"<b>{label}</b>",
                SPV(B, V0, pol, "s_per_sample_mean", "f2") + " s",
                SPV(B, V4, pol, "s_per_sample_mean", "f2") + " s",
                f"<b>{SPR(B, V4, pol, 'rel1s')} %</b>",
                f"<b>{SPR(B, V4, pol, 'inv2')} × más rápido</b>",
            ]
        )
    TAB(
        [
            "Régimen",
            "M0 (base), s por muestra",
            "M2 con pesos fusionados, s por muestra",
            "Tiempo total",
            "Velocidad",
        ],
        body,
        W(0.29, 0.17, 0.2, 0.13, 0.21),
        "tiempo total de decodificación: M0 frente a M2 (adapter de PARD con los pesos fusionados). Segundos por muestra, media de dos pasadas idénticas; «tiempo total» = tiempo de M2 / tiempo de M0 − 1.",
        [PSP],
        note=f"MGSM-es, PARD τ = {tau()}, una L4: {V(f'{SD}/design.csv', 'value', 'int', key='itens_b32')} ítems a B = 32 y {SPV(1, V0, 'keep', 'n', 'int')} a B = 1 {M}. Sin revisión humana.",
        font=8.6,
    )
    body2 = [
        [
            "Forwards por respuesta (NFE, B = 32, keep)",
            V(
                Q32,
                "value",
                "f1",
                **{"pass": "1", "label": "M0 peft-fp32 all/keep", "metric": "nfe"},
            ),
            V(
                Q32,
                "value",
                "f1",
                **{"pass": "1", "label": "M2 merged-bf16 all/keep", "metric": "nfe"},
            ),
            RAT(
                Q32,
                "value",
                "rel1s",
                {"pass": "1", "label": "M2 merged-bf16 all/keep", "metric": "nfe"},
                {"pass": "1", "label": "M0 peft-fp32 all/keep", "metric": "nfe"},
            )
            + " %",
        ],
        [
            "Costo de un forward, B = 32 (ms; caché de 456 tokens)",
            V(FT, "mean_ms", "f1", variant=V0, policy="full", B="32", ctx="456"),
            V(FT, "mean_ms", "f1", variant=V4, policy="full", B="32", ctx="456"),
            V(FT, "ratio_vs_m0", "rel1s", variant=V4, policy="full", B="32", ctx="456") + " %",
        ],
        [
            "Costo de un forward, B = 1 (ms; caché de 456 tokens)",
            V(FT, "mean_ms", "f1", variant=V0, policy="slice", B="1", ctx="456"),
            V(FT, "mean_ms", "f1", variant=V4, policy="slice", B="1", ctx="456"),
            V(FT, "ratio_vs_m0", "rel1s", variant=V4, policy="slice", B="1", ctx="456") + " %",
        ],
        [
            "Forwards del batch (suma de los 7 lotes, B = 32, keep)",
            V(DEC, "batch_forwards", "int", B="32", variant=V0, policy="keep"),
            V(DEC, "batch_forwards", "int", B="32", variant=V4, policy="keep"),
            V(DEC, "ratio_forwards_same", "rel1s", B="32", variant=V4, policy="keep") + " %",
        ],
    ]
    TAB(
        ["De dónde sale", "M0", "M2 con pesos fusionados", "Diferencia"],
        body2,
        W(0.46, 0.15, 0.22, 0.17),
        "de dónde sale la ganancia: cuántos forwards hacen falta y cuánto cuesta cada uno.",
        [Q32, FT, DEC],
        font=8.2,
    )
    BUL(
        [
            f"<b>La ganancia viene del fine-tuning, no de hacer más barato el forward.</b> M2 revela más tokens por forward y necesita {RAT(Q32, 'value', 'arel1', {'pass': '1', 'label': 'M2 merged-bf16 all/keep', 'metric': 'nfe'}, {'pass': '1', 'label': 'M0 peft-fp32 all/keep', 'metric': 'nfe'})} % menos forwards por respuesta {M}. Con los pesos fusionados cada forward cuesta lo mismo que en M0 (diferencias de ±1 %), así que esa ventaja llega al reloj.",
            f"<b>Por qué a B = 32 se gana menos que a B = 1.</b> En un batch todas las filas esperan a la más lenta, y los forwards del batch bajan solo {V(DEC, 'ratio_forwards_same', 'arel1', B='32', variant=V4, policy='keep')} % {M}. A B = 1 no hay batch que espere: la reducción de forwards llega casi entera ({SPR(1, V4, 'keep', 'arel1')} % menos tiempo).",
            f"<b>Con el adapter tal como corre hoy</b> (PEFT fp32, sin fusionar), las mismas tres filas dan M2 más lento que M0: {SPR(32, V1, 'keep', 'f2')}, {SPR(32, V1, 'compactación', 'f2')} y {SPR(1, V1, 'keep', 'f2')} veces el tiempo de M0 {M}. La diferencia con este cuadro es solo la forma de calcular el adapter (sección 3.1).",
            f"<b>La compactación acelera a los dos modelos.</b> M0 con compactación tarda {SPV(32, V0, 'compactación', 'ratio_today_mean', 'f2')} de su tiempo de hoy, y M2 con pesos fusionados y compactación {SPV(32, V4, 'compactación', 'ratio_today_mean', 'f2')} {M}. Ese {SPV(32, V4, 'compactación', 'ratio_today_mean', 'f2')} mezcla dos cosas: lo que aporta el adapter es la segunda fila del cuadro; el resto es la compactación, que también le sirve a M0.",
            "<b>La calidad no cambió.</b> Aciertos, tokens por forward y NFE quedan dentro del ruido de n = 200 frente a M2 de hoy (sección 6). Las respuestas no son idénticas a las de hoy: son las mismas métricas, no las mismas salidas.",
            "<b>Límites.</b> Un benchmark (MGSM-es), una GPU, una semilla y un extractor de aciertos sin validar. Las dos pasadas dieron salidas idénticas y tiempos dentro de ±1 % (sección 4).",
        ]
    )


# ---------------------------------------------------------------- 2. why M2 was slower
def s_cp1():
    sec("Por qué M2 era más lento en el checkpoint 1", "2")
    P(
        f"En el checkpoint 1 (MGSM-es, B = 32, keep) M2 tardó {V(VAL, 'checkpoint1_total_s', 'f1', variant=V1)} s y M0 {V(VAL, 'checkpoint1_total_s', 'f1', variant=V0)} s: {RAT(VAL, 'checkpoint1_total_s', 'arel1', {'variant': V1}, {'variant': V0})} % más {M}. Cada respuesta de M2 usa menos forwards ({V(f'{P2B32}/quality.csv', 'value', 'f1', **{'pass': '1', 'label': 'M2 peft-fp32 all/keep', 'metric': 'nfe'})} frente a {V(f'{P2B32}/quality.csv', 'value', 'f1', **{'pass': '1', 'label': 'M0 peft-fp32 all/keep', 'metric': 'nfe'})} NFE por respuesta; medidos en la fase 2; las salidas de M2 son las del checkpoint 1 {M}), pero cada forward cuesta más. Son dos efectos distintos:",
    )
    BUL(
        [
            f"<b>Costo por forward.</b> El decode de M2 a B = 32 cuesta {V(FT, 'mean_ms', 'f1', variant=V1, policy='full', B='32', ctx='200')} ms por forward frente a {V(FT, 'mean_ms', 'f1', variant=V0, policy='full', B='32', ctx='200')} ms de M0 (caché 200), la diferencia del adapter PEFT fp32 sin fusionar {M} (fase 1). La medición del checkpoint 1 da lo mismo: {V(CP1FT, 'mean_ms', 'f1', model='M2', role='decode', batch_size='32')} contra {V(CP1FT, 'mean_ms', 'f1', model='M0', role='decode', batch_size='32')} ms {M}. El commit, con el adapter apagado, casi no cambia ({V(CP1FT, 'mean_ms', 'f1', model='M2', role='commit', batch_size='32')} contra {V(CP1FT, 'mean_ms', 'f1', model='M0', role='commit', batch_size='32')} ms).",
            f"<b>Sincronización del batch.</b> En cada forward de decode el batch entero espera a su fila más lenta. M2 termina sus bloques antes, pero una parte mayor de sus lugares fila × forward queda ociosa esperando a otra fila del mismo bloque: {V(CP1RS, 'idle_in_block', 'pc1', model='M2')} % frente a {V(CP1RS, 'idle_in_block', 'pc1', model='M0')} % en M0, y menos activas ({V(CP1RS, 'active', 'pc1', model='M2')} % contra {V(CP1RS, 'active', 'pc1', model='M0')} %). Las terminadas, que <i>keep</i> sigue cargando, son casi las mismas ({V(CP1RS, 'finished', 'pc1', model='M2')} % y {V(CP1RS, 'finished', 'pc1', model='M0')} %) {M}, de las trazas del checkpoint 1.",
        ]
    )
    P(
        "La figura de costo por forward pone los dos costos lado a lado, y el cuadro siguiente los da con su razón. El efecto del adapter por forward y la sincronización son las dos palancas que las alternativas de las secciones 3 y 5 atacan."
    )
    FIG(
        f"{FG}/fig-cp1-costo.png",
        "Costo de un forward en el checkpoint 1: decode a B = 8 y B = 32, y commit a B = 32. El commit tiene el adapter apagado y cuesta casi lo mismo en los dos modelos.",
        "Medias por forward de las trazas de la corrida de timing del checkpoint 1 (siete batches de 32, una medición por batch).",
        [f"{SD}/forward_times.csv"],
        max_h=6.4 * cm,
    )
    TAB(
        [
            "Medida (checkpoint 1, MGSM-es, B = 32, keep)",
            "M0",
            "M2 (PEFT fp32, hoy)",
            "Razón M2 / M0",
        ],
        [
            [
                "Tiempo total de la corrida de timing (s)",
                V(VAL, "checkpoint1_total_s", "f1", variant=V0),
                V(VAL, "checkpoint1_total_s", "f1", variant=V1),
                RAT(VAL, "checkpoint1_total_s", "f2", {"variant": V1}, {"variant": V0}),
            ],
            [
                "NFE por respuesta (fase 2, pasada 1)",
                V(
                    f"{P2B32}/quality.csv",
                    "value",
                    "f1",
                    **{"pass": "1", "label": "M0 peft-fp32 all/keep", "metric": "nfe"},
                ),
                V(
                    f"{P2B32}/quality.csv",
                    "value",
                    "f1",
                    **{"pass": "1", "label": "M2 peft-fp32 all/keep", "metric": "nfe"},
                ),
                RAT(
                    f"{P2B32}/quality.csv",
                    "value",
                    "f2",
                    {"pass": "1", "label": "M2 peft-fp32 all/keep", "metric": "nfe"},
                    {"pass": "1", "label": "M0 peft-fp32 all/keep", "metric": "nfe"},
                ),
            ],
            [
                "ms por forward de decode (media)",
                V(CP1FT, "mean_ms", "f1", model="M0", role="decode", batch_size="32"),
                V(CP1FT, "mean_ms", "f1", model="M2", role="decode", batch_size="32"),
                RAT(
                    CP1FT,
                    "mean_ms",
                    "f2",
                    {"model": "M2", "role": "decode", "batch_size": "32"},
                    {"model": "M0", "role": "decode", "batch_size": "32"},
                ),
            ],
            [
                "ms por forward de decode (media, B = 8)",
                V(CP1FT, "mean_ms", "f1", model="M0", role="decode", batch_size="8"),
                V(CP1FT, "mean_ms", "f1", model="M2", role="decode", batch_size="8"),
                RAT(
                    CP1FT,
                    "mean_ms",
                    "f2",
                    {"model": "M2", "role": "decode", "batch_size": "8"},
                    {"model": "M0", "role": "decode", "batch_size": "8"},
                ),
            ],
            [
                "Lugares activas (%)",
                V(CP1RS, "active", "pc1", model="M0"),
                V(CP1RS, "active", "pc1", model="M2"),
                RAT(CP1RS, "active", "f2", {"model": "M2"}, {"model": "M0"}),
            ],
            [
                "Lugares ociosas en el bloque (%)",
                V(CP1RS, "idle_in_block", "pc1", model="M0"),
                V(CP1RS, "idle_in_block", "pc1", model="M2"),
                RAT(CP1RS, "idle_in_block", "f2", {"model": "M2"}, {"model": "M0"}),
            ],
            [
                "Lugares terminadas que siguen en el batch (%)",
                V(CP1RS, "finished", "pc1", model="M0"),
                V(CP1RS, "finished", "pc1", model="M2"),
                RAT(CP1RS, "finished", "f2", {"model": "M2"}, {"model": "M0"}),
            ],
        ],
        W(0.46, 0.14, 0.2, 0.2),
        "M0 y M2 del checkpoint 1 lado a lado. La última columna es la razón M2 / M0 (no una resta).",
        [f"{SD}/forward_times.csv", f"{SD}/row_slots.csv", VAL, f"{P2B32}/quality.csv"],
        note="Los NFE son de la fase 2 con la misma configuración (M2 reproduce las salidas del checkpoint 1; ver la validación de la sección 4). Las filas de lugares vienen de las trazas del bench del checkpoint 1 (no de la fase 2); son los mismos batches.",
        font=8,
    )


# ---------------------------------------------------------------- 3. the alternatives
def s_alternativas():
    sec("Las alternativas, explicadas", "3")
    P(
        "Esta sección explica qué hace cada alternativa antes de mostrar resultados. Son tres ejes independientes. El primero es cómo se calcula la parte LoRA de cada capa; el segundo, qué filas del batch entran a cada forward de decode; el tercero, cuántas filas tiene el batch (B = 32 para throughput, B = 1 para la latencia de una pregunta). Las combinaciones medidas son las del cuadro del resumen.",
    )
    sec("Cuatro formas de calcular la parte LoRA", "3.1", level=2)
    P(
        "Cada capa lineal de M2 calcula su salida como <i>y = W x + s · B (A x)</i>, con W el peso base congelado, A y B las matrices del adapter (rango 32) y s la escala. Solo cambia cómo se calcula el último término y en qué precisión, y por eso el costo y la salida cambian a la vez.",
    )
    TAB(
        [
            "Alternativa",
            "Qué hace el forward",
            "Memoria extra",
            "Pico de memoria, GiB (fase 2, B = 32)",
            "Salida frente a la del adapter de hoy (por capa, CPU)",
        ],
        [
            [
                V1,
                "PEFT calcula W x y luego A x y B · (A x) con el adapter en fp32, con casts de x a fp32 en cada módulo. Es lo que corre hoy.",
                "El adapter (fp32)",
                V(PSP, "peak_mem_gib", "f1", B="32", variant=V1, policy="keep"),
                "referencia",
            ],
            [
                V2,
                "Lo medido en la fase 1 es una emulación: el mismo orden de operaciones que PEFT, con el adapter en bf16, en un forward propio que además saca el despacho de Python de PEFT. El cambio de una línea en PEFT (autocast_adapter_dtype = False) no se midió.",
                "El adapter (bf16)",
                "no medido en la fase 2 (fase 1: "
                + V(FM, "peak_run_gib", "f1", impl="peft-bf16")
                + " GiB)",
                "elementos distintos: mediana "
                + V(MS, "median", "pc1", column="peft_bf16_vs_fp32_diff_share")
                + " %",
            ],
            [
                V3,
                "Calcula W x y después suma s · (A x) · B con un addmm_ en el mismo buffer, en bf16 y sin cast de x. Una redondeada menos que PEFT.",
                "Ninguna",
                V(PSP, "peak_mem_gib", "f1", B="32", variant=V3, policy="keep"),
                "elementos distintos: mediana "
                + V(MS, "median", "pc1", column="fused_bf16_vs_fp32_diff_share")
                + " %",
            ],
            [
                V4,
                "Guarda W' = bf16(W + s · B A) una vez y decodifica con W' en las pasadas bidireccionales (el adapter se apaga en las causales).",
                "W' junto a W, "
                + DIF(
                    PSP,
                    "peak_mem_gib",
                    "f1",
                    {"B": "32", "variant": V4, "policy": "keep"},
                    {"B": "32", "variant": V1, "policy": "keep"},
                )
                + " GiB medidos",
                V(PSP, "peak_mem_gib", "f1", B="32", variant=V4, policy="keep"),
                "elementos distintos: mediana "
                + V(MS, "median", "pc1", column="merged_bf16_vs_fp32_diff_share")
                + " %",
            ],
        ],
        W(0.17, 0.37, 0.12, 0.14, 0.20),
        "las cuatro alternativas del adapter. Memoria: pico de la fase 2 (B = 32, keep); la columna de fase 1 de PEFT bf16 es el pico de max_memory_allocated de su forward.",
        [f"{SD}/merge_precision_summary.csv", f"{PSP}"],
        note=f"Diferencia de salida: por capa, en {V(MS, 'n', 'int', column='delta_lost_share')} matrices (capas 0, 13 y 25, las siete proyecciones), con activaciones sintéticas N(0, 1) redondeadas a bf16 ({LIT(PLAN, '64 tokens', '64')} tokens). La medida es la fracción de elementos de salida que difieren de PEFT fp32; la mediana está sobre las 21 matrices. Es una medida de una capa, no del modelo entero; lo de punta a punta está en la sección 6.",
        font=7.4,
    )
    P(
        f"Lo que se ve en el cuadro de alternativas {M}: el camino de hoy paga el adapter en fp32 en cada forward; los pesos fusionados eliminan el costo pero cambian la salida mucho más que los otros caminos (la mediana de elementos distintos es {V(MS, 'median', 'pc1', column='merged_bf16_vs_fp32_diff_share')} % contra {V(MS, 'median', 'pc1', column='fused_bf16_vs_fp32_diff_share')} % del fusionado en el lugar). No es que pierdan exactitud: contra el resultado exacto en fp64, el error de la salida es el mismo en los dos caminos (mediana {V(MS, 'median', 'f4', column='merged_bf16_err_over_out')} con pesos fusionados contra {V(MS, 'median', 'f4', column='peft_fp32_err_over_out')} con el adapter de hoy, como fracción de la salida) {M}. Lo que cambia es dónde se redondea: los pesos fusionados redondean W + s·BA una sola vez (la mediana del delta es {V(MS, 'median', 'f1', column='dW_ulps_median')} unidades de la grilla de bf16 de cada peso, y el delta redondeado tiene coseno {V(MS, 'median', 'f3', column='delta_cos')} con el exacto), mientras que el camino de hoy redondea la salida. Son errores distintos y casi independientes, así que la salida queda tan cerca del resultado exacto como la de hoy, pero lejos de la de hoy: a {V(MS, 'median', 'f2', column='merged_bf16_vs_fp32_over_fp32_err')} veces el error propio del camino de hoy {H}. El fusionado en el lugar hace la misma cuenta con una redondeada menos y queda cerca de la salida actual. El adapter en bf16 (PEFT bf16) se midió por forward en la fase 1 (cuesta menos que fp32 a B grande), pero su tiempo de punta a punta es solo una proyección.",
    )
    sec("Tres políticas para las filas del batch", "3.2", level=2)
    P(
        "En un batch de decodificación hay tres tipos de filas en cada forward: las <b>activas</b> (su bloque actual todavía tiene máscaras), las <b>ociosas en el bloque</b> (ya no tienen máscaras en su bloque, pero otra fila del batch sí) y las <b>terminadas</b> (ya no avanzan). Las políticas difieren en cuáles entran al forward:",
    )
    BUL(
        [
            "<b>keep</b> (el protocolo de hoy y el preregistrado): todas las filas, incluidas las terminadas, entran a cada forward. Es el valor por defecto.",
            "<b>drop</b> (ya existía en el código, <i>finished_rows: drop</i>): las filas terminadas salen del batch y de su caché de forma permanente. Como la compactación, cambia la composición del batch, así que también puede cambiar la salida.",
            f"<b>compactación</b> (nueva, <i>decode_rows: active</i>): en cada forward de decode entran solo las filas activas; se copian sus filas de caché y la máscara de padding se recorta, y los logits vuelven a su fila. El commit (la escritura de la caché) sigue con el batch entero, así que no cambia las filas. Es código nuevo de unas {LIT(PLAN, '~60 líneas', '60')} líneas con pruebas en CPU.",
        ]
    )
    FIG(
        f"{FG}/fig-filas.png",
        "Lugares fila × forward de decode según la política, para M0 y M2 (trazas del checkpoint 1, batches de 32).",
        "Compactación: todo lugar que entra al forward es activo. Con keep, cada forward procesa todas las filas. Las cifras de la derecha son la razón con keep del número de filas que entran al forward.",
        [f"{SD}/row_slots_policy.csv"],
        max_h=6.2 * cm,
    )
    TAB(
        [
            "Política",
            "Filas que entran al forward (M2)",
            "Filas que entran / keep",
            "Efecto en la salida (fase 2, pasada 1, mismo modelo)",
        ],
        [
            [
                "keep",
                "todas las filas del batch",
                V(RS, "rows_per_forward_vs_keep", "f2", model="M2", policy="keep"),
                "referencia",
            ],
            [
                "drop",
                "activas + ociosas (sin terminadas)",
                V(RS, "rows_per_forward_vs_keep", "f2", model="M2", policy="drop"),
                "M2: "
                + V(
                    f"{P2B32}/pairs.csv",
                    "identical_outputs",
                    "int",
                    rule="policy",
                    **{
                        "pass": "1",
                        "label_a": "M2 peft-fp32 all/drop",
                        "label_b": "M2 peft-fp32 all/keep",
                    },
                )
                + " de "
                + V(
                    f"{P2B32}/pairs.csv",
                    "n_paired",
                    "int",
                    rule="policy",
                    **{
                        "pass": "1",
                        "label_a": "M2 peft-fp32 all/drop",
                        "label_b": "M2 peft-fp32 all/keep",
                    },
                )
                + " salidas iguales a keep",
            ],
            [
                "compactación",
                "solo activas",
                V(RS, "rows_per_forward_vs_keep", "f2", model="M2", policy="compactación"),
                "M2: "
                + V(
                    f"{P2B32}/pairs.csv",
                    "identical_outputs",
                    "int",
                    rule="policy",
                    **{
                        "pass": "1",
                        "label_a": "M2 peft-fp32 active/keep",
                        "label_b": "M2 peft-fp32 all/keep",
                    },
                )
                + " de "
                + V(
                    f"{P2B32}/pairs.csv",
                    "n_paired",
                    "int",
                    rule="policy",
                    **{
                        "pass": "1",
                        "label_a": "M2 peft-fp32 active/keep",
                        "label_b": "M2 peft-fp32 all/keep",
                    },
                )
                + " iguales a keep",
            ],
        ],
        W(0.14, 0.34, 0.14, 0.38),
        "qué filas entran a un forward de decode con cada política (M2, trazas del checkpoint 1) y cuánto cambia la salida respecto de keep.",
        [f"{SD}/row_slots_policy.csv", f"{P2B32}/pairs.csv"],
        note="La compactación cambia la composición del batch y, en bf16, puede mover tokens en empates: el cambio de salida es el costo de la política, y se mide en la sección 6.",
        font=7.8,
    )
    sec("B = 32 frente a B = 1", "3.3", level=2)
    P(
        f"B = 32 es el régimen de rendimiento: 32 respuestas comparten cada forward. B = 1 es la latencia de una pregunta: una respuesta a la vez, un forward por paso. Por muestra, M0 tarda {SPV(32, V0, 'keep', 's_per_sample_mean', 'f2')} s con B = 32 y {SPV(1, V0, 'keep', 's_per_sample_mean', 'f2')} s con B = 1. Con B = 1 el costo de un forward es casi fijo (los pesos y los lanzamientos de kernels pesan más que las filas), así que el adapter de hoy, que suma un costo fijo por forward, pierde más {H}. Con B = 1 las salidas también cambian de B = 32: M2 da la misma respuesta en {V(f'{P2B1}/reference_run.csv', 'identical_outputs', 'int', label='M2 peft-fp32 all/keep', **{'pass': '1'})} de {V(f'{P2B1}/reference_run.csv', 'n_paired', 'int', label='M2 peft-fp32 all/keep', **{'pass': '1'})} ítems que en el checkpoint 1 a B = 32 {M}.",
    )


# ---------------------------------------------------------------- 4. how it was measured
def s_metodo():
    sec("Cómo se midió", "4")
    sec("Fase 1: microbenchmark de forwards", "4.1", level=2)
    P(
        f"Se midió un forward de decode aislado con estados reales de PARD: los del batch 0 de los 7 batches congelados de MGSM-es (32 prompts de {LIT(PLAN, '32 prompts de 127-200 tokens', '127-200')} tokens), en dos cachés, {V(FT, 'ctx', 'str', variant=V0, policy='full', B='32', ctx='200')} y {V(FT, 'ctx', 'str', variant=V0, policy='full', B='32', ctx='456')} tokens. En la caché de 456 hay {LIT(PLAN, '25 filas activas', '25')} filas activas, así que también se midieron forwards con menos filas. Cada celda tiene {V(f'{SD}/design.csv', 'value', 'int', key='calentamiento')} forwards de calentamiento y {V(f'{SD}/design.csv', 'value', 'int', key='medidos')} medidos, en {V(f'{SD}/design.csv', 'value', 'int', key='rondas')} rondas en orden inverso, con eventos de CUDA. Se miden B = {{1, 2, 4, 8, 16, 32}} con las políticas <i>slice</i> (las primeras B filas, sin copia), <i>compact</i> (las activas, con copia), y B = 32 completo. Además se contaron las decisiones de PARD de 40 estados reales contra PEFT fp32 ({V(f'{SD}/design.csv', 'value', 'int', key='estados_fidelidad')} estados, {V(f'{FWD}/decisions_summary.csv', 'n_rows', 'int', comparison='impl', impl='peft-fp32')} decisiones de filas activas) y un perfil de torch.profiler de un forward a B = 32."
    )
    sec("Fase 2: decodificación de punta a punta", "4.2", level=2)
    P(
        f"Cada configuración decodifica los {V(f'{SD}/design.csv', 'value', 'int', key='itens_b32')} ítems de MGSM-es en sus {V(f'{SD}/design.csv', 'value', 'int', key='lotes_b32')} lotes congelados de B = 32 (seis de 32 y uno de 8), con la misma semilla, greedy y PARD τ = {tau()}; {V(f'{SD}/design.csv', 'value', 'int', key='configs_b32')} configuraciones y {V(f'{SD}/design.csv', 'value', 'int', key='pasadas_b32')} pasadas en orden de ida y vuelta, para ver la deriva de la máquina. A B = 1 se decodifican los primeros {V(f'{SD}/design.csv', 'value', 'int', key='itens_b1')} ítems, con {V(f'{SD}/design.csv', 'value', 'int', key='configs_b1')} configuraciones y dos pasadas. El tiempo es el del job de timing con sincronización por batch; el puntaje es el del extractor <i>final_answer</i> sin validar. Los IC son bootstrap pareado por ítem, {V(f'{SD}/design.csv', 'value', 'int', key='remuestreos')} remuestreos, semilla 0. La lectura de velocidad usa cada pasada por separado. Las cifras salen de <i>scripts/speed_report.py</i>, sin cálculos a mano."
    )
    sec("Validación", "4.3", level=2)
    TAB(
        ["Comprobación", "Resultado", "Referencia"],
        [
            [
                "M2 con keep y B = 32 reproduce las salidas guardadas del checkpoint 1 (pasada 1)",
                V(
                    f"{P2B32}/reference_run.csv",
                    "identical_outputs",
                    "int",
                    label="M2 peft-fp32 all/keep",
                    **{"pass": "1"},
                )
                + " de "
                + V(
                    f"{P2B32}/reference_run.csv",
                    "n_paired",
                    "int",
                    label="M2 peft-fp32 all/keep",
                    **{"pass": "1"},
                )
                + " salidas idénticas",
                f"{P2B32}/reference_run.csv",
            ],
            [
                "Repetibilidad de M2 con keep y B = 32: pasada 2 igual a pasada 1",
                V(
                    f"{P2B32}/repeatability.csv",
                    "identical_outputs",
                    "int",
                    label="M2 peft-fp32 all/keep",
                    **{"pass": "2"},
                )
                + " de "
                + V(
                    f"{P2B32}/repeatability.csv",
                    "n_paired",
                    "int",
                    label="M2 peft-fp32 all/keep",
                    **{"pass": "2"},
                )
                + " salidas idénticas",
                f"{P2B32}/repeatability.csv",
            ],
            [
                "Tiempo de M0 con keep frente al checkpoint 1 (s)",
                V(VAL, "phase2_total_s_mean", "f1", variant=V0)
                + " frente a "
                + V(VAL, "checkpoint1_total_s", "f1", variant=V0)
                + " ("
                + V(VAL, "ratio_phase2_over_checkpoint1", "rel1s", variant=V0)
                + " %)",
                VAL,
            ],
            [
                "Tiempo de M2 (PEFT fp32) con keep frente al checkpoint 1 (s)",
                V(VAL, "phase2_total_s_mean", "f1", variant=V1)
                + " frente a "
                + V(VAL, "checkpoint1_total_s", "f1", variant=V1)
                + " ("
                + V(VAL, "ratio_phase2_over_checkpoint1", "rel1s", variant=V1)
                + " %)",
                VAL,
            ],
            [
                "Deriva por batch: M2 con keep a B = 1 frente a B = 32 (pasada 1)",
                V(
                    f"{P2B1}/reference_run.csv",
                    "identical_outputs",
                    "int",
                    label="M2 peft-fp32 all/keep",
                    **{"pass": "1"},
                )
                + " de "
                + V(
                    f"{P2B1}/reference_run.csv",
                    "n_paired",
                    "int",
                    label="M2 peft-fp32 all/keep",
                    **{"pass": "1"},
                )
                + " salidas idénticas",
                f"{P2B1}/reference_run.csv",
            ],
            [
                "Fase 1: decodificación de referencia frente a las salidas guardadas (mismo batch)",
                LIT(PLAN, "32 de 32", "32 de 32")
                + " por sha256 de prompt + salida; el campo de su manifiesto dice "
                + LIT(f"{FWD}/manifest.json", '"n_match": 0', "0")
                + " por un error de formato corregido después de la corrida",
                f"{PLAN}, {FWD}/manifest.json",
            ],
        ],
        W(0.44, 0.36, 0.2),
        "validación de la medición. Dos cosas que no son regresiones: el campo de reference_run de la fase 1 (0 de 32) era un error de formato del código, corregido después; y la deriva de B = 1 es la diferencia entre batches, no un error.",
        [f"{P2B32}/reference_run.csv", f"{P2B32}/repeatability.csv", VAL],
        font=7.8,
    )
    sec("Costo", "4.4", level=2)
    P(
        f"Las sesiones de la VM no están en ningún archivo. La fase 1 corrió en una VM de {SES('unos 60 min', 'operaciones de la VM, log de la sesión')} ({SES('14:29 a 15:31 UTC', 'operaciones de la VM, log de la sesión')}) (smoke de 4 min y corrida completa de {SES('29 min', 'operaciones de la VM, log de la sesión')}). La fase 2 corrió de {SES('16:01 a 18:56 UTC', 'operaciones de la VM, log de la sesión')} ({SES('2 h 55 min', 'operaciones de la VM, log de la sesión')}): B = 32 tardó {SES('2 h 17 min', 'operaciones de la VM, log de la sesión')} y B = 1, {SES('33 min', 'operaciones de la VM, log de la sesión')}. A {LIT(EVAL, '0,74-0,85 USD/h', '0,74-0,85')} USD/h {H} el total sale del orden de {SES('3 USD', 'estimación de este reporte: horas de la VM × precio, hipótesis')}, dentro del presupuesto previsto en el plan."
    )


# ---------------------------------------------------------------- 5. breakdown
def s_desglose():
    sec("Breakdown de velocidad, desde cada ángulo", "5")
    P(
        "Esta sección mira el mismo resultado desde siete ángulos: el costo de un forward según B y la caché, dónde va el tiempo dentro de un forward, el tiempo de punta a punta por configuración, la descomposición del tiempo total, el escalón de cada cambio, la memoria, y la proyección de la fase 1 frente a lo medido."
    )

    sec("Costo de un forward según B y la caché", "5.1", level=2)
    FIG(
        f"{FG}/fig-forward-b.png",
        "Costo de un forward de decode según B (caché 200). A: milisegundos por forward. B: milisegundos extra frente a M0 con el mismo B; la línea en cero es M0.",
        "Medias de las dos rondas de la mediana de cada celda (fwd-bench). A B ≤ 16 se usa la política <i>slice</i>; B = 32 es el forward completo. Los pesos fusionados quedan sobre M0 en todos los B.",
        [f"{SD}/fwd_timing.csv"],
        max_h=6.8 * cm,
    )
    body = []
    for B in (1, 4, 8, 32):
        pol = "full" if B == 32 else "slice"
        body.append(
            [
                str(B),
                V(FT, "mean_ms", "f1", variant=V0, policy=pol, B=str(B), ctx="200"),
                V(FT, "extra_vs_m0_ms", "f1s", variant=V1, policy=pol, B=str(B), ctx="200"),
                V(FT, "extra_vs_m0_ms", "f1s", variant=V2, policy=pol, B=str(B), ctx="200"),
                V(FT, "extra_vs_m0_ms", "f1s", variant=V3, policy=pol, B=str(B), ctx="200"),
                V(FT, "extra_vs_m0_ms", "f1s", variant=V4, policy=pol, B=str(B), ctx="200"),
            ]
        )
    TAB(
        [
            "B",
            "M0 (ms)",
            "PEFT fp32 (ms extra)",
            "PEFT bf16 (ms extra)",
            "Fusionado en el lugar (ms extra)",
            "Pesos fusionados (ms extra)",
        ],
        body,
        W(0.08, 0.14, 0.2, 0.19, 0.2, 0.19),
        "forward de decode, caché 200: milisegundos de M0 y milisegundos extra de cada alternativa frente a M0 con el mismo B. A B chico el extra es casi fijo; a B grande crece con las filas, y con el fusionado en el lugar queda en pocos ms.",
        [f"{SD}/fwd_timing.csv"],
        note=f"Los valores de la caché {V(FT, 'ctx', 'str', variant=V0, policy='full', B='32', ctx='456')} están en el anexo A1. Con caché {V(FT, 'ctx', 'str', variant=V0, policy='full', B='32', ctx='456')} el extra de PEFT fp32 a B = 32 es del mismo orden que con caché 200, y no depende de la caché (los forwards de atención crecen, el adaptador no).",
        font=7.8,
    )

    sec("Dónde va el tiempo dentro de un forward", "5.2", level=2)
    P(
        f"El perfil de torch.profiler de un forward de decode a B = 32 (caché 200) separa el tiempo CUDA propio de cada operación en cinco grupos. Las filas <i>aten</i> del perfil reparten el tiempo de los kernels sin repetirlo ({V(FPT, 'coverage', 'pc1', impl='none')} % del total de M0 queda en esas filas). La fila «Command Buffer Full» no se cuenta: sus porcentajes se suman por encima de 100 % junto con las demás, así que es una espera de la cola de comandos y no tiempo de kernel {M}."
    )
    body = []
    for impl, name in (
        ("none", V0),
        ("peft-fp32", V1),
        ("peft-bf16", V2),
        ("fused-bf16", V3),
        ("merged-bf16", V4),
    ):
        cells = [name]
        for cat in ("GEMM", "atención", "elementwise", "copias y casts", "otros"):
            cells.append(V(FP, "self_cuda_ms", "f0", impl=impl, category=cat))
        cells.append(V(FPT, "self_cuda_total_ms", "f0", impl=impl))
        body.append(cells)
    TAB(
        [
            "Alternativa",
            "GEMM",
            "Atención",
            "Elementwise",
            "Copias y casts",
            "Otros",
            "Total CUDA del perfil (ms)",
        ],
        body,
        W(0.22, 0.12, 0.12, 0.14, 0.16, 0.1, 0.14),
        "tiempo CUDA propio por grupo, en ms, de un forward de decode a B = 32 (caché 200), perfil de un forward por alternativa.",
        [f"{SD}/fwd_profile.csv", f"{SD}/fwd_profile_total.csv"],
        note="GEMM: aten::mm, addmm, bmm. Atención: los kernels de atención eficiente de PyTorch. Elementwise: suma, multiplicación, SiLU, potencias, medias y similares. Copias y casts: copy_, clone, cat, _to_copy. Otros: el resto de las operaciones aten.",
        font=7.8,
    )
    P(
        f"Lectura {H}: el adapter de hoy agrega {V(FP, 'self_cuda_ms', 'f0', impl='peft-fp32', category='elementwise')} ms de elementwise y {V(FP, 'self_cuda_ms', 'f0', impl='peft-fp32', category='copias y casts')} ms de copias y casts, contra {V(FP, 'self_cuda_ms', 'f0', impl='none', category='elementwise')} y {V(FP, 'self_cuda_ms', 'f0', impl='none', category='copias y casts')} ms de M0. Son los casts de x a fp32 y las multiplicaciones del LoRA, que el camino fusionado en el lugar no hace. Las GEMM pasan de {V(FP, 'self_cuda_ms', 'f0', impl='none', category='GEMM')} a {V(FP, 'self_cuda_ms', 'f0', impl='peft-fp32', category='GEMM')} ms: el delta en fp32 corre como GEMM extra. Los pesos fusionados tienen el mismo perfil que M0. La suma de las filas aten da {V(FPT, 'counted_ms', 'f0', impl='none')} ms para M0 y {V(FPT, 'counted_ms', 'f0', impl='peft-fp32')} ms para PEFT fp32."
    )
    FIG(
        f"{FG}/fig-perfil.png",
        "Tiempo CUDA propio por grupo de operación, en ms, de un forward de decode a B = 32 (caché 200), por alternativa.",
        "Cada barra suma las filas aten del perfil (la cobertura frente al total CUDA de torch.profiler está en el cuadro del perfil). Gris: una escala de magnitud, no identidad; la identidad de cada alternativa está en el eje.",
        [f"{SD}/fwd_profile.csv"],
        max_h=6.4 * cm,
    )

    sec("Tiempo de punta a punta por configuración", "5.3", level=2)
    body = []
    for B, variant, pol, label in [
        (32, V0, "keep", "M0, keep"),
        (32, V1, "keep", "M2 PEFT fp32 (hoy), keep"),
        (32, V1, "drop", "M2 PEFT fp32, drop"),
        (32, V1, "compactación", "M2 PEFT fp32, compactación"),
        (32, V0, "drop", "M0, drop"),
        (32, V0, "compactación", "M0, compactación"),
        (32, V3, "keep", "M2 fusionado en el lugar, keep"),
        (32, V3, "compactación", "M2 fusionado, compactación"),
        (32, V4, "keep", "M2 pesos fusionados, keep"),
        (32, V4, "compactación", "M2 pesos fusionados, compactación"),
    ]:
        body.append(_row_e2e(B, variant, pol, label))
    TAB(
        [
            "Configuración (B = 32, 200 ítems)",
            "s/muestra, pasada 1",
            "s/muestra, pasada 2",
            "s/muestra, media",
            "Razón vs M0 misma política",
            "Diferencia (%)",
            "Razón vs M0 de hoy",
        ],
        body,
        W(0.27, 0.12, 0.12, 0.12, 0.13, 0.11, 0.13),
        "tiempo de punta a punta a B = 32, las dos pasadas y su media, con la razón a M0 con la misma política (la comparación que importa) y a M0 con keep (el protocolo de hoy).",
        [PSP],
        note="Fusionado en el lugar y pesos fusionados no se midieron con drop (no está en la matriz de la fase 2). Las pasadas de cada configuración son las dos rondas de la fase 2, no un intervalo de confianza.",
        font=7.6,
    )
    body = []
    for variant, pol, label in [
        (V0, "keep", "M0, keep"),
        (V1, "keep", "M2 PEFT fp32, keep"),
        (V3, "keep", "M2 fusionado, keep"),
        (V4, "keep", "M2 pesos fusionados, keep"),
    ]:
        body.append(_row_e2e(1, variant, pol, label))
    TAB(
        [
            "Configuración (B = 1, 50 ítems)",
            "s/muestra, pasada 1",
            "s/muestra, pasada 2",
            "s/muestra, media",
            "Razón vs M0 misma política",
            "Diferencia (%)",
            "Razón vs M0 de hoy",
        ],
        body,
        W(0.27, 0.12, 0.12, 0.12, 0.13, 0.11, 0.13),
        "lo mismo a B = 1 (latencia de una pregunta), 50 ítems. Con B = 1 la razón vs M0 de hoy no aplica (M0 de hoy es B = 32).",
        [P2B1 + "/speed.csv"],
        note="A B = 1 hay una sola política (keep). Con n = 50 los IC son anchos: el orden de las alternativas se lee; la magnitud de cada una, con cuidado.",
        font=7.6,
    )
    FIG(
        f"{FG}/fig-extremo.png",
        "Tiempo de punta a punta por muestra (media de dos pasadas). A: B = 32 con cada política; la barra hueca con rayado es la proyección de PEFT bf16 (no medida). B: B = 1.",
        "Las × marcan las combinaciones no medidas (fusionado y pesos fusionados con drop).",
        [PSP],
        max_h=7.0 * cm,
    )

    sec("Descomposición del tiempo total", "5.4", level=2)
    P(
        f"El tiempo total es la suma de los tiempos de cada lote, y cada lote es sus forwards × lo que cuesta cada forward. Eso separa dos efectos: cuántos forwards hace falta para responder (forwards del batch: menos es mejor) y cuánto cuesta cada forward (la implementación del adapter y las filas que entran). Por ejemplo, M2 con PEFT fp32 y keep hace {V(DEC, 'ratio_forwards_same', 'f2', B='32', variant=V1, policy='keep')} veces los forwards de M0, pero cada uno cuesta {V(DEC, 'ratio_spf_same', 'f2', B='32', variant=V1, policy='keep')} veces lo de M0: el producto es {V(DEC, 'ratio_total_same', 'f2', B='32', variant=V1, policy='keep')} {X}. Con pesos fusionados el primer factor es {V(DEC, 'ratio_forwards_same', 'f2', B='32', variant=V4, policy='keep')} y el segundo {V(DEC, 'ratio_spf_same', 'f2', B='32', variant=V4, policy='keep')}."
    )
    body = []
    for variant, pol in [
        (V0, "keep"),
        (V0, "compactación"),
        (V1, "keep"),
        (V1, "drop"),
        (V1, "compactación"),
        (V3, "keep"),
        (V3, "compactación"),
        (V4, "keep"),
        (V4, "compactación"),
    ]:
        body.append(
            [
                f"{variant}, {pol}",
                V(DEC, "batch_forwards", "int", B="32", variant=variant, policy=pol),
                V(DEC, "s_per_fwd", "f3", B="32", variant=variant, policy=pol),
                V(DEC, "ratio_total_same", "f2", B="32", variant=variant, policy=pol),
                V(DEC, "ratio_forwards_same", "f2", B="32", variant=variant, policy=pol),
                V(DEC, "ratio_spf_same", "f2", B="32", variant=variant, policy=pol),
                V(DEC, "ratio_total_vs_keep", "f2", B="32", variant=variant, policy=pol),
            ]
        )
    TAB(
        [
            "Configuración (B = 32)",
            "Forwards del batch",
            "s por forward",
            "Razón total",
            "Razón forwards",
            "Razón s/forward",
            "Total vs keep del mismo modelo",
        ],
        body,
        W(0.25, 0.13, 0.13, 0.12, 0.12, 0.12, 0.13),
        "forwards del batch (suma de los 7 lotes), segundos por forward (tiempo total / forwards) y la descomposición de la razón con M0 de la misma política: razón total = razón de forwards × razón de segundos por forward.",
        [f"{SD}/phase2_decomposition.csv", f"{P2B32}/items.csv"],
        note="Forwards: el campo batch_fwd de items.csv, igual para todos los ítems de un lote. Segundos por forward: el tiempo de cada lote (runs/speed, la medición por lote) dividido por sus forwards; incluye el prefill, el commit y el arnés. La última columna compara la misma variante con keep.",
        font=7.6,
    )
    FIG(
        f"{FG}/fig-descomposicion.png",
        "Descomposición de la razón de tiempo con M0 de la misma política, B = 32. Cada fila: tiempo total (rombo), forwards del batch (círculo) y segundos por forward (cuadrado, color de la alternativa).",
        "El rombo lleva el valor de la razón total. Cuando el círculo está a la izquierda y el cuadrado a la derecha, la alternativa hace menos forwards y cada uno cuesta más.",
        [f"{SD}/phase2_decomposition.csv"],
        max_h=6.8 * cm,
    )

    sec("De M2 hoy a M2 con compactación: el escalón", "5.5", level=2)
    P(
        f"El escalón de la figura muestra los cambios uno a uno, con el mismo B = 32 y keep como punto de partida. Cambiar el adapter de PEFT fp32 a pesos fusionados baja {DIF(PSP, 's_per_sample_mean', 'f2', {'B': '32', 'variant': V1, 'policy': 'keep'}, {'B': '32', 'variant': V4, 'policy': 'keep'})} s por muestra; sumar la compactación baja otros {DIF(PSP, 's_per_sample_mean', 'f2', {'B': '32', 'variant': V4, 'policy': 'keep'}, {'B': '32', 'variant': V4, 'policy': 'compactación'})} s. M0 con compactación, en cambio, baja de {SPV(32, V0, 'keep', 's_per_sample_mean', 'f2')} a {SPV(32, V0, 'compactación', 's_per_sample_mean', 'f2')} s. Sumado, M2 con pesos fusionados y compactación tarda {SPV(32, V4, 'compactación', 'ratio_today_mean', 'f2')} veces el M0 con keep de hoy {M}."
    )
    FIG(
        f"{FG}/fig-escalon.png",
        "Escalón de M2 de hoy a pesos fusionados y compactación, y de M0 a compactación (B = 32, segundos por muestra, media de dos pasadas).",
        "Línea punteada: M0 con keep (protocolo de hoy). Las etiquetas de la barra son s por muestra; las de la línea de puntos, la diferencia en s con el paso anterior.",
        [PSP],
        max_h=6.4 * cm,
    )

    sec("Memoria por alternativa", "5.6", level=2)
    body = []
    impls = {V0: "none", V1: "peft-fp32", V2: "peft-bf16", V3: "fused-bf16", V4: "merged-bf16"}
    for variant in (V0, V1, V2, V3, V4):
        f1 = V(FM, "peak_run_gib", "f1", impl=impls[variant])
        f2 = SPV(32, variant, "keep", "peak_mem_gib", "f1") if variant != V2 else "no medido"
        ratio = (
            "—"
            if variant in (V0, V2)
            else RAT(
                PSP,
                "peak_mem_gib",
                "f2",
                {"B": "32", "variant": variant, "policy": "keep"},
                {"B": "32", "variant": V0, "policy": "keep"},
            )
        )
        body.append([variant, f1, f2, ratio])
    TAB(
        [
            "Alternativa",
            "Fase 1: pico de la corrida, GiB",
            "Fase 2: pico de decode, GiB (B = 32, keep)",
            "Fase 2 / M0",
        ],
        body,
        W(0.26, 0.28, 0.28, 0.18),
        f"memoria pico por alternativa en la L4 ({LIT(FWD + '/manifest.json', N_VRAM, '22,03')} GiB). Son dos medidas distintas: fase 1 es el máximo de todos los forwards medidos (max_memory_allocated); fase 2, el pico del decode completo con las cachés del batch.",
        [f"{SD}/fwd_memory.csv", PSP],
        note=f"PEFT bf16 no se decodificó de punta a punta: no tiene pico de la fase 2. Los pesos fusionados guardan W' al lado de W: el pico sube {DIF(PSP, 'peak_mem_gib', 'f1', {'B': '32', 'variant': V4, 'policy': 'keep'}, {'B': '32', 'variant': V1, 'policy': 'keep'})} GiB frente al adapter de hoy. Con el 8B, los pesos fusionados probablemente no entrarían en {LIT('AGENTS.md', 'RTX 4090 (24 GB)', '24')} GB, porque la copia de las proyecciones pesa casi lo mismo que los propios pesos {H}.",
        font=7.8,
    )

    sec("Proyección de la fase 1 frente a lo medido", "5.7", level=2)
    P(
        f"La fase 1 proyectó el tiempo de punta a punta con la traza de decode del checkpoint 1 y los tiempos medidos por forward {H}. La figura de proyección y el cuadro siguiente comparan cada proyección con lo medido en la fase 2. La proyección acertó el orden y la magnitud en los pesos fusionados y en el fusionado en el lugar. Con el adapter de hoy subestimó el costo cuando las filas son muchas (keep y drop) y lo sobrestimó con compactación: a pocas filas el adapter cuesta menos de lo que proyectaba el ajuste lineal de la nota del plan."
    )
    body = []
    for variant, pol in [
        (V1, "keep"),
        (V1, "drop"),
        (V1, "compactación"),
        (V3, "keep"),
        (V3, "compactación"),
        (V4, "keep"),
        (V4, "compactación"),
    ]:
        body.append(
            [
                variant,
                pol,
                V(PVM, "projected_ratio", "f2", variant=variant, policy=pol),
                V(PVM, "measured_ratio", "f2", variant=variant, policy=pol),
                V(PVM, "measured_minus_projected", "f2s", variant=variant, policy=pol),
            ]
        )
    TAB(
        [
            "Alternativa",
            "Política",
            "Proyección (hipótesis)",
            "Medido en la fase 2",
            "Medido − proyección",
        ],
        body,
        W(0.3, 0.16, 0.18, 0.18, 0.18),
        "razón con M0 de la misma política, a B = 32: proyectada en la fase 1 frente a medida en la fase 2. Medido − proyección en unidades de razón (M0 = 1).",
        [PVM],
        font=7.8,
    )
    FIG(
        f"{FG}/fig-proyeccion.png",
        "Razón con M0 de la misma política, B = 32: proyección de la fase 1 (hueco, hipótesis) y medido en la fase 2 (lleno).",
        "Los pares están unidos por una línea gris. La fila de «no medido» es una combinación que la fase 2 no corrió.",
        [PVM],
        max_h=6.6 * cm,
    )


def _row_e2e(B: int, variant: str, pol: str, label: str) -> list[str]:
    ratio_same = SPR(B, variant, pol, "f2")
    diff = SPR(B, variant, pol, "rel1s") + " %"
    today = SPV(B, variant, pol, "ratio_today_mean", "f2") if B == 32 else "—"
    return [
        label,
        SPV(B, variant, pol, "s_per_sample_p1", "f2"),
        SPV(B, variant, pol, "s_per_sample_p2", "f2"),
        SPV(B, variant, pol, "s_per_sample_mean", "f2"),
        ratio_same,
        diff,
        today,
    ]


# ---------------------------------------------------------------- 6. quality
PAIRS = f"{P2B32}/pairs.csv"
DIFFS = f"{P2B32}/differences.csv"
QUAL = f"{P2B32}/quality.csv"


def s_calidad():
    sec("Calidad: el control", "6")
    P(
        f"La velocidad solo importa si la salida sigue siendo la misma en lo que se mide. Se compara cada alternativa con M2 con el adapter de hoy y keep (el protocolo preregistrado), en la misma pasada, con IC bootstrap pareado {M}. El extractor de respuestas es <i>final_answer</i> y no está validado contra etiquetas humanas: los aciertos son un control, no una medida de calidad."
    )
    rows_q = [
        ("Aciertos (extractor sin validar)", "accuracy", "f3", "pc1"),
        ("Tokens de contenido por forward (media por ítem)", "tpf_all_items", "f3", None),
        ("NFE por respuesta", "nfe", "f2", None),
    ]
    body = []
    for label, metric, kind, _ in rows_q:
        lab_hoy = "M2 peft-fp32 all/keep"
        body.append(
            [
                label,
                V(QUAL, "value", kind, **{"pass": "1", "label": lab_hoy, "metric": metric}),
                V(
                    QUAL,
                    "value",
                    kind,
                    **{"pass": "1", "label": "M2 merged-bf16 all/keep", "metric": metric},
                ),
                CI(
                    DIFFS,
                    ("difference", "ci_lo", "ci_hi"),
                    "f3s",
                    rule="variant",
                    **{
                        "pass": "1",
                        "label_a": "M2 merged-bf16 all/keep",
                        "label_b": lab_hoy,
                        "metric": metric,
                    },
                ),
                V(
                    QUAL,
                    "value",
                    kind,
                    **{"pass": "1", "label": "M2 fused-bf16 all/keep", "metric": metric},
                ),
                CI(
                    DIFFS,
                    ("difference", "ci_lo", "ci_hi"),
                    "f3s",
                    rule="variant",
                    **{
                        "pass": "1",
                        "label_a": "M2 fused-bf16 all/keep",
                        "label_b": lab_hoy,
                        "metric": metric,
                    },
                ),
            ]
        )
    body.append(
        [
            "Salidas idénticas al adapter de hoy (keep)",
            "referencia",
            V(
                PAIRS,
                "identical_outputs",
                "int",
                rule="variant",
                **{
                    "pass": "1",
                    "label_a": "M2 merged-bf16 all/keep",
                    "label_b": "M2 peft-fp32 all/keep",
                },
            )
            + " de "
            + V(
                PAIRS,
                "n_paired",
                "int",
                rule="variant",
                **{
                    "pass": "1",
                    "label_a": "M2 merged-bf16 all/keep",
                    "label_b": "M2 peft-fp32 all/keep",
                },
            ),
            "—",
            V(
                PAIRS,
                "identical_outputs",
                "int",
                rule="variant",
                **{
                    "pass": "1",
                    "label_a": "M2 fused-bf16 all/keep",
                    "label_b": "M2 peft-fp32 all/keep",
                },
            )
            + " de "
            + V(
                PAIRS,
                "n_paired",
                "int",
                rule="variant",
                **{
                    "pass": "1",
                    "label_a": "M2 fused-bf16 all/keep",
                    "label_b": "M2 peft-fp32 all/keep",
                },
            ),
            "—",
        ]
    )
    body.append(
        [
            "Mediana del primer token distinto",
            "—",
            V(
                PAIRS,
                "first_diff_median",
                "f0",
                rule="variant",
                **{
                    "pass": "1",
                    "label_a": "M2 merged-bf16 all/keep",
                    "label_b": "M2 peft-fp32 all/keep",
                },
            ),
            "—",
            V(
                PAIRS,
                "first_diff_median",
                "f0",
                rule="variant",
                **{
                    "pass": "1",
                    "label_a": "M2 fused-bf16 all/keep",
                    "label_b": "M2 peft-fp32 all/keep",
                },
            ),
            "—",
        ]
    )
    TAB(
        [
            "Métrica (B = 32, keep, pasada 1)",
            "M2 hoy (PEFT fp32)",
            "Pesos fusionados",
            "Diferencia [IC 95 %]",
            "Fusionado en el lugar",
            "Diferencia [IC 95 %]",
        ],
        body,
        W(0.27, 0.13, 0.14, 0.19, 0.12, 0.15),
        "calidad de M2 con el adapter de hoy frente a las dos variantes fusionadas, con la diferencia y su IC pareado. La diferencia es la variante menos M2 de hoy.",
        [QUAL, DIFFS, PAIRS],
        note="Diferencia: resta de medias por ítem sobre los mismos 200 ítems. Un IC que incluye 0 no es evidencia de cambio: con n = 200 el ancho del IC de los aciertos es de unos 5 puntos. Tokens de contenido por forward: media por ítem de tokens de contenido / NFE total.",
        font=7.4,
    )
    P(
        f"Lectura: ningún cambio de velocidad movió los aciertos, los tokens por forward ni los NFE más allá del ruido de n = 200 {M}. Lo que sí cambia es la salida: con las variantes del adapter solo son idénticas {V(PAIRS, 'identical_outputs_share', 'pc1', rule='variant', **{'pass': '1', 'label_a': 'M2 merged-bf16 all/keep', 'label_b': 'M2 peft-fp32 all/keep'})} % (pesos fusionados) y {V(PAIRS, 'identical_outputs_share', 'pc1', rule='variant', **{'pass': '1', 'label_a': 'M2 fused-bf16 all/keep', 'label_b': 'M2 peft-fp32 all/keep'})} % (fusionado en el lugar) de las respuestas, y con la compactación, {V(PAIRS, 'identical_outputs_share', 'pc1', rule='policy', **{'pass': '1', 'label_a': 'M2 peft-fp32 active/keep', 'label_b': 'M2 peft-fp32 all/keep'})} % son idénticas. Eso son «las mismas métricas agregadas», no «las mismas salidas».",
    )
    FIG(
        f"{FG}/fig-calidad.png",
        "Calidad de M2 con keep, B = 32: aciertos (A) y tokens de contenido por forward (B), con IC 95 %; M0 y las tres variantes de M2, todas con keep.",
        "Los IC son los de quality.csv (bootstrap por ítem). Colores y marcas como en las demás figuras.",
        [QUAL],
        max_h=6.2 * cm,
    )
    body = [
        [
            "PEFT bf16",
            "vs PEFT fp32",
            V(
                f"{FWD}/decisions_summary.csv",
                "frac_same_decision",
                "pc1",
                comparison="impl",
                impl="peft-bf16",
            ),
            V(f"{FWD}/decisions_summary.csv", "n_rows", "int", comparison="impl", impl="peft-bf16"),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_rows_near_tau",
                "int",
                comparison="impl",
                impl="peft-bf16",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_token_flips",
                "int",
                comparison="impl",
                impl="peft-bf16",
            ),
        ],
        [
            "Fusionado en el lugar",
            "vs PEFT fp32",
            V(
                f"{FWD}/decisions_summary.csv",
                "frac_same_decision",
                "pc1",
                comparison="impl",
                impl="fused-bf16",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_rows",
                "int",
                comparison="impl",
                impl="fused-bf16",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_rows_near_tau",
                "int",
                comparison="impl",
                impl="fused-bf16",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_token_flips",
                "int",
                comparison="impl",
                impl="fused-bf16",
            ),
        ],
        [
            "Pesos fusionados",
            "vs PEFT fp32",
            V(
                f"{FWD}/decisions_summary.csv",
                "frac_same_decision",
                "pc1",
                comparison="impl",
                impl="merged-bf16",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_rows",
                "int",
                comparison="impl",
                impl="merged-bf16",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_rows_near_tau",
                "int",
                comparison="impl",
                impl="merged-bf16",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_token_flips",
                "int",
                comparison="impl",
                impl="merged-bf16",
            ),
        ],
        [
            "PEFT fp32 con la fila sola (otra forma del batch)",
            "vs PEFT fp32, batch",
            V(
                f"{FWD}/decisions_summary.csv",
                "frac_same_decision",
                "pc1",
                comparison="row-alone-same-cache",
                impl="peft-fp32",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_rows",
                "int",
                comparison="row-alone-same-cache",
                impl="peft-fp32",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_rows_near_tau",
                "int",
                comparison="row-alone-same-cache",
                impl="peft-fp32",
            ),
            V(
                f"{FWD}/decisions_summary.csv",
                "n_token_flips",
                "int",
                comparison="row-alone-same-cache",
                impl="peft-fp32",
            ),
        ],
        [
            "Compactación (activas) con PEFT fp32",
            "vs completo",
            V(
                f"{FWD}/compaction_summary.csv",
                "frac_same_decision",
                "pc1",
                comparison="compact-vs-full",
                impl="peft-fp32",
            ),
            V(
                f"{FWD}/compaction_summary.csv",
                "n_rows",
                "int",
                comparison="compact-vs-full",
                impl="peft-fp32",
            ),
            V(
                f"{FWD}/compaction_summary.csv",
                "n_rows_near_tau",
                "int",
                comparison="compact-vs-full",
                impl="peft-fp32",
            ),
            V(
                f"{FWD}/compaction_summary.csv",
                "n_token_flips",
                "int",
                comparison="compact-vs-full",
                impl="peft-fp32",
            ),
        ],
    ]
    TAB(
        [
            "Variante",
            "Comparada con",
            "Decisiones iguales (%)",
            "Filas",
            "Filas cerca de τ",
            "Tokens cambiados",
        ],
        body,
        W(0.32, 0.18, 0.15, 0.12, 0.11, 0.12),
        f"fidelidad de las decisiones de PARD en la fase 1 (40 estados reales, filas activas). Una decisión es la posición y el token que el planner de producción revela en cada fila; «cerca de τ» es la confianza a menos de {LIT(FWD + '/manifest.json', N_NEAR, '0,02')} de τ.",
        [f"{FWD}/decisions_summary.csv", f"{FWD}/compaction_summary.csv"],
        note="Ninguna variante es idéntica a PEFT fp32; la fila sola con la misma caché (otra forma del batch) cambia tanto como las variantes del adapter. Esto mide decisiones, no las salidas de punta a punta (esas están en el cuadro de calidad).",
        font=7.4,
    )


# ---------------------------------------------------------------- 7-8 meaning, limits
def s_significa():
    sec("Qué significa y qué falta decidir", "7")
    BUL(
        [
            f"<b>Hay una alternativa más rápida que M0 con el mismo protocolo.</b> Los pesos fusionados, con keep y con compactación, tardan menos que M0 con la misma política ({SPR(32, V4, 'keep', 'rel1s')} % y {SPR(32, V4, 'compactación', 'rel1s')} %) y sus aciertos no se movieron {M}. El fine-tuning alineado con PARD da velocidad en reloj; lo que tapaba esa ganancia era cómo se calculaba el adapter {H}.",
            f"<b>La compactación es la palanca grande y no depende del adapter.</b> M0 con compactación tarda {SPV(32, V0, 'compactación', 'ratio_today_mean', 'f2')} de M0 con keep {M}: un cambio del motor que sirve también a los checkpoints anteriores. Sus salidas son idénticas en solo {V(PAIRS, 'identical_outputs_share', 'pc1', rule='policy', **{'pass': '1', 'label_a': 'M0 peft-fp32 active/keep', 'label_b': 'M0 peft-fp32 all/keep'})} % de los ítems ({V(PAIRS, 'identical_outputs', 'int', rule='policy', **{'pass': '1', 'label_a': 'M0 peft-fp32 active/keep', 'label_b': 'M0 peft-fp32 all/keep'})} de {V(PAIRS, 'n_paired', 'int', rule='policy', **{'pass': '1', 'label_a': 'M0 peft-fp32 active/keep', 'label_b': 'M0 peft-fp32 all/keep'})}) {M}.",
            f"<b>Decidir (Ciro):</b> (1) si los tiempos que se reportan del método usan pesos fusionados y compactación, o se mantiene el protocolo preregistrado (keep, PEFT fp32) y estas variantes van como anexo; (2) si se adoptan para el checkpoint 3, que cambia el protocolo de tiempo y deja sus tiempos sin comparar con los checkpoints 1 y 2; (3) si el 8B entra en 24 GB con pesos fusionados (la cuenta del plan da {LIT(PLAN, '+6,05 GB', '6,05')} GB extra {H}; medido, {DIF(PSP, 'peak_mem_gib', 'f1', {'B': '32', 'variant': V4, 'policy': 'keep'}, {'B': '32', 'variant': V1, 'policy': 'keep'})} GiB); (4) si el reporte se revisa antes de usarlo en el paper.",
            "<b>Lo que no decide este reporte.</b> La decisión de adoptar una alternativa depende de cuánto se acepta que la salida cambie (ver el cuadro de calidad) con métricas iguales. Eso lo decide quien revisa el paper, no las medidas.",
        ]
    )


def s_limitaciones():
    sec("Limitaciones", "8")
    BUL(
        [
            f"Una sola L4 ({LIT(FWD + '/manifest.json', N_VRAM, '22,03')} GiB), con el driver y el kernel fijados en el anexo A3. La GPU llega a su tope de potencia a B ≥ 16 en la fase 1, con la frecuencia baja igual en todas las variantes.",
            f"Fase 1: un solo batch (32 prompts), dos cachés, {V(f'{SD}/design.csv', 'value', 'int', key='medidos')} forwards por celda: los milisegundos son de estos estados. La compactación a B = 1 a 8 con pocas filas está extrapolada en la proyección.",
            f"Fase 2: MGSM-es solamente, {V(f'{SD}/design.csv', 'value', 'int', key='itens_b32')} ítems a B = 32 y {V(f'{SD}/design.csv', 'value', 'int', key='itens_b1')} a B = 1, con {V(f'{SD}/design.csv', 'value', 'int', key='pasadas_b32')} pasadas. Con n = 50 los IC de B = 1 son anchos y el orden entre alternativas es lo que se lee.",
            "Los aciertos salen de un extractor sin validar contra etiquetas humanas. Los tokens por forward son la métrica de todos los ítems del checkpoint 1: el tiempo de la corrida no guarda trazas por paso.",
            "Las proyecciones (PEFT bf16, y la compactación a B bajo) son hipótesis; solo se confirman con medición, y PEFT bf16 no se midió de punta a punta.",
            "Sin revisión humana de ningún número ni lectura. Las horas y el precio de la VM vienen del log de la sesión, no de archivos.",
        ]
    )


# ---------------------------------------------------------------- annex
def s_anexo():
    sec("Anexo", "A", newpage=True)
    sec("A1. Fase 1: tiempo de un forward de decode por B, caché y ronda", "A1", level=2)
    body = []
    for ctx in ("200", "456"):
        for B in (1, 2, 4, 8, 16, 32):
            pol = "full" if B == 32 else "slice"
            cells = [ctx, str(B)]
            for variant in (V0, V1, V2, V3, V4):
                cells.append(
                    V(FT, "round1_ms", "f1", variant=variant, policy=pol, B=str(B), ctx=ctx)
                    + " / "
                    + V(FT, "round2_ms", "f1", variant=variant, policy=pol, B=str(B), ctx=ctx)
                )
            body.append(cells)
    TAB(
        ["Caché", "B", "M0", "PEFT fp32", "PEFT bf16", "Fusionado en el lugar", "Pesos fusionados"],
        body,
        W(0.09, 0.06, 0.17, 0.17, 0.17, 0.17, 0.17),
        f"mediana de cada ronda (ms) de un forward de decode. Cada celda son la ronda 1 / la ronda 2 (orden inverso). La caché {V(FT, 'ctx', 'str', variant=V0, policy='full', B='32', ctx='200')} y la {V(FT, 'ctx', 'str', variant=V0, policy='full', B='32', ctx='456')} son el largo real de la caché física.",
        [f"{SD}/fwd_timing.csv"],
        font=7.2,
    )
    sec("A2. Fase 2: las dos pasadas por configuración", "A2", level=2)
    body = []
    for r in rows(PSP):
        if r["B"] != "32" and r["B"] != "1":
            continue
        body.append(
            [
                f"B = {r['B']}: {r['variant']}, {r['policy']}",
                V(PSP, "total_s_p1", "f1", B=r["B"], variant=r["variant"], policy=r["policy"]),
                V(PSP, "total_s_p2", "f1", B=r["B"], variant=r["variant"], policy=r["policy"]),
                V(PSP, "ratio_same_p1", "f3", B=r["B"], variant=r["variant"], policy=r["policy"])
                if r["ratio_same_p1"] != ""
                else "—",
                V(PSP, "ratio_same_p2", "f3", B=r["B"], variant=r["variant"], policy=r["policy"])
                if r["ratio_same_p2"] != ""
                else "—",
            ]
        )
    TAB(
        [
            "Configuración",
            "Total pasada 1 (s)",
            "Total pasada 2 (s)",
            "Razón pasada 1",
            "Razón pasada 2",
        ],
        body,
        W(0.4, 0.15, 0.15, 0.15, 0.15),
        "tiempo total de cada pasada y su razón con M0 de la misma política. Las dos pasadas difieren en menos de 1 % en todas las configuraciones.",
        [PSP],
        note="Razón: total de la configuración / total de M0 con la misma política, en la misma pasada.",
        font=7.2,
    )
    sec("A3. Condiciones", "A3", level=2)
    TAB(
        ["Dato", "Valor"],
        [
            [
                "GPU y controlador",
                "NVIDIA L4, "
                + LIT(f"{FWD}/manifest.json", N_VRAM, "22,03")
                + " GiB; driver "
                + LIT(f"{FWD}/manifest.json", '"driver": "580.178.04"', "580.178.04"),
            ],
            [
                "Kernel",
                LIT(f"{FWD}/manifest.json", '"release": "7.0.0-1017-gcp"', "7.0.0-1017-gcp"),
            ],
            [
                "Software",
                "torch "
                + LIT(f"{FWD}/manifest.json", '"torch": "2.9.1+cu128"', "2.9.1+cu128")
                + ", transformers "
                + LIT(f"{FWD}/manifest.json", '"transformers": "4.57.6"', "4.57.6")
                + ", peft "
                + LIT(f"{FWD}/manifest.json", '"peft": "0.22.0"', "0.22.0"),
            ],
            [
                "Modelo",
                "nvidia/Nemotron-Labs-Diffusion-3B, revisión "
                + LIT(
                    f"{FWD}/manifest.json",
                    '"revision": "0d51902da1f8869f83413ce642fab402fa5641e0"',
                    "0d51902da1f8869f83413ce642fab402fa5641e0",
                )
                + "; adapter M2 ckpt-p100",
            ],
            [
                "Código, fase 1",
                "git "
                + LIT(
                    f"{FWD}/manifest.json",
                    '"sha": "8e3bd293e8dd383e2a7ea820ffcc6a5189c5973a"',
                    "8e3bd293e8dd383e2a7ea820ffcc6a5189c5973a",
                )
                + ", sin cambios locales",
            ],
            [
                "Código, fase 2",
                "git "
                + LIT(
                    f"{P2B32}/manifest.json",
                    '"sha": "3c021f7c9cb6aa4eb5685df3434779bf3ac69f1e"',
                    "3c021f7c9cb6aa4eb5685df3434779bf3ac69f1e",
                )
                + ", sin cambios locales; la lectura con speed_report.py",
            ],
            [
                "Decodificación",
                "PARD threshold-prefix × co-reveal, τ = "
                + tau()
                + f", bloque de 32, bf16, greedy, {LIT(FWD + '/manifest.json', N_MAXTOK, '512')} tokens máximo",
            ],
        ],
        W(0.24, 0.76),
        "condiciones de la medición. Los valores vienen de los manifiestos de las corridas.",
        [f"{FWD}/manifest.json", f"{P2B32}/manifest.json"],
        font=7.4,
    )
    sec("A4. Archivos", "A4", level=2)
    BUL(
        [
            "<b>Este reporte:</b> <i>speed_options/derive.py</i> (tablas de data/), <i>figures.py</i> (figures/), <i>build_pdf.py</i> (ft-es-velocidad.pdf), <i>check_numbers.py</i> (verificación). Los scripts de análisis anteriores de la carpeta (<i>analyze_traces.py</i>, <i>merge_precision.py</i>, <i>phase1_projection.py</i>) generan las tablas de la fase 1 del checkpoint 1.",
            "<b>Resultados de la fase 1:</b> <i>results/ft-es/speed/fwd-bench/</i> (timing.csv, decisions_summary.csv, compaction_summary.csv, profile_*.txt, manifest.json).",
            "<b>Resultados de la fase 2:</b> <i>results/ft-es/speed/phase2-b32/</i> y <i>phase2-b1/</i> (speed.csv, quality.csv, differences.csv, pairs.csv, repeatability.csv, reference_run.csv, items.csv, summary.md, manifest.json). La medición por lote está en <i>runs/speed/ft-es-phase2/</i>, gitignored.",
            "<b>Notas:</b> el plan y las decisiones en <i>vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md</i>; la evaluación de costo en <i>vault/30-experiments/2026-12-05-ft-es-eval.md</i>.",
        ]
    )


# ---------------------------------------------------------------- story
def build_story() -> list:
    REG.clear()
    ST.clear()
    _pending.clear()
    _cache.clear()
    pdfkit._counters.update({"fig": 0, "tab": 0})
    cover()
    for s in (
        s_resumen,
        s_cp1,
        s_alternativas,
        s_metodo,
        s_desglose,
        s_calidad,
        s_significa,
        s_limitaciones,
        s_anexo,
    ):
        s()
    while _pending:
        ST.append(_pending.pop(0))
    return ST


def main() -> None:
    story = build_story()
    doc = Doc(
        PDF,
        title="Experimento 3 (ft-es): velocidad del modelo con adapter",
        author="dllm-planners (Claude Code, para Ciro)",
    )
    doc.multiBuild(story)
    print(
        f"wrote {PDF.relative_to(ROOT)} ({PDF.stat().st_size // 1024} KB); {len(REG)} registered numbers"
    )


if __name__ == "__main__":
    main()
