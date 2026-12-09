# ruff: noqa: E501
"""Builds the Spanish PDF of the ft-es experiment, checkpoint 1 (M0, M1, M2 on MGSM-es and MGSM-en),
for the team. Run from the repository root after derive.py and figures.py:

    uv run --no-project --with reportlab --with pillow python reports/experiment_3_ft_es/checkpoint_1/build_pdf.py

Every number is read at build time from a file, through one of three registered helpers that
check_numbers.py replays:
- V / CI: a cell of a CSV (the worker's report of record, its D1/D2b/timing outputs, the Nemotron
  experiment's T1/T2, or this folder's data/*.csv written by derive.py);
- CALC: arithmetic on those files, recomputed independently by check_numbers.py;
- LIT: a literal that must occur in a named text file (COST.md, RUNLOG.md, a vault note, the
  preregistration).
Layout from reports/experiment_1/pdfkit.py. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import math
import sys
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "reports" / "experiment_1"))

import pdfkit  # noqa: E402

pdfkit.HEADER = (
    "Experimento 3 (ft-es) · checkpoint 1: M0, M1 y M2 en MGSM-es y MGSM-en · sin revisión humana"
)

from pdfkit import TEXT_W, Doc, box, btable, bullets, figure, heading, para  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import KeepTogether, PageBreak, Spacer  # noqa: E402

PDF = HERE / "ft-es-checkpoint-1.pdf"
W = "results/ft-es/checkpoint-1"
REC = f"{W}/tables/report-20261205T183436Z"
D1S = f"{W}/tables/d1/commits-summary.csv"
D2BS = f"{W}/tables/d2b/argmax-summary.csv"
TIM = f"{W}/tables/timing/timing.csv"
NEMO = "results/nemotron/checkpoint-1/tables/report-20261128T231418Z"
DATA = "reports/experiment_3_ft_es/checkpoint_1/data"
FIGS = "reports/experiment_3_ft_es/checkpoint_1/figures"
TRAIN_NOTE = "vault/30-experiments/2026-12-04-ft-es-training.md"
DATA_NOTE = "vault/30-experiments/2026-12-04-ft-es-data.md"
PREREG = "specs/ft_es_experiment/preregistration.md"
DESIGN = "vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md"
M = "<i>[medido]</i>"
H = "<i>[hipótesis]</i>"
X = "<i>[medido; cálculo de este reporte, no preregistrado]</i>"
ARMS = ("M0", "M1", "M2")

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
    return s.replace("-", "−")


def fmt(x: float | str, kind: str) -> str:
    """kinds: str (as is); int; ans (a number with only the decimals it has); pp / pp0 (a proportion
    in percentage points, 1 / 0 decimals); rel (100 * (x - 1), 1 decimal); fN (N decimals); a
    trailing "s" adds an explicit sign."""
    if kind == "str":
        return str(x)
    if kind == "ans":
        s = str(x)
        v = float(s)
        if v.is_integer():
            return es(v, 0)
        return es(v, len(s.split(".")[1].rstrip("0")))
    x = float(x)
    if kind == "int":
        return es(round(x), 0)
    signed = kind.endswith("s")
    k = kind[:-1] if signed else kind
    if k == "pp":
        v, d = 100 * x, 1
    elif k == "pp0":
        v, d = 100 * x, 0
    elif k == "rel":
        v, d = 100 * (x - 1), 1
    elif k.startswith("f"):
        v, d = x, int(k[1:])
    else:
        raise ValueError(kind)
    s = es(v, d)
    if signed and not s.startswith("−") and s.strip("0,") != "":
        s = "+" + s
    return s


def V(rel: str, col: str, kind: str, **sel) -> str:
    raw = pick(rel, sel)[col]
    s = fmt(raw if kind in ("str", "ans") else float(raw), kind)
    REG.append({"type": "csv", "src": rel, "sel": sel, "col": col, "kind": kind, "text": s})
    return s


def CI(rel: str, cols: tuple[str, str, str], kind: str, **sel) -> str:
    v, lo, hi = (V(rel, c, kind, **sel) for c in cols)
    return f"{v} [{lo}; {hi}]"


def CALC(key: str, value: float, kind: str) -> str:
    s = fmt(value, kind)
    REG.append({"type": "calc", "key": key, "kind": kind, "text": s})
    return s


def LIT(rel: str, needle: str, printed: str) -> str:
    REG.append({"type": "lit", "src": rel, "needle": needle, "text": printed})
    return printed


# shorthands for the report of record
def sbs(lang: str, metric: str, arm: str, kind: str) -> str:
    return CI(
        f"{REC}/mgsm-{lang}_side_by_side.csv",
        (arm, f"{arm}_ci_lo", f"{arm}_ci_hi"),
        kind,
        metric=metric,
    )


def sbv(lang: str, metric: str, arm: str, kind: str) -> str:
    return V(f"{REC}/mgsm-{lang}_side_by_side.csv", arm, kind, metric=metric)


def dif(lang: str, comp: str, metric: str, kind: str, disc: bool = False) -> str:
    rel = f"{REC}/mgsm-{lang}_differences.csv"
    s = CI(rel, ("difference", "ci_lo", "ci_hi"), kind, comparison=comp, metric=metric)
    if disc:
        a = V(rel, "a_only", "int", comparison=comp, metric=metric)
        b = V(rel, "b_only", "int", comparison=comp, metric=metric)
        s += f"; {a} / {b}"
    return s


def dval(lang: str, comp: str, metric: str, kind: str) -> str:
    return V(
        f"{REC}/mgsm-{lang}_differences.csv", "difference", kind, comparison=comp, metric=metric
    )


def num(rel: str, col: str, **sel) -> float:
    return float(pick(rel, sel)[col])


SPEC = "configs/experiments/ft-es-c1-mgsm-es.yaml"


def tau() -> str:
    return LIT(SPEC, "tau: [0.9]", "0,9")


def delta_pp() -> str:
    """The margin delta in pp, no decimals ("5")."""
    return V(f"{REC}/q2.csv", "delta", "pp0")


def neg_delta_pp() -> str:
    """-delta in pp ("−5"), recomputed from q2.csv by check_numbers."""
    return CALC("delta:neg_pp0", -num(f"{REC}/q2.csv", "delta"), "pp0")


def scale(s: str) -> str:
    """A D2 confidence scale, from the cell label of the D2 table ("1,15", "1,3")."""
    return LIT(f"{REC}/mgsm-es_d2.csv", f"M1@cs{s}", s.replace(".", ","))


def pr(needle: str, printed: str) -> str:
    """A number of a prediction, as the preregistration writes it."""
    return LIT(PREREG, needle, printed)


# ---------------------------------------------------------------- story helpers
ST: list = []
_pending: list = []


def mono(s, size=8.0):
    return f"<font name='Mono' size='{size}'>{escape(str(s))}</font>"


def src_line(sources):
    files = ", ".join(mono(s, 6.9) for s in sources)
    return f"<font color='#555555' size='7.4'>Fuente: {files}</font>"


def sec(text, num_, level=1, newpage=True):
    while _pending:
        ST.append(_pending.pop(0))
    if level == 1 and newpage and ST:
        ST.append(PageBreak())
    _pending.append(heading(text, level, num_))


def _push(flowables):
    if _pending:
        first, *rest = flowables
        # A KeepTogether nested in a KeepTogether wraps to an unbounded height, which forces a page
        # break before every heading that precedes a table or a figure: flatten it.
        inner = first._content if isinstance(first, KeepTogether) else [first]
        ST.append(KeepTogether([*_pending, *inner]))
        _pending.clear()
        ST.extend(rest)
    else:
        ST.extend(flowables)


def g(text):
    """The Palatino face has no arrow glyph: set "→" in the registered Consolas face."""
    return str(text).replace("→", "<font name='Mono'>→</font>")


def P(text, style="body"):
    _push([para(g(text), style)])


def B(items):
    _push(bullets([g(t) for t in items]))


def BOX(title, paragraphs):
    _push([box(g(title), [g(t) for t in paragraphs])])


def TAB(header, body, widths, caption, sources, note="", **kw):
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
    cap = f"{g(caption)}<br/>{src_line(sources or [rel])}"
    _push(figure(ROOT / rel, cap, g(note), {}, width=width, max_h=max_h))


def code(s):
    return f"<i>{escape(s)}</i>"


# ---------------------------------------------------------------- sections
LC = f"{DATA}/lora_cost_summary.csv"
LCP = f"{DATA}/lora_cost.csv"
TD = f"{DATA}/time_decomposition.csv"
TM = f"{DATA}/timing_models.csv"
TB = f"{DATA}/timing_batches.csv"
BW_NOTE = "vault/10-research/investigations/2026-11-02-analytic-forward-cost.md"
ADAPTER_HDR = "artifacts/ft-es/m2/ckpt-p100/adapter_model.safetensors"


def cover():
    ST.append(Spacer(1, 22))
    ST.append(
        para(
            "Experimento 3 (ft-es), checkpoint 1: fine-tuning en español de Nemotron-Labs-Diffusion-3B",
            "title",
        )
    )
    day = LIT(f"{W}/launch-env.txt", "date_utc: 2026-12-05", "2026-12-05")
    ST.append(
        para(
            f"M0 (sin adapter), M1 (pérdida estándar) y M2 (pérdida alineada a PARD) en MGSM-es y MGSM-en · PARD τ = {tau()} · corrida del worker del {day} en una L4",
            "subtitle",
        )
    )
    ST.append(Spacer(1, 8))
    BOX(
        "Sin revisión humana. Cómo leer este documento",
        [
            "<b>Sin revisión humana.</b> Ningún número ni lectura de este documento lo revisó una persona. Los números salen del reporte de registro del worker (<i>scripts/ft_report.py</i>) y de tablas que este reporte deriva de los mismos datos; el texto lo redactó Claude Code.",
            f"Etiquetas: {M} lo midió el proyecto; {X} es un número nuestro que el preregistro no pedía; <i>[fuente: …]</i> viene de un documento leído; {H} es una interpretación o una cuenta sin verificar. Cada modelo va lado a lado y, aparte, las diferencias pareadas con IC 95 %; una diferencia describe dos corridas completas, no aísla un ingrediente.",
        ],
    )


def s_resumen():
    sec("Resumen", "1", newpage=False)
    n = V(f"{REC}/q2.csv", "acc_n_paired", "int")
    P(
        f"<b>Qué se comparó.</b> Dos adapters LoRA entrenados en español sobre Nemotron-Labs-Diffusion-3B: <b>M1</b>, con la pérdida estándar de difusión (máscaras al azar), y <b>M2</b>, con una pérdida alineada al planner PARD. Se comparan con el modelo base <b>M0</b> decodificando MGSM con PARD (τ = {tau()}), {n} ítems por celda, una semilla de entrenamiento y de decodificación.",
        "body0",
    )
    m2m1 = "M2 - M1"
    B(
        [
            f"<b>En español los tres aciertan lo mismo dentro del ruido</b>: M0 {sbs('es', 'accuracy', 'M0', 'pp')} %, M1 {sbs('es', 'accuracy', 'M1', 'pp')} %, M2 {sbs('es', 'accuracy', 'M2', 'pp')} % {M}. Los adapters sí suben los tokens por forward: {sbv('es', 'tpf', 'M0', 'f3')}, {sbv('es', 'tpf', 'M1', 'f3')} y {sbv('es', 'tpf', 'M2', 'f3')} {M}.",
            f"<b>Q2, M2 frente a M1:</b> M2 fija {dif('es', m2m1, 'tpf', 'f3s')} tokens por forward más que M1 y acierta lo mismo ({dval('es', m2m1, 'accuracy', 'pps')} pp) {M}. El veredicto automático, {code('more_tpf_quality_loss_not_ruled_out')}, sale porque el IC de aciertos llega a {V(f'{REC}/q2.csv', 'acc_ci_lo', 'pps')} pp, medio punto debajo del margen de {neg_delta_pp()} pp: falta potencia, no hay evidencia de pérdida.",
            f"<b>Q3, inglés:</b> M1 − M0 {dif('en', 'M1 - M0', 'accuracy', 'pps')} pp, M2 − M0 {dif('en', 'M2 - M0', 'accuracy', 'pps')} pp {M}: no se detecta olvido en M1; en M2 el IC pasa de {neg_delta_pp()} pp, así que no se puede descartar, pero tampoco es evidencia de olvido.",
            f"<b>Más tokens por forward no fue más rápido:</b> segundos por muestra M0 {V(TM, 's_per_sample', 'f2', model='M0')}, M1 {V(TM, 's_per_sample', 'f2', model='M1')}, M2 {V(TM, 's_per_sample', 'f2', model='M2')} {M}. Dos causas: cada forward del batch cuesta más con el adapter ({V(TM, 's_per_fwd', 'f3', model='M0')} → {V(TM, 's_per_fwd', 'f3', model='M2')} s en M2) {X}, probablemente por el tráfico de memoria de un LoRA sin fusionar en float32 {H}; y el padding del batch se come casi todo el ahorro de forwards por fila {M}. Sección 7.",
            f"<b>Diagnósticos:</b> afilando la confianza de M1 (escalas {scale('1.15')} y {scale('1.3')}) sus tokens por forward quedan a uno y otro lado de los de M2 {M}; que una recalibración alcance a M2 es una {H}. Aun así M1 y M2 eligen un token distinto en el {V(f'{DATA}/d2b_boot.csv', 'frac_disagree', 'pp', source='all')} % de las posiciones de validación, algo que un reescalado no produce {M}. Al 25 % de los pasos M2 ya tiene el {V(f'{DATA}/e7_share.csv', 'share', 'pp', arm='M2', pct='25')} % de su ganancia final de tokens por forward {X}.",
            f"<b>Límites:</b> una semilla, {n} ítems por celda, extractor de respuestas y métrica de palabras rotas sin validar, una medición de tiempo por batch. Predicciones Pr1-Pr7: sección 9.",
        ]
    )


def s_metodo():
    sec("Qué se midió", "2", newpage=False)
    tok = V(f"{DATA}/e7_marginal.csv", "tokens_seen_log", "int", cell="M2")
    steps = V(f"{REC}/mgsm-es_e7.csv", "horizon", "int", cell="M2", metric="tpf")
    n = V(f"{REC}/q2.csv", "acc_n_paired", "int")
    TAB(
        ["Dato", "Valor"],
        [
            [
                "Modelos",
                f"M0: nvidia/Nemotron-Labs-Diffusion-3B @ 0d51902d, bf16. M1 y M2: M0 más un LoRA de rango {LIT(PREREG, 'r = 32', '32')}, α = {LIT(PREREG, 'α = 64', '64')}, en los 7 lineales de cada capa, prendido solo en los forwards bidireccionales. M1: máscaras al azar. M2: con probabilidad ρ = {LIT(DESIGN, 'probabilidad ρ = 0,5', '0,5')}, la pérdida de M1; si no, un estado de PARD con KL + CE sobre el prefijo acertado más el primer error <i>[fuente: diseño §5]</i>",
            ],
            [
                "Entrenamiento",
                f"{LIT(DATA_NOTE, '(7.206 train, 397 val)', '7.206')} ejemplos (salidas greedy del modo AR del propio modelo, {LIT(DATA_NOTE, 'mezcla de train 65 % matemática', '65')} % gsm8k-es, {LIT(DATA_NOTE, 'y 35 % general', '35')} % bactrian-x; nunca MGSM) <i>[fuente: nota de datos]</i>; {steps} actualizaciones (3 épocas), {tok} tokens, LR {LIT(TRAIN_NOTE, '--lr 5e-5', '5e-5')}; checkpoints al 25, 50, 75 y 100 % para E7 {M}",
            ],
            [
                "Decodificación",
                f"PARD = <i>threshold-prefix</i> × <i>co-reveal</i>, τ = {tau()}, bloque de 32; motor <i>batched</i>, B = 32 con padding, filas terminadas <i>keep</i>; greedy; hasta 512 tokens",
            ],
            [
                "Benchmarks e IC",
                f"MGSM-es y MGSM-en, CoT 0-shot, los 200 pares de los experimentos 1 y 2; n = {n} por celda, 14 celdas. IC 95 % por bootstrap pareado por ítem, {V(f'{REC}/q2.csv', 'n_resamples', 'int')} remuestreos: cubren el muestreo de ítems, no la variación entre entrenamientos",
            ],
            [
                "Métricas",
                "aciertos: exact match de <i>final_answer</i> (sin validar); tokens por forward: tokens de contenido / forwards, media por ítem; forwards por palabra: suma / suma; NFE por respuesta: forwards de la fila, prefill incluido; forwards del batch: los que corrió el batch de la fila (termina con su fila más larga)",
            ],
            [
                "Gate y código",
                f"{LIT(f'{W}/RESULT.md', '5 passed in 2370.98s', '5')} de 5 tests de GPU con los adapters finales antes de evaluar {M}; commit b297fe8, árbol limpio; una NVIDIA L4 de GCP",
            ],
        ],
        [1.5, 6.5],
        f"Condiciones del checkpoint 1 {M}.",
        [f"{W}/RESULT.md", PREREG, DATA_NOTE, TRAIN_NOTE],
        font=7.8,
    )


ES_SPEC = [
    ("aciertos (%)", "accuracy", "pp"),
    ("tokens por forward", "tpf", "f3"),
    ("forwards por palabra", "forwards_per_word", "f3"),
    ("NFE por respuesta", "nfe", "f1"),
    ("forwards del batch", "batch_forwards", "f1"),
    ("palabras rotas c/100 palabras", "broken_per_100", "f3"),
    ("cortes en 512 (%)", "cap_hits", "pp"),
    ("tokens de contenido", "content_tokens", "f1"),
]


def s_q1():
    sec("Q1: MGSM-es, los tres modelos lado a lado", "3", newpage=False)
    TAB(
        ["Métrica", "M0", "M1", "M2"],
        [[lab] + [sbs("es", met, a, k) for a in ARMS] for lab, met, k in ES_SPEC],
        [2.2, 2.0, 2.0, 2.0],
        f"MGSM-es, PARD τ = {tau()}: valor [IC 95 %], n = 200 por modelo, ninguna salida vacía {M}.",
        [f"{REC}/mgsm-es_side_by_side.csv"],
        align_right=(1, 2, 3),
    )
    TAB(
        ["Métrica", "M1 − M0", "M2 − M0", "M2 − M1"],
        [
            [lab]
            + [
                dif("es", c, met, k + "s", disc=met == "accuracy")
                for c in ("M1 - M0", "M2 - M0", "M2 - M1")
            ]
            for lab, met, k in ES_SPEC
        ],
        [2.2, 2.0, 2.0, 2.0],
        f"MGSM-es: diferencias pareadas [IC 95 %], 200 pares {M}. En aciertos, «a / b»: ítems que acierta solo el primer modelo y solo el segundo.",
        [f"{REC}/mgsm-es_differences.csv"],
        align_right=(1, 2, 3),
    )
    FIG(
        f"{FIGS}/fig-puntaje-tpf.png",
        "Aciertos contra tokens por forward, con IC 95 % en los dos ejes. Izquierda: MGSM-es (Q1); derecha: MGSM-en (Q3).",
        sources=[f"{REC}/mgsm-es_side_by_side.csv", f"{REC}/mgsm-en_side_by_side.csv"],
        max_h=7.4 * cm,
    )
    P(
        f"<b>Lectura.</b> Las tres diferencias de aciertos incluyen 0 {M}. Los dos adapters corren el punto hacia la derecha: más tokens por forward ({dval('es', 'M1 - M0', 'tpf', 'f3s')} con M1 y {dval('es', 'M2 - M0', 'tpf', 'f3s')} con M2) y menos NFE por respuesta ({dval('es', 'M1 - M0', 'nfe', 'f1s')} y {dval('es', 'M2 - M0', 'nfe', 'f1s')}), con respuestas del mismo largo (las diferencias de tokens de contenido incluyen 0) {M}. Los forwards del batch bajan bastante menos que el NFE, y M2 corre más que M1 ({dval('es', 'M2 - M1', 'batch_forwards', 'f1s')}) {M}: el batch espera a su fila más larga (sección 7.2). Qué refutaría «mismo puntaje»: un IC entero bajo 0 con más ítems, o que la auditoría humana del extractor cambie los discordantes."
    )


def s_q2():
    sec("Q2: M2 frente a M1, con margen δ", "4", newpage=False)
    q = f"{REC}/q2.csv"
    d200 = V(q, "acc_n_paired", "int")
    n1 = CALC(
        "correct:es:M1",
        num(f"{REC}/mgsm-es_side_by_side.csv", "M1", metric="accuracy") * 200,
        "int",
    )
    n2 = CALC(
        "correct:es:M2",
        num(f"{REC}/mgsm-es_side_by_side.csv", "M2", metric="accuracy") * 200,
        "int",
    )
    disc = int(num(q, "m1_only_correct")) + int(num(q, "m2_only_correct"))
    ncap = sum(
        1
        for r in rows(f"{DATA}/q2_discordant.csv")
        if r["m1_cap"] == "True" or r["m2_cap"] == "True"
    )
    BOX(
        "El veredicto automático, en llano",
        [
            f"<b>La regla</b> (preregistro §5): «sí» si el IC de tokens por forward de M2 − M1 queda entero sobre 0 <i>y</i> el límite inferior del IC de aciertos de M2 − M1 es −δ = {neg_delta_pp()} pp o más.",
            f"<b>Tokens por forward:</b> {CI(q, ('tpf_difference', 'tpf_ci_lo', 'tpf_ci_hi'), 'f3s')}, entero sobre 0: cumple {M}. <b>Aciertos:</b> {CI(q, ('acc_difference', 'acc_ci_lo', 'acc_ci_hi'), 'pps')} pp; el límite inferior queda medio punto debajo de {neg_delta_pp()}, y por eso la herramienta escribe {code(pick(q, {})['verdict'])} («más tokens por forward, sin poder descartar pérdida de calidad») {M}.",
            f"<b>Qué quiere decir:</b> M1 y M2 aciertan exactamente la misma cantidad ({n1} y {n2} de {d200}); hay {CALC('q2:discordant', disc, 'int')} ítems discordantes, {V(q, 'm1_only_correct', 'int')} para cada lado. Con tantos discordantes, el IC de una diferencia de 0 mide unos ±{delta_pp()} pp: los datos no alcanzan para asegurar que una pérdida, si la hubiera, sea menor que {delta_pp()} pp. Es falta de potencia, <b>no evidencia de pérdida</b>: la estimación es 0.",
            f"<b>Cuánto faltó</b> {H}: con la aproximación normal, el semiancho es 1,96 · √d / n; con d = {CALC('q2:discordant', disc, 'int')} da {CALC('q2:halfwidth_normal_pp', 1.96 * math.sqrt(disc) / 200 * 100, 'f1')} pp, y hacían falta {CALC('q2:max_discordant', math.floor((0.05 * 200 / 1.96) ** 2), 'int')} discordantes o menos. En {CALC('q2:discordant_with_cap', ncap, 'int')} de los discordantes alguna salida llegó al tope de 512 tokens {M}. La lista está en <i>data/q2_discordant.csv</i>; la auditoría humana del extractor puede cambiar el veredicto.",
        ],
    )
    FIG(
        f"{FIGS}/fig-dif-aciertos.png",
        f"Diferencias pareadas de aciertos (pp) con IC 95 %, en español y en inglés. Línea roja: −δ = {neg_delta_pp()} pp, el margen de Q2 y de Q3. A la derecha: diferencia [IC] y los ítems que acierta solo el primer modelo / solo el segundo.",
        sources=[f"{REC}/mgsm-es_differences.csv", f"{REC}/mgsm-en_differences.csv"],
        max_h=6.6 * cm,
    )


def s_q3():
    sec("Q3: MGSM-en, ¿se olvida el inglés?", "5", newpage=False)
    spec = [
        ("aciertos (%)", "accuracy", "pp"),
        ("tokens por forward", "tpf", "f3"),
        ("forwards por palabra", "forwards_per_word", "f3"),
        ("NFE por respuesta", "nfe", "f1"),
        ("palabras de salida", "out_words", "f1"),
        ("palabras rotas c/100 palabras", "broken_per_100", "f3"),
    ]
    TAB(
        ["Métrica", "M0", "M1", "M2"],
        [[lab] + [sbs("en", met, a, k) for a in ARMS] for lab, met, k in spec],
        [2.2, 2.0, 2.0, 2.0],
        f"MGSM-en, PARD τ = {tau()}: valor [IC 95 %], n = 200 por modelo {M}.",
        [f"{REC}/mgsm-en_side_by_side.csv"],
        align_right=(1, 2, 3),
    )
    q3 = f"{REC}/mgsm-en_q3.csv"
    B(
        [
            f"<b>M1:</b> M1 − M0 = {dval('en', 'M1 - M0', 'accuracy', 'pps')} pp, IC hasta {V(q3, 'lower_bound', 'pps', comparison='M1 - M0')}: dentro del margen, {code('no_detectable_forgetting')} {M}. Un olvido menor que {V(q3, 'detection_limit', 'pp', comparison='M1 - M0')} pp no se puede descartar.",
            f"<b>M2:</b> M2 − M0 = {dval('en', 'M2 - M0', 'accuracy', 'pps')} pp, IC hasta {V(q3, 'lower_bound', 'pps', comparison='M2 - M0')}: {code('forgetting_not_ruled_out')} {M}. El IC incluye 0: no es evidencia de olvido, es falta de potencia como en Q2.",
            f"<b>Deriva del texto:</b> ninguna salida en inglés de M1 o M2 es idéntica a la de M0, aunque la respuesta coincide en el {V(q3, 'same_answer_rate', 'pp', comparison='M1 - M0')} y el {V(q3, 'same_answer_rate', 'pp', comparison='M2 - M0')} % de los ítems {M}. En inglés los tokens por forward también suben ({dval('en', 'M1 - M0', 'tpf', 'f3s')} y {dval('en', 'M2 - M0', 'tpf', 'f3s')}) {M}.",
        ]
    )


def s_e7():
    sec("Q4 (E7): según el avance del entrenamiento", "6", newpage=False)
    e7m = f"{DATA}/e7_marginal.csv"
    e7r = f"{REC}/mgsm-es_e7.csv"
    sh = f"{DATA}/e7_share.csv"
    FIG(
        f"{FIGS}/fig-e7.png",
        "E7: tokens por forward (izquierda) y aciertos (derecha) de M1 y M2 en MGSM-es al 25, 50, 75 y 100 % de los pasos, con IC 95 %. El punto de 0 % es M0. Valores en el anexo A.1.",
        sources=[e7m],
        max_h=6.6 * cm,
    )
    P(
        f"<b>Lectura.</b> La ganancia de tokens por forward llega temprano: al 25 % de los pasos M2 ya tiene el {CI(sh, ('share', 'ci_lo', 'ci_hi'), 'pp', arm='M2', pct='25')} % de su ganancia final sobre M0, y M1 el {CI(sh, ('share', 'ci_lo', 'ci_hi'), 'pp', arm='M1', pct='25')} % {X}. M2 al 75 % está por encima de su valor final ({V(e7m, 'tpf', 'f3', cell='M2-p75')} contra {V(e7m, 'tpf', 'f3', cell='M2')}) {M}; por qué no se midió. En aciertos ningún checkpoint se separa de M0 salvo M1 al 25 % ({V(e7r, 'difference', 'pps', cell='M1-p25', metric='accuracy')} pp, IC {V(e7r, 'ci_lo', 'pps', cell='M1-p25', metric='accuracy')} a {V(e7r, 'ci_hi', 'pps', cell='M1-p25', metric='accuracy')}) {M}, una de 8 comparaciones sin corrección; que sea ruido es la lectura más simple {H}."
    )


def peft_file(name: str) -> str:
    """The installed peft source file (repo-relative), wherever the venv puts site-packages."""
    hits = sorted((ROOT / ".venv").glob(f"**/site-packages/peft/{name}"))
    if len(hits) != 1:
        raise SystemExit(f"peft/{name}: {len(hits)} files")
    return hits[0].relative_to(ROOT).as_posix()


def LINE(rel: str, lo: int, hi: int, needles: list[str]) -> str:
    """A source line range "L<lo>-<hi>" (or "L<lo>") that must contain every needle."""
    printed = f"L{lo}" if lo == hi else f"L{lo}-{hi}"
    REG.append(
        {"type": "line", "src": rel, "lo": lo, "hi": hi, "needles": needles, "text": printed}
    )
    return printed


def s_tiempo():
    sec("Tiempo real", "7", newpage=False)
    tm, td, lc = TM, TD, LC
    P(
        f"Se cronometraron los mismos 200 ítems de MGSM-es en los mismos 7 batches congelados (6 de 32 filas y 1 de 8), B = 32 con padding, en la L4. Cada modelo se cargó fuera del cronómetro y corrió un batch de calentamiento; cada batch se midió <b>una sola vez</b>, así que no hay intervalo {M}."
    )
    TAB(
        [
            "Modelo",
            "Segundos (7 batches)",
            "s por muestra",
            "Relación con M0",
            "Forwards del batch (suma)",
            "s por forward del batch",
            "Relación con M0",
        ],
        [
            [
                a,
                V(tm, "total_s", "f2", model=a),
                V(tm, "s_per_sample", "f3", model=a),
                V(tm, "ratio_s_to_M0", "f3", model=a),
                V(tm, "batch_fwd_total", "int", model=a),
                V(tm, "s_per_fwd", "f3", model=a),
                V(tm, "ratio_s_per_fwd_to_M0", "f3", model=a),
            ]
            for a in ARMS
        ],
        [0.8, 1.3, 1.1, 1.1, 1.5, 1.4, 1.1],
        f"Tiempo de MGSM-es por modelo {M}. Los segundos son del job de timing; los forwards del batch, de la corrida del bench sobre los mismos batches. Que el timing repitió esos forwards es un supuesto {H}: la herramienta de timing no los registra. Por batch: anexo A.2.",
        [TIM, tm, "runs/ft-es-c1-mgsm-es-*/samples/*/result.json (batch_fwd)"],
        align_right=(1, 2, 3, 4, 5, 6),
        font=7.8,
    )
    P(
        f"<b>Más tokens por forward no fue más rápido</b> {M}: M1 y M2 tardan un {V(tm, 'ratio_s_to_M0', 'rel', model='M1')} % y un {V(tm, 'ratio_s_to_M0', 'rel', model='M2')} % más que M0. El tiempo total es (segundos por forward del batch) × (forwards del batch), así que la relación con M0 se separa en esos dos factores; para M2, {V(td, 'ratio_s_per_fwd', 'f3', model='M2')} × {V(td, 'ratio_fwd_sum', 'f3', model='M2')} = {V(td, 'product_sum', 'f3', model='M2')} {X}. El primero sube porque el adapter encarece cada forward (7.1); el segundo baja mucho menos que el NFE por fila por el padding (7.2)."
    )
    FIG(
        f"{FIGS}/fig-costo-forward.png",
        "Izquierda: segundos por forward del batch medidos, y M0 más el tráfico extra estimado del adapter (rayado, cuenta de la sección 7.1). Derecha: relación con M0 de los dos factores y del tiempo; rayado, el tiempo si los forwards del batch bajaran como el NFE por fila con el mismo costo por forward.",
        sources=[tm, td, lc],
        max_h=6.8 * cm,
    )

    sec("Por qué cada forward cuesta más con el adapter", "7.1", level=2)
    lay = V(lc, "n_layers", "int")
    pm = peft_file("peft_model.py")
    pl = peft_file("tuners/lora/layer.py")
    ver = LIT(peft_file("__init__.py"), '__version__ = "0.22.0"', "0.22.0")
    gbl = CALC("lora:gb_per_layer", num(lc, "bytes_per_layer") / 1e9, "f1")
    P(
        "Un adapter LoRA no toca los pesos del modelo: al lado de cada capa lineal agrega dos matrices chicas, A y B, y a la salida de la capa le suma B·A·x por una escala. «Sin fusionar» quiere decir que esa suma se calcula aparte en cada forward. Así lo corremos, en los forwards bidireccionales."
    )
    B(
        [
            f"<b>Qué hay en el adapter</b> <i>[medido: encabezado de {ADAPTER_HDR}]</i>: {V(lc, 'n_tensors', 'int')} tensores, todos {V(lc, 'dtypes', 'str')} (float32), {CALC('lora:mparams', num(lc, 'n_params') / 1e6, 'f1')} M de parámetros; LoRA r = {V(lc, 'r', 'int')} (α = {V(lc, 'lora_alpha', 'int')}) en las 7 proyecciones (q, k, v, o, gate, up, down) de las {lay} capas: {V(lc, 'n_lora_layers', 'int')} capas LoRA. El modelo base corre en bf16.",
            f"<b>PEFT lo deja en float32</b> <i>[fuente: peft {ver}, peft_model.py {LINE(pm, 489, 489, ['autocast_adapter_dtype: bool = True'])} y {LINE(pm, 520, 524, ['autocast_adapter_dtype', 'bfloat16 to float32'])}]</i>: <i>PeftModel.from_pretrained</i> carga con <i>autocast_adapter_dtype=True</i> por defecto, que mantiene (o lleva) los pesos del adapter en float32. Nuestro cargador (<i>attach_adapter</i> en <i>src/dllm_planners/models/nemotron_lora.py</i>) usa ese valor por defecto.",
            f"<b>Qué corre cada capa LoRA en cada forward</b> <i>[fuente: peft {ver}, tuners/lora/layer.py {LINE(pl, 1177, 1218, ['result = self.base_layer(x, *args, **kwargs)', 'x = self._cast_input_dtype(x, lora_A.weight.dtype)', 'result = result + lora_B(lora_A(dropout(x))) * scaling', 'result = result.to(torch_result_dtype)'])}]</i>: (1) la capa original, en bf16; (2) la entrada x se convierte a float32; (3) se suma lora_B(lora_A(x)) × escala; (4) el resultado vuelve a bf16. Los pasos 2 a 4 leen y escriben tensores del tamaño completo de la entrada o de la salida (tokens × ancho), varios en float32, que una capa sin adapter no toca.",
            f"<b>Lo que cuesta es mover memoria, no multiplicar</b> {H} (aritmética, no perfilado). Los productos de LoRA son el {CALC('lora:flop_share', num(lc, 'lora_flop_share'), 'pp')} % de las FLOPs de las 7 proyecciones con r = {V(lc, 'r', 'int')}. Los tensores intermedios, en cambio, son grandes: cada forward bidireccional procesa B = 32 filas × 32 posiciones del bloque = {V(lc, 'tokens_per_forward', 'int')} tokens <i>[fuente: src/dllm_planners/models/nemotron_batch.py, el bloque contra la caché]</i>, y eso da ~{gbl} GB de tráfico extra por capa (gate y up, de {V(LCP, 'd_out', 'int', proj='gate_proj')} de ancho, son los más grandes; las tres proyecciones del MLP se llevan el {CALC('lora:mlp_share', num(lc, 'mlp_share'), 'pp0')} %), ~{CALC('lora:gb_per_forward', num(lc, 'bytes_per_forward') / 1e9, 'f0')} GB por forward. A los {LIT(BW_NOTE, '300 GB/s; 24 GB', '300')} GB/s de la L4 <i>[fuente: página de NVIDIA, citada en la nota de costo analítico]</i> son ~{CALC('lora:ms_estimate', num(lc, 'ms_estimate'), 'f0')} ms.",
            f"<b>Contra lo medido:</b> el forward del batch sube {V(td, 'extra_ms_per_fwd', 'f0s', model='M1')} ms con M1 y {V(td, 'extra_ms_per_fwd', 'f0s', model='M2')} ms con M2 ({V(tm, 's_per_fwd', 'f3', model='M0')} → {V(tm, 's_per_fwd', 'f3', model='M1')} y {V(tm, 's_per_fwd', 'f3', model='M2')} s) {X}: el mismo orden que la estimación. No se compara uno a uno: el promedio medido mezcla forwards causales (prefill y commit, sin adapter) con los bidireccionales, y la estimación supone que cada paso lee y escribe todo una vez. Lo confirmaría un profiler.",
        ]
    )
    P(
        "<font size='7.6' color='#555555'>Cuenta de bytes por capa LoRA con T tokens, entrada de ancho d_in y salida d_out: convertir x a float32, 6·T·d_in; lora_A lee x, 4·T·d_in; lora_B escribe 4·T·d_out; la escala lee y escribe, 8·T·d_out; la suma lee bf16 y float32 y escribe float32, 10·T·d_out; volver a bf16, 6·T·d_out; más los términos de rango r y una lectura de A y B. Código: <i>derive.py</i>, <i>lora_bytes</i>.</font>",
        "body",
    )

    sec("El padding del batch se come el ahorro de forwards", "7.2", level=2)
    sb = f"{REC}/mgsm-es_side_by_side.csv"
    capb = {
        a: sum(1 for r in rows(TB) if r["model"] == a and r["longest_row_tokens"] == "512")
        for a in ARMS
    }
    P(
        f"Por fila, M2 hace un {CALC('time:nfe_drop:M2', 1 - num(sb, 'M2', metric='nfe') / num(sb, 'M0', metric='nfe'), 'pp0')} % menos de forwards que M0 (NFE por respuesta {sbv('es', 'nfe', 'M0', 'f1')} → {sbv('es', 'nfe', 'M2', 'f1')}) {M}. Pero un batch de 32 filas con padding termina cuando termina su fila más larga, y las filas ya terminadas siguen en el batch: los forwards del batch por fila bajan solo un {CALC('time:bfwd_drop:M2', 1 - num(sb, 'M2', metric='batch_forwards') / num(sb, 'M0', metric='batch_forwards'), 'pp0')} % ({sbv('es', 'batch_forwards', 'M0', 'f1')} → {sbv('es', 'batch_forwards', 'M2', 'f1')}) {M}. Una fila en el tope de 512 tokens alarga todo su batch: pasó en {CALC('timing:batches_at_cap:M0', capb['M0'], 'int')} de los 7 batches con M0, en {CALC('timing:batches_at_cap:M1', capb['M1'], 'int')} con M1 y en {CALC('timing:batches_at_cap:M2', capb['M2'], 'int')} con M2 {M}."
    )
    P(
        f"<b>Las cuentas</b> {X}. Con las sumas de los 7 batches del timing, los forwards del batch de M2 son {V(tm, 'batch_fwd_total', 'int', model='M2')} contra {V(tm, 'batch_fwd_total', 'int', model='M0')} (× {V(td, 'ratio_fwd_sum', 'f3', model='M2')}), y {V(td, 'ratio_s_per_fwd', 'f3', model='M2')} × {V(td, 'ratio_fwd_sum', 'f3', model='M2')} = {V(td, 'product_sum', 'f3', model='M2')}, igual al tiempo medido ({V(td, 'ratio_time', 'f3', model='M2')}) por construcción: los segundos por forward se calcularon dividiendo por esas sumas. Con la media por fila de los forwards del batch (× {V(td, 'ratio_fwd_row', 'f3', model='M2')}, pesa distinto el batch de 8 filas) el producto da {V(td, 'product_row', 'f3', model='M2')} contra {V(td, 'ratio_time', 'f3', model='M2')} medido {H}: la descomposición es aproximada. Si los forwards del batch bajaran como el NFE por fila (× {V(td, 'ratio_nfe', 'f3', model='M2')}) con el mismo costo por forward, M2 tardaría {V(td, 'product_nfe', 'f3', model='M2')} veces M0 {H}."
    )
    P(
        f"M2 tardó más que M1 en {V(tm, 'batches_m2_slower_than_m1', 'int', model='M2')} de los 7 batches {M}; con una medición por batch, la diferencia entre ellos ({V(tm, 's_per_sample', 'f3', model='M1')} contra {V(tm, 's_per_sample', 'f3', model='M2')} s por muestra) no se separa del ruido de medición, que no se midió."
    )

    sec("A batch 1 (no medido)", "7.3", level=2)
    P(
        f"El timing corrió solo a B = 32. A batch 1 cambian los dos efectos {H}: el tráfico extra escala con los tokens por forward (32 en vez de {V(lc, 'tokens_per_forward', 'int')}), así que pesa mucho menos; pesan relativamente más los costos fijos por capa (lanzamientos de kernels extra y el Python de PEFT en {V(lc, 'n_lora_layers', 'int')} capas); y sin padding la reducción de forwards por fila podría llegar entera al reloj. Si M2 es más rápido que M0 a B = 1 es una pregunta abierta: lo responde el mismo job de timing a otro batch."
    )
    sec("Qué lo bajaría (nada de esto se midió)", "7.4", level=2)
    B(
        [
            f"Adapter en bf16 y sin convertir la entrada a float32 {H}: menos bytes por paso; puede cambiar un poco las salidas.",
            f"Un LoRA fusionado propio: la escala dentro de B y la suma en el lugar (<i>addmm</i>), sin tensores intermedios {H}.",
            f"Pesos fusionados (W + BA) solo para los forwards bidireccionales: una segunda copia en bf16 de las proyecciones, ~{CALC('lora:merged_gb', num(lc, 'merged_copy_gb'), 'f0')} GB más {H}; el redondeo a bf16 puede perder parte del delta.",
            f"<i>torch.compile</i> o CUDA graphs del forward bidireccional, que fusionan las operaciones elemento a elemento {H}; también aceleraría a M0.",
            f"LoRA solo en atención, sin el MLP {H}: hay que reentrenar y puede bajar la ganancia de tokens por forward.",
            f"Batches agrupados por largo o sacar las filas terminadas, para que el ahorro de forwards por fila llegue al reloj {H}; vale para todos los modelos y cambia el protocolo.",
        ]
    )


def s_diag():
    sec("Diagnósticos: D2 y D2b", "8", newpage=False)
    d2 = f"{REC}/mgsm-es_d2.csv"
    P(
        f"<b>D2</b> (preregistro §6): ¿M2 aprendió algo útil para PARD o solo se volvió más confiado? M1 se decodifica con las confianzas de softmax(s · logits): el token elegido no cambia, solo se afila la confianza. Con s = {scale('1.15')}, M1 llega a {CI(d2, ('tpf', 'tpf_ci_lo', 'tpf_ci_hi'), 'f3', cell='M1@cs1.15')} tokens por forward ({V(d2, 'tpf_minus_M2', 'f3s', cell='M1@cs1.15')} contra M2); con s = {scale('1.3')}, a {CI(d2, ('tpf', 'tpf_ci_lo', 'tpf_ci_hi'), 'f3', cell='M1@cs1.3')} ({V(d2, 'tpf_minus_M2', 'f3s', cell='M1@cs1.3')}); los dos IC de la diferencia excluyen 0, de lados opuestos {M}. Los aciertos quedan cerca de M2 ({V(d2, 'accuracy', 'pp', cell='M1@cs1.15')} y {V(d2, 'accuracy', 'pp', cell='M1@cs1.3')} %, diferencias con IC que incluye 0) {M}. Una escala intermedia probablemente igualaría los tokens por forward de M2 {H}: no se midió. Si fuera así, recalibrar la confianza de M1 daría buena parte de la ganancia de M2 {H}."
    )
    P(
        f"<b>D2b:</b> sobre los mismos lienzos de validación en estados de PARD, M1 y M2 eligen un token distinto en el {CI(f'{DATA}/d2b_boot.csv', ('frac_disagree', 'ci_lo', 'ci_hi'), 'pp', source='all')} % de las posiciones enmascaradas {M}. Multiplicar los logits por un escalar no cambia el argmax, así que esa parte de M2 no es «M1 más confiado» {M}. Falta la referencia (la misma fracción contra M0), y no dice si esos tokens son mejores. Tablas: anexo A.3 (D1) y A.4 (D2b)."
    )


def s_pred():
    sec("Predicciones Pr1-Pr7 contra lo medido", "9", newpage=False)
    P(
        "Las únicas predicciones escritas antes de los resultados son las de Claude Code (preregistro §7, todas hipótesis). El preregistro no fija cómo se puntúan: esta lectura es de Claude Code y <b>no tiene revisión humana</b>."
    )
    sb = f"{REC}/mgsm-es_side_by_side.csv"
    cl = f"{DATA}/cross_lang.csv"
    sh = f"{DATA}/e7_share.csv"
    q = f"{REC}/q2.csv"
    gap = {"quantity": "fpw_ratio_es_over_en"}
    body = [
        [
            "Pr1",
            f"M1, MGSM-es: tokens por forward entre {pr('between 2.3 and 2.6', '2,3')} y {pr('between 2.3 and 2.6', '2,6')}; puntaje a ±{pr('score within ±3 pp of M0 (85.5)', '3')} pp de M0.",
            f"{sbs('es', 'tpf', 'M1', 'f3')}; aciertos M1 − M0 {dif('es', 'M1 - M0', 'accuracy', 'pps')} pp",
            f"<b>No</b> en tokens por forward (IC sobre {pr('between 2.3 and 2.6', '2,6')}). Puntaje: el punto sí, el IC es más ancho.",
        ],
        [
            "Pr2",
            f"M2: más que M1, entre {pr('between 2.6 and 3.4', '2,6')} y {pr('between 2.6 and 3.4', '3,4')} ({pr('(1.15-1.5 times M0)', '1,15')}-{pr('(1.15-1.5 times M0)', '1,5')} veces M0); puntaje {pr('a score between 81 and 87', '81')}-{pr('a score between 81 and 87', '87')}. Confianza ~{pr('Confidence ~55 %', '55')} %.",
            f"M2 − M1 {CI(q, ('tpf_difference', 'tpf_ci_lo', 'tpf_ci_hi'), 'f3s')}; M2 {sbs('es', 'tpf', 'M2', 'f3')}, {CALC('pred:tpf_ratio_M2_M0_es', num(sb, 'M2', metric='tpf') / num(sb, 'M0', metric='tpf'), 'f3')} veces M0; aciertos {sbs('es', 'accuracy', 'M2', 'pp')} %",
            "<b>Sí</b> en tokens por forward (IC dentro del rango). Puntaje: el punto sí, el IC es más ancho.",
        ],
        [
            "Pr3",
            f"Los forwards por palabra en español bajan con M2, y la brecha es/en sigue sobre el {pr('stays above 20 %', '20')} %.",
            f"M2 − M0 {dif('es', 'M2 - M0', 'forwards_per_word', 'f3s')}; brecha M0 {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'rel', model='M0', **gap)} %, M2 {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'rel', model='M2', **gap)} %",
            f"Bajan: <b>sí</b>. Brecha: <b>no en el punto</b> ({V(cl, 'value', 'rel', model='M2', **gap)} %); el IC apenas toca el {pr('stays above 20 %', '20')} %. Falta FLORES+.",
        ],
        [
            "Pr4",
            f"MGSM-en: M1 y M2 a ±{pr('stay within ±3 pp of M0 (89.5)', '3')} pp de M0; tokens por forward en inglés suben con M2, menos que en español.",
            f"M1 − M0 {dif('en', 'M1 - M0', 'accuracy', 'pps')}, M2 − M0 {dif('en', 'M2 - M0', 'accuracy', 'pps')} pp; ganancia de M2 es {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'pps', quantity='tpf_gain_es', model='M2')} %, en {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'pps', quantity='tpf_gain_en', model='M2')} %; es − en {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'pps', quantity='tpf_gain_es_minus_en', model='M2')} pp",
            "Tokens por forward: <b>sí</b> (IC de es − en sin 0). Puntaje: puntos a ±3 pp, IC más anchos: no se puede confirmar.",
        ],
        [
            "Pr5",
            f"E7: M2 logra la mayor parte de su mejora antes del {pr('before 50 % of the steps', '50')} % de los pasos.",
            f"al 25 %: {CI(sh, ('share', 'ci_lo', 'ci_hi'), 'pp', arm='M2', pct='25')} % de la ganancia final",
            "<b>Sí</b>, en tokens por forward (no hay tiempo por checkpoint).",
        ],
        [
            "Pr6",
            "E2: a iguales tokens por forward, M2 puntúa igual o más que M1.",
            "necesita el barrido de τ (checkpoint 3)",
            "<b>Todavía no se puede juzgar</b>; D2 no es E2.",
        ],
        [
            "Pr7",
            "Las palabras rotas en español no suben de forma detectable con M2.",
            f"M2 − M0 {dif('es', 'M2 - M0', 'broken_per_100', 'f3s')}; M2 − M1 {dif('es', 'M2 - M1', 'broken_per_100', 'f3s')}",
            "<b>Sí en MGSM</b> (IC con 0), métrica sin validar. Falta FLORES+.",
        ],
    ]
    TAB(
        ["", "Predicción (preregistro §7)", "Medido", "Lectura"],
        body,
        [0.45, 2.5, 2.9, 2.5],
        f"Predicciones contra lo medido {M}. La brecha es/en (cociente de forwards por palabra es / en, menos 1), la ganancia relativa y la fracción de E7 son cálculos de este reporte {X}.",
        [PREREG, sb, f"{REC}/mgsm-es_differences.csv", f"{REC}/mgsm-en_differences.csv", cl, sh],
        font=7.3,
    )


def s_cost():
    sec("Costo y limitaciones", "10", newpage=False)
    cost = f"{W}/COST.md"
    launch_start = datetime.fromisoformat("2026-12-05T14:45:04+00:00")
    launch_end = datetime.fromisoformat("2026-12-05T18:39:40+00:00")
    hours = (launch_end - launch_start).total_seconds() / 3600
    h = CALC("cost:launch_hours", hours, "f2")
    TAB(
        ["Concepto", "Valor"],
        [
            [
                "L4-horas (lanzamiento → LAUNCH END)",
                f"{LIT(f'{W}/launch-env.txt', 'date_utc: 2026-12-05T14:45:04Z', '14:45:04Z')} → {LIT(f'{W}/RUNLOG.md', '2026-12-05T18:39:40Z LAUNCH END', '18:39:40Z')} = {h} L4-h, tope {LIT(cost, 'Cap: 6.0 L4-hours', '6,0')} {M}; de eso, celdas {LIT(cost, 'GPU cells: 8249 s = 2.291 h', '8.249')} s, gate {LIT(cost, '| c1-gate | GPU acceptance gate (5 passed) | 2374 |', '2.374')} s, timing {LIT(cost, '| timing | GPU diagnostic, timing', '1.872')} s",
            ],
            [
                "costo aproximado",
                f"{CALC('cost:usd_lo', hours * 0.74, 'f1')}-{CALC('cost:usd_hi', hours * 0.85, 'f1')} USD a {LIT(TRAIN_NOTE, 'A 0,74-0,85 USD por hora', '0,74')}-{LIT(TRAIN_NOTE, 'A 0,74-0,85 USD por hora', '0,85')} USD por hora {H}: precios del vault, no la factura. Datos y entrenamiento (S2 + S3): {LIT(TRAIN_NOTE, '**12,8 L4-h**', '12,8')} L4-h <i>[fuente: nota de entrenamiento]</i>",
            ],
        ],
        [2.2, 5.8],
        "Costo del checkpoint 1. El costo de API del worker no está registrado. Cómo regenerar este reporte (sin GPU): <i>README.md</i> de esta carpeta.",
        [cost, f"{W}/RUNLOG.md", f"{W}/launch-env.txt", TRAIN_NOTE],
        font=7.8,
    )
    B(
        [
            "<b>Sin revisión humana:</b> ni los números del worker, ni las tablas de este reporte, ni las lecturas.",
            "<b>Una semilla</b> de entrenamiento y de decodificación; los IC cubren el muestreo de los 200 ítems, no la variación entre entrenamientos. Un modelo de 3B; sin otro planner ni un brazo en inglés, nada dice que la mejora sea específica de PARD o del español.",
            f"<b>Extractor <i>final_answer</i> sin validar</b> (también eligió los ejemplos de matemática del entrenamiento); Q2 y Q3 dependen de él. La extracción flexible de lm-eval da mucho menos (M0: {sbv('es', 'accuracy_flexible', 'M0', 'pp')} % en español) y no se investigó por qué. Palabras rotas sin validar.",
            "<b>Tiempo:</b> una medición por batch, solo a B = 32; supone que el timing repitió los forwards del bench; sin profiler.",
            f"<b>No medido todavía:</b> la auditoría humana del extractor; argmax distinto contra M0 (D2b); una escala entre {scale('1.15')} y {scale('1.3')} (D2); tiempo a B = 1 o con otra implementación del adapter; FLORES+ (checkpoint 2) y el barrido de τ (checkpoint 3); más semillas.",
        ]
    )


# ---------------------------------------------------------------- annex
def s_annex():
    sec("Anexo", "A")
    e7m, e7r = f"{DATA}/e7_marginal.csv", f"{REC}/mgsm-es_e7.csv"
    sec("E7, valores por checkpoint", "A.1", level=2)
    body, groups = [], []
    for arm in ("M1", "M2"):
        if arm == "M2":
            groups.append(len(body))
        for pct in ("25", "50", "75", "100"):
            cell = arm if pct == "100" else f"{arm}-p{pct}"
            body.append(
                [
                    arm,
                    f"{pct} %",
                    V(e7r, "step", "int", cell=cell, metric="tpf"),
                    CI(e7m, ("tpf", "tpf_ci_lo", "tpf_ci_hi"), "f3", cell=cell),
                    CI(e7r, ("difference", "ci_lo", "ci_hi"), "f3s", cell=cell, metric="tpf"),
                    CI(e7m, ("accuracy", "accuracy_ci_lo", "accuracy_ci_hi"), "pp", cell=cell),
                    CI(e7r, ("difference", "ci_lo", "ci_hi"), "pps", cell=cell, metric="accuracy"),
                ]
            )
    TAB(
        ["Brazo", "Pasos", "Paso", "Tokens por forward", "− M0", "Aciertos (%)", "− M0 (pp)"],
        body,
        [0.6, 0.6, 0.6, 1.9, 1.9, 1.8, 1.9],
        f"E7 en MGSM-es: cada checkpoint con su IC 95 % (de este reporte, con la función de la herramienta) y su diferencia pareada con M0 {M}. M0: {CI(e7m, ('tpf', 'tpf_ci_lo', 'tpf_ci_hi'), 'f3', cell='M0')} tokens por forward, {CI(e7m, ('accuracy', 'accuracy_ci_lo', 'accuracy_ci_hi'), 'pp', cell='M0')} % de aciertos.",
        [e7r, e7m],
        group_rows=groups,
        align_right=(2, 3, 4, 5, 6),
        font=7.4,
    )

    sec("Tiempo por batch", "A.2", level=2)
    body = []
    for b in range(7):
        sel = lambda a, b=b: {"model": a, "batch": str(b)}  # noqa: E731
        body.append(
            [
                f"b{b}",
                V(TB, "n_samples", "int", **sel("M0")),
                " / ".join(V(TB, "elapsed_s", "f1", **sel(a)) for a in ARMS),
                " / ".join(V(TB, "batch_fwd", "int", **sel(a)) for a in ARMS),
                " / ".join(V(TB, "longest_row_tokens", "int", **sel(a)) for a in ARMS),
            ]
        )
    TAB(
        [
            "Batch",
            "Filas",
            "Segundos M0 / M1 / M2",
            "Forwards del batch M0 / M1 / M2",
            "Fila más larga (tokens) M0 / M1 / M2",
        ],
        body,
        [0.7, 0.6, 2.2, 2.4, 2.4],
        f"Por batch: segundos (timing, una medición), forwards del batch y tokens de la fila más larga (bench) {M}.",
        [TIM, TB],
        align_right=(1, 2, 3, 4),
        font=7.6,
    )

    sec("D1: los commits de PARD", "A.3", level=2)
    d1, d1b = D1S, f"{DATA}/d1_boot.csv"
    mk = {
        "M0": "nemotron-labs-diffusion-3b",
        "M1": "nemotron-labs-diffusion-3b-ft-m1",
        "M2": "nemotron-labs-diffusion-3b-ft-m2",
    }

    def bci(metric, model, kind):
        return CI(
            d1b, ("value", "ci_lo", "ci_hi"), kind, metric=metric, row_kind="model", model=model
        )

    def dci(metric, comp, kind):
        return CI(
            d1b, ("value", "ci_lo", "ci_hi"), kind, metric=metric, row_kind="difference", model=comp
        )

    TAB(
        ["Medida", "M0", "M1", "M2"],
        [
            ["commits"] + [V(d1, "n_decode_steps", "int", model=mk[a]) for a in ARMS],
            ["largo medio de commit (tokens)"] + [bci("commit_len", a, "f3") for a in ARMS],
            ["posición forzada (% de commits)"] + [bci("forced_leftmost", a, "pp") for a in ARMS],
            ["desacuerdo con el modo AR (%)"] + [bci("ar_disagree", a, "pp") for a in ARMS],
            ["prefijo igual al AR, primera frontera"]
            + [bci("f1_ar_prefix", a, "f3") for a in ARMS],
        ],
        [2.4, 1.9, 1.9, 1.9],
        f"D1 en MGSM-es, 200 salidas por modelo {M}; IC 95 % de este reporte (bootstrap sobre ítems) {X}.",
        [d1, d1b],
        align_right=(1, 2, 3),
        font=7.6,
    )
    P(
        f"Los commits se alargan como los tokens por forward {M}. Con los dos adapters sube la fracción de commits que no coinciden con el modo AR ({dci('ar_disagree', 'M1 - M0', 'pps')} y {dci('ar_disagree', 'M2 - M0', 'pps')} pp), sin diferencia entre M2 y M1 ({dci('ar_disagree', 'M2 - M1', 'pps')} pp) {X}. El modo AR no es la respuesta correcta: no coincidir con él no es un error."
    )

    sec("D2b: argmax de M1 contra M2", "A.4", level=2)
    db = f"{DATA}/d2b_boot.csv"
    srcname = {
        "all": "todas",
        "bactrian-x": "bactrian-x (general)",
        "gsm8k-es": "gsm8k-es (matemática)",
    }
    TAB(
        [
            "Fuente",
            "Ejemplos",
            "Lienzos",
            "Posiciones enmascaradas",
            "Fracción distinta [IC 95 %] (%)",
        ],
        [
            [
                srcname[s],
                V(db, "n_examples", "int", source=s),
                V(D2BS, "n_canvases", "int", source=s),
                V(db, "n_masked", "int", source=s),
                CI(db, ("frac_disagree", "ci_lo", "ci_hi"), "pp", source=s),
            ]
            for s in ("all", "bactrian-x", "gsm8k-es")
        ],
        [1.9, 1.0, 1.0, 1.7, 2.4],
        f"D2b: argmax de M1 y M2 en estados de PARD fijos sobre la validación (<i>datasets/ft-es/val-v1.jsonl</i>, nunca MGSM) {M}; IC de este reporte, bootstrap sobre ejemplos {X}.",
        [D2BS, db],
        align_right=(1, 2, 3, 4),
        font=7.6,
    )

    sec("Entrenamiento", "A.5", level=2)
    tv = f"{DATA}/training_val.csv"
    sel0 = lambda arm, step: {"arm": arm, "step": step}  # noqa: E731
    TAB(
        ["Validación", "Paso 0 (= M0)", "M1, paso 676", "M2, paso 676"],
        [
            [lab]
            + [V(tv, col, k, **sel0("M1", "0"))]
            + [V(tv, col, k, **sel0(a, "676")) for a in ("M1", "M2")]
            for col, lab, k in (
                ("val_fixed", "val_fixed (CE, máscaras al azar)", "f4"),
                ("m2_native", "m2_native (pérdida de M2)", "f4"),
            )
        ],
        [2.6, 1.4, 1.4, 1.4],
        f"Validación al principio y al final de cada rama ({LIT(TRAIN_NOTE, '256 de los 397 ejemplos de val', '256')} ejemplos, máscaras fijas) {M}.",
        [
            tv,
            "results/ft-es/training/runs/m1/log.jsonl",
            "results/ft-es/training/runs/m2/log.jsonl",
        ],
        align_right=(1, 2, 3),
        font=7.6,
    )
    d_m1 = CALC(
        "train:val_fixed_delta:M1",
        num(tv, "val_fixed", arm="M1", step="676") - num(tv, "val_fixed", arm="M1", step="0"),
        "f4s",
    )
    d_m2 = CALC(
        "train:val_fixed_delta:M2",
        num(tv, "val_fixed", arm="M2", step="676") - num(tv, "val_fixed", arm="M2", step="0"),
        "f4s",
    )
    P(
        f"Las dos ramas quedaron marcadas {code('diverged')} por la regla de seguridad de S1: <i>val_fixed</i> terminó apenas arriba del paso 0 ({d_m1} en M1, {d_m2} en M2) {M}, dentro de lo que la nota de entrenamiento considera posible ruido <i>[fuente: nota de entrenamiento]</i>. La pérdida de train por época sí baja en las dos ramas {M} (<i>data/training_epochs.csv</i>). No dice que los adapters estén rotos: en decodificación cambiaron los tokens por forward y no los aciertos."
    )

    sec("M0 contra el experimento 2", "A.6", level=2)
    t1, t2 = f"{NEMO}/T1_scores.csv", f"{NEMO}/T2_speed.csv"
    nm = {"benchmark": "mgsm", "model": "Nemotron-3B", "decoder": "PARD t=0.9"}
    TAB(
        ["Cantidad", "M0 acá, es", "Exp. 2, es", "M0 acá, en", "Exp. 2, en"],
        [
            [
                "aciertos (%)",
                sbs("es", "accuracy", "M0", "pp"),
                CI(t1, ("value", "ci_lo", "ci_hi"), "f1", lang="es", metric="score", **nm),
                sbs("en", "accuracy", "M0", "pp"),
                CI(t1, ("value", "ci_lo", "ci_hi"), "f1", lang="en", metric="score", **nm),
            ],
            [
                "tokens por forward",
                sbs("es", "tpf", "M0", "f3"),
                CI(
                    t2,
                    ("value", "ci_lo", "ci_hi"),
                    "f3",
                    lang="es",
                    metric="tokens_per_forward",
                    **nm,
                ),
                sbs("en", "tpf", "M0", "f3"),
                CI(
                    t2,
                    ("value", "ci_lo", "ci_hi"),
                    "f3",
                    lang="en",
                    metric="tokens_per_forward",
                    **nm,
                ),
            ],
        ],
        [1.6, 1.6, 1.6, 1.6, 1.6],
        f"M0 junto a Nemotron-Labs-Diffusion-3B con PARD τ = {tau()} en el checkpoint 1 del experimento 2 (sin revisión humana), mismos 200 pares {M}. Cada valor queda dentro del IC del otro; el experimento 2 mezclaba idiomas en el batch, así que el chequeo es aproximado {H}.",
        [f"{REC}/mgsm-es_side_by_side.csv", f"{REC}/mgsm-en_side_by_side.csv", t1, t2],
        align_right=(1, 2, 3, 4),
        font=7.6,
    )


def build_story() -> list:
    REG.clear()
    ST.clear()
    _pending.clear()
    _cache.clear()
    pdfkit._counters.update({"fig": 0, "tab": 0})
    cover()
    for s in (
        s_resumen,
        s_metodo,
        s_q1,
        s_q2,
        s_q3,
        s_e7,
        s_tiempo,
        s_diag,
        s_pred,
        s_cost,
        s_annex,
    ):
        s()
    while _pending:
        ST.append(_pending.pop(0))
    return ST


def main() -> None:
    story = build_story()
    doc = Doc(
        PDF,
        title="Experimento 3 (ft-es), checkpoint 1",
        author="dllm-planners (Claude Code, para Ciro)",
    )
    doc.multiBuild(story)
    print(
        f"wrote {PDF.relative_to(ROOT)} ({PDF.stat().st_size // 1024} KB); {len(REG)} registered numbers"
    )


if __name__ == "__main__":
    main()
