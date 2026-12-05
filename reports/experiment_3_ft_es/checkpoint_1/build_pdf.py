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
        ST.append(KeepTogether([*_pending, first]))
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
            f"Etiquetas: {M} lo midió el proyecto (se cita el archivo); {X} es un número nuestro que el preregistro no pedía; <i>[fuente: …]</i> viene de un documento leído; {H} es una interpretación sin verificar. El extractor <i>final_answer</i> (aciertos) y la métrica de palabras rotas no están validados; los veredictos de Q2 y Q3 son automáticos.",
            "Cada modelo va lado a lado y, aparte, columnas de diferencia (M1 − M0, M2 − M0, M2 − M1) con IC pareado. Una diferencia describe dos corridas completas; no aísla el efecto de un ingrediente.",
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
            f"<b>En español los tres aciertan lo mismo dentro del ruido</b>: M0 {sbs('es', 'accuracy', 'M0', 'pp')} %, M1 {sbs('es', 'accuracy', 'M1', 'pp')} %, M2 {sbs('es', 'accuracy', 'M2', 'pp')} % {M}. Los adapters sí cambian la velocidad por forward: tokens por forward {sbv('es', 'tpf', 'M0', 'f3')}, {sbv('es', 'tpf', 'M1', 'f3')} y {sbv('es', 'tpf', 'M2', 'f3')}; forwards por palabra {sbv('es', 'forwards_per_word', 'M0', 'f3')}, {sbv('es', 'forwards_per_word', 'M1', 'f3')} y {sbv('es', 'forwards_per_word', 'M2', 'f3')} {M}.",
            f"<b>Q2, M2 frente a M1:</b> M2 fija {dif('es', m2m1, 'tpf', 'f3s')} tokens por forward más que M1 y acierta lo mismo ({dval('es', m2m1, 'accuracy', 'pps')} pp; {V(f'{REC}/q2.csv', 'm1_only_correct', 'int')} ítems los acierta solo M1 y {V(f'{REC}/q2.csv', 'm2_only_correct', 'int')} solo M2) {M}. El veredicto automático es {code('more_tpf_quality_loss_not_ruled_out')} porque el IC de la diferencia de aciertos llega a {V(f'{REC}/q2.csv', 'acc_ci_lo', 'pps')} pp, apenas debajo del margen de {neg_delta_pp()} pp. Con n = {n} no hay potencia para asegurar «sin pérdida»; no es evidencia de pérdida.",
            f"<b>Q3, inglés:</b> M1 − M0 {dif('en', 'M1 - M0', 'accuracy', 'pps')} pp ({code('no_detectable_forgetting')}); M2 − M0 {dif('en', 'M2 - M0', 'accuracy', 'pps')} pp ({code('forgetting_not_ruled_out')}: el IC pasa de {neg_delta_pp()} pp; tampoco es evidencia de olvido) {M}. En inglés los tokens por forward también suben: {sbv('en', 'tpf', 'M0', 'f3')}, {sbv('en', 'tpf', 'M1', 'f3')} y {sbv('en', 'tpf', 'M2', 'f3')} {M}.",
            f"<b>Más tokens por forward no fue más rápido:</b> segundos por muestra M0 {V(f'{DATA}/timing_models.csv', 's_per_sample', 'f2', model='M0')}, M1 {V(f'{DATA}/timing_models.csv', 's_per_sample', 'f2', model='M1')}, M2 {V(f'{DATA}/timing_models.csv', 's_per_sample', 'f2', model='M2')} (7 batches, cada uno medido una vez) {M}. Con el adapter cada forward del batch cuesta más ({V(f'{DATA}/timing_models.csv', 's_per_fwd', 'f3', model='M0')} s en M0; {V(f'{DATA}/timing_models.csv', 's_per_fwd', 'f3', model='M1')} y {V(f'{DATA}/timing_models.csv', 's_per_fwd', 'f3', model='M2')} s) y un batch con padding espera a su fila más larga {X}.",
            f"<b>Diagnósticos:</b> M1 con la confianza afilada (escala {scale('1.3')}) llega a {V(f'{REC}/mgsm-es_d2.csv', 'tpf', 'f3', cell='M1@cs1.3')} tokens por forward y {V(f'{REC}/mgsm-es_d2.csv', 'accuracy', 'pp', cell='M1@cs1.3')} % de aciertos, cerca de M2 {M}; que la ganancia de M2 sea una recalibración de la confianza es una {H} que D2 no puede probar. M1 y M2 eligen un token distinto en el {V(f'{DATA}/d2b_boot.csv', 'frac_disagree', 'pp', source='all')} % de las posiciones enmascaradas de validación (D2b), algo que un reescalado de los logits no produce {M}. Al 25 % de los pasos M2 ya tiene el {V(f'{DATA}/e7_share.csv', 'share', 'pp', arm='M2', pct='25')} % de su ganancia final de tokens por forward {X}.",
            f"<b>Nada de esto tiene revisión humana.</b> Una semilla, {n} ítems por celda, extractor sin validar. Predicciones Pr1-Pr7: sección 10.",
        ]
    )


def s_metodo():
    sec("Qué se midió y cómo", "2")
    tok = V(f"{DATA}/e7_marginal.csv", "tokens_seen_log", "int", cell="M2")
    steps = V(f"{REC}/mgsm-es_e7.csv", "horizon", "int", cell="M2", metric="tpf")
    n = V(f"{REC}/q2.csv", "acc_n_paired", "int")
    TAB(
        ["Dato", "Valor"],
        [
            [
                "M0",
                "nvidia/Nemotron-Labs-Diffusion-3B @ 0d51902d, bf16, sin adapter (clave <i>nemotron-labs-diffusion-3b</i>)",
            ],
            [
                "M1 y M2",
                f"M0 más un LoRA de rango {LIT(PREREG, 'r = 32', '32')}, α = {LIT(PREREG, 'α = 64', '64')}, en los 7 lineales de cada capa; prendido solo en los forwards bidireccionales (el prefill, el forward de commit y el modo AR usan los pesos de M0). <b>M1</b>: pérdida de máscaras al azar de NLD. <b>M2</b>: en cada bloque, con probabilidad ρ = {LIT(DESIGN, 'probabilidad ρ = 0,5', '0,5')}, la pérdida de M1; si no, un estado de PARD (prefijo visible, sufijo enmascarado) con KL + CE sobre el prefijo acertado más el primer error <i>[fuente: diseño §5]</i>.",
            ],
            [
                "Datos de entrenamiento",
                f"{LIT(DATA_NOTE, '(7.206 train, 397 val)', '7.206')} ejemplos de train: salidas greedy del modo AR del propio modelo, filtradas ({LIT(DATA_NOTE, 'mezcla de train 65 % matemática', '65')} % matemática de gsm8k-es, {LIT(DATA_NOTE, 'y 35 % general', '35')} % general de bactrian-x). Nunca MGSM ni FLORES+ <i>[fuente: nota de datos]</i>.",
            ],
            [
                "Entrenamiento",
                f"{steps} actualizaciones de 32 secuencias (3 épocas), {tok} tokens reales, LR {LIT(TRAIN_NOTE, '--lr 5e-5', '5e-5')}, AdamW con coseno; una semilla por rama; checkpoints al 25, 50, 75 y 100 % para E7 {M}",
            ],
            [
                "Decodificación",
                f"PARD = <i>threshold-prefix</i> × <i>co-reveal</i>, τ = {tau()}, bloque de 32; motor <i>batched</i>, B = 32 con padding, filas terminadas <i>keep</i>; greedy, semilla 0; hasta 512 tokens nuevos",
            ],
            [
                "Benchmarks",
                f"MGSM-es y MGSM-en, CoT nativo 0-shot, los mismos 200 pares de los experimentos 1 y 2; n = {n} por celda. 14 celdas: en español M0, M1, M2, los seis checkpoints de E7 y M1 con dos escalas de confianza (D2); en inglés M0, M1, M2",
            ],
            [
                "Intervalos",
                f"IC 95 % percentil por bootstrap, pareado por ítem, {V(f'{REC}/q2.csv', 'n_resamples', 'int')} remuestreos, semilla {V(f'{REC}/q2.csv', 'seed', 'int')} (<i>scripts/ft_report.py</i>). Cubren el muestreo de ítems; no la variación entre entrenamientos ni entre corridas",
            ],
            [
                "Gate antes de evaluar",
                f"{LIT(f'{W}/RESULT.md', '5 passed in 2370.98s', '5')} de 5 tests de GPU con los adapters finales (X1: el modo AR no cambia con el adapter; X2: con el adapter apagado PARD da lo mismo que M0; X4: sin fuga de la caché; recarga; el adapter prendido cambia PARD) {M}",
            ],
            [
                "Código y máquina",
                "commit b297fe8 (rama <i>cv/ftes-eval</i>), árbol limpio en las 14 celdas y en los diagnósticos; una NVIDIA L4 de GCP",
            ],
        ],
        [1.5, 6.5],
        f"Condiciones del checkpoint 1 {M}.",
        [f"{W}/RESULT.md", f"{W}/adapter_acceptance.json", PREREG, DATA_NOTE, TRAIN_NOTE],
    )
    TAB(
        ["Métrica", "Qué es"],
        [
            [
                "aciertos",
                "exact match de la respuesta que extrae <i>final_answer</i>; el puntaje principal; <b>sin validar</b> contra etiquetas humanas",
            ],
            [
                "aciertos flexibles",
                "<i>flexible-extract</i> de lm-eval; columna secundaria, se reporta tal cual",
            ],
            [
                "tokens por forward",
                "tokens de contenido / forwards hasta el último token de contenido; media por ítem",
            ],
            [
                "forwards por palabra",
                "forwards de generación / palabras de salida, sumados sobre los ítems (suma / suma)",
            ],
            ["NFE por respuesta", "forwards totales de la respuesta, prefill incluido"],
            [
                "palabras rotas",
                "palabras partidas cada 100 palabras (<i>broken_words@2</i>); <b>sin validar</b> en español ni en inglés",
            ],
            ["cortes en 512", "fracción de salidas que llegan al tope de 512 tokens nuevos"],
            [
                "forwards del batch",
                "forwards que corrió el batch de 32 filas del ítem; el batch termina con su fila más larga",
            ],
        ],
        [1.5, 6.5],
        "Las métricas, como las define el preregistro (§4).",
        [PREREG, "src/dllm_planners/analysis/ft_es.py"],
    )
    P(
        f"Los aciertos flexibles quedan muy por debajo de los de <i>final_answer</i> (en M0, {sbv('es', 'accuracy_flexible', 'M0', 'pp')} % contra {sbv('es', 'accuracy', 'M0', 'pp')} % en español) {M}. No se investigó por qué; es otra razón para la auditoría humana del extractor."
    )


def s_q1():
    sec("Q1: MGSM-es, los tres modelos lado a lado", "3")
    P(
        f"<b>Pregunta (preregistro §5):</b> en MGSM-es con PARD τ = {tau()}, ¿qué puntaje, tokens por forward, forwards por palabra y NFE por respuesta logran M0, M1 y M2?"
    )
    spec = [
        ("aciertos (%)", "accuracy", "pp"),
        ("aciertos flexibles (%)", "accuracy_flexible", "pp"),
        ("tokens por forward", "tpf", "f3"),
        ("forwards por palabra", "forwards_per_word", "f3"),
        ("NFE por respuesta", "nfe", "f1"),
        ("palabras rotas c/100 palabras", "broken_per_100", "f3"),
        ("cortes en 512 (%)", "cap_hits", "pp"),
        ("tokens de contenido", "content_tokens", "f1"),
        ("palabras de salida", "out_words", "f1"),
        ("forwards del batch", "batch_forwards", "f1"),
    ]
    TAB(
        ["Métrica", "M0", "M1", "M2"],
        [[lab] + [sbs("es", met, a, k) for a in ARMS] for lab, met, k in spec],
        [2.2, 2.0, 2.0, 2.0],
        f"MGSM-es, PARD τ = {tau()}: valor [IC 95 %] por modelo, n = 200 por modelo, ninguna fila nula, ninguna salida vacía {M}.",
        [f"{REC}/mgsm-es_side_by_side.csv"],
        align_right=(1, 2, 3),
    )
    TAB(
        ["Métrica", "M1 − M0", "M2 − M0", "M2 − M1"],
        [
            [lab]
            + [
                dif("es", c, met, k + "s", disc=met.startswith("accuracy"))
                for c in ("M1 - M0", "M2 - M0", "M2 - M1")
            ]
            for lab, met, k in spec
        ],
        [2.2, 2.0, 2.0, 2.0],
        f"MGSM-es: diferencias pareadas [IC 95 %], 200 pares en cada fila {M}. En las filas de aciertos, «a / b» cuenta los ítems que acierta solo el primer modelo de la columna y solo el segundo.",
        [f"{REC}/mgsm-es_differences.csv"],
        align_right=(1, 2, 3),
    )
    FIG(
        f"{FIGS}/fig-puntaje-tpf.png",
        "Aciertos contra tokens por forward, M0, M1 y M2, con IC 95 % en los dos ejes. Izquierda: MGSM-es (Q1); derecha: MGSM-en (Q3).",
        sources=[f"{REC}/mgsm-es_side_by_side.csv", f"{REC}/mgsm-en_side_by_side.csv"],
        max_h=8.2 * cm,
    )
    P(
        f"<b>Lectura.</b> Las tres diferencias de aciertos incluyen 0 {M}. Los dos adapters mueven el punto hacia la derecha: más tokens por forward ({dval('es', 'M1 - M0', 'tpf', 'f3s')} con M1 y {dval('es', 'M2 - M0', 'tpf', 'f3s')} con M2) y menos NFE por respuesta ({dval('es', 'M1 - M0', 'nfe', 'f1s')} y {dval('es', 'M2 - M0', 'nfe', 'f1s')}) {M}. El largo de las respuestas casi no cambia (tokens de contenido: todas las diferencias incluyen 0) {M}. Qué refutaría «mismo puntaje»: un IC de diferencia entero bajo 0 con más ítems, o que la auditoría del extractor cambie los aciertos de los discordantes."
    )
    P(
        f"Los forwards del batch bajan menos que el NFE por respuesta ({dval('es', 'M1 - M0', 'batch_forwards', 'f1s')} y {dval('es', 'M2 - M0', 'batch_forwards', 'f1s')}), y M2 corre más forwards de batch que M1 ({dif('es', 'M2 - M1', 'batch_forwards', 'f1s')}) aunque cada respuesta suya use menos forwards {M}: el batch espera a su fila más larga (sección 7)."
    )
    ag = f"{REC}/mgsm-es_agreement.csv"
    TAB(
        ["Base", "Otro", "Misma respuesta", "Salida idéntica (tokens)"],
        [
            [
                b,
                o,
                f"{V(ag, 'same_answer', 'int', base=b, other=o)} de {V(ag, 'n_paired', 'int', base=b, other=o)} ({V(ag, 'same_answer_rate', 'pp', base=b, other=o)} %)",
                V(ag, "identical_output_ids", "int", base=b, other=o),
            ]
            for b, o in (("M0", "M1"), ("M0", "M2"), ("M1", "M2"))
        ],
        [1.0, 1.0, 2.4, 2.4],
        f"MGSM-es: coincidencia entre modelos, descriptiva {M}.",
        [ag],
        align_right=(2, 3),
    )
    eo = f"{REC}/mgsm-es_empty_outputs.csv"
    P(
        f"<b>Salidas vacías.</b> Ningún modelo produjo una salida vacía, así que la métrica de sensibilidad sobre todos los ítems (tokens de contenido / NFE total, una salida vacía cuenta 0) cuenta la misma historia: M2 − M1 {CI(eo, ('tpf_all_items_difference', 'tpf_all_items_ci_lo', 'tpf_all_items_ci_hi'), 'f3s', comparison='M2 - M1')}, y el veredicto de Q2 no cambia ({code('speed_reading_changes')} = {V(f'{REC}/q2.csv', 'speed_reading_changes', 'str')}) {M}."
    )


def s_q2():
    sec("Q2: M2 frente a M1, con margen δ", "4")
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
    BOX(
        "El veredicto automático, en llano",
        [
            f"<b>La regla</b> (preregistro §5): «sí» si el IC de tokens por forward de M2 − M1 queda entero sobre 0 <i>y</i> el límite inferior del IC de aciertos de M2 − M1 es −δ = {neg_delta_pp()} pp o más.",
            f"<b>Tokens por forward:</b> {CI(q, ('tpf_difference', 'tpf_ci_lo', 'tpf_ci_hi'), 'f3s')}. Cumple: entero sobre 0 {M}.",
            f"<b>Aciertos:</b> {CI(q, ('acc_difference', 'acc_ci_lo', 'acc_ci_hi'), 'pps')} pp. El límite inferior, {V(q, 'acc_ci_lo', 'pps')} pp, queda medio punto debajo de {neg_delta_pp()}: por eso la herramienta escribe {code(pick(q, {})['verdict'])} («más tokens por forward, sin poder descartar pérdida de calidad») {M}.",
            f"<b>Qué quiere decir:</b> M1 y M2 aciertan exactamente la misma cantidad ({n1} y {n2} de {d200}). Hay {CALC('q2:discordant', disc, 'int')} ítems discordantes, {V(q, 'm1_only_correct', 'int')} y {V(q, 'm2_only_correct', 'int')}. Con tantos discordantes en {d200} ítems, el IC de una diferencia de 0 mide unos ±{delta_pp()} pp: los datos no alcanzan para asegurar que una pérdida, si la hubiera, sea menor que {delta_pp()} pp. Es falta de potencia, <b>no evidencia de pérdida</b>: la estimación es 0.",
            f"<b>Cuánto faltó</b> {H}: con la aproximación normal, el semiancho del IC de una diferencia de 0 es 1,96 · √d / n, con d discordantes. Con d = {CALC('q2:discordant', disc, 'int')} da {CALC('q2:halfwidth_normal_pp', 1.96 * math.sqrt(disc) / 200 * 100, 'f1')} pp; para que el límite quede en {neg_delta_pp()} pp o más hacían falta {CALC('q2:max_discordant', math.floor((0.05 * 200 / 1.96) ** 2), 'int')} discordantes o menos. El veredicto real sale del bootstrap de la herramienta, no de esta cuenta.",
            "<b>Qué podría cambiarlo:</b> la auditoría humana de los discordantes (si corrige respuestas que el extractor leyó mal), más ítems o más semillas. Alcance (preregistro §5): vale para estos dos checkpoints, entrenados con una semilla; no le atribuye la diferencia a un ingrediente de M2.",
        ],
    )
    TAB(
        ["Campo", "Valor"],
        [
            [
                "comparación; δ",
                f"M2 − M1; δ = {V(q, 'delta', 'f2')} (proporción) = {delta_pp()} pp",
            ],
            [
                "tokens por forward, M2 − M1",
                f"{CI(q, ('tpf_difference', 'tpf_ci_lo', 'tpf_ci_hi'), 'f3s')}; {V(q, 'tpf_n_paired', 'int')} pares; nulos M1 {V(q, 'tpf_null_m1', 'int')}, M2 {V(q, 'tpf_null_m2', 'int')}",
            ],
            ["aciertos M1 / M2", f"{V(q, 'acc_m1', 'pp')} % / {V(q, 'acc_m2', 'pp')} %"],
            [
                "aciertos, M2 − M1",
                f"{CI(q, ('acc_difference', 'acc_ci_lo', 'acc_ci_hi'), 'pps')} pp; {V(q, 'acc_n_paired', 'int')} pares",
            ],
            [
                "discordantes",
                f"acierta solo M2: {V(q, 'm2_only_correct', 'int')}; solo M1: {V(q, 'm1_only_correct', 'int')}",
            ],
            ["veredicto automático", code(pick(q, {})["verdict"])],
            [
                "sensibilidad (todos los ítems)",
                f"tokens por forward M2 − M1 {CI(q, ('tpf_all_items_difference', 'tpf_all_items_ci_lo', 'tpf_all_items_ci_hi'), 'f3s')}; veredicto {code(pick(q, {})['verdict_tpf_all_items'])}",
            ],
        ],
        [2.2, 5.8],
        f"Q2 tal como la escribió la herramienta {M}.",
        [q],
    )
    FIG(
        f"{FIGS}/fig-dif-aciertos.png",
        f"Diferencias pareadas de aciertos (pp) con IC 95 %, en español y en inglés. La línea roja es −δ = {neg_delta_pp()} pp, el margen de Q2 y de Q3. A la derecha: diferencia [IC] y los ítems que acierta solo el primer modelo / solo el segundo.",
        sources=[f"{REC}/mgsm-es_differences.csv", f"{REC}/mgsm-en_differences.csv"],
        max_h=7.8 * cm,
    )
    dq = f"{DATA}/q2_discordant.csv"
    body, groups = [], []
    for i, r in enumerate(rows(dq)):
        if i and r["correct"] != rows(dq)[i - 1]["correct"]:
            groups.append(i)
        cap = []
        if r["m1_cap"] == "True":
            cap.append("M1")
        if r["m2_cap"] == "True":
            cap.append("M2")
        body.append(
            [
                mono(r["item_id"], 7.2),
                V(dq, "gold", "ans", item_id=r["item_id"]),
                V(dq, "m1_answer", "ans", item_id=r["item_id"]),
                V(dq, "m2_answer", "ans", item_id=r["item_id"]),
                f"solo {r['correct']}",
                " y ".join(cap) if cap else "–",
            ]
        )
    ncap = sum(1 for r in rows(dq) if r["m1_cap"] == "True" or r["m2_cap"] == "True")
    TAB(
        ["Ítem", "Respuesta correcta", "M1 extrajo", "M2 extrajo", "Acierta", "Llegó a 512 tokens"],
        body,
        [1.6, 1.3, 1.2, 1.2, 1.0, 1.5],
        f"Los {CALC('q2:discordant', disc, 'int')} ítems de MGSM-es que acierta solo uno de M1 y M2, con la respuesta que extrajo <i>final_answer</i> {M}.",
        [dq, "results/ft-es-c1-mgsm-es/items.csv"],
        f"En {CALC('q2:discordant_with_cap', ncap, 'int')} de los {CALC('q2:discordant', disc, 'int')} al menos una de las dos salidas llegó al tope de 512 tokens {M}; ahí el ítem lo decide en parte el corte {H}. Estos ítems (más {pr('plus 20 concordant ones', '20')} concordantes sorteados, a ciegas) son los que revisa la auditoría humana del preregistro (§5).",
        group_rows=groups,
        align_right=(1, 2, 3),
        font=7.6,
    )


def s_q3():
    sec("Q3: MGSM-en, ¿se olvida el inglés?", "5")
    P(
        f"<b>Pregunta (preregistro §5):</b> en MGSM-en, ¿qué puntaje, tokens por forward y coincidencia con M0 logran M1 y M2, al lado de M0? No hay olvido detectable si el límite inferior del IC pareado de aciertos contra M0 es −δ = {neg_delta_pp()} pp o más."
    )
    spec = [
        ("aciertos (%)", "accuracy", "pp"),
        ("aciertos flexibles (%)", "accuracy_flexible", "pp"),
        ("tokens por forward", "tpf", "f3"),
        ("forwards por palabra", "forwards_per_word", "f3"),
        ("NFE por respuesta", "nfe", "f1"),
        ("palabras rotas c/100 palabras", "broken_per_100", "f3"),
        ("cortes en 512 (%)", "cap_hits", "pp"),
        ("tokens de contenido", "content_tokens", "f1"),
        ("palabras de salida", "out_words", "f1"),
        ("forwards del batch", "batch_forwards", "f1"),
    ]
    TAB(
        ["Métrica", "M0", "M1", "M2"],
        [[lab] + [sbs("en", met, a, k) for a in ARMS] for lab, met, k in spec],
        [2.2, 2.0, 2.0, 2.0],
        f"MGSM-en, PARD τ = {tau()}: valor [IC 95 %], n = 200 por modelo, ninguna salida vacía {M}.",
        [f"{REC}/mgsm-en_side_by_side.csv"],
        align_right=(1, 2, 3),
    )
    TAB(
        ["Métrica", "M1 − M0", "M2 − M0", "M2 − M1"],
        [
            [lab]
            + [
                dif("en", c, met, k + "s", disc=met.startswith("accuracy"))
                for c in ("M1 - M0", "M2 - M0", "M2 - M1")
            ]
            for lab, met, k in spec
        ],
        [2.2, 2.0, 2.0, 2.0],
        f"MGSM-en: diferencias pareadas [IC 95 %], 200 pares; «a / b» como en el cuadro de MGSM-es {M}.",
        [f"{REC}/mgsm-en_differences.csv"],
        align_right=(1, 2, 3),
    )
    q3 = f"{REC}/mgsm-en_q3.csv"
    TAB(
        ["", "M1 − M0", "M2 − M0"],
        [
            ["aciertos M0 / brazo (%)"]
            + [
                f"{V(q3, 'acc_base', 'pp', comparison=c)} / {V(q3, 'acc_arm', 'pp', comparison=c)}"
                for c in ("M1 - M0", "M2 - M0")
            ],
            ["diferencia [IC 95 %] (pp)"]
            + [
                CI(q3, ("acc_difference", "acc_ci_lo", "acc_ci_hi"), "pps", comparison=c)
                for c in ("M1 - M0", "M2 - M0")
            ],
            ["límite inferior contra −δ"]
            + [
                f"{V(q3, 'lower_bound', 'pps', comparison=c)} contra {CALC('delta:neg_pp', -num(q3, 'delta', comparison=c), 'pp')}"
                for c in ("M1 - M0", "M2 - M0")
            ],
            ["veredicto automático"]
            + [code(pick(q3, {"comparison": c})["verdict"]) for c in ("M1 - M0", "M2 - M0")],
            ["límite de detección (semiancho del IC, pp)"]
            + [V(q3, "detection_limit", "pp", comparison=c) for c in ("M1 - M0", "M2 - M0")],
            ["ítems que mejoran / empeoran"]
            + [
                f"{V(q3, 'improved', 'int', comparison=c)} / {V(q3, 'worsened', 'int', comparison=c)}"
                for c in ("M1 - M0", "M2 - M0")
            ],
            ["misma respuesta que M0 (%)"]
            + [V(q3, "same_answer_rate", "pp", comparison=c) for c in ("M1 - M0", "M2 - M0")],
            ["salida idéntica a M0 (%)"]
            + [
                V(q3, "identical_output_ids_rate", "pp", comparison=c)
                for c in ("M1 - M0", "M2 - M0")
            ],
        ],
        [2.6, 2.2, 2.2],
        f"Q3 tal como la escribió la herramienta {M}.",
        [q3],
        align_right=(1, 2),
    )
    BOX(
        "Los veredictos de Q3, en llano",
        [
            f"<b>M1:</b> M1 − M0 = {dval('en', 'M1 - M0', 'accuracy', 'pps')} pp y el IC no pasa de {V(q3, 'lower_bound', 'pps', comparison='M1 - M0')} pp, dentro del margen: no se detecta un olvido mayor que {delta_pp()} pp. Un olvido menor que el límite de detección ({V(q3, 'detection_limit', 'pp', comparison='M1 - M0')} pp) no se puede descartar {M}.",
            f"<b>M2:</b> M2 − M0 = {dval('en', 'M2 - M0', 'accuracy', 'pps')} pp, con IC hasta {V(q3, 'lower_bound', 'pps', comparison='M2 - M0')} pp: con n = 200 no se puede descartar un olvido algo mayor que {delta_pp()} pp, y la herramienta escribe {code('forgetting_not_ruled_out')} {M}. La estimación puntual y los {V(q3, 'improved', 'int', comparison='M2 - M0')} ítems que mejoran contra {V(q3, 'worsened', 'int', comparison='M2 - M0')} que empeoran <b>no son evidencia de olvido</b> por sí solos: el IC incluye 0.",
            f"<b>Deriva del texto:</b> ninguna salida en inglés de M1 o M2 es idéntica a la de M0, pero la respuesta coincide en el {V(q3, 'same_answer_rate', 'pp', comparison='M1 - M0')} % (M1) y el {V(q3, 'same_answer_rate', 'pp', comparison='M2 - M0')} % (M2) de los ítems {M}. El adapter, entrenado solo en español, cambia el texto de todas las respuestas en inglés; palabras por respuesta, M1 − M0: {dif('en', 'M1 - M0', 'out_words', 'f1s')} {M}.",
            f"<b>Velocidad en inglés:</b> los tokens por forward suben {dval('en', 'M1 - M0', 'tpf', 'f3s')} (M1) y {dval('en', 'M2 - M0', 'tpf', 'f3s')} (M2) {M}. Las palabras rotas de M2 suben {dif('en', 'M2 - M0', 'broken_per_100', 'f3s')} cada 100 palabras sobre niveles muy bajos ({sbv('en', 'broken_per_100', 'M0', 'f3')} → {sbv('en', 'broken_per_100', 'M2', 'f3')}; métrica sin validar) {M}.",
        ],
    )
    ag = f"{REC}/mgsm-en_agreement.csv"
    P(
        f"M1 y M2 entre sí coinciden en la respuesta en {V(ag, 'same_answer', 'int', base='M1', other='M2')} de {V(ag, 'n_paired', 'int', base='M1', other='M2')} ítems y tienen {V(ag, 'identical_output_ids', 'int', base='M1', other='M2')} salidas idénticas {M}. La figura de diferencias de aciertos (sección 4) muestra las filas de inglés junto a las de español."
    )


def s_e7():
    sec("Q4 (E7): según el avance del entrenamiento", "6")
    P(
        "<b>Pregunta (preregistro §5):</b> ¿cómo cambian los tokens por forward y el puntaje de M1 y M2 en MGSM-es al 25, 50, 75 y 100 % de los pasos? No se declara un «umbral de datos» por el primer checkpoint que sale del IC de M0."
    )
    e7m, e7r = f"{DATA}/e7_marginal.csv", f"{REC}/mgsm-es_e7.csv"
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
                    V(e7r, "tokens_seen", "int", cell=cell, metric="tpf"),
                    CI(e7m, ("tpf", "tpf_ci_lo", "tpf_ci_hi"), "f3", cell=cell),
                    CI(e7r, ("difference", "ci_lo", "ci_hi"), "f3s", cell=cell, metric="tpf"),
                    CI(e7m, ("accuracy", "accuracy_ci_lo", "accuracy_ci_hi"), "pp", cell=cell),
                    CI(e7r, ("difference", "ci_lo", "ci_hi"), "pps", cell=cell, metric="accuracy")
                    + f"; {V(e7r, 'a_only', 'int', cell=cell, metric='accuracy')} / {V(e7r, 'b_only', 'int', cell=cell, metric='accuracy')}",
                ]
            )
    TAB(
        [
            "Brazo",
            "Pasos",
            "Paso",
            "Tokens de train vistos",
            "Tokens por forward",
            "− M0",
            "Aciertos (%)",
            "− M0 (pp); a / b",
        ],
        body,
        [0.6, 0.6, 0.6, 1.3, 1.8, 1.8, 1.7, 2.1],
        f"E7: cada checkpoint con su IC 95 % y su diferencia pareada con M0 (200 pares) {M}. M0: tokens por forward {CI(e7m, ('tpf', 'tpf_ci_lo', 'tpf_ci_hi'), 'f3', cell='M0')}, aciertos {CI(e7m, ('accuracy', 'accuracy_ci_lo', 'accuracy_ci_hi'), 'pp', cell='M0')} %. «a / b»: ítems que acierta solo el checkpoint / solo M0.",
        [e7r, e7m],
        "El IC propio de cada checkpoint lo calcula este reporte con la misma función que la herramienta (<i>analysis/ft_es.py</i>); la herramienta escribe solo las diferencias. Los tokens vistos salen del log de cada rama y coinciden con los de la herramienta; son iguales en M1 y M2 porque las dos ramas ven los mismos ejemplos en el mismo orden.",
        group_rows=groups,
        align_right=(2, 3, 4, 5, 6, 7),
        font=7.4,
    )
    FIG(
        f"{FIGS}/fig-e7.png",
        "E7: tokens por forward (izquierda) y aciertos (derecha) de M1 y M2 al 25, 50, 75 y 100 % de los pasos, con IC 95 %. El punto de 0 % es M0.",
        sources=[e7m],
        max_h=7.4 * cm,
    )
    sh = f"{DATA}/e7_share.csv"
    P(
        f"<b>Lectura.</b> La ganancia de tokens por forward llega temprano: al 25 % de los pasos M2 ya tiene el {CI(sh, ('share', 'ci_lo', 'ci_hi'), 'pp', arm='M2', pct='25')} % de su ganancia final sobre M0, y M1 el {CI(sh, ('share', 'ci_lo', 'ci_hi'), 'pp', arm='M1', pct='25')} % {X}. M2 al 75 % tiene más tokens por forward que al final ({V(e7m, 'tpf', 'f3', cell='M2-p75')} contra {V(e7m, 'tpf', 'f3', cell='M2')}; el 75 % está en el {CI(sh, ('share', 'ci_lo', 'ci_hi'), 'pp', arm='M2', pct='75')} % de la ganancia final) {X}; por qué baja al final no se midió."
    )
    P(
        f"En aciertos, ningún checkpoint se separa de M0 salvo M1 al 25 % ({V(e7r, 'difference', 'pps', cell='M1-p25', metric='accuracy')} pp, IC {V(e7r, 'ci_lo', 'pps', cell='M1-p25', metric='accuracy')} a {V(e7r, 'ci_hi', 'pps', cell='M1-p25', metric='accuracy')}) {M}. Es una de 8 comparaciones sin corrección por multiplicidad, y los checkpoints siguientes de M1 vuelven al nivel de M0: que sea ruido es la lectura más simple {H}."
    )


def s_tiempo():
    sec("Tiempo real", "7")
    tm, tb = f"{DATA}/timing_models.csv", f"{DATA}/timing_batches.csv"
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
        f"Tiempo de los mismos 200 ítems de MGSM-es en los mismos 7 batches congelados (6 de 32 filas y 1 de 8), B = 32 con padding, en la L4 {M}.",
        [TIM, tm, "runs/ft-es-c1-mgsm-es-*/samples/*/result.json (batch_fwd)"],
        f"Cada modelo se cargó fuera del cronómetro y corrió un batch de calentamiento sin medir; cada batch se midió <b>una sola vez</b>, sin repeticiones, así que no hay intervalo. Los segundos son del job <i>timing</i>; los forwards del batch, de la corrida del bench sobre los mismos batches: que el job de timing haya repetido esos mismos forwards es un supuesto ({H}: decodificación greedy de los mismos batches, no verificado; la herramienta de timing no registra forwards). Los segundos por forward mezclan forwards de prefill, de decodificación y de commit.",
        align_right=(1, 2, 3, 4, 5, 6),
        font=7.8,
    )
    body = []
    for b in range(7):
        sel = lambda a, b=b: {"model": a, "batch": str(b)}  # noqa: E731
        body.append(
            [
                f"b{b}",
                V(tb, "n_samples", "int", **sel("M0")),
                " / ".join(V(tb, "elapsed_s", "f1", **sel(a)) for a in ARMS),
                " / ".join(V(tb, "batch_fwd", "int", **sel(a)) for a in ARMS),
                " / ".join(V(tb, "longest_row_tokens", "int", **sel(a)) for a in ARMS),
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
        f"Por batch: segundos (timing), forwards del batch y tokens de la fila más larga (bench) {M}.",
        [TIM, tb],
        align_right=(1, 2, 3, 4),
    )
    FIG(
        f"{FIGS}/fig-tiempo.png",
        "Arriba: segundos por muestra y segundos por forward del batch, por modelo. Abajo: segundos de cada batch. Una medición por batch, sin intervalos.",
        sources=[TIM, tm, tb],
        max_h=10.5 * cm,
    )
    capb = {
        a: sum(1 for r in rows(tb) if r["model"] == a and r["longest_row_tokens"] == "512")
        for a in ARMS
    }
    P(
        f"<b>Más tokens por forward no es más rápido acá</b> {M}: M1 y M2 tardan un {V(tm, 'ratio_s_to_M0', 'rel', model='M1')} % y un {V(tm, 'ratio_s_to_M0', 'rel', model='M2')} % más que M0. Dos motivos, los mismos que anticipaba el diseño (§6):"
    )
    B(
        [
            f"<b>El LoRA sin fusionar suma costo a cada forward.</b> Respecto de M0, M1 y M2 corren {V(tm, 'ratio_fwd_to_M0', 'rels', model='M1')} % y {V(tm, 'ratio_fwd_to_M0', 'rels', model='M2')} % de forwards de batch, pero cada forward cuesta {V(tm, 'ratio_s_per_fwd_to_M0', 'rels', model='M1')} % y {V(tm, 'ratio_s_per_fwd_to_M0', 'rels', model='M2')} % {X}. El adapter se aplica solo en los forwards bidireccionales <i>[fuente: preregistro §2]</i>; fusionarlo en los pesos lo aplicaría también al prefill, al commit y al modo AR {H}. Una implementación más rápida del adapter no se probó.",
            f"<b>Un batch con padding termina cuando termina su fila más larga.</b> El NFE por respuesta baja {dval('es', 'M1 - M0', 'nfe', 'f1s')} (M1) y {dval('es', 'M2 - M0', 'nfe', 'f1s')} (M2) {M}, pero el batch espera a su fila más larga: M0 tuvo una fila en el tope de 512 tokens en {CALC('timing:batches_at_cap:M0', capb['M0'], 'int')} de 7 batches, M1 en {CALC('timing:batches_at_cap:M1', capb['M1'], 'int')} y M2 en {CALC('timing:batches_at_cap:M2', capb['M2'], 'int')} {M}.",
            f"M2 tardó más que M1 en {V(tm, 'batches_m2_slower_than_m1', 'int', model='M2')} de los 7 batches {M}. Con una sola medición por batch, la diferencia de tiempo entre M1 y M2 ({V(tm, 's_per_sample', 'f3', model='M1')} contra {V(tm, 's_per_sample', 'f3', model='M2')} s por muestra) no se puede separar del ruido de medición, que no se midió.",
        ]
    )


def s_diag():
    sec("Diagnósticos del mecanismo", "8")
    d2 = f"{REC}/mgsm-es_d2.csv"
    sec("D2: ¿alcanza con afilar la confianza de M1?", "8.1", level=2)
    P(
        f"<b>Pregunta (preregistro §6):</b> ¿M2 aprendió algo útil para PARD o solo se volvió más confiado en todo? M1 se decodifica con PARD sobre las confianzas de softmax(s · logits), s = {scale('1.15')} y {scale('1.3')}: el token elegido no cambia, solo se afila la confianza. Solo se lee si alguna escala reproduce el punto de M2 (aciertos y tokens por forward)."
    )
    lab = {
        "M1@cs1.15": f"M1, s = {scale('1.15')}",
        "M1@cs1.3": f"M1, s = {scale('1.3')}",
        "M1": "M1 (s = 1)",
        "M2": "M2",
    }
    body = []
    for c in ("M1", "M1@cs1.15", "M1@cs1.3", "M2"):
        scaled = c.startswith("M1@")
        body.append(
            [
                lab[c],
                CI(d2, ("accuracy", "accuracy_ci_lo", "accuracy_ci_hi"), "pp", cell=c),
                CI(
                    d2,
                    ("accuracy_minus_M2", "accuracy_minus_M2_ci_lo", "accuracy_minus_M2_ci_hi"),
                    "pps",
                    cell=c,
                )
                if scaled
                else "–",
                CI(d2, ("tpf", "tpf_ci_lo", "tpf_ci_hi"), "f3", cell=c),
                CI(d2, ("tpf_minus_M2", "tpf_minus_M2_ci_lo", "tpf_minus_M2_ci_hi"), "f3s", cell=c)
                if scaled
                else "–",
            ]
        )
    TAB(
        [
            "Celda",
            "Aciertos (%)",
            "Aciertos − M2 (pp)",
            "Tokens por forward",
            "Tokens por forward − M2",
        ],
        body,
        [1.3, 1.8, 1.9, 1.8, 1.9],
        f"D2 en MGSM-es: valor [IC 95 %] y diferencia pareada con M2 (200 pares) {M}.",
        [d2],
        align_right=(1, 2, 3, 4),
    )
    FIG(
        f"{FIGS}/fig-d2.png",
        f"D2: M1 con escala de confianza 1, {scale('1.15')} y {scale('1.3')} (cuadrados) junto a M2 (triángulo) y M0 (círculo), con IC 95 %.",
        sources=[d2, f"{REC}/mgsm-es_side_by_side.csv"],
        max_h=7.0 * cm,
    )
    P(
        f"<b>Lectura.</b> Ninguna de las dos escalas reproduce los tokens por forward de M2: con {scale('1.15')} quedan {V(d2, 'tpf_minus_M2', 'f3s', cell='M1@cs1.15')} y con {scale('1.3')} {V(d2, 'tpf_minus_M2', 'f3s', cell='M1@cs1.3')}, los dos IC sin el 0 y de lados opuestos {M}. En aciertos, las dos escalas quedan cerca de M2 ({V(d2, 'accuracy_minus_M2', 'pps', cell='M1@cs1.15')} y {V(d2, 'accuracy_minus_M2', 'pps', cell='M1@cs1.3')} pp, IC con el 0) {M}. Una escala intermedia entre {scale('1.15')} y {scale('1.3')} probablemente igualaría los tokens por forward de M2 {H}: no se midió. Por eso «la calibración de la confianza reproduce la ganancia de M2» es una <b>hipótesis</b>, no un resultado. Aun si una escala igualara el punto, D2 no diría qué aprendió M2: métricas agregadas iguales pueden esconder predicciones distintas (preregistro §6). Eso lo mira D2b."
    )
    sec("D2b: ¿M1 y M2 eligen tokens distintos?", "8.2", level=2)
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
            "Argmax distinto",
            "Fracción [IC 95 %] (%)",
        ],
        [
            [
                srcname[s],
                V(db, "n_examples", "int", source=s),
                V(D2BS, "n_canvases", "int", source=s),
                V(db, "n_masked", "int", source=s),
                V(db, "n_disagree", "int", source=s),
                CI(db, ("frac_disagree", "ci_lo", "ci_hi"), "pp", source=s),
            ]
            for s in ("all", "bactrian-x", "gsm8k-es")
        ],
        [1.8, 0.9, 0.9, 1.5, 1.3, 1.9],
        f"D2b: argmax de M1 y M2 sobre los mismos lienzos de validación en estados de PARD fijos (<i>datasets/ft-es/val-v1.jsonl</i>, nunca MGSM) {M}. El IC es de este reporte (bootstrap sobre ejemplos) {X}.",
        [D2BS, db],
        align_right=(1, 2, 3, 4, 5),
    )
    P(
        f"<b>Lectura.</b> Multiplicar los logits por un escalar positivo no cambia el argmax, así que cada una de esas posiciones es un cambio que el reescalado de D2 no puede producir {M}: M2 no es solo «M1 más confiado». La fracción es mayor en el texto general que en el matemático ({V(db, 'frac_disagree', 'pp', source='bactrian-x')} contra {V(db, 'frac_disagree', 'pp', source='gsm8k-es')} %) {M}. Falta una referencia: la misma fracción para M1 contra M0 (o M2 contra M0) no se midió, así que no se sabe si {V(db, 'frac_disagree', 'pp0', source='all')} % es mucho para cualquier fine-tuning. Tampoco dice si los argmax distintos de M2 son mejores."
    )
    sec("D1: cómo cambian los commits de PARD", "8.3", level=2)
    P(
        "<b>Qué mide (preregistro §6):</b> sobre las trazas de PARD de MGSM-es más una pasada causal del modelo base por salida: el largo de cada commit, la frecuencia de la posición forzada (la de más a la izquierda cuando nada pasa τ), la confianza en la frontera y si el commit coincide con lo que fijaría el modo AR sobre el mismo prefijo; separando la primera frontera de cada bloque (f = 1) de las posteriores. Describe cómo cambiaron los commits; no responde Q2."
    )
    d1, d1b = D1S, f"{DATA}/d1_boot.csv"

    def bci(metric, model, kind):
        return CI(
            d1b, ("value", "ci_lo", "ci_hi"), kind, metric=metric, row_kind="model", model=model
        )

    mk = {
        "M0": "nemotron-labs-diffusion-3b",
        "M1": "nemotron-labs-diffusion-3b-ft-m1",
        "M2": "nemotron-labs-diffusion-3b-ft-m2",
    }
    rows_ = [
        ["commits"] + [V(d1, "n_decode_steps", "int", model=mk[a]) for a in ARMS],
        ["largo medio de commit (tokens)"] + [bci("commit_len", a, "f3") for a in ARMS],
        ["posición forzada (% de commits)"] + [bci("forced_leftmost", a, "pp") for a in ARMS],
        ["confianza media en la frontera"] + [bci("frontier_conf", a, "f3") for a in ARMS],
        ["desacuerdo con el AR, todos (%)"] + [bci("ar_disagree", a, "pp") for a in ARMS],
        ["desacuerdo con el AR, f = 1 (%)"] + [bci("f1_ar_disagree", a, "pp") for a in ARMS],
        ["desacuerdo con el AR, f &gt; 1 (%)"] + [bci("later_ar_disagree", a, "pp") for a in ARMS],
        ["prefijo que coincide con el AR, f = 1"] + [bci("f1_ar_prefix", a, "f3") for a in ARMS],
        ["prefijo que coincide con el AR, f &gt; 1"]
        + [bci("later_ar_prefix", a, "f3") for a in ARMS],
    ]
    TAB(
        ["Medida", "M0", "M1", "M2"],
        rows_,
        [2.4, 1.9, 1.9, 1.9],
        f"D1 en MGSM-es, 200 salidas por modelo {M}. Los valores son los de la herramienta; los IC 95 % son de este reporte (bootstrap sobre los 200 ítems) {X}.",
        [d1, d1b, f"{W}/tables/d1/commits.csv.gz"],
        align_right=(1, 2, 3),
    )

    def dci(metric, comp, kind):
        return CI(
            d1b, ("value", "ci_lo", "ci_hi"), kind, metric=metric, row_kind="difference", model=comp
        )

    TAB(
        ["Medida", "M1 − M0", "M2 − M0", "M2 − M1"],
        [
            ["largo medio de commit (tokens)"]
            + [dci("commit_len", c, "f3s") for c in ("M1 - M0", "M2 - M0", "M2 - M1")],
            ["desacuerdo con el AR, todos (pp)"]
            + [dci("ar_disagree", c, "pps") for c in ("M1 - M0", "M2 - M0", "M2 - M1")],
            ["desacuerdo con el AR, f = 1 (pp)"]
            + [dci("f1_ar_disagree", c, "pps") for c in ("M1 - M0", "M2 - M0", "M2 - M1")],
            ["prefijo que coincide con el AR, f = 1"]
            + [dci("f1_ar_prefix", c, "f3s") for c in ("M1 - M0", "M2 - M0", "M2 - M1")],
        ],
        [2.4, 1.9, 1.9, 1.9],
        f"D1: diferencias pareadas por ítem [IC 95 %] {X}.",
        [d1b],
        align_right=(1, 2, 3),
    )
    FIG(
        f"{FIGS}/fig-d1.png",
        "D1: largo medio de commit, porcentaje de commits que no coinciden con el modo AR y largo del prefijo que coincide con el AR, por frontera (f = 1: la primera de cada bloque).",
        sources=[d1b],
        max_h=6.6 * cm,
    )
    P(
        f"<b>Lectura.</b> Los commits se alargan ({V(d1, 'mean_commit_len', 'f3', model=mk['M0'])} → {V(d1, 'mean_commit_len', 'f3', model=mk['M1'])} → {V(d1, 'mean_commit_len', 'f3', model=mk['M2'])} tokens), como los tokens por forward {M}. Con los dos adapters sube unos 2 pp la fracción de commits que no coinciden con el modo AR ({dci('ar_disagree', 'M1 - M0', 'pps')} y {dci('ar_disagree', 'M2 - M0', 'pps')} pp), y M2 y M1 quedan iguales entre sí ({dci('ar_disagree', 'M2 - M1', 'pps')} pp) aunque M2 fije commits más largos {X}. El modo AR no es la respuesta correcta: no coincidir con él no es un error, y los aciertos no cambiaron (sección 3). En la primera frontera de cada bloque, donde PARD arranca siempre, el prefijo que coincide con el AR crece de {V(d1, 'f1_mean_ar_prefix', 'f3', model=mk['M0'])} a {V(d1, 'f1_mean_ar_prefix', 'f3', model=mk['M1'])} (M1) y {V(d1, 'f1_mean_ar_prefix', 'f3', model=mk['M2'])} (M2) tokens {M}."
    )


def s_train():
    sec("Contexto del entrenamiento", "9")
    tv, te = f"{DATA}/training_val.csv", f"{DATA}/training_epochs.csv"
    FIG(
        f"{FIGS}/fig-entrenamiento.png",
        f"Arriba, validación cada 100 actualizaciones ({LIT(TRAIN_NOTE, '256 de los 397 ejemplos de val', '256')} ejemplos de val, máscaras fijas): <i>val_fixed</i> (CE con máscaras al azar, el tipo de máscara de M1, sin el peso 1/p_mask), <i>m2_native</i> (la pérdida completa de M2: mitad máscaras al azar, mitad estado PARD) y <i>active_len</i> (largo medio del prefijo acertado más el primer error, sobre lienzos teacher-forced). Abajo, pérdida de train por época con error estándar. Definiciones: <i>[fuente: nota de entrenamiento, §2]</i>.",
        sources=[tv, te],
        max_h=10.0 * cm,
    )
    sel0 = lambda arm, step: {"arm": arm, "step": step}  # noqa: E731
    body = []
    for col, lab, k in (
        ("val_fixed", "val_fixed", "f4"),
        ("m2_native", "m2_native", "f4"),
        ("active_len", "active_len", "f3"),
    ):
        body.append(
            [lab]
            + [V(tv, col, k, **sel0("M1", "0"))]
            + [V(tv, col, k, **sel0(a, "676")) for a in ("M1", "M2")]
        )
    TAB(
        ["Validación", "Paso 0 (= M0)", "M1, paso 676", "M2, paso 676"],
        body,
        [1.6, 1.4, 1.4, 1.4],
        f"Validación al principio y al final de cada rama {M}.",
        [
            tv,
            "results/ft-es/training/runs/m1/log.jsonl",
            "results/ft-es/training/runs/m2/log.jsonl",
        ],
        align_right=(1, 2, 3),
    )
    ebody = []
    for e in ("1", "2", "3"):
        ebody.append(
            [
                e,
                f"{V(te, 'l_rand', 'f4', arm='M1', epoch=e)} ({V(te, 'l_rand_se', 'f3', arm='M1', epoch=e)})",
                f"{V(te, 'l_rand', 'f4', arm='M2', epoch=e)} ({V(te, 'l_rand_se', 'f3', arm='M2', epoch=e)})",
                f"{V(te, 'l_pard', 'f4', arm='M2', epoch=e)} ({V(te, 'l_pard_se', 'f3', arm='M2', epoch=e)})",
            ]
        )
    TAB(
        ["Época", "l_rand M1 (EE)", "l_rand M2 (EE)", "l_pard M2 (EE)"],
        ebody,
        [0.8, 1.8, 1.8, 1.8],
        f"Pérdida de train, media por época (actualizaciones {'; '.join(V(te, 'first_update', 'int', arm='M1', epoch=e) + '-' + V(te, 'last_update', 'int', arm='M1', epoch=e) for e in ('1', '2', '3'))}) y error estándar de la media {M}. <i>l_rand</i> de M2 cubre solo sus bloques de máscaras al azar.",
        [te],
        align_right=(1, 2, 3),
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
    B(
        [
            f"<b>Las dos ramas quedaron marcadas {code('diverged')}</b> por la regla de S1: el <i>val_fixed</i> final no es menor o igual que el del paso 0 ({d_m1} en M1, {d_m2} en M2) {M}. La regla se pensó como chequeo de seguridad del learning rate en S1, no como veredicto de S3 <i>[fuente: nota de entrenamiento, §2]</i>. Qué significa: con máscaras al azar en validación, la CE no mejoró. No dice que los adapters estén rotos: en decodificación cambiaron los tokens por forward y no los aciertos (secciones 3 y 6) {M}. El ruido de <i>val_fixed</i> entre corridas no se midió; diferencias de {LIT(TRAIN_NOTE, 'diferencias de ~0,005-0,01', '0,005')}-{LIT(TRAIN_NOTE, 'diferencias de ~0,005-0,01', '0,01')} pueden estar dentro de él <i>[fuente: nota de entrenamiento]</i>.",
            f"<b>Corrección de la nota de entrenamiento:</b> la pérdida de train por época sí baja: <i>l_rand</i> de M1 {V(te, 'l_rand', 'f3', arm='M1', epoch='1')} → {V(te, 'l_rand', 'f3', arm='M1', epoch='3')}, de M2 {V(te, 'l_rand', 'f3', arm='M2', epoch='1')} → {V(te, 'l_rand', 'f3', arm='M2', epoch='3')}, y <i>l_pard</i> de M2 {V(te, 'l_pard', 'f3', arm='M2', epoch='1')} → {V(te, 'l_pard', 'f3', arm='M2', epoch='3')} {M}. Una versión anterior de la nota leía solo tramos de 100 actualizaciones y concluía que no bajaba <i>[fuente: nota de entrenamiento, Problemas]</i>. Que la baja venga de repetir ejemplos (ajuste a train sin generalizar a val) es una {H} de la nota.",
            f"<b>m2_native de M2 baja casi toda en las primeras 100 actualizaciones</b> ({V(tv, 'm2_native', 'f4', arm='M2', step='0')} → {V(tv, 'm2_native', 'f4', arm='M2', step='100')}), y E7 muestra la mayor parte de la ganancia de tokens por forward de M2 ya al 25 % de los pasos {M}. Que las dos cosas tengan la misma causa es una {H}: no se midió la decodificación antes del paso {V(f'{REC}/mgsm-es_e7.csv', 'step', 'int', cell='M2-p25', metric='tpf')}.",
        ]
    )


def s_pred():
    sec("Predicciones Pr1-Pr7 contra lo medido", "10")
    P(
        "Las únicas predicciones escritas antes de cualquier resultado son las de Claude Code (preregistro §7, todas hipótesis); las de Ciro y Juan quedaron como «no escritas». El preregistro no fija cómo se puntúa cada una: esta lectura es de Claude Code y <b>no tiene revisión humana</b>. Cuando el punto cae en el rango pero el IC es más ancho que el rango, se dice."
    )
    sb = f"{REC}/mgsm-es_side_by_side.csv"
    cl = f"{DATA}/cross_lang.csv"
    sh = f"{DATA}/e7_share.csv"
    q = f"{REC}/q2.csv"
    gap = {"quantity": "fpw_ratio_es_over_en"}
    body = [
        [
            "Pr1",
            f"M1 en MGSM-es: tokens por forward entre {pr('between 2.3 and 2.6', '2,3')} y {pr('between 2.3 and 2.6', '2,6')}; puntaje a ±{pr('score within ±3 pp of M0 (85.5)', '3')} pp de M0.",
            f"tokens por forward {sbs('es', 'tpf', 'M1', 'f3')}; M1 − M0 en aciertos {dif('es', 'M1 - M0', 'accuracy', 'pps')} pp",
            f"<b>No se cumple</b> en tokens por forward: todo el IC queda sobre {pr('between 2.3 and 2.6', '2,6')}. Puntaje: el punto está a ±{pr('score within ±3 pp of M0 (85.5)', '3')} pp, pero el IC es más ancho.",
        ],
        [
            "Pr2",
            f"M2 en MGSM-es: más tokens por forward que M1, entre {pr('between 2.6 and 3.4', '2,6')} y {pr('between 2.6 and 3.4', '3,4')} ({pr('(1.15-1.5 times M0)', '1,15')}-{pr('(1.15-1.5 times M0)', '1,5')} veces M0); puntaje entre {pr('a score between 81 and 87', '81')} y {pr('a score between 81 and 87', '87')}. Confianza ~{pr('Confidence ~55 %', '55')} %.",
            f"M2 − M1 {CI(q, ('tpf_difference', 'tpf_ci_lo', 'tpf_ci_hi'), 'f3s')}; M2 {sbs('es', 'tpf', 'M2', 'f3')}, {CALC('pred:tpf_ratio_M2_M0_es', num(sb, 'M2', metric='tpf') / num(sb, 'M0', metric='tpf'), 'f3')} veces M0; aciertos {sbs('es', 'accuracy', 'M2', 'pp')} %",
            f"<b>Se cumple</b> en tokens por forward (todo el IC dentro del rango). Puntaje: el punto está entre {pr('a score between 81 and 87', '81')} y {pr('a score between 81 and 87', '87')}, el IC es más ancho que el rango.",
        ],
        [
            "Pr3",
            f"Los forwards por palabra en español bajan con M2, y la brecha es/en en forwards por palabra sigue sobre el {pr('stays above 20 %', '20')} %.",
            f"M2 − M0 {dif('es', 'M2 - M0', 'forwards_per_word', 'f3s')}; brecha es/en: M0 {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'rel', model='M0', **gap)} %, M2 {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'rel', model='M2', **gap)} %",
            f"Bajan: <b>se cumple</b>. Brecha: <b>no se cumple en el punto</b> ({V(cl, 'value', 'rel', model='M2', **gap)} % contra {pr('stays above 20 %', '20')} %), pero el límite superior del IC, {V(cl, 'ci_hi', 'rel', model='M2', **gap)} %, apenas lo toca. Juzgado en MGSM; FLORES+ (checkpoint 2) dará otra lectura.",
        ],
        [
            "Pr4",
            f"MGSM-en: M1 y M2 a ±{pr('stay within ±3 pp of M0 (89.5)', '3')} pp de M0; los tokens por forward en inglés también suben con M2, proporcionalmente menos que en español.",
            f"aciertos M1 − M0 {dif('en', 'M1 - M0', 'accuracy', 'pps')}, M2 − M0 {dif('en', 'M2 - M0', 'accuracy', 'pps')} pp; ganancia relativa de M2: es {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'pps', quantity='tpf_gain_es', model='M2')} %, en {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'pps', quantity='tpf_gain_en', model='M2')} %, es − en {CI(cl, ('value', 'ci_lo', 'ci_hi'), 'pps', quantity='tpf_gain_es_minus_en', model='M2')} pp",
            f"Tokens por forward: <b>se cumple</b> (suben, y menos que en español: el IC de es − en excluye 0). Puntaje: los dos puntos están a ±{pr('stay within ±3 pp of M0 (89.5)', '3')} pp, pero los IC son más anchos: no se puede confirmar.",
        ],
        [
            "Pr5",
            f"E7: M2 alcanza la mayor parte de su mejora de velocidad antes del {pr('before 50 % of the steps', '50')} % de los pasos.",
            f"al 25 %: {CI(sh, ('share', 'ci_lo', 'ci_hi'), 'pp', arm='M2', pct='25')} % de la ganancia final de tokens por forward",
            "<b>Se cumple</b> en tokens por forward (no hay tiempo real por checkpoint).",
        ],
        [
            "Pr6",
            "E2: con los mismos tokens por forward, M2 tiene un puntaje igual o mayor que M1.",
            "necesita el barrido de τ (E2, checkpoint 3)",
            "<b>No se puede juzgar todavía.</b> D2 no es E2: varía la escala de confianza de M1, no τ.",
        ],
        [
            "Pr7",
            "Las palabras rotas en español no suben de forma detectable con M2.",
            f"M2 − M0 {dif('es', 'M2 - M0', 'broken_per_100', 'f3s')}; M2 − M1 {dif('es', 'M2 - M1', 'broken_per_100', 'f3s')} cada 100 palabras",
            "<b>Se cumple en MGSM</b> (IC con el 0), con una métrica sin validar. FLORES+ en→es (checkpoint 2) es la otra mitad.",
        ],
    ]
    TAB(
        ["", "Predicción (preregistro §7)", "Medido", "Lectura"],
        body,
        [0.45, 2.4, 2.9, 2.6],
        f"Predicciones de Claude Code contra lo medido en el checkpoint 1 {M}. La brecha es/en (Pr3), la ganancia relativa (Pr4) y la fracción de E7 (Pr5) son cálculos de este reporte {X}.",
        [
            PREREG,
            f"{REC}/mgsm-es_side_by_side.csv",
            f"{REC}/mgsm-es_differences.csv",
            f"{REC}/mgsm-en_differences.csv",
            cl,
            sh,
        ],
        font=7.5,
    )
    P(
        f"La brecha es/en es el cociente de los forwards por palabra (suma / suma) en español y en inglés, menos 1, con los 200 pares de MGSM remuestreados juntos en los dos idiomas. Se achicó con los dos adapters (M1: {V(cl, 'value', 'rel', model='M1', **gap)} %) {X}; en parte puede venir de que en inglés cambió la redacción (palabras por respuesta en inglés, M1 − M0: {dval('en', 'M1 - M0', 'out_words', 'f1s')}) {H}."
    )


def s_repro():
    sec("M0 contra el experimento 2 (chequeo de reproducibilidad)", "11")
    t1, t2 = f"{NEMO}/T1_scores.csv", f"{NEMO}/T2_speed.csv"
    nm = {"benchmark": "mgsm", "model": "Nemotron-3B", "decoder": "PARD t=0.9"}
    fi = f"{DATA}/m0_fpw_item.csv"

    def n1(lang):
        return CI(t1, ("value", "ci_lo", "ci_hi"), "f1", lang=lang, metric="score", **nm)

    def n2(lang, metric, kind):
        return CI(t2, ("value", "ci_lo", "ci_hi"), kind, lang=lang, metric=metric, **nm)

    TAB(
        ["Cantidad", "M0 acá, es", "Nemotron cp1, es", "M0 acá, en", "Nemotron cp1, en"],
        [
            [
                "aciertos (%)",
                sbs("es", "accuracy", "M0", "pp"),
                n1("es"),
                sbs("en", "accuracy", "M0", "pp"),
                n1("en"),
            ],
            [
                "tokens por forward",
                sbs("es", "tpf", "M0", "f3"),
                n2("es", "tokens_per_forward", "f3"),
                sbs("en", "tpf", "M0", "f3"),
                n2("en", "tokens_per_forward", "f3"),
            ],
            [
                "NFE por respuesta",
                sbs("es", "nfe", "M0", "f1"),
                n2("es", "nfe_total", "f1"),
                sbs("en", "nfe", "M0", "f1"),
                n2("en", "nfe_total", "f1"),
            ],
            [
                "forwards por palabra (media por ítem)",
                CI(fi, ("fpw_item_mean", "ci_lo", "ci_hi"), "f3", lang="es"),
                n2("es", "forwards_per_word", "f3"),
                CI(fi, ("fpw_item_mean", "ci_lo", "ci_hi"), "f3", lang="en"),
                n2("en", "forwards_per_word", "f3"),
            ],
        ],
        [1.8, 1.7, 1.7, 1.7, 1.7],
        f"M0 de este checkpoint junto a Nemotron-Labs-Diffusion-3B con PARD τ = {tau()} en el checkpoint 1 del experimento 2, mismos 200 pares de MGSM {M}.",
        [f"{REC}/mgsm-es_side_by_side.csv", f"{REC}/mgsm-en_side_by_side.csv", fi, t1, t2],
        f"Los forwards por palabra de M0 se recalculan acá como media por ítem, la agregación de T2 (el reporte de registro de ft-es usa suma / suma: {sbv('es', 'forwards_per_word', 'M0', 'f3')} en español). Los valores del experimento 2 no tienen revisión humana.",
        align_right=(1, 2, 3, 4),
    )
    P(
        f"<b>Lectura.</b> Todos los valores quedan dentro del IC del otro {M}; la mayor distancia es en aciertos en español ({sbv('es', 'accuracy', 'M0', 'pp')} contra {V(t1, 'value', 'f1', lang='es', metric='score', **nm)} %). El chequeo es aproximado: el experimento 2 armó sus batches mezclando español e inglés, así que cada ítem tuvo otros vecinos y otro padding, y eso puede cambiar salidas {H}. No se calculó una comparación pareada ni se compararon las salidas una por una."
    )


def s_cost():
    sec("Costo, limitaciones y qué no se midió", "12")
    cost = f"{W}/COST.md"
    launch_start = datetime.fromisoformat("2026-12-05T14:45:04+00:00")
    launch_end = datetime.fromisoformat("2026-12-05T18:39:40+00:00")
    hours = (launch_end - launch_start).total_seconds() / 3600
    h = CALC("cost:launch_hours", hours, "f2")
    TAB(
        ["Concepto", "Valor"],
        [
            [
                "L4-horas contadas (lanzamiento → LAUNCH END)",
                f"{LIT(f'{W}/launch-env.txt', 'date_utc: 2026-12-05T14:45:04Z', '14:45:04Z')} → {LIT(f'{W}/RUNLOG.md', '2026-12-05T18:39:40Z LAUNCH END', '18:39:40Z')} = {h} L4-h, tope {LIT(cost, 'Cap: 6.0 L4-hours', '6,0')} {M}",
            ],
            [
                f"celdas de GPU (14 celdas, {LIT(cost, '(14 cells, 2800 samples)', '2.800')} muestras)",
                f"{LIT(cost, 'GPU cells: 8249 s = 2.291 h', '8.249')} s = {LIT(cost, 'GPU cells: 8249 s = 2.291 h', '2,29')} h {M}",
            ],
            [
                "gate de aceptación",
                f"{LIT(cost, '| c1-gate | GPU acceptance gate (5 passed) | 2374 |', '2.374')} s {M}",
            ],
            [
                "diagnósticos D1 / D2b / timing",
                f"{LIT(cost, '| d1-commits |', '64')} / {LIT(cost, '| d2b-argmax | GPU diagnostic D2b | 262 |', '262')} / {LIT(cost, '| timing | GPU diagnostic, timing', '1.872')} s {M}",
            ],
            [
                "costo aproximado de la L4",
                f"{CALC('cost:usd_lo', hours * 0.74, 'f1')}-{CALC('cost:usd_hi', hours * 0.85, 'f1')} USD a {LIT(TRAIN_NOTE, 'A 0,74-0,85 USD por hora', '0,74')}-{LIT(TRAIN_NOTE, 'A 0,74-0,85 USD por hora', '0,85')} USD por hora {H}: precios del vault, no la factura",
            ],
            [
                "contexto: generar datos y entrenar (S2 + S3)",
                f"{LIT(TRAIN_NOTE, '**12,8 L4-h**', '12,8')} L4-h, unos {LIT(TRAIN_NOTE, '~10-11 USD', '10-11')} USD <i>[fuente: nota de entrenamiento]</i>",
            ],
            ["costo de API del worker", "no está registrado en <i>results/ft-es/checkpoint-1/</i>"],
        ],
        [2.6, 5.4],
        "Costo del checkpoint 1.",
        [cost, f"{W}/RUNLOG.md", f"{W}/launch-env.txt", TRAIN_NOTE],
    )
    sec("Limitaciones", "12.1", level=2)
    B(
        [
            "<b>Sin revisión humana:</b> ni los números del worker, ni las tablas derivadas de este reporte, ni las lecturas.",
            "<b>Una semilla</b> de entrenamiento por rama y de decodificación; los IC cubren el muestreo de los 200 ítems, no la variación entre entrenamientos ni entre corridas. Un entrenamiento corto, un tamaño de modelo (3B).",
            "<b>Extractor <i>final_answer</i> sin validar</b>; además eligió los ejemplos de matemática del entrenamiento (preregistro §11). Los veredictos de Q2 y Q3 dependen de él.",
            "<b>Palabras rotas sin validar</b> en español y en inglés.",
            "<b>Tiempo:</b> una medición por batch, sin repeticiones, en una L4; los segundos por forward suponen que el job de timing repitió los forwards del bench.",
            "<b>Alcance</b> (anti-objetivos del preregistro): no hay otro planner ni un brazo en inglés, así que nada de esto dice que la mejora sea específica de PARD o del español.",
        ]
    )
    sec("Qué no se midió", "12.2", level=2)
    B(
        [
            "La auditoría humana del extractor sobre los discordantes (<i>ft_report.py --audit-out</i>); la hacen los humanos.",
            "La fracción de argmax distinto de M1 o M2 contra M0 (la referencia que le falta a D2b).",
            f"Una escala de confianza entre {scale('1.15')} y {scale('1.3')} para M1 (D2).",
            "Tiempo real con el adapter fusionado o con otra implementación, y repeticiones del timing.",
            "FLORES+ en→es (E5, checkpoint 2) y el barrido de τ (E2, checkpoint 3): Pr6 y la otra mitad de Pr3 y Pr7 dependen de ellos.",
            "Más semillas de entrenamiento.",
        ]
    )
    sec("Cómo regenerar", "12.3", level=2)
    P(
        "Desde la raíz del repo, sin GPU: ver <i>reports/experiment_3_ft_es/checkpoint_1/README.md</i> (<i>derive.py</i>, <i>figures.py</i>, <i>build_pdf.py</i> y <i>check_numbers.py</i>)."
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
        s_train,
        s_pred,
        s_repro,
        s_cost,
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
