// Page logic of the Benchmarks overview (the three research studies): Spanish copy for visitors
// outside the project, labels for the codes the result files use, number formats per unit and the
// scale of a chart panel. No statistic is computed here: every value comes from a committed CSV
// through /api/studies (src/dllm_planners/api/studies.py), which names the file.
//
// The copy below describes what each study asked and how to read each chart. It carries no
// numbers. Each caveat names the file it was read from.
import type { ChartPanel, FolderSummary, StudyChart, WebApproval } from "../api/client.ts";
import { formatNumber, formatRate, MISSING } from "./format.ts";

export type Unit = NonNullable<ChartPanel["unit"]>;

export type StudyCopy = {
  title: string;
  short: string;
  question: string;
  setup: string;
};

/** What each study asked, in plain Spanish. Sources: reports/*\/README.md, the specs'
 * `description` in configs/experiments/ and the vault notes named on each study page. */
export const STUDY_COPY: Record<string, StudyCopy> = {
  "comparison-final": {
    title: "Experimento 1: planificadores de Fast-dLLM v2 en español e inglés",
    short: "Experimento 1",
    question:
      "¿Qué le pasa a la calidad, y a las palabras del español, cuando un modelo de difusión revela varios tokens en cada pasada? ¿Cambia algo si el planificador elige qué revelar de otra forma?",
    setup:
      "Modelo principal: Fast-dLLM v2 7B, en bf16 sobre una GPU L4, lote 16. Controles: LLaDA 8B Instruct (lote 1, parte de los ítems) y el modelo autorregresivo Qwen2.5-7B-Instruct. Datos: MGSM (200 pares es/en), FLORES+ devtest (962 pares) e IFEval (491 pares), más 50 pares piloto por benchmark. Planificadores: top-k con k = 1, 2, 4 y 8; umbral τ = 0,9; agrupamientos por palabra (una por palabra, ritmo aleatorio, sin pares adyacentes, borde desplazado); PARD τ = 0,9 y L2R (τ = 1,0). Cinco checkpoints, del 0 al 4.",
  },
  nemotron: {
    title: "Experimento 2: Nemotron-Labs-Diffusion-3B, decodificadores e idiomas",
    short: "Experimento 2",
    question:
      "Con los mismos pesos, ¿cómo rinden los distintos decodificadores (modo autorregresivo, L2R, PARD, top-k) en español y en inglés? ¿Y cómo cambia el puntaje de matemática en otros nueve idiomas?",
    setup:
      "Modelo: Nemotron-Labs-Diffusion-3B, que decodifica en modo autorregresivo (AR) o por difusión, lote 32. Decodificadores: AR, L2R (τ = 1,0), PARD τ = 0,9 y top-k con k = 2 y 4. Checkpoint 1: MGSM (200 pares es/en) y FLORES+ devtest (962 pares, tope 128 tokens). Checkpoint 2: MGSM, 200 problemas en cada uno de bn, de, fr, ja, ru, sw, te, th y zh, con AR y PARD.",
  },
  "ft-es": {
    title: "Experimento 3: ajuste fino en español (ft-es)",
    short: "Experimento 3",
    question:
      "¿Un adapter entrenado con texto en español hace que el modelo fije más tokens por pasada sin perder aciertos?",
    setup:
      "Dos adapters LoRA sobre Nemotron-Labs-Diffusion-3B: M1 (pérdida estándar) y M2 (pérdida alineada a PARD), contra M0 (sin adapter). Decodificación PARD τ = 0,9, lote 32. Checkpoint 1: MGSM-es y MGSM-en, 200 problemas cada uno. Checkpoint 2: FLORES+ devtest inglés → español, 962 oraciones, tope 256 tokens.",
  },
};

export type ChartCopy = {
  title: string;
  reading: string;
  caveat: string;
  /** Model, data and n of the caption (from the specs' descriptions in configs/experiments/). */
  setup: string;
  /** A figure (with its table of values) or a table alone. */
  form: "figure" | "table";
  /** Bold the highest value of each column (only meaningful when rows are configurations). */
  bestPerColumn: boolean;
};

/** How to read each featured chart (ids of CHARTS in api/studies.py). */
export const CHART_COPY: Record<string, ChartCopy> = {
  "exp1-k-sweep": {
    title: "Calidad según cuántos tokens se revelan por pasada",
    reading:
      "k es la cantidad de tokens que el modelo revela en cada pasada; τ = 0,9 revela según un umbral de confianza. Cada barra es el puntaje en un idioma.",
    caveat:
      "Descriptivo: intervalos por celda, sin contraste pareado (results/comparison-final/checkpoint-1/RESULT.md). Lote global 16.",
    setup: "Fast-dLLM v2 7B, lote 16; ítems principales de MGSM (200 pares), FLORES+ devtest (962) e IFEval (491)",
    form: "figure",
    bestPerColumn: true,
  },
  "exp1-table37": {
    title: "Cuánto más se rompen las palabras del español al pasar de k = 1 a k = 4",
    reading:
      "Aumento de palabras mal formadas cada 100 palabras, español menos inglés. La fila «Todos juntos» es la decisión: su etiqueta («yes») está en el CSV, y la regla que la asigna, en results/comparison-final/checkpoint-1/RESULT.md. Las otras filas son descriptivas.",
    caveat:
      "La métrica de palabras rotas no está validada con etiquetas humanas en ningún idioma (columnas validation_es y validation_en del CSV: unvalidated).",
    setup: "Fast-dLLM v2 7B, top-k, k = 1 frente a k = 4; pares es/en de MGSM, FLORES+ e IFEval; IC 95 % por bootstrap pareado (10.000 remuestreos)",
    form: "figure",
    bestPerColumn: false,
  },
  "exp1-ar-anchor": {
    title: "Un modelo autorregresivo de referencia frente a variantes de Fast-dLLM v2",
    reading:
      "La fila qwen2.5-7b-instruct-ar es el ancla autorregresiva (un token por vez). Las demás son Fast-dLLM v2 con agrupamientos por palabra y con PARD.",
    caveat:
      "Descriptivo, sin contraste pareado (results/comparison-final/checkpoint-3/RESULT.md).",
    setup: "Qwen2.5-7B-Instruct (autorregresivo) y Fast-dLLM v2 7B, lote 16; MGSM (200 pares), FLORES+ (962) e IFEval (491)",
    form: "table",
    bestPerColumn: true,
  },
  "exp1-l2r-pard": {
    title: "Los mismos pesos, dos planificadores: L2R y PARD",
    reading:
      "L2R (umbral τ = 1,0) revela de izquierda a derecha; PARD con τ = 0,9 puede revelar varios tokens por pasada.",
    caveat:
      "El checkpoint no asigna etiqueta ni calcula contraste: lo hacen las personas (results/comparison-final/checkpoint-4/RESULT.md).",
    setup: "Fast-dLLM v2 7B, lote 16; MGSM (200 pares), FLORES+ (962) e IFEval (491, solo L2R)",
    form: "table",
    bestPerColumn: true,
  },
  "nemo-languages": {
    title: "Puntaje de matemática (MGSM) en 11 idiomas",
    reading:
      "Para cada idioma, el decodificador autorregresivo (AR) y PARD con τ = 0,9, sobre los mismos 200 problemas traducidos.",
    caveat:
      "El extractor de la respuesta final (final_answer) no está validado con etiquetas humanas en ningún idioma (results/nemotron/checkpoint-2/RESULT.md).",
    setup: "Nemotron-Labs-Diffusion-3B, lote 32; MGSM, 200 problemas por idioma",
    form: "figure",
    bestPerColumn: false,
  },
  "nemo-decoders": {
    title: "Cinco decodificadores del mismo modelo, en español y en inglés",
    reading:
      "AR es el modo autorregresivo; L2R, PARD y k = 2 o 4 son decodificadores por difusión. En FLORES+, «es» es la dirección inglés → español y «en» es español → inglés.",
    caveat:
      "El extractor final_answer de MGSM no está validado con etiquetas humanas (results/nemotron/checkpoint-1/RESULT.md).",
    setup: "Nemotron-Labs-Diffusion-3B, lote 32; MGSM (200 pares) y FLORES+ (962 pares, tope 128 tokens)",
    form: "table",
    bestPerColumn: true,
  },
  "ftes-mgsm-es": {
    title: "MGSM en español: aciertos y tokens por pasada de M0, M1 y M2",
    reading:
      "accuracy es la proporción de respuestas finales correctas; tpf son los tokens que se fijan por pasada del modelo. Más tokens por pasada no implica menos tiempo de reloj: el adapter encarece cada pasada (nota del vault 2026-12-05-ft-es-eval).",
    caveat:
      "El extractor final_answer no está validado con etiquetas humanas (results/ft-es/checkpoint-1/RESULT.md).",
    setup: "Nemotron-Labs-Diffusion-3B sin adapter (M0) y con adapters LoRA (M1, M2), PARD τ = 0,9, lote 32; MGSM-es, 200 problemas",
    form: "table",
    bestPerColumn: true,
  },
  "ftes-flores-es": {
    title: "Traducción inglés → español: chrF++ sobre la traducción extraída",
    reading:
      "chrF++ compara la traducción con la de referencia, carácter por carácter; más alto es más parecido.",
    caveat:
      "El extractor de traducciones no está validado contra etiquetas humanas, y estos números no son comparables con FLORES+ del experimento 2 (256 tokens contra 128) (results/ft-es/checkpoint-2/RESULT.md).",
    setup: "Nemotron-Labs-Diffusion-3B, M0, M1 y M2, PARD τ = 0,9, tope 256 tokens; FLORES+ devtest inglés → español, 962 oraciones",
    form: "table",
    bestPerColumn: true,
  },
};

const PANEL_LABELS: Record<string, string> = {
  mgsm: "MGSM · problemas de matemática",
  flores: "FLORES+ · traducción",
  ifeval: "IFEval · seguir instrucciones",
  word_break: "Palabras rotas cada 100 palabras, español menos inglés",
  accuracy: "Aciertos",
  tpf: "Tokens por pasada",
  chrf_extracted: "chrF++ de la traducción extraída",
};

export function panelLabel(key: string): string {
  return PANEL_LABELS[key] ?? key;
}

const LANG_LABELS: Record<string, string> = {
  es: "Español",
  en: "Inglés",
  de: "Alemán",
  fr: "Francés",
  ru: "Ruso",
  ja: "Japonés",
  zh: "Chino",
  th: "Tailandés",
  bn: "Bengalí",
  sw: "Suajili",
  te: "Telugu",
};

/** "es" -> "Español"; an unknown series is shown as it comes. */
export function seriesLabel(series: string): string {
  return LANG_LABELS[series] ?? series;
}

const GROUPINGS: Record<string, string> = {
  gopw: "una por palabra",
  grp: "ritmo aleatorio",
  gnap: "sin pares adyacentes",
  gsb: "borde desplazado (placebo)",
};

const SCOPES: Record<string, string> = {
  pooled: "Todos juntos (decisión)",
  mgsm: "MGSM",
  flores: "FLORES+",
  ifeval: "IFEval",
};

function decimal(text: string): string {
  return text.replace(".", ",");
}

/** A Spanish reading of a row label: the cell setting codes of the specs (k4-gopw-b16,
 * ptau0.9-b16, ar-b32, steps128, ...), "model · setting" pairs, table 37 scopes and language
 * codes. Null when the label has no known reading (the page then shows the code alone). */
export function rowLabel(label: string): string | null {
  if (label in SCOPES) return SCOPES[label];
  if (label in LANG_LABELS) return LANG_LABELS[label];
  const parts = label.split(" · ");
  const setting = parts[parts.length - 1];
  const read = settingLabel(setting);
  if (!read) return null;
  return parts.length > 1 ? `${parts.slice(0, -1).join(" · ")} · ${read}` : read;
}

/** The setting codes of configs/experiments/*.yaml cells, read in Spanish. */
export function settingLabel(code: string): string | null {
  const pieces = code.split("-");
  const words: string[] = [];
  for (const piece of pieces) {
    let match: RegExpExecArray | null;
    if ((match = /^k(\d+)$/.exec(piece))) words.push(`k = ${match[1]}`);
    else if ((match = /^ptau([\d.]+)$/.exec(piece)))
      words.push(match[1] === "1.0" ? "L2R (PARD τ = 1,0)" : `PARD τ = ${decimal(match[1])}`);
    else if ((match = /^tau([\d.]+)$/.exec(piece))) words.push(`umbral τ = ${decimal(match[1])}`);
    else if ((match = /^b(\d+)$/.exec(piece))) words.push(`lote ${match[1]}`);
    else if ((match = /^steps(\d+)$/.exec(piece))) words.push(`${match[1]} pasos`);
    else if (piece in GROUPINGS) words.push(GROUPINGS[piece]);
    else if (piece === "ar") words.push("autorregresivo");
    else if (piece === "gen") continue;
    else return null;
  }
  return words.length > 0 ? words.join(" · ") : null;
}

/** A value in its unit, for a visitor: proportions as percentages, percentage points with "%",
 * chrF++ points and ratios with decimals, word breaks with a sign. */
export function formatValue(value: number | null | undefined, unit: Unit | null): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return MISSING;
  switch (unit) {
    case "proportion":
      return formatRate(value, 1);
    case "pp":
      return `${formatNumber(value, 1)} %`;
    case "points":
      return formatNumber(value, 1);
    case "ratio":
      return formatNumber(value, 2);
    case "per100": {
      const text = formatNumber(value, 2);
      return value > 0 ? `+${text}` : text;
    }
    case "count":
      return formatNumber(value, 0);
    default:
      return formatNumber(value, 3);
  }
}

export type Scale = { min: number; max: number };

function niceCeil(value: number): number {
  if (!(value > 0)) return 1;
  const power = 10 ** Math.floor(Math.log10(value));
  for (const step of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) {
    if (step * power >= value) return step * power;
  }
  return 10 * power;
}

/** The shared axis of one panel: fixed for proportions and percentages, from zero to a round
 * value above the largest bound otherwise, and including zero for signed values. */
export function panelScale(panel: ChartPanel): Scale {
  if (panel.unit === "proportion") return { min: 0, max: 1 };
  if (panel.unit === "pp") return { min: 0, max: 100 };
  const values: number[] = [];
  for (const row of panel.rows) {
    for (const point of row.points) {
      for (const v of [point.value, point.lo, point.hi]) {
        if (typeof v === "number" && Number.isFinite(v)) values.push(v);
      }
    }
  }
  if (values.length === 0) return { min: 0, max: 1 };
  const low = Math.min(0, ...values);
  const high = Math.max(0, ...values);
  const max = niceCeil(high);
  const min = low < 0 ? -niceCeil(-low) : 0;
  return { min, max: panel.unit === "points" ? Math.min(100, max) : max };
}

/** Where a value sits on the scale, in percent of the track, clamped to [0, 100]. */
export function position(value: number, scale: Scale): number {
  const span = scale.max - scale.min;
  if (!(span > 0)) return 0;
  return Math.min(100, Math.max(0, ((value - scale.min) / span) * 100));
}

const FIXED_SERIES_HUES: Record<string, number> = { es: 2, en: 1 };
const OTHER_HUES = [3, 4, 0];

/** The run-hue slot of each series of a chart: Spanish and English keep one hue on every chart;
 * other series (decoders, languages of a one-series row) take the remaining slots in order. */
export function seriesHues(chart: StudyChart): Map<string, number> {
  const hues = new Map<string, number>();
  let next = 0;
  for (const panel of chart.panels) {
    for (const row of panel.rows) {
      for (const point of row.points) {
        if (hues.has(point.series)) continue;
        const fixed = FIXED_SERIES_HUES[point.series];
        hues.set(point.series, fixed ?? OTHER_HUES[next++ % OTHER_HUES.length]);
      }
    }
  }
  return hues;
}

/** "checkpoint-2" -> "Checkpoint 2"; other folder names as they are. */
export function folderTitle(folder: Pick<FolderSummary, "name" | "checkpoint">): string {
  return folder.checkpoint !== null ? `Checkpoint ${folder.checkpoint}` : folder.name;
}

export type ReviewState = "approved" | "web" | "done" | "open";

type ReviewFolder = Pick<FolderSummary, "approved" | "done"> & { web_approval?: WebApproval | null };

/** Approved (a HUMAN_APPROVED marker in the folder), web (no marker, but the approval recorded
 * for the web's results, api/approvals.yaml), done (DONE only) or open. */
export function reviewState(folder: ReviewFolder): ReviewState {
  if (folder.approved) return "approved";
  if (folder.web_approval) return "web";
  if (folder.done) return "done";
  return "open";
}

/** "Aprobado por Franco (2026-12-09)". */
export function approvalLabel(approval: Pick<WebApproval, "approved_by" | "date">): string {
  return `Aprobado por ${approval.approved_by} (${approval.date})`;
}

export const REVIEW_LABELS: Record<Exclude<ReviewState, "web">, string> = {
  approved: "Aprobado por una persona",
  done: "Terminado, sin aprobación humana",
  open: "Sin marcas de estado",
};

/** The chip text of a folder's review state. */
export function reviewLabel(folder: ReviewFolder): string {
  const state = reviewState(folder);
  if (state === "web" && folder.web_approval) return approvalLabel(folder.web_approval);
  return REVIEW_LABELS[state === "web" ? "open" : state];
}

/** Whether an experiment name (a spec or a results/ folder) belongs to a study. */
export function belongsTo(name: string, prefixes: readonly string[]): boolean {
  return prefixes.some((prefix) => name.startsWith(prefix));
}

/** A byte count for a download link ("1,2 MB", "830 KB"). */
export function formatSize(bytes: number): string {
  if (bytes >= 1_000_000) return `${formatNumber(bytes / 1_000_000, 1)} MB`;
  return `${formatNumber(Math.max(1, Math.round(bytes / 1000)), 0)} KB`;
}

/** Whether an experiment has committed results to show (report.json, or scored CSV rows). */
export function hasResults(exp: { report_available: boolean; scored: number }): boolean {
  return exp.report_available || exp.scored > 0;
}

/** Where a spec without committed results stands, as the repo files record it (by name prefix;
 * the first match wins). Null when nothing is recorded. */
const PLANNED_NOTES: readonly [string, string][] = [
  ["gap-", "Corrida planificada para el paper; vault/30-experiments/2026-12-09-paper-gap-runs-plan.md dice «Plan, no resultados»."],
  ["h001-pilot", "Piloto de H-001, sin correr: vault/20-hypotheses/H-001-co-reveal-broken-words.md fija su diseño antes de correrlo."],
  ["nemo-b-mgsm11-l2r", "Rama condicional: results/nemotron/checkpoint-2/RESULT.md registra «l2r: skip», no se corrió."],
  ["ft-es-c3-tau", "Checkpoint 3 de ft-es (barrido de τ), todavía sin carpeta en results/ft-es/."],
  ["ft-es-gen-pilot", "Generación piloto de datos de entrenamiento: sin report.json; está documentada en vault/30-experiments/2026-12-03-ft-es-smoke.md."],
  ["ft-es-gen", "Generación de los datos de entrenamiento: sin report.json; está documentada en results/ft-es/data/ y vault/30-experiments/2026-12-04-ft-es-data.md."],
  ["ar-gate-", "Sin resultados en results/, reports/ ni vault/30-experiments/."],
];

export function plannedNote(name: string): string | null {
  return PLANNED_NOTES.find(([prefix]) => name.startsWith(prefix))?.[1] ?? null;
}
