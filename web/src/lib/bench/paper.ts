// Paper-format helpers for the Benchmarks study pages: what each panel measures (label, unit,
// direction), fixed-decimal cell text, the best value of a column, the n line of a caption and
// the axis of a figure. Display only: every value comes from the API untouched; proportions are
// shown as percentages (x 100) and everything is rounded for display, never recomputed.
import type { ChartPanel, ChartPoint, StudyChart } from "../api/client.ts";
import { MISSING } from "./format.ts";
import { panelScale, type Scale, type Unit } from "./studies.ts";
import { niceTicks } from "./scale.ts";

export type PanelMeta = {
  /** What is measured, for a table group header or an axis title. */
  label: string;
  /** The unit as printed in headers ("%", "puntos chrF++", ...). */
  unit: string;
  /** "↑" when higher is better; a sentence otherwise. */
  direction: string;
  /** Whether "best" (the highest value) is well defined for this measure. */
  higherIsBetter: boolean;
};

const META: Record<string, PanelMeta> = {
  mgsm: { label: "MGSM, exactitud de la respuesta", unit: "%", direction: "↑", higherIsBetter: true },
  ifeval: { label: "IFEval, instrucciones cumplidas (prompt-level strict)", unit: "%", direction: "↑", higherIsBetter: true },
  flores: { label: "FLORES+, chrF++ de corpus", unit: "puntos", direction: "↑", higherIsBetter: true },
  accuracy: { label: "MGSM-es, exactitud de la respuesta final", unit: "%", direction: "↑", higherIsBetter: true },
  chrf_extracted: { label: "FLORES+ en→es, chrF++ de la traducción extraída", unit: "puntos", direction: "↑", higherIsBetter: true },
  tpf: {
    label: "Tokens por pasada (tpf)",
    unit: "tokens/forward",
    direction: "más alto = más paralelismo, no necesariamente menos tiempo",
    higherIsBetter: false,
  },
  word_break: {
    label: "Aumento de palabras rotas de k = 1 a k = 4, español menos inglés",
    unit: "por 100 palabras",
    direction: "positivo = el español rompe más palabras que el inglés",
    higherIsBetter: false,
  },
};

export function panelMeta(key: string): PanelMeta {
  return META[key] ?? { label: key, unit: "", direction: "", higherIsBetter: false };
}

/** Decimals printed for a unit (the same in every cell of a column). */
export function unitDecimals(unit: Unit | null): number {
  switch (unit) {
    case "proportion":
    case "pp":
    case "points":
      return 1;
    case "ratio":
    case "per100":
      return 2;
    case "count":
      return 0;
    default:
      return 3;
  }
}

/** The number as shown: proportions x 100 (shown as %), fixed decimals, decimal comma, a sign
 * for signed differences. No unit sign: the unit is in the header. */
export function cellNumber(value: number | null | undefined, unit: Unit | null): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return MISSING;
  const shown = unit === "proportion" ? value * 100 : value;
  const text = Math.abs(shown).toFixed(unitDecimals(unit)).replace(".", ",");
  const negative = shown < 0 && Number(text.replace(",", ".")) !== 0;
  if (negative) return `−${text}`;
  return unit === "per100" && shown > 0 ? `+${text}` : text;
}

/** "61,5 [55,0; 68,0]": the value and its 95% interval (when both bounds exist). */
export function cellText(point: Pick<ChartPoint, "value" | "lo" | "hi">, unit: Unit | null): string {
  const value = cellNumber(point.value, unit);
  if (point.lo === null || point.hi === null) return value;
  return `${value} [${cellNumber(point.lo, unit)}; ${cellNumber(point.hi, unit)}]`;
}

/** The series of a chart in first-seen order (the table's value columns). */
export function seriesOrder(chart: Pick<StudyChart, "panels">): string[] {
  const seen: string[] = [];
  for (const panel of chart.panels) {
    for (const row of panel.rows) {
      for (const point of row.points) if (!seen.includes(point.series)) seen.push(point.series);
    }
  }
  return seen;
}

/** The highest value of one series in a panel, as displayed (ties at display precision are all
 * bold); null when "best" is not defined for the panel or the column has no value. */
export function bestShown(panel: ChartPanel, series: string): string | null {
  if (!panelMeta(panel.key).higherIsBetter) return null;
  let best: number | null = null;
  for (const row of panel.rows) {
    for (const point of row.points) {
      if (point.series !== series || point.value === null) continue;
      if (best === null || point.value > best) best = point.value;
    }
  }
  return best === null ? null : cellNumber(best, panel.unit);
}

/** The n of a row: one number when every point shares it, else each series' n joined by "/". */
export function rowN(points: readonly Pick<ChartPoint, "n">[]): string {
  const values = points.map((p) => (p.n === null ? MISSING : String(p.n)));
  return new Set(values).size === 1 ? values[0] ?? MISSING : values.join("/");
}

/** "n = 200" or "n = 200–962" over every point of the chart (the caption's n). */
export function nRange(chart: Pick<StudyChart, "panels">): string {
  const ns: number[] = [];
  for (const panel of chart.panels) {
    for (const row of panel.rows) for (const p of row.points) if (p.n !== null) ns.push(p.n);
  }
  if (ns.length === 0) return "n no informado";
  const lo = Math.min(...ns);
  const hi = Math.max(...ns);
  return lo === hi ? `n = ${lo}` : `n = ${lo}–${hi}`;
}

/** The decimals sentence of a table footnote. */
export function decimalsNote(chart: Pick<StudyChart, "panels">): string {
  const units = new Set(chart.panels.map((panel) => panel.unit));
  const parts: string[] = [];
  if (units.has("proportion")) parts.push("proporciones del CSV mostradas como % con 1 decimal");
  if (units.has("pp") || units.has("points")) parts.push("1 decimal");
  if (units.has("ratio") || units.has("per100")) parts.push("2 decimales");
  return `Redondeo solo para mostrar (${parts.join("; ") || "3 decimales"}); el CSV tiene la precisión completa.`;
}

export type Axis = { scale: Scale; ticks: { value: number; label: string }[] };

/** The x axis of a figure panel: the panel's scale and round ticks inside it, labelled in the
 * displayed unit (proportions as %). */
export function figureAxis(panel: ChartPanel, count = 5): Axis {
  const scale = panelScale(panel);
  const ticks = niceTicks(scale.min, scale.max, count).filter((v) => v >= scale.min - 1e-9 && v <= scale.max + 1e-9);
  return {
    scale,
    ticks: ticks.map((value) => ({
      value,
      label: (panel.unit === "proportion" ? value * 100 : value).toLocaleString("es-AR", { maximumFractionDigits: 2 }),
    })),
  };
}

/** The axis title of a figure panel: what, unit and direction. */
export function axisTitle(panel: ChartPanel): string {
  const meta = panelMeta(panel.key);
  const unit = meta.unit ? ` (${meta.unit})` : "";
  return `${meta.label}${unit}`;
}
