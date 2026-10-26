// Number formats of the Benchmarks pages: Spanish (Argentina) notation, decimal comma, and one
// glyph for a value the API serves as null (undefined, not zero). See also ../format.ts.
import type { Provisional } from "../api/client.ts";

/** A value the API serves as null: undefined (no denominator, no CI), never zero. Same glyph as
 * the comparator's telemetry table. */
export const MISSING = "—";

type Value = number | null | undefined;

function finite(value: Value): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

const cache = new Map<string, Intl.NumberFormat>();

function formatter(key: string, options: Intl.NumberFormatOptions): Intl.NumberFormat {
  let format = cache.get(key);
  if (!format) {
    format = new Intl.NumberFormat("es-AR", options);
    cache.set(key, format);
  }
  return format;
}

/** A plain number with a fixed number of decimals ("1,27"); thousands use a dot. */
export function formatNumber(value: Value, decimals = 2): string {
  if (!finite(value)) return MISSING;
  return formatter(`n${decimals}`, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
    signDisplay: "negative",
  }).format(value);
}

/** A count ("1.492"). */
export function formatCount(value: Value): string {
  return formatNumber(value, 0);
}

/** A rate in [0, 1] as a percentage with one decimal ("31,4%"). */
export function formatRate(value: Value, decimals = 1): string {
  if (!finite(value)) return MISSING;
  return formatter(`p${decimals}`, {
    style: "percent",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
    signDisplay: "negative",
  }).format(value);
}

/** A difference of two rates, in percentage points with a sign ("+0,68 pp", "-0,03 pp",
 * "0,00 pp"). Two decimals because the paired differences are small. */
export function formatRateDelta(value: Value, decimals = 2): string {
  if (!finite(value)) return MISSING;
  const text = formatter(`d${decimals}`, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
    signDisplay: "exceptZero",
  }).format(value * 100);
  return `${text} pp`;
}

/** Realized parallelism, kept tokens per revealing forward ("1,27 tok/fwd"). */
export function formatTokensPerStep(value: Value): string {
  if (!finite(value)) return MISSING;
  return `${formatNumber(value, 2)} tok/fwd`;
}

/** A 95% interval with a semicolon between the bounds, since the comma is the decimal mark
 * ("[21,3%; 45,2%]"). Either bound missing means the interval is undefined. */
export function formatInterval(
  lo: Value,
  hi: Value,
  format: (value: number) => string = (value) => formatRate(value),
): string {
  if (!finite(lo) || !finite(hi)) return MISSING;
  return `[${format(lo)}; ${format(hi)}]`;
}

export type ProvisionalLabel = {
  /** Short badge text. */
  label: string;
  /** Longer sentence for a title or a notice. */
  detail: string;
  reviewed: boolean;
};

/** The badge every metric of a report carries. A missing `provisional` block is treated as
 * unreviewed: the page must never imply a review that the data does not record. */
export function provisionalLabel(provisional: Provisional | null | undefined): ProvisionalLabel {
  const metric = provisional?.metric?.trim() || null;
  if (provisional?.reviewed === true) {
    return {
      label: "Revisada",
      detail: metric ? `Métrica ${metric}, revisada por una persona.` : "Métrica revisada por una persona.",
      reviewed: true,
    };
  }
  return {
    label: "Provisional",
    detail: metric
      ? `Métrica provisional (${metric}): sin revisión humana.`
      : "Métrica provisional: sin revisión humana.",
    reviewed: false,
  };
}
