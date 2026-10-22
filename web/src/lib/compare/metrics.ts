import type { CompareRow } from "../api/client.ts";
import { formatDecimal, formatInt } from "../format.ts";

export type Direction = "lower" | "higher" | "none";
export type MetricRow = {
  key: string;
  label: string;
  direction: Direction;
  read: (row: CompareRow) => number | null;
};

/** Rows of the telemetry table. `direction` says which value is best; "none" never highlights. */
export const COMPARE_ROWS: readonly MetricRow[] = [
  { key: "nfe_total", label: "Forwards (NFE)", direction: "lower", read: (r) => r.totals.nfe_total },
  {
    key: "nfe_per_token",
    label: "Forwards por token",
    direction: "lower",
    read: (r) => r.totals.nfe_per_token,
  },
  { key: "wall_s", label: "Tiempo de pared (s)", direction: "lower", read: (r) => r.totals.wall_s },
  {
    key: "n_generated",
    label: "Tokens generados",
    direction: "none",
    read: (r) => r.totals.n_generated,
  },
  { key: "words_out", label: "Palabras", direction: "none", read: (r) => r.totals.words_out ?? null },
  {
    // Derived by the API: reveals whose why starts with "forced:" (adapter-forced). The planner
    // reason forced_min ("mínimo forzado (ninguna supera τ)") is a different thing and is not
    // counted here. [hypothesis, ADR-0007] Fewer forced reveals is better: not measured against
    // quality yet, so treat the highlight as a reading aid, not a result.
    key: "forced_reveals",
    label: "Reveals forzados por el adaptador",
    direction: "lower",
    read: (r) => r.summary.forced_reveals,
  },
  {
    // [hypothesis, ADR-0007] Whether a higher mean confidence means a better answer is untested
    // (a planner that reveals easy tokens first also scores high), so this row is never ranked.
    key: "mean_chosen_conf",
    label: "Confianza media (contenido)",
    direction: "none",
    read: (r) => r.summary.mean_chosen_conf,
  },
  {
    key: "content_tokens",
    label: "Tokens de contenido",
    direction: "none",
    read: (r) => r.summary.content_tokens,
  },
];

// Mirrors api.service MIN_COMPARE_RUNS / MAX_COMPARE_RUNS: the API rejects other counts.
export const MIN_COMPARE_RUNS = 2;
export const MAX_COMPARE_RUNS = 4;

export function canCompareRuns(count: number): boolean {
  return count >= MIN_COMPARE_RUNS && count <= MAX_COMPARE_RUNS;
}

// The fields the API reports as differing (service.CONFIG_FIELDS), in the team's words.
const DIFFERING_LABELS: Readonly<Record<string, string>> = {
  "model.key": "modelo",
  "model.revision": "revisión del modelo",
  "dtype.effective": "dtype efectivo",
  "planner.name": "planner",
  "planner.count": "regla de conteo",
  "planner.grouping": "regla de agrupación",
  regime: "régimen",
  sampling: "muestreo",
};

export function differingLabel(field: string): string {
  return DIFFERING_LABELS[field] ?? field;
}

/** Indices of the best values. Missing values are ignored; no best when fewer than two values
 * are present or when they are all equal. */
export function bestIndices(values: readonly (number | null)[], direction: Direction): number[] {
  if (direction === "none") return [];
  const present = values.flatMap((value, index) => (value === null ? [] : [{ value, index }]));
  if (present.length < 2) return [];
  const numbers = present.map((entry) => entry.value);
  if (Math.min(...numbers) === Math.max(...numbers)) return [];
  const target = direction === "lower" ? Math.min(...numbers) : Math.max(...numbers);
  return present.filter((entry) => entry.value === target).map((entry) => entry.index);
}

const DECIMAL_KEYS = new Set(["nfe_per_token", "wall_s", "mean_chosen_conf"]);

export function formatMetric(key: string, value: number): string {
  return DECIMAL_KEYS.has(key) ? formatDecimal(value) : formatInt(value);
}
