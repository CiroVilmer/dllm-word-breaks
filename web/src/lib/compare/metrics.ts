import type { CompareRow } from "../api/client.ts";
import { formatDecimal, formatInt } from "../format.ts";

export type Direction = "lower" | "higher" | "none";
export type MetricRow = {
  key: string;
  label: string;
  direction: Direction;
  read: (row: CompareRow) => number | null;
  /** Values this row never ranks (never the best); the others are still shown. */
  unranked?: (value: number) => boolean;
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
  {
    key: "wall_s",
    label: "Tiempo de pared (s)",
    direction: "lower",
    read: (r) => r.totals.wall_s,
    // A wall time of 0 is a missing measurement (derived AR timings), not an instant answer.
    unranked: (value) => value === 0,
  },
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

type MaybeBatched = {
  totals: { batch?: { batch_size: number } | null };
  regime?: { [key: string]: unknown };
  sample_id?: string;
};

/** The real batch size of one row, as analysis/items.py `row_batch_size`: `totals.batch.batch_size`
 * (engine batched), else the size of the recorded batch (manifest `regime.engine.batches`, engine
 * hf-generate) that contains the sample id, else 1 (the loop engine). */
export function rowBatchSize(row: MaybeBatched): number {
  const recorded = row.totals.batch?.batch_size;
  if (typeof recorded === "number") return recorded;
  const engine = row.regime?.engine;
  const batches = (engine as { batches?: unknown } | null | undefined)?.batches;
  if (!Array.isArray(batches) || row.sample_id === undefined) return 1;
  const found = batches.find((batch) => Array.isArray(batch) && batch.includes(row.sample_id));
  return Array.isArray(found) ? found.length : 1;
}

/** The batch size of the compared rows when any of them ran in a batch of more than one row
 * (the one shared size, or 0 when the batched rows disagree); null for batch-1 and non-batched
 * runs. In a batched run `fwd` is the batch's forward index and `wall_s` the batch clock over its
 * rows, which is not the speed of one answer (trace/schema.py, Totals.batch). */
export function batchSize(rows: readonly MaybeBatched[]): number | null {
  const sizes = new Set(
    rows.flatMap((row) => {
      const size = rowBatchSize(row);
      return size > 1 ? [size] : [];
    }),
  );
  if (sizes.size === 0) return null;
  return sizes.size === 1 ? [...sizes][0] : 0;
}

/** The table rows for these runs: wall time is not ranked when a run is batched. */
export function compareRows(rows: readonly MaybeBatched[]): readonly MetricRow[] {
  if (batchSize(rows) === null) return COMPARE_ROWS;
  return COMPARE_ROWS.map((metric) =>
    metric.key === "wall_s" ? { ...metric, direction: "none" as const } : metric,
  );
}

export function wallTimeNote(rows: readonly MaybeBatched[]): string | null {
  return batchSize(rows) === null
    ? null
    : "Tiempo de pared en corridas por batch: reloj del batch dividido por sus filas; no es la velocidad de una respuesta.";
}

export function batchAxisNote(rows: readonly MaybeBatched[]): string | null {
  const size = batchSize(rows);
  if (size === null) return null;
  const batch = size > 0 ? `batch de ${size}` : "batch";
  return `Eje: forwards del ${batch}; los forwards de cada respuesta son el NFE de la tabla.`;
}

// The fields the API reports as differing (service.CONFIG_FIELDS), in the team's words.
const DIFFERING_LABELS: Readonly<Record<string, string>> = {
  "model.key": "modelo",
  "model.adapter": "adapter",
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

/** Indices of the rows with the best value of one table row, leaving out the values the row
 * never ranks (a wall time of 0). */
export function bestRowIndices(metric: MetricRow, rows: readonly CompareRow[]): number[] {
  const values = rows.map((row) => {
    const value = metric.read(row);
    return value !== null && metric.unranked?.(value) ? null : value;
  });
  return bestIndices(values, metric.direction);
}

const DECIMAL_KEYS = new Set(["nfe_per_token", "wall_s", "mean_chosen_conf"]);

export function formatMetric(key: string, value: number): string {
  return DECIMAL_KEYS.has(key) ? formatDecimal(value) : formatInt(value);
}
