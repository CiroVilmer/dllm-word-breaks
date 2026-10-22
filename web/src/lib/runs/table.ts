import type { RunSummary } from "../api/client.ts";
import { describePlanner } from "../trace/planner.ts";
import { exactTime, relativeTime } from "./time.ts";

/** One row of the runs table: the fields it shows, sorts and filters on, flattened from a
 * RunSummary. Numbers are the totals of the run's first sample (what the API returns). */
export type RunRow = {
  runId: string;
  /** First sample, the one the row links to; null when the run has no samples. */
  sampleId: string | null;
  /** model_key@revision#prompt_sha256: runs with the same key can be compared. */
  groupKey: string;
  createdAt: string;
  /** Relative to the server render ("hace 3 h"), and the exact time for the tooltip. Computed on
   * the server so the browser hydrates the same text. */
  when: string;
  whenExact: string;
  model: string;
  revision: string;
  /** Count rule of the planner ("top-k", "threshold", ...), the planner filter's value. */
  plannerRule: string;
  planner: string;
  prompt: string;
  nfe: number;
  tokens: number;
  nfePerToken: number;
  wallS: number;
};

export function toRow(run: RunSummary, now: number): RunRow {
  return {
    runId: run.run_id,
    sampleId: run.sample_ids[0] ?? null,
    groupKey: run.group_key,
    createdAt: run.created_at,
    when: relativeTime(run.created_at, now),
    whenExact: exactTime(run.created_at),
    model: run.model_key,
    revision: run.revision,
    plannerRule: run.planner_name.split(" x ")[0].trim(),
    planner: describePlanner(run.planner_name, run.planner_params),
    prompt: run.prompt_preview,
    nfe: run.totals.nfe_total,
    tokens: run.totals.n_generated,
    nfePerToken: run.totals.nfe_per_token,
    wallS: run.totals.wall_s,
  };
}

export type SortKey =
  | "createdAt"
  | "model"
  | "planner"
  | "prompt"
  | "nfe"
  | "tokens"
  | "nfePerToken"
  | "wallS";
export type SortDirection = "ascending" | "descending";
export type Sort = { key: SortKey; direction: SortDirection };

export const DEFAULT_SORT: Sort = { key: "createdAt", direction: "descending" };

const TEXT_COLLATOR = new Intl.Collator("es", { sensitivity: "base", numeric: true });

function compareBy(key: SortKey, a: RunRow, b: RunRow): number {
  const left = a[key];
  const right = b[key];
  if (typeof left === "number" && typeof right === "number") return left - right;
  // ISO timestamps sort correctly as plain strings; the collator would ignore their punctuation.
  if (key === "createdAt") return String(left).localeCompare(String(right), "en");
  return TEXT_COLLATOR.compare(String(left), String(right));
}

/** A sorted copy. Ties fall back to newest first, then run id, so the order is stable. */
export function sortRows(rows: readonly RunRow[], sort: Sort): RunRow[] {
  const sign = sort.direction === "ascending" ? 1 : -1;
  return [...rows].sort(
    (a, b) =>
      sign * compareBy(sort.key, a, b) ||
      compareBy("createdAt", b, a) ||
      a.runId.localeCompare(b.runId, "en"),
  );
}

// Text columns start A to Z; numbers and dates start with the largest (newest, costliest).
const TEXT_KEYS: ReadonlySet<SortKey> = new Set(["model", "planner", "prompt"]);

/** The sort after clicking a header: the same column flips direction, a new one starts at its
 * natural direction. */
export function nextSort(current: Sort, key: SortKey): Sort {
  if (current.key === key) {
    return { key, direction: current.direction === "ascending" ? "descending" : "ascending" };
  }
  return { key, direction: TEXT_KEYS.has(key) ? "ascending" : "descending" };
}

export type Filters = {
  /** null means every model. */
  model: string | null;
  /** A count rule, or null for every planner. */
  planner: string | null;
  /** Searched in the prompt, case and accent insensitive. */
  query: string;
};

export const NO_FILTERS: Filters = { model: null, planner: null, query: "" };

function fold(text: string): string {
  return text.normalize("NFD").replace(/\p{Diacritic}/gu, "").toLowerCase();
}

export function filterRows(rows: readonly RunRow[], filters: Filters): RunRow[] {
  const query = fold(filters.query.trim());
  return rows.filter(
    (row) =>
      (filters.model === null || row.model === filters.model) &&
      (filters.planner === null || row.plannerRule === filters.planner) &&
      (query === "" || fold(row.prompt).includes(query)),
  );
}

export function isFiltered(filters: Filters): boolean {
  return filters.model !== null || filters.planner !== null || filters.query.trim() !== "";
}

/** The distinct models and planner rules, sorted, for the filter menus. */
export function filterOptions(rows: readonly RunRow[]): { models: string[]; planners: string[] } {
  const sorted = (values: Iterable<string>) => [...new Set(values)].sort(TEXT_COLLATOR.compare);
  return {
    models: sorted(rows.map((row) => row.model)),
    planners: sorted(rows.map((row) => row.plannerRule)),
  };
}

/** Each value as a fraction of the column maximum, in [0, 1]; all zeros when the max is not
 * positive. Drives the per-row cost bar. */
export function shareOfMax(values: readonly number[]): number[] {
  const max = Math.max(0, ...values.filter((value) => Number.isFinite(value)));
  return values.map((value) => (max > 0 && Number.isFinite(value) ? Math.max(0, value) / max : 0));
}

function plural(count: number, one: string, many: string): string {
  return `${count} ${count === 1 ? one : many}`;
}

/** The context line under the page title: "5 corridas · 2 modelos · 3 prompts". Prompts are told
 * apart by the hash that ends each group key (model_key@revision#prompt_sha256). */
export function describeRows(rows: readonly RunRow[]): string {
  const models = new Set(rows.map((row) => row.model));
  const prompts = new Set(rows.map((row) => row.groupKey.slice(row.groupKey.indexOf("#") + 1)));
  return [
    plural(rows.length, "corrida", "corridas"),
    plural(models.size, "modelo", "modelos"),
    plural(prompts.size, "prompt", "prompts"),
  ].join(" · ");
}
