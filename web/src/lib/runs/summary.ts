import { filterOptions, shareOfMax, type RunRow } from "./table.ts";

/** The run hues are four; a fifth model reuses the first (the legend names every model). */
export const MODEL_HUES = 4;

export type ModelEntry = { name: string; hue: number; runs: number };

export type CostBar = {
  runId: string;
  model: string;
  hue: number;
  planner: string;
  nfePerToken: number;
  /** Fraction of the largest NFE/token, in [0, 1]. */
  share: number;
};

export type RunsSummary = {
  runs: number;
  models: ModelEntry[];
  prompts: number;
  /** Runs in the biggest group that can be compared (same model, revision and prompt). */
  largestGroup: number;
  /** Relative age of the newest run ("hace 3 h"), null when there are no rows. */
  newestWhen: string | null;
  /** Oldest first, so the strip reads left to right in time. */
  bars: CostBar[];
  maxNfePerToken: number;
};

/** Hue slot of each model, by its position in the sorted model list. The table and the summary
 * share it so a model keeps one colour on the whole page. */
export function modelHues(rows: readonly RunRow[]): Map<string, number> {
  const { models } = filterOptions(rows);
  return new Map(models.map((name, index) => [name, index % MODEL_HUES]));
}

function countBy(keys: readonly string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const key of keys) counts.set(key, (counts.get(key) ?? 0) + 1);
  return counts;
}

/** Everything the summary band shows, derived only from the rows the page already has. Prompts
 * are told apart by the hash that ends each group key (model_key@revision#prompt_sha256). */
export function summarizeRows(rows: readonly RunRow[]): RunsSummary {
  const hues = modelHues(rows);
  const perModel = countBy(rows.map((row) => row.model));
  const perGroup = countBy(rows.map((row) => row.groupKey));
  const prompts = new Set(rows.map((row) => row.groupKey.slice(row.groupKey.indexOf("#") + 1)));
  const oldestFirst = [...rows].sort((a, b) => a.createdAt.localeCompare(b.createdAt, "en"));
  const shares = shareOfMax(oldestFirst.map((row) => row.nfePerToken));
  const finite = rows.map((row) => row.nfePerToken).filter(Number.isFinite);
  return {
    runs: rows.length,
    models: [...hues].map(([name, hue]) => ({ name, hue, runs: perModel.get(name) ?? 0 })),
    prompts: prompts.size,
    largestGroup: Math.max(0, ...perGroup.values()),
    newestWhen: oldestFirst.at(-1)?.when ?? null,
    bars: oldestFirst.map((row, index) => ({
      runId: row.runId,
      model: row.model,
      hue: hues.get(row.model) ?? 0,
      planner: row.planner,
      nfePerToken: row.nfePerToken,
      share: shares[index],
    })),
    maxNfePerToken: Math.max(0, ...finite),
  };
}
