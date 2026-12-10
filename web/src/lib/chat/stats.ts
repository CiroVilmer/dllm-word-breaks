/** Rows of the Chat page's "Desempeño por planner" table, from /api/chat-store/planner-stats: one
 * row per model and planner, with the Spanish and English persona replies side by side, as the
 * paper reads them. The numbers are computed in Python (broken_words@2, pooled, bootstrap CIs);
 * this only orders and labels them. */

import type { PlannerStat } from "../api/client.ts";
import { describePlanner } from "../trace/planner.ts";

export type StatRow = {
  key: string;
  label: string;
  /** The model, shown only when it is not the store's main one (the one with most replies). */
  model: string | null;
  all: PlannerStat;
  es: PlannerStat | null;
  en: PlannerStat | null;
};

export function statRows(stats: readonly PlannerStat[]): StatRow[] {
  const replies = new Map<string, number>();
  for (const stat of stats) {
    if (stat.lang === "all") replies.set(stat.model_key, (replies.get(stat.model_key) ?? 0) + stat.n_replies);
  }
  const main = [...replies.entries()].reduce<[string, number] | null>(
    (best, entry) => (best === null || entry[1] > best[1] ? entry : best),
    null,
  )?.[0];
  const rows = new Map<string, Partial<StatRow> & { key: string }>();
  for (const stat of stats) {
    const key = `${stat.model_key}|${stat.planner_name}|${JSON.stringify(stat.planner_params)}`;
    const row = rows.get(key) ?? {
      key,
      label: describePlanner(stat.planner_name, stat.planner_params),
      model: stat.model_key === main ? null : stat.model_key,
      es: null,
      en: null,
    };
    if (stat.lang === "all") row.all = stat;
    else if (stat.lang === "es") row.es = stat;
    else if (stat.lang === "en") row.en = stat;
    rows.set(key, row);
  }
  return [...rows.values()]
    .filter((row): row is StatRow => row.all !== undefined)
    .sort((a, b) => {
      if ((a.model === null) !== (b.model === null)) return a.model === null ? -1 : 1;
      return a.label.localeCompare(b.label, "es", { numeric: true, sensitivity: "base" });
    });
}
