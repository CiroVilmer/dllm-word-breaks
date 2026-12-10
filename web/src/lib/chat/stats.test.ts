import { test } from "node:test";
import assert from "node:assert/strict";
import type { PlannerStat } from "../api/client.ts";
import { statRows } from "./stats.ts";

const stat = (model_key: string, planner_name: string, planner_params: Record<string, unknown>, lang: string, n = 10) =>
  ({ model_key, planner_name, planner_params, lang, n_replies: n }) as unknown as PlannerStat;

test("one row per model and planner, with its languages side by side", () => {
  const rows = statRows([
    stat("m7", "top-k x co-reveal", { k: 8 }, "all"),
    stat("m7", "top-k x co-reveal", { k: 8 }, "es"),
    stat("m7", "top-k x co-reveal", { k: 2 }, "all"),
    stat("m7", "top-k x co-reveal", { k: 2 }, "en"),
  ]);
  assert.deepEqual(
    rows.map((r) => [r.label, r.es?.lang ?? null, r.en?.lang ?? null]),
    [
      ["top-k k=2", null, "en"],
      ["top-k k=8", "es", null],
    ],
  );
});

test("a model other than the main one is named and goes last", () => {
  const rows = statRows([
    stat("small", "threshold-prefix x co-reveal", { tau: 0.9 }, "all", 1),
    stat("big", "top-k x co-reveal", { k: 4 }, "all", 90),
  ]);
  assert.deepEqual(rows.map((r) => [r.label, r.model]), [
    ["top-k k=4", null],
    ["PARD τ = 0,9", "small"],
  ]);
});
