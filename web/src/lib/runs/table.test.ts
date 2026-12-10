import { test } from "node:test";
import assert from "node:assert/strict";
import type { RunSummary } from "../api/client.ts";
import { paradigmLabel } from "../theme/label.ts";
import {
  DEFAULT_SORT,
  NO_FILTERS,
  filterOptions,
  filterRows,
  isFiltered,
  nextSort,
  shareOfMax,
  sortRows,
  toRow,
  type RunRow,
} from "./table.ts";

const NOW = Date.parse("2026-10-21T17:00:00Z");

function summary(overrides: Partial<RunSummary> = {}): RunSummary {
  return {
    run_id: "20261021-140000-a",
    created_at: "2026-10-21T14:00:00+00:00",
    git_dirty: false,
    group_key: "m@r#p",
    paradigm: "full-diffusion",
    model_key: "qwen3-0.6b-mdlm",
    revision: "c8d24a3f4adaeef4",
    planner_name: "top-k x co-reveal",
    planner_params: { k: 2 },
    prompt_preview: "¿Por qué el cielo es azul?",
    regime: {},
    sample_ids: ["s0"],
    totals: {
      n_generated: 50,
      nfe_by_role: {},
      nfe_decode: 25,
      nfe_per_token: 0.5,
      nfe_total: 25,
      t_forward_s: 1,
      tokens_processed_per_token: 1,
      wall_s: 2.5,
    },
    ...overrides,
  };
}

function row(overrides: Partial<RunRow>): RunRow {
  return { ...toRow(summary(), NOW), ...overrides };
}

test("a run row carries the paradigm, so the runs list can mark an AR run", () => {
  assert.equal(toRow(summary(), NOW).paradigm, "full-diffusion");
  const ar = toRow(summary({ model_key: "qwen3-0.6b-ar", paradigm: "autoregressive" }), NOW);
  assert.equal(ar.paradigm, "autoregressive");
  assert.equal(paradigmLabel(ar.paradigm), "AR");
  assert.equal(paradigmLabel(toRow(summary({ paradigm: null }), NOW).paradigm), null);
});

test("a run summary becomes a row with the planner label and first-sample totals", () => {
  const result = toRow(summary({ planner_name: "threshold x word-serial", planner_params: { tau: 0.3 } }), NOW);
  assert.equal(result.planner, "threshold τ = 0,3 · word-serial");
  assert.equal(result.plannerRule, "threshold");
  assert.equal(result.sampleId, "s0");
  assert.equal(result.nfe, 25);
  assert.equal(result.tokens, 50);
  assert.equal(result.nfePerToken, 0.5);
  assert.equal(result.wallS, 2.5);
  assert.equal(result.when, "hace 3 h");
});

test("a run without samples has no sample to link to", () => {
  assert.equal(toRow(summary({ sample_ids: [] }), NOW).sampleId, null);
});

test("the default sort is newest first", () => {
  const rows = [
    row({ runId: "old", createdAt: "2026-10-20T10:00:00+00:00" }),
    row({ runId: "new", createdAt: "2026-10-21T10:00:00+00:00" }),
  ];
  assert.deepEqual(sortRows(rows, DEFAULT_SORT).map((r) => r.runId), ["new", "old"]);
});

test("numeric columns sort by value and ties fall back to newest first", () => {
  const rows = [
    row({ runId: "a", nfe: 64, createdAt: "2026-10-20T00:00:00Z" }),
    row({ runId: "b", nfe: 8, createdAt: "2026-10-20T00:00:00Z" }),
    row({ runId: "c", nfe: 64, createdAt: "2026-10-21T00:00:00Z" }),
  ];
  assert.deepEqual(
    sortRows(rows, { key: "nfe", direction: "ascending" }).map((r) => r.runId),
    ["b", "c", "a"],
  );
  assert.deepEqual(
    sortRows(rows, { key: "nfe", direction: "descending" }).map((r) => r.runId),
    ["c", "a", "b"],
  );
});

test("text columns sort case and accent insensitive, with numbers in natural order", () => {
  const rows = [
    row({ runId: "x", planner: "top-k k=10" }),
    row({ runId: "y", planner: "Top-k k=2" }),
    row({ runId: "z", planner: "threshold τ = 0,9" }),
  ];
  assert.deepEqual(
    sortRows(rows, { key: "planner", direction: "ascending" }).map((r) => r.runId),
    ["z", "y", "x"],
  );
});

test("sorting does not mutate its input", () => {
  const rows = [row({ runId: "a", nfe: 2 }), row({ runId: "b", nfe: 1 })];
  sortRows(rows, { key: "nfe", direction: "ascending" });
  assert.deepEqual(rows.map((r) => r.runId), ["a", "b"]);
});

test("clicking the sorted column flips it; a new column starts at its natural direction", () => {
  assert.deepEqual(nextSort(DEFAULT_SORT, "createdAt"), { key: "createdAt", direction: "ascending" });
  assert.deepEqual(nextSort(DEFAULT_SORT, "planner"), { key: "planner", direction: "ascending" });
  assert.deepEqual(nextSort(DEFAULT_SORT, "nfe"), { key: "nfe", direction: "descending" });
});

test("filters combine model, planner rule and an accent-insensitive prompt search", () => {
  const rows = [
    row({ runId: "a", model: "m1", plannerRule: "top-k", prompt: "¿Por qué el cielo es azul?" }),
    row({ runId: "b", model: "m2", plannerRule: "top-k", prompt: "why is the sky blue?" }),
    row({ runId: "c", model: "m1", plannerRule: "threshold", prompt: "Explicá la fotosíntesis" }),
  ];
  const ids = (filters: typeof NO_FILTERS) => filterRows(rows, filters).map((r) => r.runId);
  assert.deepEqual(ids(NO_FILTERS), ["a", "b", "c"]);
  assert.deepEqual(ids({ ...NO_FILTERS, model: "m1" }), ["a", "c"]);
  assert.deepEqual(ids({ ...NO_FILTERS, model: "m1", planner: "top-k" }), ["a"]);
  assert.deepEqual(ids({ ...NO_FILTERS, query: "  POR QUE " }), ["a"]);
  assert.deepEqual(ids({ ...NO_FILTERS, query: "fotosintesis" }), ["c"]);
});

test("filters count as active only when one is set", () => {
  assert.equal(isFiltered(NO_FILTERS), false);
  assert.equal(isFiltered({ ...NO_FILTERS, query: "   " }), false);
  assert.equal(isFiltered({ ...NO_FILTERS, planner: "top-k" }), true);
});

test("filter options are the distinct sorted values", () => {
  const rows = [
    row({ model: "qwen", plannerRule: "top-k" }),
    row({ model: "fast-dllm", plannerRule: "threshold" }),
    row({ model: "qwen", plannerRule: "top-k" }),
  ];
  assert.deepEqual(filterOptions(rows), { models: ["fast-dllm", "qwen"], planners: ["threshold", "top-k"] });
});

test("share of max scales to the largest value and is zero when nothing is positive", () => {
  assert.deepEqual(shareOfMax([1, 2, 4]), [0.25, 0.5, 1]);
  assert.deepEqual(shareOfMax([0, 0]), [0, 0]);
  assert.deepEqual(shareOfMax([]), []);
  assert.deepEqual(shareOfMax([Number.NaN, 2]), [0, 1]);
});
