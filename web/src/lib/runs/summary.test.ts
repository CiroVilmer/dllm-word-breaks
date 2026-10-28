import assert from "node:assert/strict";
import test from "node:test";
import { MODEL_HUES, modelHues, summarizeRows } from "./summary.ts";
import type { RunRow } from "./table.ts";

function row(overrides: Partial<RunRow>): RunRow {
  return {
    runId: "r",
    sampleId: "s0",
    groupKey: "a@1#p1",
    createdAt: "2026-10-21T14:00:00+00:00",
    when: "hace 3 h",
    whenExact: "",
    model: "a",
    paradigm: null,
    revision: "1",
    plannerRule: "top-k",
    planner: "top-k",
    prompt: "p",
    nfe: 10,
    tokens: 10,
    nfePerToken: 1,
    wallS: 1,
    ...overrides,
  };
}

const ROWS = [
  row({ runId: "r1", createdAt: "2026-10-21T10:00:00+00:00", when: "hace 7 h", nfePerToken: 2 }),
  row({ runId: "r2", createdAt: "2026-10-21T14:00:00+00:00", when: "hace 3 h", nfePerToken: 4 }),
  row({ runId: "r3", createdAt: "2026-10-20T14:00:00+00:00", when: "hace 1 d", model: "b", groupKey: "b@2#p1", nfePerToken: 1 }),
  row({ runId: "r4", createdAt: "2026-10-21T12:00:00+00:00", model: "b", groupKey: "b@2#p2", nfePerToken: 0 }),
];

test("the summary counts runs, models and distinct prompts", () => {
  const summary = summarizeRows(ROWS);
  assert.equal(summary.runs, 4);
  assert.equal(summary.prompts, 2);
  assert.deepEqual(summary.models, [
    { name: "a", hue: 0, runs: 2, paradigm: null },
    { name: "b", hue: 1, runs: 2, paradigm: null },
  ]);
});

test("the largest group is the most runs that share a group key", () => {
  assert.equal(summarizeRows(ROWS).largestGroup, 2);
  assert.equal(summarizeRows(ROWS.slice(1, 4)).largestGroup, 1);
});

test("the cost strip runs oldest first, scaled to the largest NFE per token", () => {
  const { bars, maxNfePerToken, newestWhen } = summarizeRows(ROWS);
  assert.deepEqual(bars.map((bar) => bar.runId), ["r3", "r1", "r4", "r2"]);
  assert.deepEqual(bars.map((bar) => bar.share), [0.25, 0.5, 0, 1]);
  assert.deepEqual(bars.map((bar) => bar.hue), [1, 0, 1, 0]);
  assert.equal(maxNfePerToken, 4);
  assert.equal(newestWhen, "hace 3 h");
});

test("an empty list summarizes to zeros", () => {
  const summary = summarizeRows([]);
  assert.equal(summary.runs, 0);
  assert.equal(summary.largestGroup, 0);
  assert.equal(summary.newestWhen, null);
  assert.deepEqual(summary.bars, []);
});

test("a fifth model takes the fifth hue and a sixth reuses a hue slot", () => {
  const rows = ["a", "b", "c", "d", "e", "f"].map((model) => row({ model }));
  assert.equal(modelHues(rows).get("e"), 4);
  assert.equal(modelHues(rows).get("f"), 5 % MODEL_HUES);
});

test("the paradigm reaches the legend entry and the cost bars; a model's first non-null one wins", () => {
  const rows = [
    row({ runId: "r1", createdAt: "2026-10-21T10:00:00+00:00", model: "ar-m", paradigm: null }),
    row({ runId: "r2", createdAt: "2026-10-21T11:00:00+00:00", model: "ar-m", paradigm: "autoregressive" }),
    row({ runId: "r3", createdAt: "2026-10-21T12:00:00+00:00", model: "d-m", paradigm: "full-diffusion" }),
  ];
  const { models, bars } = summarizeRows(rows);
  assert.deepEqual(models.map((m) => [m.name, m.paradigm]), [
    ["ar-m", "autoregressive"],
    ["d-m", "full-diffusion"],
  ]);
  assert.deepEqual(bars.map((b) => [b.runId, b.paradigm]), [
    ["r1", null],
    ["r2", "autoregressive"],
    ["r3", "full-diffusion"],
  ]);
});
