import { test } from "node:test";
import assert from "node:assert/strict";
import { COMPARE_ROWS, bestIndices, canCompareRuns, differingLabel, formatMetric } from "./metrics.ts";
import { formatDecimal, formatInt } from "../format.ts";

test("the best value is the smallest for lower-is-better rows", () => {
  assert.deepEqual(bestIndices([3, 1, 2], "lower"), [1]);
});

test("the best value is the largest for higher-is-better rows", () => {
  assert.deepEqual(bestIndices([3, 1, 2], "higher"), [0]);
});

test("ties share the best", () => {
  assert.deepEqual(bestIndices([2, 2, 5], "lower"), [0, 1]);
});

test("nothing is best when every value is equal, when there is one value, or for neutral rows", () => {
  assert.deepEqual(bestIndices([4, 4], "lower"), []);
  assert.deepEqual(bestIndices([null, 4], "lower"), []);
  assert.deepEqual(bestIndices([1, 2], "none"), []);
});

test("missing values are ignored when choosing the best", () => {
  assert.deepEqual(bestIndices([null, 4, 6], "lower"), [1]);
});

test("metric keys are unique", () => {
  const keys = COMPARE_ROWS.map((row) => row.key);
  assert.equal(new Set(keys).size, keys.length);
});

test("counts print as integers and rates as three decimals", () => {
  assert.equal(formatMetric("nfe_total", 1234), formatInt(1234));
  assert.equal(formatMetric("wall_s", 1.5), formatDecimal(1.5));
});

test("the forced count says who forced it; confidence is never ranked", () => {
  const forced = COMPARE_ROWS.find((row) => row.key === "forced_reveals");
  assert.equal(forced?.label, "Reveals forzados por el adaptador");
  assert.equal(forced?.direction, "lower");
  const confidence = COMPARE_ROWS.find((row) => row.key === "mean_chosen_conf");
  assert.equal(confidence?.direction, "none");
});

test("differing config fields read as human labels, unknown ones stay as they are", () => {
  assert.equal(differingLabel("planner.count"), "regla de conteo");
  assert.equal(differingLabel("model.revision"), "revisión del modelo");
  assert.equal(differingLabel("something.new"), "something.new");
});

test("only two to four runs can be compared (the API rejects other counts)", () => {
  assert.deepEqual([1, 2, 3, 4, 5].map(canCompareRuns), [false, true, true, true, false]);
});
