import { test } from "node:test";
import assert from "node:assert/strict";
import {
  COMPARE_ROWS,
  batchAxisNote,
  batchSize,
  bestIndices,
  compareRows,
  differingLabel,
  formatMetric,
  wallTimeNote,
} from "./metrics.ts";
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
  assert.equal(differingLabel("model.adapter"), "adapter");
  assert.equal(differingLabel("model.key"), "modelo");
});

// Batched rows: wall_s is the batch clock over its rows and the timeline axis is the batch's
// forward index, so neither reads as the speed of one answer (trace/schema.py, Totals.batch).
type BatchedLike = { totals: { batch?: { batch_size: number } | null } };
const row = (size?: number): BatchedLike => ({
  totals: size === undefined ? {} : { batch: { batch_size: size } },
});

test("batchSize is null for batch-1 and non-batched rows, the size when any row is batched", () => {
  assert.equal(batchSize([row(), row()]), null);
  assert.equal(batchSize([row(1), row()]), null);
  assert.equal(batchSize([row(32), row(32)]), 32);
  assert.equal(batchSize([row(32), row()]), 32);
});

test("batchSize is 0 when batched rows disagree on the size", () => {
  assert.equal(batchSize([row(32), row(16)]), 0);
});

test("wall time is never ranked when a compared row is batched", () => {
  const wall = (rows: readonly BatchedLike[]) =>
    compareRows(rows).find((metric) => metric.key === "wall_s");
  assert.equal(wall([row(32), row(32)])?.direction, "none");
  assert.equal(wall([row(32), row()])?.direction, "none");
  assert.equal(wall([row(), row()])?.direction, "lower");
  assert.equal(wall([row(1), row(1)])?.direction, "lower");
});

test("other rows keep their direction when rows are batched", () => {
  const nfe = compareRows([row(32), row(32)]).find((metric) => metric.key === "nfe_total");
  assert.equal(nfe?.direction, "lower");
  assert.equal(compareRows([row(), row()]).length, COMPARE_ROWS.length);
});

test("the notes only appear for batched rows and use the real batch size", () => {
  assert.equal(wallTimeNote([row(), row(1)]), null);
  assert.equal(batchAxisNote([row(), row(1)]), null);
  assert.match(wallTimeNote([row(32)]) ?? "", /no es la velocidad de una respuesta/);
  assert.equal(
    batchAxisNote([row(32), row(32)]),
    "Eje: forwards del batch de 32; los forwards de cada respuesta son el NFE de la tabla.",
  );
  assert.equal(
    batchAxisNote([row(32), row(16)]),
    "Eje: forwards del batch; los forwards de cada respuesta son el NFE de la tabla.",
  );
});
