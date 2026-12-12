import { test } from "node:test";
import assert from "node:assert/strict";
import {
  COMPARE_ROWS,
  batchAxisNote,
  batchSize,
  bestIndices,
  bestRowIndices,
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
type BatchedLike = {
  totals: { batch?: { batch_size: number } | null };
  regime?: Record<string, unknown>;
  sample_id?: string;
};
const row = (size?: number): BatchedLike => ({
  totals: size === undefined ? {} : { batch: { batch_size: size } },
});
// A row of an hf-generate run: no totals.batch, the batches are recorded in the manifest's
// regime.engine.batches (lists of item ids; analysis/items.py row_batch_size).
const hfRow = (sampleId: string, batches: string[][]): BatchedLike => ({
  totals: {},
  regime: { engine: { name: "hf-generate", batches } },
  sample_id: sampleId,
});
const ids = (n: number, prefix = "s"): string[] =>
  Array.from({ length: n }, (_, i) => `${prefix}${i}`);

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

test("hf-generate rows with a recorded batch of more than one row are batched", () => {
  const batches = [ids(16), ids(16, "t")];
  assert.equal(batchSize([hfRow("s3", batches), hfRow("t5", batches)]), 16);
  assert.equal(batchSize([hfRow("s3", batches), row()]), 16);
  const wall = (rows: readonly BatchedLike[]) =>
    compareRows(rows).find((metric) => metric.key === "wall_s");
  assert.equal(wall([hfRow("s3", batches), hfRow("t5", batches)])?.direction, "none");
  assert.match(wallTimeNote([hfRow("s3", batches)]) ?? "", /no es la velocidad de una respuesta/);
  assert.equal(
    batchAxisNote([hfRow("s3", batches)]),
    "Eje: forwards del batch de 16; los forwards de cada respuesta son el NFE de la tabla.",
  );
});

test("hf-generate rows with recorded batches of one row are not batched", () => {
  const batches = [["a"], ["b"]];
  assert.equal(batchSize([hfRow("a", batches), hfRow("b", batches)]), null);
  const wall = compareRows([hfRow("a", batches)]).find((metric) => metric.key === "wall_s");
  assert.equal(wall?.direction, "lower");
});

test("a sample missing from the recorded batches counts as batch 1; totals.batch wins", () => {
  assert.equal(batchSize([hfRow("zzz", [ids(16)])]), null);
  const both: BatchedLike = { ...hfRow("s0", [ids(16)]), totals: { batch: { batch_size: 4 } } };
  assert.equal(batchSize([both]), 4);
});

test("a wall time of 0 is never highlighted as the best", () => {
  const wall = COMPARE_ROWS.find((metric) => metric.key === "wall_s")!;
  const wallRow = (wall_s: number) => ({ totals: { wall_s } }) as never;
  assert.deepEqual(bestRowIndices(wall, [wallRow(0), wallRow(2)]), []);
  assert.deepEqual(bestRowIndices(wall, [wallRow(0), wallRow(2), wallRow(3)]), [1]);
  assert.deepEqual(bestRowIndices(wall, [wallRow(1), wallRow(2)]), [0]);
  // other rows still rank a zero (zero forced reveals is a real best)
  const forced = COMPARE_ROWS.find((metric) => metric.key === "forced_reveals")!;
  const forcedRow = (n: number) => ({ summary: { forced_reveals: n } }) as never;
  assert.deepEqual(bestRowIndices(forced, [forcedRow(0), forcedRow(3)]), [0]);
});
