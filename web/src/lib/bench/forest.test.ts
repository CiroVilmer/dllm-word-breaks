import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { PairedRow } from "../api/client.ts";
import { UNDEFINED_DIFFERENCE, buildForest, statusReason, type ForestPoint } from "./forest.ts";

function row(fields: Partial<PairedRow>): PairedRow {
  return {
    model: "m",
    tag: null,
    seed: 0,
    status: "ok",
    n_prompts: 10,
    parallel_setting: "tau0.7",
    reference_setting: "tau1.0",
    parallel_run_id: "par",
    reference_run_id: "ref",
    kept_tokens_per_reveal_fwd_par: 1.3,
    kept_tokens_per_reveal_fwd_ref: 1,
    identical_outputs: 3,
    d_oov_rate: 0.01,
    d_oov_rate_lo: -0.01,
    d_oov_rate_hi: 0.03,
    d_oov_rate_n: 10,
    oov_rate_ref: 0.3,
    oov_rate_par: 0.31,
    d_dup_rate: null,
    d_dup_rate_lo: null,
    d_dup_rate_hi: null,
    d_dup_rate_n: null,
    ...fields,
  } as PairedRow;
}

test("no paired rows give no rows and no domain", () => {
  assert.deepEqual(buildForest([], "oov_rate"), { rows: [], domain: null });
});

test("an ok row is a point with its CI, reference and parallel values", () => {
  const { rows, domain } = buildForest([row({})], "oov_rate");
  const point = rows[0] as ForestPoint;
  assert.equal(point.kind, "point");
  assert.equal(point.estimate, 0.01);
  assert.deepEqual([point.lo, point.hi], [-0.01, 0.03]);
  assert.deepEqual([point.ref, point.par, point.xRef, point.xPar], [0.3, 0.31, 1, 1.3]);
  assert.equal(point.partial, false);
  assert.equal(point.note, null);
  assert.deepEqual(domain, [-0.01, 0.03]);
});

test("a row whose status is not ok is a text row with a Spanish reason", () => {
  const { rows, domain } = buildForest(
    [row({ status: "ambiguous_reference", reference_setting: "tau1.0;steps256", d_oov_rate: null })],
    "oov_rate",
  );
  assert.equal(rows[0].kind, "text");
  if (rows[0].kind === "text") {
    assert.equal(rows[0].status, "ambiguous_reference");
    assert.equal(
      rows[0].reason,
      "Referencia ambigua: hay más de una celda de referencia (tau1.0;steps256).",
    );
  }
  assert.equal(domain, null);
});

test("a not-ok row stays a text row even when it carries a difference", () => {
  const { rows } = buildForest([row({ status: "no_reference" })], "oov_rate");
  assert.equal(rows[0].kind, "text");
});

test("every paired.py status has its own reason; null and unknown ones are named", () => {
  const statuses = [
    "no_reference",
    "ambiguous_reference",
    "no_pairing_fields",
    "reference_missing_fields",
    "no_common_prompts",
  ];
  const reasons = new Set(statuses.map((status) => statusReason(status)));
  assert.equal(reasons.size, statuses.length);
  assert.ok(statusReason("no_pairing_fields").includes("volver a correr score"));
  assert.ok(statusReason("reference_missing_fields").includes("volver a correr score"));
  assert.equal(statusReason(null), "Sin estado: la fila no dice si está pareada.");
  assert.equal(statusReason("weird"), "No pareada (estado: weird).");
});

test("an ok row with an undefined difference is a text row, not a zero", () => {
  const { rows } = buildForest([row({})], "dup_rate");
  assert.equal(rows[0].kind, "text");
  if (rows[0].kind === "text") assert.equal(rows[0].reason, UNDEFINED_DIFFERENCE);
});

test("an undefined CI leaves the point without whiskers", () => {
  const { rows, domain } = buildForest(
    [row({ d_oov_rate: 0.02, d_oov_rate_lo: null, d_oov_rate_hi: 0.05 })],
    "oov_rate",
  );
  const point = rows[0] as ForestPoint;
  assert.deepEqual([point.lo, point.hi], [null, null]);
  assert.deepEqual(domain, [0, 0.02]);
});

test("a difference over fewer prompts than n_prompts is flagged", () => {
  const partial = buildForest([row({ d_oov_rate_n: 8 })], "oov_rate").rows[0] as ForestPoint;
  assert.equal(partial.partial, true);
  assert.equal(partial.note, "Calculada sobre 8 de 10 prompts en común.");
  const unknown = buildForest([row({ d_oov_rate_n: null })], "oov_rate").rows[0] as ForestPoint;
  assert.equal(unknown.partial, false);
  const noTotal = buildForest([row({ n_prompts: null, d_oov_rate_n: 3 })], "oov_rate").rows[0] as ForestPoint;
  assert.equal(noTotal.partial, false);
});

test("rows order by model, tag, seed, then realized parallelism with missing last", () => {
  const { rows } = buildForest(
    [
      row({ model: "b", parallel_setting: "x" }),
      row({ model: "a", seed: 1, parallel_setting: "s1" }),
      row({ model: "a", parallel_setting: "none", kept_tokens_per_reveal_fwd_par: null }),
      row({ model: "a", parallel_setting: "fast", kept_tokens_per_reveal_fwd_par: 3.9 }),
      row({ model: "a", parallel_setting: "slow", kept_tokens_per_reveal_fwd_par: 2 }),
    ],
    "oov_rate",
  );
  assert.deepEqual(
    rows.map((entry) => `${entry.model}/${entry.seed}/${entry.parallelSetting}`),
    ["a/0/slow", "a/0/fast", "a/0/none", "a/1/s1", "b/0/x"],
  );
  assert.equal(new Set(rows.map((entry) => entry.key)).size, rows.length);
});

test("seeds of one model stay separate rows", () => {
  const { rows } = buildForest([row({ seed: 0 }), row({ seed: 1, d_oov_rate: 0.05 })], "oov_rate");
  assert.deepEqual(
    rows.map((entry) => (entry as ForestPoint).estimate),
    [0.01, 0.05],
  );
});

test("the committed h001-smoke report gives four point rows around zero", () => {
  const path = fileURLToPath(new URL("../../../../results/h001-smoke/report.json", import.meta.url));
  const report = JSON.parse(readFileSync(path, "utf8"));
  const { rows, domain } = buildForest(report.paired, "oov_rate");
  assert.equal(rows.length, 4);
  assert.ok(rows.every((entry) => entry.kind === "point"));
  assert.ok(domain && domain[0] <= 0 && domain[1] >= 0);
});

test("rows are flagged when their run is not a cell of the spec", () => {
  const cells = [{ run_id: "par", model: "m" }];
  const inside = buildForest([row({})], "oov_rate", cells).rows[0];
  assert.equal(inside.outsideSpec, false);
  const removed = buildForest([row({ parallel_run_id: "gone", model: "old" })], "oov_rate", cells).rows[0];
  assert.equal(removed.outsideSpec, true);
});

test("a row without a run id is outside the spec when its model is", () => {
  const cells = [{ run_id: "par", model: "m" }];
  assert.equal(buildForest([row({ parallel_run_id: null })], "oov_rate", cells).rows[0].outsideSpec, false);
  assert.equal(
    buildForest([row({ parallel_run_id: null, model: "old" })], "oov_rate", cells).rows[0].outsideSpec,
    true,
  );
  assert.equal(buildForest([row({ parallel_run_id: null, model: null })], "oov_rate", cells).rows[0].outsideSpec, true);
});

test("without cells nothing is flagged", () => {
  assert.equal(buildForest([row({ parallel_run_id: "x" })], "oov_rate").rows[0].outsideSpec, false);
});
