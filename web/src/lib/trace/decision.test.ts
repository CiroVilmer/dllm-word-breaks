import { test } from "node:test";
import assert from "node:assert/strict";
import { candidateRows, chosenReasons, thresholdLabel, topChoices, whyLabel } from "./decision.ts";

const step = {
  cand: [7, 9, 4],
  conf: [0.2, 0.9, 0.5],
  top_ids: [
    [11, 12],
    [21, 22],
    [31, 32],
  ],
  top_p: [
    [0.2, 0.1],
    [0.9, 0.05],
    [0.5, 0.3],
  ],
  chosen: [9, 4],
  why: ["gt_tau", "forced:commit_argmax"],
};

test("candidates are sorted by confidence and their predicted token is the top-1 id", () => {
  const rows = candidateRows(step);
  assert.deepEqual(
    rows.map((row) => row.pos),
    [9, 4, 7],
  );
  assert.equal(rows[0].topId, 21);
  assert.equal(rows[0].chosen, true);
  assert.equal(rows[2].chosen, false);
});

test("the top-5 of a candidate carry their probabilities and display text", () => {
  assert.deepEqual(topChoices(step, 1, { "21": "hola" }), [
    { id: 21, text: "hola", p: 0.9 },
    { id: 22, text: "", p: 0.05 },
  ]);
});

test("reasons carry their Spanish labels and the forced flag", () => {
  assert.deepEqual(chosenReasons(step), [
    { pos: 9, reason: "gt_tau", label: "confianza > τ", forced: false },
    {
      pos: 4,
      reason: "forced:commit_argmax",
      label: "argmax forzado al cerrar bloque",
      forced: true,
    },
  ]);
});

test("a reason the labels do not know is shown as it is", () => {
  assert.equal(whyLabel("new_rule"), "new_rule");
});

test("the threshold label is tau with a Spanish decimal comma, two to three digits", () => {
  assert.equal(thresholdLabel(0.3), "τ 0,30");
  assert.equal(thresholdLabel(0.9), "τ 0,90");
  assert.equal(thresholdLabel(0.875), "τ 0,875");
});
