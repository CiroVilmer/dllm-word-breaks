import { test } from "node:test";
import assert from "node:assert/strict";
import {
  candidateRows,
  chosenReasons,
  emptyStepText,
  ranksByScore,
  thresholdLabel,
  topChoices,
  whyLabel,
} from "./decision.ts";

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

test("PARD's fallback reads as a planner minimum, not as an adapter reveal", () => {
  assert.deepEqual(chosenReasons({ chosen: [3], why: ["forced_leftmost"] }), [
    {
      pos: 3,
      reason: "forced_leftmost",
      label: "mínimo forzado (la primera no supera τ)",
      forced: false,
    },
  ]);
});

test("a reason the labels do not know is shown as it is", () => {
  assert.equal(whyLabel("new_rule"), "new_rule");
});

test("the threshold label is tau with a Spanish decimal comma, two to three digits", () => {
  assert.equal(thresholdLabel(0.3), "τ = 0,30");
  assert.equal(thresholdLabel(0.9), "τ = 0,90");
  assert.equal(thresholdLabel(0.875), "τ = 0,875");
});

// A sampling step shaped like a Dream trace: `score` ranks the candidates (negative entropy, so
// the order differs from conf), and position 4 got a sampled token (99) that is not its argmax.
const scored = {
  cand: [7, 9, 4],
  conf: [0.9, 0.2, 0.5],
  score: [-1.5, -0.2, -0.7],
  top_ids: [
    [11, 12],
    [21, 22],
    [31, 32],
  ],
  chosen: [9, 4],
  tok: [21, 99],
};

test("with a score, candidates are ordered by score, not by conf, ties by position", () => {
  const rows = candidateRows(scored);
  assert.deepEqual(
    rows.map((row) => row.pos),
    [9, 4, 7],
  );
  assert.deepEqual(
    rows.map((row) => row.score),
    [-0.2, -0.7, -1.5],
  );
  const tied = candidateRows({ ...scored, score: [-0.5, -0.5, -0.5] });
  assert.deepEqual(
    tied.map((row) => row.pos),
    [4, 7, 9],
  );
  assert.equal(ranksByScore(scored), true);
});

test("a chosen token other than the argmax is flagged as sampled and shown as revealed", () => {
  const rows = candidateRows(scored);
  const sampled = rows.find((row) => row.pos === 4);
  assert.equal(sampled?.sampled, true);
  assert.equal(sampled?.tokenId, 99);
  assert.equal(sampled?.topId, 31);
  const argmax = rows.find((row) => row.pos === 9);
  assert.equal(argmax?.sampled, false);
  assert.equal(argmax?.tokenId, 21);
  assert.equal(rows.find((row) => row.pos === 7)?.sampled, false, "not chosen, not sampled");
});

test("without a score, the rows are as before: by conf, the argmax shown, nothing sampled", () => {
  const plain = { ...scored, score: undefined };
  const rows = candidateRows(plain);
  assert.deepEqual(
    rows.map((row) => row.pos),
    [7, 4, 9],
  );
  assert.ok(rows.every((row) => row.score === null && !row.sampled && row.tokenId === row.topId));
  assert.deepEqual(candidateRows({ ...scored, score: null }), rows);
  assert.equal(ranksByScore(plain), false);
  assert.equal(ranksByScore({ score: null }), false);
});

test("a forward that revealed nothing says so; one that revealed something has no such text", () => {
  assert.equal(
    emptyStepText({ chosen: [] }),
    "Paso sin revelados: este forward no reveló ninguna posición.",
  );
  assert.equal(emptyStepText({ chosen: [3] }), null);
  assert.deepEqual(chosenReasons({ chosen: [], why: [] }), []);
  const rows = candidateRows({ ...scored, chosen: [], tok: [] });
  assert.equal(rows.length, 3);
  assert.ok(rows.every((row) => !row.chosen && !row.sampled));
});
