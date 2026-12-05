import assert from "node:assert/strict";
import { test } from "node:test";
import { generationSummary, visibleToken } from "./generation.ts";

// prompt of 2 tokens (pos 0-1); output "Hola mundo" + stop at pos 2..4
const bundle = {
  manifest: { model: { stop_ids: [99] } },
  result: {
    output_text: "Hola mundo",
    output_ids: [10, 11, 99],
    id_display: { "10": "Hola", "11": " mundo", "99": "<|end|>" },
    tokens: [
      { pos: 2, id: 10, char_span: [0, 4] },
      { pos: 3, id: 11, char_span: [4, 10] },
      { pos: 4, id: 99, char_span: null },
    ],
    totals: { nfe_total: 4 },
  },
  steps: [
    { fwd: 0, chosen: [], tok: [] },
    { fwd: 1, chosen: [3, 2], tok: [11, 10] },
    { fwd: 2, chosen: [], tok: [] },
    { fwd: 3, chosen: [4], tok: [99] },
  ],
} as unknown as Parameters<typeof generationSummary>[0];

test("lists only the forwards that revealed tokens, numbered from 1, tokens in output order", () => {
  const g = generationSummary(bundle);
  assert.deepEqual(
    g.steps.map((s) => [s.n, s.fwd, s.multi, s.tokens.map((t) => t.text)]),
    [
      [1, 1, true, ["Hola", " mundo"]],
      [2, 3, false, ["<|end|>"]],
    ],
  );
  assert.equal(g.steps[1].tokens[0].stop, true);
});

test("counts co-reveal steps and reads NFE from the stored totals", () => {
  const g = generationSummary(bundle);
  assert.equal(g.multiSteps, 1);
  assert.equal(g.multiTokens, 2);
  assert.equal(g.maxPerStep, 2);
  assert.equal(g.tokens, 3);
  assert.equal(g.nfe, 4);
  assert.deepEqual(g.heights, [1, 0.5]);
});

test("a trace without totals gives a null NFE, never a formula", () => {
  const g = generationSummary({ ...bundle, result: { ...bundle.result, totals: {} } } as typeof bundle);
  assert.equal(g.nfe, null);
});

test("visibleToken shows spaces, line breaks and empty tokens", () => {
  assert.equal(visibleToken(" de"), "·de");
  assert.equal(visibleToken("\n"), "↵");
  assert.equal(visibleToken(""), "∅");
});
