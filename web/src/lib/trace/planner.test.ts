import { test } from "node:test";
import assert from "node:assert/strict";
import { describeRegime, thresholdOf } from "./planner.ts";

test("the threshold of a threshold planner is its tau, and null for other planners", () => {
  assert.equal(thresholdOf({ tau: 0.9 }), 0.9);
  assert.equal(thresholdOf({ k: 2 }), null);
});

test("the regime line lists steps, block size and the canvas length", () => {
  assert.equal(
    describeRegime({ steps: 128, block_size: 32, max_new_tokens: 128 }),
    "128 pasos · bloques de 32 · 128 tokens máx.",
  );
  assert.equal(describeRegime({}), "régimen sin datos");
});
