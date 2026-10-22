import { test } from "node:test";
import assert from "node:assert/strict";
import { clampFwd, lastFwd, normalizedHeights, revealIndex } from "./canvas.ts";

// Fixture: position 11 is not revealed until a later forward (a lazily opened block); position 13
// is a forced reveal at a commit forward; position 40 lies past the stop and is not in the output.
const steps = [
  { fwd: 0, chosen: [10], tok: [1] },
  { fwd: 1, chosen: [12], tok: [2] },
  { fwd: 2, chosen: [13], tok: [3] },
  { fwd: 3, chosen: [40], tok: [30] },
];

test("the reveal index maps each position to the forward and token that revealed it", () => {
  const index = revealIndex(steps);
  assert.deepEqual(index.get(10), { fwd: 0, id: 1 });
  assert.deepEqual(index.get(13), { fwd: 2, id: 3 });
});

test("a position that no forward has revealed yet is absent", () => {
  assert.equal(revealIndex(steps).get(11), undefined);
});

test("a position revealed twice is a contract violation", () => {
  const twice = [
    { fwd: 0, chosen: [5], tok: [1] },
    { fwd: 1, chosen: [5], tok: [2] },
  ];
  assert.throws(() => revealIndex(twice), /revealed twice/);
});

test("the last forward is the largest fwd, and zero when there are no steps", () => {
  assert.equal(lastFwd(steps), 3);
  assert.equal(lastFwd([]), 0);
});

test("a shorter run is clamped to its last forward", () => {
  assert.equal(clampFwd(10, 3), 3);
  assert.equal(clampFwd(-1, 3), 0);
  assert.equal(clampFwd(2, 3), 2);
});

test("tick heights are relative to the largest count", () => {
  assert.deepEqual(normalizedHeights([2, 4, 0]), [0.5, 1, 0]);
  assert.deepEqual(normalizedHeights([0, 0]), [0, 0]);
});
