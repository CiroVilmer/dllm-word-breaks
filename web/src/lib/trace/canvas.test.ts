import { test } from "node:test";
import assert from "node:assert/strict";
import {
  clampFwd,
  forwardLabel,
  forwardNumber,
  lastFwd,
  moveTo,
  normalizedHeights,
  revealIndex,
  tickHeights,
} from "./canvas.ts";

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

test("a move that lands on the same forward returns the very same position", () => {
  const current = { fwd: 3, animate: false };
  assert.equal(moveTo(current, 3, 3, true), current);
  assert.equal(moveTo(current, 9, 3, true), current, "a step past the end is clamped to no move");
  assert.equal(moveTo({ fwd: 0, animate: true }, -1, 3, true).fwd, 0);
});

test("a move to another forward records whether it animates", () => {
  assert.deepEqual(moveTo({ fwd: 1, animate: false }, 2, 3, true), { fwd: 2, animate: true });
  assert.deepEqual(moveTo({ fwd: 1, animate: true }, 0, 3, false), { fwd: 0, animate: false });
});

test("the forward label is 1-based and counts forwards, not indices", () => {
  assert.equal(forwardLabel(0, 34), "forward 1 de 35");
  assert.equal(forwardLabel(34, 34), "forward 35 de 35");
  assert.equal(forwardLabel(0, 0), "forward 1 de 1");
});

test("the forward number is the 1-based form of a forward index", () => {
  assert.equal(forwardNumber(0), 1);
  assert.equal(forwardNumber(34), 35);
});

test("tick heights are placed by step.fwd, so a missing forward is a flat tick", () => {
  const sparse = [
    { fwd: 0, chosen: [1, 2] },
    { fwd: 2, chosen: [3, 4, 5, 6] },
  ];
  assert.deepEqual(tickHeights(sparse, 3), [0.5, 0, 1, 0]);
  assert.deepEqual(tickHeights([], 0), [0]);
});

test("a step beyond the last forward does not stretch the ticks", () => {
  assert.deepEqual(tickHeights([{ fwd: 5, chosen: [1] }], 2), [0, 0, 0]);
});

test("an empty decode step (chosen: []) reveals nothing and is a flat tick", () => {
  const withEmpty = [
    { fwd: 0, chosen: [10], tok: [1] },
    { fwd: 1, chosen: [], tok: [] },
    { fwd: 2, chosen: [11, 12], tok: [2, 3] },
  ];
  const index = revealIndex(withEmpty);
  assert.equal(index.size, 3);
  assert.deepEqual(index.get(11), { fwd: 2, id: 2 });
  assert.equal(lastFwd(withEmpty), 2);
  assert.deepEqual(tickHeights(withEmpty, 2), [0.5, 0, 1]);
});
