import { test } from "node:test";
import assert from "node:assert/strict";
import {
  extent,
  includeValue,
  linearScale,
  niceDomain,
  niceTicks,
  stepDecimals,
  tickStep,
} from "./scale.ts";

test("a linear scale maps the domain ends onto the range ends, inverted ranges included", () => {
  const x = linearScale([0, 10], [40, 440]);
  assert.equal(x(0), 40);
  assert.equal(x(10), 440);
  assert.equal(x(5), 240);
  const y = linearScale([0, 1], [300, 20]);
  assert.equal(y(0), 300);
  assert.equal(y(1), 20);
  assert.deepEqual(y.domain, [0, 1]);
  assert.deepEqual(y.range, [300, 20]);
});

test("a degenerate domain maps every value to the middle of the range", () => {
  const x = linearScale([2, 2], [0, 100]);
  assert.equal(x(2), 50);
  assert.equal(x(7), 50);
});

test("extent skips nulls, undefined and non-finite values", () => {
  assert.deepEqual(extent([3, null, 1, undefined, Number.NaN, 2, Infinity]), [1, 3]);
  assert.equal(extent([]), null);
  assert.equal(extent([null, undefined, Number.NaN]), null);
  assert.deepEqual(extent([4]), [4, 4]);
});

test("includeValue widens a domain to contain zero, and builds one from nothing", () => {
  assert.deepEqual(includeValue([0.1, 0.3], 0), [0, 0.3]);
  assert.deepEqual(includeValue([-0.2, -0.1], 0), [-0.2, 0]);
  assert.deepEqual(includeValue([-0.2, 0.1], 0), [-0.2, 0.1]);
  assert.deepEqual(includeValue(null, 0), [0, 0]);
});

test("tick steps are 1, 2 or 5 times a power of ten", () => {
  assert.equal(tickStep(1, 5), 0.2);
  assert.equal(tickStep(10, 5), 2);
  assert.equal(tickStep(3, 5), 0.5);
  assert.equal(tickStep(100, 10), 10);
  assert.equal(tickStep(0, 5), 0);
  assert.equal(tickStep(Number.NaN, 5), 0);
});

test("step decimals print the step exactly", () => {
  assert.equal(stepDecimals(0.05), 2);
  assert.equal(stepDecimals(0.2), 1);
  assert.equal(stepDecimals(1), 0);
  assert.equal(stepDecimals(20), 0);
  assert.equal(stepDecimals(0), 0);
});

test("nice ticks cover the data with round values and no float noise", () => {
  assert.deepEqual(niceTicks(0, 1), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.deepEqual(niceTicks(1, 3.92), [1, 1.5, 2, 2.5, 3, 3.5, 4]);
  assert.deepEqual(niceTicks(0.21, 0.45), [0.2, 0.25, 0.3, 0.35, 0.4, 0.45]);
  assert.deepEqual(niceTicks(-0.011, 0.027), [-0.02, -0.01, 0, 0.01, 0.02, 0.03]);
  for (const tick of niceTicks(0.1, 0.7)) assert.equal(tick, Number(tick.toFixed(3)));
});

test("nice ticks never print negative zero", () => {
  for (const tick of niceTicks(-1, 1)) assert.ok(!Object.is(tick, -0));
});

test("reversed ends are reordered", () => {
  assert.deepEqual(niceTicks(1, 0), niceTicks(0, 1));
});

test("equal ends are padded so the axis still has ticks", () => {
  const ticks = niceTicks(1, 1);
  assert.ok(ticks.length >= 2);
  assert.ok(ticks[0] < 1 && ticks.at(-1)! > 1);
  const zero = niceTicks(0, 0);
  assert.ok(zero[0] <= -1 && zero.at(-1)! >= 1);
});

test("non-finite ends give no ticks and no domain", () => {
  assert.deepEqual(niceTicks(Number.NaN, 1), []);
  assert.deepEqual(niceTicks(0, Infinity), []);
  assert.equal(niceDomain(Number.NaN, 1), null);
});

test("the nice domain is the first and last tick", () => {
  assert.deepEqual(niceDomain(1, 3.92), [1, 4]);
  assert.deepEqual(niceDomain(0.21, 0.45), [0.2, 0.45]);
});
