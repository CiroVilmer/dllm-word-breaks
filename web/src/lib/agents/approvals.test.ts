import assert from "node:assert/strict";
import { test } from "node:test";
import { secondsLeft, timeLeftLabel } from "./approvals.ts";

test("seconds left never go below zero", () => {
  assert.equal(secondsLeft(1000, 990_000), 10);
  assert.equal(secondsLeft(1000, 1_005_000), 0);
});

test("the countdown label", () => {
  assert.equal(timeLeftLabel(0), "vencida");
  assert.equal(timeLeftLabel(42), "quedan 42 s");
  assert.equal(timeLeftLabel(125), "quedan 2 min 5 s");
});
