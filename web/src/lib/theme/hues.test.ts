import { test } from "node:test";
import assert from "node:assert/strict";
import { RUN_HUES, hueSlots, runHueVar } from "./hues.ts";

test("models take hue slots by their sorted position", () => {
  const slots = hueSlots(["qwen3-0.6b-mdlm", "dream-7b", "fast-dllm-v2-1.5b", "dream-7b"]);
  assert.deepEqual([...slots], [
    ["dream-7b", 0],
    ["fast-dllm-v2-1.5b", 1],
    ["qwen3-0.6b-mdlm", 2],
  ]);
});

test("the fifth model takes run-4 and a sixth reuses run-0", () => {
  assert.equal(RUN_HUES, 5);
  const slots = hueSlots(["a", "b", "c", "d", "e", "f"]);
  assert.equal(slots.get("e"), 4);
  assert.equal(slots.get("f"), 0);
});

test("numeric parts sort as numbers", () => {
  assert.deepEqual([...hueSlots(["m10", "m2"]).keys()], ["m2", "m10"]);
});

test("no models give an empty map", () => {
  assert.equal(hueSlots([]).size, 0);
});

test("a slot maps to its custom property, wrapped into range", () => {
  assert.equal(runHueVar(3), "var(--run-3)");
  assert.equal(runHueVar(7), "var(--run-2)");
  assert.equal(runHueVar(-1), "var(--run-4)");
  assert.equal(runHueVar(Number.NaN), "var(--run-0)");
});
