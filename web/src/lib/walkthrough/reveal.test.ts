import assert from "node:assert/strict";
import { test } from "node:test";
import type { SampleBundle } from "../api/client.ts";
import { revealPlan } from "./reveal.ts";

type Bundle = Pick<SampleBundle, "manifest" | "result" | "steps">;

/** A bundle whose forward i reveals token i (one token per forward). */
function bundle(forwards: number): Bundle {
  const promptLen = 5;
  const ids = Array.from({ length: forwards }, (_, i) => 100 + i);
  return {
    manifest: { model: { stop_ids: [] } },
    result: {
      prompt_ids: Array.from({ length: promptLen }, (_, i) => i),
      output_ids: ids,
      output_text: ids.join(" "),
      id_display: Object.fromEntries(ids.map((t) => [String(t), `t${t}`])),
    },
    steps: ids.map((t, i) => ({ chosen: [promptLen + i], tok: [t] })),
  } as unknown as Bundle;
}

const OPTS = { stepMs: 60, maxMs: 8000 };

test("a null bundle plans nothing", () => {
  assert.deepEqual(revealPlan(null, OPTS), { events: [], tickMs: 0, totalMs: 0, forwards: 0 });
});

test("a bundle with 3 forwards counts 3 forwards", () => {
  const plan = revealPlan(bundle(3), OPTS);
  assert.equal(plan.forwards, 3);
  assert.equal(plan.events.length, 5); // start + 3 steps + done
  assert.equal(plan.tickMs, 60);
  assert.equal(plan.totalMs, 300);
});

test("a 400-forward bundle fits in maxMs", () => {
  const plan = revealPlan(bundle(400), OPTS);
  assert.equal(plan.forwards, 400);
  assert.ok(plan.totalMs <= 8000, `totalMs ${plan.totalMs}`);
  assert.ok(plan.tickMs < 60);
});
