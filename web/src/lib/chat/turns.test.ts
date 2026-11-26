import { test } from "node:test";
import assert from "node:assert/strict";
import { requestState, settingsFromForm } from "./turns.ts";

const BASE_FORM = { planner: "threshold-prefix", tau: "0.9", k: "", grouping: "co-reveal", maxNewTokens: "128", seed: "0" } as const;

test("settings need tau for threshold planners", () => {
  const out = settingsFromForm({ ...BASE_FORM, tau: "" });
  assert.ok("error" in out && /tau/.test(out.error));
  const thr = settingsFromForm({ ...BASE_FORM, planner: "threshold", tau: "  " });
  assert.ok("error" in thr);
});

test("settings need k for topk", () => {
  const out = settingsFromForm({ ...BASE_FORM, planner: "topk", tau: "", k: "" });
  assert.ok("error" in out && /k/.test(out.error));
});

test("valid settings map to the API body", () => {
  assert.deepEqual(settingsFromForm(BASE_FORM), {
    planner: "threshold-prefix",
    tau: 0.9,
    k: null,
    grouping: "co-reveal",
    max_new_tokens: 128,
    seed: 0,
  });
  assert.deepEqual(settingsFromForm({ ...BASE_FORM, planner: "topk", tau: "0.5", k: "2" }), {
    planner: "topk",
    tau: null,
    k: 2,
    grouping: "co-reveal",
    max_new_tokens: 128,
    seed: 0,
  });
});

test("max new tokens must be a positive integer", () => {
  assert.ok("error" in settingsFromForm({ ...BASE_FORM, maxNewTokens: "0" }));
});

test("request state", () => {
  assert.equal(requestState("pending"), "queued-or-running");
  assert.equal(requestState({ status: "ok" }), "ok");
  assert.equal(requestState({ status: "error" }), "error");
});

test("decimal strings parse, including a decimal comma and a half-typed value", () => {
  const out = settingsFromForm({ ...BASE_FORM, tau: "0,5" });
  assert.ok(!("error" in out) && out.tau === 0.5);
  assert.ok("error" in settingsFromForm({ ...BASE_FORM, tau: "abc" }));
  assert.ok("error" in settingsFromForm({ ...BASE_FORM, seed: "x" }));
  assert.ok("error" in settingsFromForm({ ...BASE_FORM, maxNewTokens: "" }));
});
