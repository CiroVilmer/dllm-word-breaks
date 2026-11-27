import { test } from "node:test";
import assert from "node:assert/strict";
import { pendingRequestId, postErrorMessage, requestState, settingsFromForm } from "./turns.ts";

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

test("the pending request is the last user turn with no reply and no error", () => {
  const user = (rid: string, status: string | null = null) => ({
    role: "user",
    content: "hola",
    request_id: rid,
    status,
    error: null,
  });
  const reply = (rid: string) => ({ ...user(rid, "ok"), role: "assistant" });
  assert.equal(pendingRequestId([]), null);
  assert.equal(pendingRequestId([user("r1")]), "r1");
  assert.equal(pendingRequestId([user("r1"), reply("r1")]), null);
  assert.equal(pendingRequestId([user("r1", "error")]), null);
  assert.equal(pendingRequestId([user("r1"), reply("r1"), user("r2")]), "r2");
});

test("a 409 on posting a turn reads as a turn still running", () => {
  assert.match(postErrorMessage(409, "HTTP 409 ..."), /todavía/);
  assert.equal(postErrorMessage(500, "HTTP 500 boom"), "HTTP 500 boom");
  assert.equal(postErrorMessage(null, "network down"), "network down");
});
