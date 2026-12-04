import assert from "node:assert/strict";
import { test } from "node:test";
import { formatStamp, stopInfo } from "./stops.ts";

test("a persona run that ended by itself is ok", () => {
  assert.equal(stopInfo("persona", "all_ended").tone, "ok");
});

test("a budget limit is not an error", () => {
  const info = stopInfo("persona", "max_rounds");
  assert.equal(info.tone, "limit");
  assert.match(info.label, /rondas/);
});

test("a run that never started is an error with an explanation", () => {
  const info = stopInfo("persona", "invalid_settings");
  assert.equal(info.tone, "error");
  assert.ok(info.help.length > 0);
});

test("agent stops", () => {
  assert.equal(stopInfo("agent", "answered").tone, "ok");
  assert.equal(stopInfo("agent", "max_turns").tone, "limit");
});

test("an unknown or missing reason is shown as it came, as an error", () => {
  assert.equal(stopInfo("persona", "weird").label, "weird");
  assert.equal(stopInfo("persona", "weird").tone, "error");
  assert.equal(stopInfo("agent", null).tone, "error");
});

test("formatStamp reads the session id's UTC stamp", () => {
  assert.equal(formatStamp("20261204T133136211176Z"), "2026-12-04 13:31 UTC");
  assert.equal(formatStamp("20261204T135344652161Z-adhoc"), "2026-12-04 13:53 UTC");
  assert.equal(formatStamp("demo"), null);
});

test("personaEndInfo", async () => {
  const { personaEndInfo } = await import("./stops.ts");
  assert.equal(personaEndInfo("max_turns").tone, "ok");
  assert.equal(personaEndInfo(null).tone, "limit");
  assert.equal(personaEndInfo("error").tone, "error");
});
