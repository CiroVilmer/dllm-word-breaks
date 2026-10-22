import { test } from "node:test";
import assert from "node:assert/strict";
import { exactTime, relativeTime } from "./time.ts";

const NOW = Date.parse("2026-10-21T20:00:00Z");

test("recent times read relative to now", () => {
  assert.equal(relativeTime("2026-10-21T19:59:30Z", NOW), "recién");
  assert.equal(relativeTime("2026-10-21T19:55:00Z", NOW), "hace 5 min");
  assert.equal(relativeTime("2026-10-21T17:00:00Z", NOW), "hace 3 h");
  assert.equal(relativeTime("2026-10-19T19:00:00Z", NOW), "hace 2 d");
});

test("times older than a week show a short date in Buenos Aires time", () => {
  assert.match(relativeTime("2026-10-01T12:00:00Z", NOW), /^1 oct/);
});

test("an unparsable date is shown as is", () => {
  assert.equal(relativeTime("ayer", NOW), "ayer");
  assert.equal(exactTime("ayer"), "ayer");
});

test("the exact time is in Buenos Aires time (UTC-3)", () => {
  assert.match(exactTime("2026-10-21T20:00:00Z"), /17:00:00/);
});
