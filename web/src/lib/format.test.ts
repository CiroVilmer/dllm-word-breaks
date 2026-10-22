import { test } from "node:test";
import assert from "node:assert/strict";
import {
  formatDecimal,
  formatInt,
  formatPercent,
  formatSeconds,
  shortRevision,
  showWhitespace,
} from "./format.ts";

test("integers print without decimals", () => {
  assert.equal(formatInt(0), "0");
  assert.equal(formatInt(7), "7");
});

test("seconds print with two decimals in Spanish notation", () => {
  assert.ok(formatSeconds(1.5).includes("1,50"), formatSeconds(1.5));
  assert.ok(formatSeconds(1.5).endsWith(" s"));
});

test("percentages print with one decimal", () => {
  assert.ok(formatPercent(0.5).includes("50,0"), formatPercent(0.5));
});

test("decimals print with three places", () => {
  assert.ok(formatDecimal(0.12345).includes("0,123"), formatDecimal(0.12345));
});

test("a revision shows its first eight characters", () => {
  assert.equal(shortRevision("c8d24a3f4adaeef46881b450e1bf7d1005203bd7"), "c8d24a3f");
});

test("whitespace in a token is made visible in pills and lists", () => {
  assert.equal(showWhitespace("\n"), "↵");
  assert.equal(showWhitespace("a\n\nb"), "a↵↵b");
  assert.equal(showWhitespace("\t"), "⇥");
  assert.equal(showWhitespace(" hola"), " hola");
  assert.equal(showWhitespace(""), "");
});
