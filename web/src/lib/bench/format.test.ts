import { test } from "node:test";
import assert from "node:assert/strict";
import {
  MISSING,
  formatCount,
  formatInterval,
  formatNumber,
  formatRate,
  formatRateDelta,
  formatTokensPerStep,
} from "./format.ts";

// es-AR may put a (narrow) no-break space before "%"; compare without it.
const plain = (text: string) => text.replace(/[   ]/g, "");

test("null, undefined and non-finite values print the missing glyph, never zero", () => {
  for (const value of [null, undefined, Number.NaN, Infinity]) {
    assert.equal(formatNumber(value), MISSING);
    assert.equal(formatCount(value), MISSING);
    assert.equal(formatRate(value), MISSING);
    assert.equal(formatRateDelta(value), MISSING);
    assert.equal(formatTokensPerStep(value), MISSING);
  }
  assert.equal(MISSING, "—");
});

test("numbers use the decimal comma and the thousands dot", () => {
  assert.equal(formatNumber(1.2692101), "1,27");
  assert.equal(formatNumber(0.5, 3), "0,500");
  assert.equal(formatCount(1492), "1.492");
  assert.equal(formatCount(0), "0");
});

test("rates print as percentages with one decimal", () => {
  assert.equal(plain(formatRate(0.31376518)), "31,4%");
  assert.equal(plain(formatRate(0)), "0,0%");
  assert.equal(plain(formatRate(1)), "100,0%");
  assert.equal(plain(formatRate(0.004048, 2)), "0,40%");
});

test("a rate that rounds to zero from below has no minus sign", () => {
  assert.equal(plain(formatRate(-0)), "0,0%");
  assert.equal(plain(formatRate(-0.00001)), "0,0%");
});

test("differences print in signed percentage points", () => {
  assert.equal(formatRateDelta(0.00678), "+0,68 pp");
  assert.equal(formatRateDelta(-0.00027), "-0,03 pp");
  assert.equal(formatRateDelta(0), "0,00 pp");
  assert.equal(formatRateDelta(-0.0000001), "0,00 pp");
});

test("realized parallelism prints with two decimals and its unit", () => {
  assert.equal(formatTokensPerStep(3.9199), "3,92 tok/fwd");
});

test("intervals separate their bounds with a semicolon", () => {
  assert.equal(plain(formatInterval(0.2127, 0.4524)), "[21,3%;45,2%]");
  assert.equal(formatInterval(-0.0113, 0.027, formatRateDelta), "[-1,13 pp; +2,70 pp]");
  assert.equal(formatInterval(null, 0.4), MISSING);
  assert.equal(formatInterval(0.1, undefined), MISSING);
});
