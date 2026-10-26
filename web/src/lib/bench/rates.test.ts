import { test } from "node:test";
import assert from "node:assert/strict";
import { RATES, compareGroup, finiteOrNull, groupKey, rateFor, rateInfo } from "./rates.ts";

test("five rates, dup only at the token level", () => {
  assert.deepEqual(
    RATES.map((rate) => rate.key),
    ["oov_rate", "oov_type_rate", "dup_rate", "combined_rate", "combined_type_rate"],
  );
  assert.equal(rateFor("oov", "type"), "oov_type_rate");
  assert.equal(rateFor("combined", "token"), "combined_rate");
  assert.equal(rateFor("dup", "token"), "dup_rate");
  assert.equal(rateFor("dup", "type"), null);
  assert.equal(rateInfo("combined_type_rate").level, "type");
});

test("groups order by model, then untagged first, then seed with missing last", () => {
  const rows = [
    { model: "b", tag: null, seed: 0 },
    { model: "a", tag: "x", seed: 1 },
    { model: "a", tag: null, seed: null },
    { model: "a", tag: null, seed: 2 },
    { model: "a", tag: null, seed: 0 },
  ];
  assert.deepEqual(
    [...rows].sort(compareGroup),
    [
      { model: "a", tag: null, seed: 0 },
      { model: "a", tag: null, seed: 2 },
      { model: "a", tag: null, seed: null },
      { model: "a", tag: "x", seed: 1 },
      { model: "b", tag: null, seed: 0 },
    ],
  );
});

test("group keys tell seeds and tags apart, and a null tag from the text null", () => {
  assert.notEqual(groupKey("m", null, 0), groupKey("m", null, 1));
  assert.notEqual(groupKey("m", null, 0), groupKey("m", "null", 0));
  assert.equal(groupKey("m", "t", 3), groupKey("m", "t", 3));
});

test("finiteOrNull keeps only finite numbers", () => {
  assert.equal(finiteOrNull(0), 0);
  assert.equal(finiteOrNull(null), null);
  assert.equal(finiteOrNull(undefined), null);
  assert.equal(finiteOrNull(Number.NaN), null);
  assert.equal(finiteOrNull("1"), null);
});
