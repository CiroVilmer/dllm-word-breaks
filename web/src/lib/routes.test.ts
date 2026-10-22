import { test } from "node:test";
import assert from "node:assert/strict";
import { compareHref, compareHrefForGroup, decodeSegment, runHref } from "./routes.ts";

test("a dynamic segment is percent-decoded once", () => {
  assert.equal(decodeSegment("20261021-test%23run%401"), "20261021-test#run@1");
  assert.equal(decodeSegment("s0"), "s0");
});

test("a malformed segment is returned as it came", () => {
  assert.equal(decodeSegment("100%"), "100%");
});

test("a run link encodes both ids", () => {
  assert.equal(runHref("a#b@1", "s 0"), "/runs/a%23b%401/s%200");
  assert.equal(runHref("20261021-x", "s0"), "/runs/20261021-x/s0");
});

test("a compare link carries the run ids, encoded and comma separated", () => {
  assert.equal(compareHref(["r1", "r2"]), "/compare?runs=r1%2Cr2");
  assert.equal(compareHref(["a#1", "b@2"]), "/compare?runs=a%231%2Cb%402");
});

test("the group compare link needs two to four runs", () => {
  assert.equal(compareHrefForGroup(["only"]), null);
  assert.equal(compareHrefForGroup(["1", "2", "3", "4", "5"]), null);
  assert.equal(compareHrefForGroup(["1", "2"]), "/compare?runs=1%2C2");
  assert.equal(compareHrefForGroup(["1", "2", "3", "4"]), "/compare?runs=1%2C2%2C3%2C4");
});
