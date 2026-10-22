import { test } from "node:test";
import assert from "node:assert/strict";
import { decodeSegment } from "./routes.ts";

test("a dynamic segment is percent-decoded once", () => {
  assert.equal(decodeSegment("20261021-test%23run%401"), "20261021-test#run@1");
  assert.equal(decodeSegment("s0"), "s0");
});

test("a malformed segment is returned as it came", () => {
  assert.equal(decodeSegment("100%"), "100%");
});
