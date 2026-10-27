import { test } from "node:test";
import assert from "node:assert/strict";
import { labelPlacement, layoutRows, wrapText } from "./chartLayout.ts";

test("labels go above, then below, then nowhere", () => {
  assert.deepEqual(labelPlacement([0, 10, 20, 30]), ["above", "below", null, null]);
  assert.deepEqual(labelPlacement([0, 60, 120]), ["above", "above", "above"]);
  assert.deepEqual(labelPlacement([]), []);
});

test("a label below frees the row when the next point is far enough", () => {
  assert.deepEqual(labelPlacement([0, 10, 60]), ["above", "below", "above"]);
});

test("wrapText breaks at spaces within the width", () => {
  assert.deepEqual(wrapText("aaa bbb ccc ddd", 7), ["aaa bbb", "ccc ddd"]);
  assert.deepEqual(wrapText("one", 10), ["one"]);
});

test("wrapText of an empty or blank text has no lines", () => {
  assert.deepEqual(wrapText("", 10), []);
  assert.deepEqual(wrapText("   ", 10), []);
});

test("wrapText breaks a word longer than the width instead of overflowing", () => {
  assert.deepEqual(wrapText("abcdefghij", 4), ["abcd", "efgh", "ij"]);
  assert.deepEqual(wrapText("ab abcdefghij", 4), ["ab", "abcd", "efgh", "ij"]);
  assert.ok(wrapText("x".repeat(200), 88).every((line) => line.length <= 88));
});

test("layoutRows: point rows keep the row height, text rows grow with their lines", () => {
  const rows = [
    { id: "a", text: null },
    { id: "b", text: "one two three four" },
    { id: "c", text: "" },
    { id: "d", text: null },
  ];
  const opts = { head: 30, row: 38, line: 14, wrap: 9 };
  const { layout, height } = layoutRows(rows, (r) => r.text, opts);
  assert.deepEqual(layout.map((l) => l.top), [30, 68, 68 + layout[1].height, 68 + layout[1].height + 38]);
  assert.deepEqual(layout[1].lines, ["one two", "three", "four"]);
  assert.equal(layout[1].height, Math.max(38, 12 + 3 * 14 + 6));
  assert.equal(layout[2].height, 38);
  assert.equal(height, layout[3].top + 38 + 8);
});
