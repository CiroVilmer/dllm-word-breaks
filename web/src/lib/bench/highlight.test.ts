import { test } from "node:test";
import assert from "node:assert/strict";
import type { PromptWord } from "../api/client.ts";
import { flagLabel, segmentText, type FlaggedSpan, type TextSpan } from "./highlight.ts";

function word(start: number, end: number, fields: Partial<PromptWord> = {}): PromptWord {
  return {
    char_start: start,
    char_end: end,
    word: "",
    oov: false,
    dup: false,
    co_revealed: false,
    pair_co_revealed: null,
    excluded: false,
    min_conf: null,
    pieces: 2,
    ...fields,
  };
}

/** [flag, text] of every span. */
const shape = (spans: TextSpan[]) => spans.map((span) => [span.flag, span.text]);

/** Spans must tile the text exactly. */
function assertTiles(text: string, spans: TextSpan[]) {
  assert.equal(spans.map((span) => span.text).join(""), text);
  let cursor = 0;
  for (const span of spans) {
    assert.equal(span.start, cursor);
    assert.ok(span.end > span.start);
    cursor = span.end;
  }
  assert.equal(cursor, Array.from(text).length);
}

test("empty text and no words give no spans", () => {
  assert.deepEqual(segmentText("", []), { spans: [], counts: { oov: 0, dup: 0, both: 0 }, skipped: 0 });
  assert.deepEqual(segmentText("", null).spans, []);
});

test("null words leave the whole text plain", () => {
  const { spans } = segmentText("hola mundo", null);
  assert.deepEqual(shape(spans), [[null, "hola mundo"]]);
});

test("oov, dup and both are told apart and carry the co-reveal flags", () => {
  const text = "uno dos tres cuatro";
  const { spans, counts } = segmentText(text, [
    word(0, 3, { oov: true, co_revealed: true }),
    word(4, 7, { dup: true, co_revealed: false, pair_co_revealed: true }),
    word(8, 12, { oov: true, dup: true, co_revealed: null }),
    word(13, 19),
  ]);
  assertTiles(text, spans);
  assert.deepEqual(shape(spans), [
    ["oov", "uno"],
    [null, " "],
    ["dup", "dos"],
    [null, " "],
    ["both", "tres"],
    [null, " cuatro"],
  ]);
  const flagged = spans.filter((span): span is FlaggedSpan => span.flag !== null);
  assert.deepEqual(
    flagged.map((span) => [span.coRevealed, span.pairCoRevealed, span.wordIndex]),
    [
      [true, null, 0],
      [false, true, 1],
      [null, null, 2],
    ],
  );
  assert.deepEqual(counts, { oov: 1, dup: 1, both: 1 });
});

test("excluded words and words with null flags are not highlighted", () => {
  const { spans, skipped } = segmentText("abc def", [
    word(0, 3, { oov: true, excluded: true }),
    word(4, 7, { oov: null, dup: null }),
  ]);
  assert.deepEqual(shape(spans), [[null, "abc def"]]);
  assert.equal(skipped, 0);
});

test("adjacent flagged words stay separate spans", () => {
  const { spans } = segmentText("abcdef", [word(0, 3, { oov: true }), word(3, 6, { dup: true })]);
  assert.deepEqual(shape(spans), [
    ["oov", "abc"],
    ["dup", "def"],
  ]);
});

test("an overlapping word is clipped past the earlier one; one inside it is skipped", () => {
  const text = "abcdefghij";
  const { spans, skipped } = segmentText(text, [
    word(4, 8, { dup: true }),
    word(0, 6, { oov: true }),
    word(1, 3, { dup: true }),
  ]);
  assertTiles(text, spans);
  assert.deepEqual(shape(spans), [
    ["oov", "abcdef"],
    ["dup", "gh"],
    [null, "ij"],
  ]);
  assert.equal((spans[1] as FlaggedSpan).clipped, true);
  assert.equal((spans[0] as FlaggedSpan).clipped, false);
  assert.equal(skipped, 1);
});

test("identical offsets keep the first row and skip the repeat", () => {
  const { spans, skipped } = segmentText("abc", [word(0, 3, { oov: true }), word(0, 3, { dup: true })]);
  assert.deepEqual(shape(spans), [["oov", "abc"]]);
  assert.equal(skipped, 1);
});

test("out-of-range offsets are clamped, and empty or reversed ones are skipped", () => {
  const text = "hola";
  const { spans, skipped } = segmentText(text, [
    word(-5, 2, { oov: true }),
    word(3, 99, { dup: true }),
    word(10, 12, { oov: true }),
    word(2, 2, { oov: true }),
    word(3, 1, { oov: true }),
    word(Number.NaN, 2, { oov: true }),
  ]);
  assertTiles(text, spans);
  assert.deepEqual(shape(spans), [
    ["oov", "ho"],
    [null, "l"],
    ["dup", "a"],
  ]);
  assert.equal(skipped, 4);
});

test("offsets count code points, so an emoji does not shift later words", () => {
  const text = "😀 hola señor";
  // Python: text.index("hola") == 2, "señor" spans 7..12.
  const { spans } = segmentText(text, [word(2, 6, { oov: true }), word(7, 12, { dup: true })]);
  assertTiles(text, spans);
  assert.deepEqual(shape(spans), [
    [null, "😀 "],
    ["oov", "hola"],
    [null, " "],
    ["dup", "señor"],
  ]);
});

test("flag labels are Spanish and name the co-reveal state", () => {
  assert.equal(flagLabel({ flag: "oov", coRevealed: true }), "Palabra fuera de vocabulario, co-revelada");
  assert.equal(flagLabel({ flag: "dup", coRevealed: false }), "Palabra duplicada, no co-revelada");
  assert.equal(
    flagLabel({ flag: "both", coRevealed: null }),
    "Palabra fuera de vocabulario y duplicada, co-revelado desconocido",
  );
});
