import { test } from "node:test";
import assert from "node:assert/strict";
import type { TokenRow } from "../api/client.ts";
import { renderSegments, tokenText } from "./segments.ts";

function token(pos: number, id: number, span: [number, number] | null, word: number | null): TokenRow {
  return {
    pos,
    id,
    piece: `raw${id}`,
    reveal_fwd: 0,
    reveal_group: null,
    reveal_unit: 0,
    conf: 0.5,
    rank: 0,
    forced: false,
    word_id_true: word,
    is_word_start_true: false,
    char_span: span,
  };
}

const OUTPUT = "abcdXYZ";
const tokens = [
  token(10, 1, [0, 2], 0), // "ab", revealed at fwd 0
  token(11, 2, [2, 4], 0), // "cd", same word as pos 10, revealed at fwd 2
  token(12, 3, [4, 5], 0), // "X", same word and same forward as pos 11
  token(13, 4, [5, 7], 1), // "YZ", another word, same forward
];
const reveals = new Map([
  [10, { fwd: 0, id: 1 }],
  [11, { fwd: 2, id: 2 }],
  [12, { fwd: 2, id: 3 }],
  [13, { fwd: 2, id: 4 }],
  [40, { fwd: 3, id: 30 }], // past the output: never rendered
]);

test("at the first forward only the first token is visible and fresh", () => {
  const segments = renderSegments({ tokens, reveals, fwd: 0, outputText: OUTPUT, idDisplay: {} });
  assert.deepEqual(segments, [
    { kind: "text", pos: 10, text: "ab", fresh: true },
    { kind: "mask", pos: 11 },
    { kind: "mask", pos: 12 },
    { kind: "mask", pos: 13 },
  ]);
});

test("pieces revealed together inside one word form one co-run; others stay separate", () => {
  const segments = renderSegments({ tokens, reveals, fwd: 2, outputText: OUTPUT, idDisplay: {} });
  assert.deepEqual(segments, [
    { kind: "text", pos: 10, text: "ab", fresh: false },
    {
      kind: "co-run",
      runId: 0,
      pieces: [
        { pos: 11, text: "cd", fresh: true },
        { pos: 12, text: "X", fresh: true },
      ],
    },
    { kind: "text", pos: 13, text: "YZ", fresh: true },
  ]);
});

test("tokens past the output are ignored even when the steps reveal them", () => {
  const segments = renderSegments({ tokens, reveals, fwd: 3, outputText: OUTPUT, idDisplay: {} });
  assert.equal(segments.length, 3);
});

test("a token without a word id is never grouped", () => {
  const loose = [token(10, 1, [0, 2], null), token(11, 2, [2, 4], null)];
  const both = new Map([
    [10, { fwd: 0, id: 1 }],
    [11, { fwd: 0, id: 2 }],
  ]);
  const segments = renderSegments({ tokens: loose, reveals: both, fwd: 0, outputText: OUTPUT, idDisplay: {} });
  assert.deepEqual(
    segments.map((segment) => segment.kind),
    ["text", "text"],
  );
});

test("a token without a char span shows the display text of its id, never the raw piece", () => {
  assert.equal(tokenText(token(10, 4, null, null), { outputText: OUTPUT, idDisplay: { "4": "!" } }), "!");
  assert.equal(tokenText(token(10, 4, null, null), { outputText: OUTPUT, idDisplay: {} }), "");
});
