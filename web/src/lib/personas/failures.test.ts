import assert from "node:assert/strict";
import { test } from "node:test";
import {
  flaggedReplies,
  forPersona,
  personaMarks,
  personaRanges,
  replyHighlight,
  replyMarks,
  segments,
  summarize,
} from "./failures.ts";

const failures = {
  note: "detectores automáticos, sin revisión humana",
  replies: {
    r1: {
      persona: "es-a",
      flags: [
        { kind: "limit", label: "Cortada en el límite de tokens" },
        {
          kind: "broken_word",
          label: "Palabras rotas o repetidas (1): «dos»",
          words: [{ word: "dos", context: "la ecuación dos dos soluciones", subtype: "duplicate" }],
        },
      ],
    },
    r2: { persona: "es-a", flags: [] },
    r3: { persona: "en-b", flags: [{ kind: "loop", label: "Bucle" }] },
  },
  persona_messages: { "7": { persona: "es-a", flags: [{ kind: "persona_echo", label: "copia 50" }] } },
  counts: {
    replies: 3,
    scored: 3,
    flagged: 2,
    by_kind: { loop: 1, broken_word: 1, limit: 1 },
    by_lang: { es: { replies: 2, flagged: 1, by_kind: { limit: 1, broken_word: 1 } } },
  },
  persona_counts: { messages: 4, flagged: 1, by_kind: { persona_echo: 1 } },
};

test("reply marks skip limit and explain each broken word", () => {
  const marks = replyMarks(failures, "r1");
  assert.equal(marks.length, 1);
  assert.equal(marks[0].flag, "broken_word");
  assert.deepEqual(marks[0].detail, ["«dos» (repetida): la ecuación dos dos soluciones"]);
  assert.deepEqual(replyMarks(failures, "r2"), []);
  assert.deepEqual(replyMarks(failures, "nope"), []);
  assert.deepEqual(replyMarks(null, "r1"), []);
  assert.deepEqual(replyMarks(failures, null), []);
});

test("persona marks are keyed by the event index", () => {
  assert.equal(personaMarks(failures, 7)[0].flag, "persona_echo");
  assert.deepEqual(personaMarks(failures, 6), []);
  assert.deepEqual(personaMarks(failures, null), []);
});

test("summary orders kinds and names them in Spanish", () => {
  const s = summarize(failures);
  assert.ok(s);
  assert.equal(s.flagged, 2);
  assert.deepEqual(
    s.byKind.map((k) => k.kind),
    ["limit", "broken_word", "loop"],
  );
  assert.equal(s.byKind[0].name, "cortada en el límite de tokens");
  assert.equal(s.byLang[0].lang, "es");
  assert.equal(s.personaFlagged, 1);
  assert.equal(summarize(null), null);
  assert.equal(summarize({ replies: {} }), null);
});

test("flagged replies are counted per persona", () => {
  assert.equal(flaggedReplies(failures, "es-a"), 1);
  assert.equal(flaggedReplies(failures, "en-b"), 1);
  assert.equal(flaggedReplies(failures, "zz"), 0);
});

test("forPersona keeps only that persona's replies and messages", () => {
  const only = forPersona(failures, "en-b") as { replies: Record<string, unknown>; persona_messages: Record<string, unknown> };
  assert.deepEqual(Object.keys(only.replies), ["r3"]);
  assert.deepEqual(only.persona_messages, {});
  assert.equal(forPersona(null, "x"), null);
});

test("segments cut the text at every range and stack overlaps", () => {
  const text = "la ecuación dos dos soluciones";
  const segs = segments(text, [
    { start: 16, end: 19, kind: "broken_word", label: "Palabra repetida" },
    { start: 12, end: 30, kind: "loop", label: "bucle" },
    { start: 100, end: 120, kind: "loop", label: "fuera" },
  ]);
  assert.equal(segs.map((s) => s.text).join(""), text);
  assert.deepEqual(
    segs.map((s) => [s.text, s.kinds]),
    [
      ["la ecuación ", []],
      ["dos ", ["loop"]],
      ["dos", ["broken_word", "loop"]],
      [" soluciones", ["loop"]],
    ],
  );
  assert.deepEqual(segments("abc", []), [{ text: "abc", kinds: [], labels: [] }]);
});

test("reply highlight reads the stored text, word and span positions", () => {
  const f = {
    replies: {
      r1: {
        text: "la ecuación dos dos",
        flags: [
          { kind: "limit", label: "cortada" },
          { kind: "broken_word", label: "x", words: [{ word: "dos", subtype: "duplicate", start: 16, end: 19 }] },
          { kind: "wrong_language", label: "y", spans: [[0, 2]] },
        ],
      },
      r2: { flags: [] },
    },
    persona_messages: { "3": { flags: [{ kind: "persona_echo", label: "z", spans: [[4, 9]] }] } },
  };
  const h = replyHighlight(f, "r1");
  assert.ok(h);
  assert.equal(h.cut, true);
  assert.deepEqual(
    h.ranges.map((r) => [r.start, r.end, r.kind, r.label]),
    [
      [16, 19, "broken_word", "Palabra repetida"],
      [0, 2, "wrong_language", "líneas en otro idioma"],
    ],
  );
  assert.equal(replyHighlight(f, "r2"), null);
  assert.equal(replyHighlight(null, "r1"), null);
  assert.deepEqual(personaRanges(f, 3).map((r) => [r.start, r.end, r.kind]), [[4, 9, "persona_echo"]]);
  assert.deepEqual(personaRanges(f, 4), []);
});
