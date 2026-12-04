import assert from "node:assert/strict";
import { test } from "node:test";
import { flaggedReplies, forPersona, personaMarks, replyMarks, summarize } from "./failures.ts";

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
