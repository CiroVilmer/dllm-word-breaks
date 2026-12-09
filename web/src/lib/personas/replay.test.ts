import assert from "node:assert/strict";
import { test } from "node:test";
import { buildTurns, endMark, neighbors, truncated, type ThreadEvent } from "./replay.ts";

const record = (status: string, extra: Record<string, unknown> = {}) => ({
  request_id: "r1",
  status,
  submitted_at: 10,
  started_at: 12,
  finished_at: 16,
  batch_peers: ["r2", "r3"],
  error: status === "error" ? "CUDA out of memory" : null,
  ...extra,
});

const ev = (kind: string, data: Record<string, unknown>): ThreadEvent => ({ kind, data });

test("a persona message, its post and its reply make two turns with stats", () => {
  const turns = buildTurns(
    [
      ev("message", { persona: "p", text: "Hola" }),
      ev("posted", { persona: "p", request_id: "r1" }),
      ev("reply", { persona: "p", request_id: "r1", record: record("ok"), n_generated: 40, text: "Buenas" }),
    ],
    128,
  );
  assert.equal(turns.length, 2);
  assert.deepEqual(turns[0], { role: "persona", text: "Hola", index: null });
  const model = turns[1];
  assert.equal(model.role, "model");
  if (model.role !== "model") return;
  assert.equal(model.status, "ok");
  assert.equal(model.text, "Buenas");
  assert.deepEqual(model.stats, { queueS: 2, runS: 4, batchSize: 3, tokens: 40, tokPerS: 10 });
  assert.deepEqual(model.marks, []);
});

test("an error record is marked with its message", () => {
  const turns = buildTurns(
    [
      ev("message", { text: "Hola" }),
      ev("posted", { request_id: "r1" }),
      ev("reply", { request_id: "r1", record: record("error"), n_generated: null, text: null }),
    ],
    128,
  );
  const model = turns[1];
  assert.ok(model.role === "model");
  assert.equal(model.status, "error");
  assert.deepEqual(
    model.marks.map((m) => m.kind),
    ["error"],
  );
  assert.match(model.marks[0].label, /CUDA out of memory/);
});

test("a post with no reply is a missing turn", () => {
  const turns = buildTurns([ev("message", { text: "Hola" }), ev("posted", { request_id: "r9" })], 128);
  const model = turns[1];
  assert.ok(model.role === "model");
  assert.equal(model.status, "missing");
  assert.equal(model.requestId, "r9");
  assert.deepEqual(
    model.marks.map((m) => m.kind),
    ["missing"],
  );
});

test("hitting the token limit and an empty reply are marked", () => {
  const turns = buildTurns(
    [
      ev("message", { text: "Hola" }),
      ev("posted", { request_id: "r1" }),
      ev("reply", { request_id: "r1", record: record("ok"), n_generated: 128, text: "  " }),
    ],
    128,
  );
  const model = turns[1];
  assert.ok(model.role === "model");
  assert.deepEqual(
    model.marks.map((m) => m.kind),
    ["limit", "empty"],
  );
});

test("a message with no text (the persona ended) adds no turn", () => {
  const turns = buildTurns([ev("message", { text: null, end: true })], 128);
  assert.deepEqual(turns, []);
});

test("truncated: no stop token in the output", () => {
  const manifest = { model: { stop_ids: [9] } };
  assert.equal(truncated({ manifest, result: { output_ids: [1, 2, 3] } }), true);
  assert.equal(truncated({ manifest, result: { output_ids: [1, 9, 0] } }), false);
});

test("endMark: normal ends are not failures", () => {
  assert.equal(endMark("ended"), null);
  assert.equal(endMark("max_turns"), null);
  assert.equal(endMark(null), null);
  assert.equal(endMark("error")?.kind, "ended");
});

test("a persona turn keeps its event index, which keys its detector flags", () => {
  const turns = buildTurns([{ kind: "message", data: { text: "Hola" }, index: 7 }], 128);
  assert.deepEqual(turns[0], { role: "persona", text: "Hola", index: 7 });
});

test("neighbors gives the persona before and after, null at the ends or when unknown", () => {
  assert.deepEqual(neighbors(["a", "b", "c"], "b"), { prev: "a", next: "c" });
  assert.deepEqual(neighbors(["a", "b", "c"], "a"), { prev: null, next: "b" });
  assert.deepEqual(neighbors(["a", "b", "c"], "c"), { prev: "b", next: null });
  assert.deepEqual(neighbors(["a"], "x"), { prev: null, next: null });
});
