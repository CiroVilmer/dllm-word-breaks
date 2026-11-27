import assert from "node:assert/strict";
import { test } from "node:test";
import { initialLive, liveReduce, liveSegments, replayEvents, type LiveEvent } from "./live.ts";

const START: LiveEvent = { type: "start", live: true, prompt_len: 10, max_new_tokens: 4 };

function step(n: number, positions: number[], display: string[], special?: boolean[]): LiveEvent {
  return {
    type: "step",
    step: n,
    positions,
    tokens: positions.map((p) => p * 7),
    display,
    special: special ?? display.map(() => false),
  };
}

function run(events: LiveEvent[]) {
  return events.reduce(liveReduce, initialLive());
}

test("start lays out max_new_tokens masked slots after the prompt", () => {
  const state = run([START]);
  assert.equal(state.phase, "live");
  assert.deepEqual(state.slots, [null, null, null, null]);
  assert.deepEqual(
    liveSegments(state).map((s) => s.kind),
    ["mask", "mask", "mask", "mask"],
  );
});

test("a step fills its absolute positions and marks them fresh until the next step", () => {
  let state = run([START, step(0, [11, 13], ["la", " casa"])]);
  assert.deepEqual(
    liveSegments(state),
    [
      { kind: "mask", pos: 10 },
      { kind: "text", pos: 11, text: "la", fresh: true },
      { kind: "mask", pos: 12 },
      { kind: "text", pos: 13, text: " casa", fresh: true },
    ],
  );
  state = liveReduce(state, step(1, [10], ["Hola"]));
  const segs = liveSegments(state);
  assert.deepEqual(segs[0], { kind: "text", pos: 10, text: "Hola", fresh: true });
  assert.deepEqual(segs[1], { kind: "text", pos: 11, text: "la", fresh: false });
  assert.equal(state.steps, 2);
});

test("special tokens render as pills", () => {
  const state = run([START, step(0, [12], ["<|im_end|>"], [true])]);
  assert.deepEqual(liveSegments(state)[2], {
    kind: "special",
    pos: 12,
    text: "<|im_end|>",
    fresh: true,
  });
});

test("done trims the canvas to the tokens the reply used", () => {
  const state = run([
    START,
    step(0, [10, 11], ["a", "b"]),
    { type: "done", text: "ab", n_tokens: 2 },
  ]);
  assert.equal(state.phase, "done");
  assert.equal(liveSegments(state).length, 2);
});

test("an error keeps what was revealed and records the detail", () => {
  const state = run([START, step(0, [10], ["a"]), { type: "error", detail: "boom" }]);
  assert.equal(state.phase, "error");
  assert.equal(state.error, "boom");
  assert.equal(liveSegments(state)[0].kind, "text");
});

test("a replayed stream (start without live) is not drawn live", () => {
  const state = run([{ type: "start", prompt_len: 10, n_tokens: 3 }]);
  assert.equal(state.phase, "replay");
  assert.deepEqual(liveSegments(state), []);
});

test("positions outside the canvas are ignored", () => {
  const state = run([START, step(0, [3, 99], ["x", "y"])]);
  assert.deepEqual(state.slots, [null, null, null, null]);
});

test("a stored reply replays as start, its revealing steps in order, then done", () => {
  const bundle = {
    manifest: { model: { stop_ids: [9] } },
    result: {
      prompt_ids: [1, 2],
      output_ids: [5, 6, 9],
      output_text: "ab",
      id_display: { "5": "a", "6": "b", "9": "<|im_end|>" },
    },
    steps: [
      { fwd: 0, chosen: [], tok: [] },
      { fwd: 1, chosen: [3], tok: [6] },
      { fwd: 2, chosen: [2, 4], tok: [5, 9] },
    ],
  } as unknown as Parameters<typeof replayEvents>[0];
  const events = replayEvents(bundle);
  assert.deepEqual(events.map((e) => e.type), ["start", "step", "step", "done"]);
  const state = events.reduce(liveReduce, initialLive());
  assert.deepEqual(liveSegments(state), [
    { kind: "text", pos: 2, text: "a", fresh: true },
    { kind: "text", pos: 3, text: "b", fresh: false },
    { kind: "special", pos: 4, text: "<|im_end|>", fresh: true },
  ]);
});
