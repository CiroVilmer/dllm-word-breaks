import assert from "node:assert/strict";
import { test } from "node:test";

import type { Scenario, WalkStep, Walkthrough } from "../api/client.ts";
import {
  activeGraph,
  chatKind,
  generationId,
  initialState,
  needsFetch,
  jumpTo,
  next,
  prev,
  standOrder,
  stepDelayMs,
  usedNodes,
} from "./player.ts";

function step(i: number, over: Partial<WalkStep> = {}): WalkStep {
  return {
    actor: "agent",
    concepts: [],
    count: 1,
    edge: null,
    generation: false,
    index: i,
    label_es: `paso ${i}`,
    node: "agent",
    ok: true,
    request_id: null,
    source_index: i,
    text: null,
    truncated: false,
    ...over,
  };
}

function scenario(id: Scenario["id"], n: number, stand = true): Scenario {
  return {
    blurb_es: "",
    id,
    missing: null,
    pill_es: id,
    source: { href: null, kind: id, models: [], note_es: null, recorded_at: null, session_id: null },
    stand,
    steps: Array.from({ length: n }, (_, i) => step(i)),
    title_es: id,
  };
}

function wt(scenarios: Scenario[]): Walkthrough {
  return { concepts: [], scenarios };
}

const W = wt([scenario("agent", 3), scenario("personas", 0), scenario("mcp", 2)]);

test("initialState starts at the first scenario with steps", () => {
  const w = wt([scenario("agent", 0), scenario("personas", 2)]);
  const s = initialState(w, { stand: false });
  assert.equal(s.scenario, "personas");
  assert.equal(s.step, 0);
  assert.equal(s.playing, false);
});

test("next at the last step without stand stops", () => {
  const s = next({ scenario: "agent", step: 2, playing: true, speed: 1, stand: false }, W);
  assert.equal(s.playing, false);
  assert.equal(s.step, 2);
  assert.equal(s.scenario, "agent");
});

test("next at the last step with stand moves to the next standOrder scenario", () => {
  const s = next({ scenario: "agent", step: 2, playing: true, speed: 1, stand: true }, W);
  assert.equal(s.scenario, "mcp");
  assert.equal(s.step, 0);
  assert.equal(s.playing, true);
});

test("next at the last step of the last stand scenario wraps to the first", () => {
  const s = next({ scenario: "mcp", step: 1, playing: true, speed: 1, stand: true }, W);
  assert.equal(s.scenario, "agent");
  assert.equal(s.step, 0);
  assert.equal(s.playing, true);
});

test("next inside a scenario advances one step", () => {
  const s = next({ scenario: "agent", step: 0, playing: true, speed: 1, stand: false }, W);
  assert.equal(s.step, 1);
});

test("standOrder skips stand:false and empty scenarios", () => {
  const w = wt([scenario("agent", 2, false), scenario("personas", 0), scenario("mcp", 1)]);
  assert.deepEqual(standOrder(w), ["mcp"]);
});

test("no playable scenario: standOrder empty, next with stand stops", () => {
  const w = wt([scenario("agent", 0), scenario("mcp", 0)]);
  assert.deepEqual(standOrder(w), []);
  const s = next({ scenario: "agent", step: 0, playing: true, speed: 1, stand: true }, w);
  assert.equal(s.playing, false);
  assert.equal(s.scenario, "agent");
});

test("prev stops at step 0", () => {
  const s = prev({ scenario: "agent", step: 0, playing: false, speed: 1, stand: false }, W);
  assert.equal(s.step, 0);
  const t = prev({ scenario: "agent", step: 2, playing: false, speed: 1, stand: false }, W);
  assert.equal(t.step, 1);
});

test("jumpTo clamps the step", () => {
  const base = { scenario: "mcp", step: 0, playing: false, speed: 1, stand: false } as const;
  assert.equal(jumpTo(base, "agent", 99, W).step, 2);
  assert.equal(jumpTo(base, "agent", -4, W).step, 0);
  assert.equal(jumpTo(base, "agent", 99, W).step, 2);
});

test("stepDelayMs formula, reduced and cap", () => {
  const o = { speed: 1, revealMs: 0, reduced: false };
  assert.equal(stepDelayMs(step(0), o), 1600);
  assert.equal(stepDelayMs(step(0, { text: "x".repeat(100) }), o), 2700);
  assert.equal(stepDelayMs(step(0), { ...o, revealMs: 3000 }), 3600);
  assert.equal(stepDelayMs(step(0), { ...o, revealMs: 3000, reduced: true }), 1600);
  assert.equal(stepDelayMs(step(0, { text: "x".repeat(5000) }), o), 12000);
  assert.equal(stepDelayMs(step(0, { text: "x".repeat(5000) }), { ...o, speed: 4 }), 3000);
  assert.equal(stepDelayMs(step(0), { ...o, speed: 4 }), 400);
});

test("activeGraph returns both endpoints for an edge step", () => {
  const g = activeGraph(step(0, { node: "agent", edge: ["agent", "mcp_server"] }));
  assert.deepEqual(g.edge, ["agent", "mcp_server"]);
  assert.deepEqual([...g.nodes].sort(), ["agent", "mcp_server"]);
  const h = activeGraph(step(0, { node: "dllm" }));
  assert.equal(h.edge, null);
  assert.deepEqual(h.nodes, ["dllm"]);
});

test("usedNodes lists each node and edge endpoint once", () => {
  const s = scenario("agent", 0);
  s.steps = [
    step(0, { node: "agent" }),
    step(1, { node: "tools", edge: ["agent", "tools"] }),
    step(2, { node: "tools" }),
  ];
  assert.deepEqual(usedNodes(s), ["agent", "tools"]);
});

test("initialState in stand mode starts at the first stand scenario", () => {
  const w = wt([scenario("agent", 3, false), scenario("personas", 2), scenario("mcp", 2)]);
  assert.equal(initialState(w, { stand: true }).scenario, "personas");
  assert.equal(initialState(w, { stand: false }).scenario, "agent");
  // An explicit scenario still wins; no stand scenario falls back to the first with steps.
  assert.equal(initialState(w, { stand: true, scenario: "mcp" }).scenario, "mcp");
  const none = wt([scenario("agent", 0), scenario("personas", 2, false)]);
  assert.equal(initialState(none, { stand: true }).scenario, "personas");
});

test("generationId only for steps flagged as generation", () => {
  assert.equal(generationId(step(0, { node: "dllm", request_id: "r1" })), null);
  assert.equal(generationId(step(0, { node: "dllm", request_id: "r1", generation: true })), "r1");
  assert.equal(generationId(step(0, { generation: true })), null);
  assert.equal(generationId(null), null);
});

test("chatKind draws the model bubble only for generations", () => {
  const queue = step(0, { actor: "chat_server", node: "dllm", edge: ["chat_server", "dllm"], request_id: "r" });
  assert.equal(chatKind(queue), "tool");
  const reply = step(1, { actor: "dllm", node: "persona", edge: ["dllm", "persona"], generation: true, request_id: "r" });
  assert.equal(chatKind(reply), "model");
  assert.equal(chatKind(step(2, { actor: "persona", node: "chat_server" })), "user");
  assert.equal(chatKind(step(3, { actor: "tools", node: "human" })), "user");
  assert.equal(chatKind(step(4, { actor: "claude", node: "claude" })), "agent");
  assert.equal(chatKind(step(5, { actor: "tools", node: "agent" })), "tool");
});

test("needsFetch retries a failed bundle only after the retry delay", () => {
  assert.equal(needsFetch(undefined, 1000, 30000), true);
  assert.equal(needsFetch({ failedAt: 1000 }, 20000, 30000), false);
  assert.equal(needsFetch({ failedAt: 1000 }, 31000, 30000), true);
  assert.equal(needsFetch({ steps: [] } as never, 99999999, 30000), false);
});
