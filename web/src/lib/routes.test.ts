import { test } from "node:test";
import assert from "node:assert/strict";
import {
  agentSessionHref,
  chatConversationHref,
  chatRequestHref,
  personaReplayHref,
  personaSessionHref,
  benchmarkHref,
  benchmarkPromptHref,
  compareHref,
  compareHrefForGroup,
  decodeSegment,
  runHref,
} from "./routes.ts";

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

test("compareHref without a sample has no sample param", () => {
  assert.equal(compareHref(["a", "b"]), "/compare?runs=a%2Cb");
});

test("compareHref with a sample", () => {
  assert.equal(compareHref(["a", "b"], "mgsm-es-0171"), "/compare?runs=a%2Cb&sample=mgsm-es-0171");
});

test("the group compare link needs two to four runs", () => {
  assert.equal(compareHrefForGroup(["only"]), null);
  assert.equal(compareHrefForGroup(["1", "2", "3", "4", "5"]), null);
  assert.equal(compareHrefForGroup(["1", "2"]), "/compare?runs=1%2C2");
  assert.equal(compareHrefForGroup(["1", "2", "3", "4"]), "/compare?runs=1%2C2%2C3%2C4");
});

test("benchmark links encode the experiment, the rate and the sample id", () => {
  assert.equal(benchmarkHref("h001-smoke"), "/benchmarks/h001-smoke");
  assert.equal(benchmarkHref("a#b", "dup_rate"), "/benchmarks/a%23b?rate=dup_rate");
  assert.equal(benchmarkPromptHref("h001-smoke", "es-hw 1"), "/benchmarks/h001-smoke/prompts/es-hw%201");
});

test("session and chat hrefs", () => {
  assert.equal(agentSessionHref("2026-eval/cp4 x"), "/agents/2026-eval/cp4%20x");
  assert.equal(personaSessionHref("2026 1"), "/personas/2026%201");
  assert.equal(chatRequestHref("a b"), "/chat/requests/a%20b");
  assert.equal(chatConversationHref("c1"), "/chat/c1");
});

test("personaReplayHref encodes both segments", () => {
  assert.equal(personaReplayHref("2026 1", "es/x"), "/personas/2026%201/es%2Fx");
});
