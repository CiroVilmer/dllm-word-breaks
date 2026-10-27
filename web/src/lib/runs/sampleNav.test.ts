import { test } from "node:test";
import assert from "node:assert/strict";
import { sampleCommitTarget, sampleKeyDirection, sampleNav } from "./sampleNav.ts";

test("a one-sample run has no selector", () => {
  assert.equal(sampleNav(["s0"], "s0"), null);
  assert.equal(sampleNav([], "s0"), null);
  assert.equal(sampleNav(null, "s0"), null);
  assert.equal(sampleNav(["s0", "s0"], "s0"), null);
});

test("neighbours follow the served order, not a re-sort", () => {
  const ids = ["es-hw-001", "es-hw-015", "es-hw-008"];
  assert.deepEqual(sampleNav(ids, "es-hw-015"), {
    options: ids,
    index: 1,
    prev: "es-hw-001",
    next: "es-hw-008",
  });
});

test("the first and the last sample have one neighbour each", () => {
  const ids = ["a", "b", "c"];
  const first = sampleNav(ids, "a");
  assert.equal(first?.prev, null);
  assert.equal(first?.next, "b");
  const last = sampleNav(ids, "c");
  assert.equal(last?.prev, "b");
  assert.equal(last?.next, null);
  assert.equal(last?.index, 2);
});

test("a current id missing from the list is listed first, not dropped", () => {
  assert.deepEqual(sampleNav(["a", "b"], "z"), { options: ["z", "a", "b"], index: 0, prev: null, next: "a" });
  // One other sample plus the page's own: still a choice.
  assert.deepEqual(sampleNav(["a"], "z")?.options, ["z", "a"]);
});

test("selector keys are plain letters and never the timeline's keys", () => {
  const plain = { altKey: false, ctrlKey: false, metaKey: false };
  assert.equal(sampleKeyDirection({ key: "p", ...plain }), "prev");
  assert.equal(sampleKeyDirection({ key: "N", ...plain }), "next");
  for (const key of ["ArrowLeft", "ArrowRight", "Home", "End", " ", "[", "]"]) {
    assert.equal(sampleKeyDirection({ key, ...plain }), null, key);
  }
  assert.equal(sampleKeyDirection({ key: "n", ...plain, ctrlKey: true }), null);
  assert.equal(sampleKeyDirection({ key: "p", ...plain, altKey: true }), null);
});

test("the dropdown commits only a different sample the run lists", () => {
  const options = ["a", "b", "c"];
  assert.equal(sampleCommitTarget("c", options, "a"), "c");
  assert.equal(sampleCommitTarget("a", options, "a"), null, "the current sample is not a navigation");
  assert.equal(sampleCommitTarget("zzz", options, "a"), null, "an id outside the list is ignored");
  assert.equal(sampleCommitTarget(null, options, "a"), null);
});
