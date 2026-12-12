import { test } from "node:test";
import assert from "node:assert/strict";
import {
  describePlanner,
  describeRegime,
  describeSampling,
  ruleName,
  runLabelParts,
  runLabels,
  runTime,
  thresholdOf,
} from "./planner.ts";

test("the threshold of a threshold planner is its tau, and null for other planners", () => {
  assert.equal(thresholdOf({ tau: 0.9 }), 0.9);
  assert.equal(thresholdOf({ k: 2 }), null);
});

test("the regime line lists steps, block size and the canvas length", () => {
  assert.equal(
    describeRegime({ steps: 128, block_size: 32, max_new_tokens: 128 }),
    "128 pasos · bloques de 32 · 128 tokens máx.",
  );
  assert.equal(describeRegime({}), "régimen sin datos");
});

// The param shapes below are the ones found in real manifests (runs/*/manifest.json): the name
// is "<count rule> x <grouping rule>" and the params are those of the count rule.
test("a top-k planner shows k, a threshold planner shows tau with a decimal comma", () => {
  assert.equal(describePlanner("top-k x co-reveal", { k: 2 }), "top-k k=2");
  assert.equal(describePlanner("threshold x co-reveal", { tau: 0.3 }), "threshold τ = 0,3");
  assert.equal(describePlanner("threshold x co-reveal", { tau: 0.9 }), "threshold τ = 0,9");
});

test("threshold-prefix is shown as PARD, and as L2R when its tau is 1", () => {
  assert.equal(describePlanner("threshold-prefix x co-reveal", { tau: 0.9 }), "PARD τ = 0,9");
  assert.equal(describePlanner("threshold-prefix x co-reveal", { tau: 0.7 }), "PARD τ = 0,7");
  assert.equal(describePlanner("threshold-prefix x co-reveal", { tau: 1 }), "L2R (PARD τ = 1,0)");
  assert.equal(ruleName("threshold-prefix"), "PARD");
  assert.equal(ruleName("threshold"), "threshold");
});

test("a scheduled planner shows its steps and hides the schedule arrays", () => {
  const params = {
    steps: 128,
    n_masked: 128,
    schedule: [1, 1],
    block_size: 32,
    steps_per_block: 32,
    block_schedules: [[1, 1]],
  };
  assert.equal(describePlanner("top-k-schedule x co-reveal", params), "top-k-schedule 128 pasos");
});

test("the grouping rule is named only when it is not the default co-reveal", () => {
  assert.equal(
    describePlanner("threshold x one-per-word", { tau: 0.3 }),
    "threshold τ = 0,3 · one-per-word",
  );
  assert.equal(describePlanner("top-k x co-reveal", {}), "top-k");
});

test("unknown params print as key=value and a name without grouping is kept whole", () => {
  assert.equal(describePlanner("custom", { alpha: 0.5, flag: true }), "custom alpha=0,5 flag=true");
  assert.equal(describePlanner("factor x co-reveal", { factor: 1.5 }), "factor 1,5");
});

test("the run time is read from the run id", () => {
  assert.equal(runTime("20261020-235413-qwen3-0.6b-mdlm-topk-steps64"), "23:54:13");
  assert.equal(runTime("handmade"), null);
});

test("runs that share a label get their time; distinct labels stay clean", () => {
  const same = { planner_name: "top-k-schedule x co-reveal", planner_params: { steps: 64 } };
  const labels = runLabels([
    { run_id: "20261020-235413-a", ...same },
    { run_id: "20261020-235454-a", ...same },
    {
      run_id: "20261021-002425-b",
      planner_name: "top-k-schedule x co-reveal",
      planner_params: { steps: 128 },
    },
  ]);
  assert.deepEqual(labels, [
    "top-k-schedule 64 pasos · 23:54:13",
    "top-k-schedule 64 pasos · 23:54:54",
    "top-k-schedule 128 pasos",
  ]);
});

test("runs with the same label and the same second fall back to the run id", () => {
  const same = { planner_name: "top-k x co-reveal", planner_params: { k: 1 } };
  const labels = runLabels([
    { run_id: "20261020-235413-a", ...same },
    { run_id: "20261020-235413-b", ...same },
  ]);
  assert.deepEqual(labels, ["top-k k=1 · 20261020-235413-a", "top-k k=1 · 20261020-235413-b"]);
});

test("runLabels names the model when models differ", () => {
  const planner = { planner_name: "top-k x co-reveal", planner_params: { k: 1 } };
  const labels = runLabels([
    { run_id: "20261020-235413-a", model_key: "nemotron-labs-diffusion-3b", ...planner },
    { run_id: "20261020-235414-b", model_key: "nemotron-labs-diffusion-3b-ft-m2", ...planner },
  ]);
  assert.ok(labels[0].startsWith("nemotron-labs-diffusion-3b · "), labels[0]);
  assert.ok(labels[1].startsWith("nemotron-labs-diffusion-3b-ft-m2 · "), labels[1]);
  assert.notEqual(labels[0], labels[1]);
});

test("runLabels unchanged for one model", () => {
  const same = { planner_name: "top-k-schedule x co-reveal", planner_params: { steps: 64 }, model_key: "m" };
  const labels = runLabels([
    { run_id: "20261020-235413-a", ...same },
    { run_id: "20261020-235454-a", ...same },
    { ...same, run_id: "20261021-002425-b", planner_params: { steps: 128 } },
  ]);
  assert.deepEqual(labels, [
    "top-k-schedule 64 pasos · 23:54:13",
    "top-k-schedule 64 pasos · 23:54:54",
    "top-k-schedule 128 pasos",
  ]);
});

// Dream's planner params and regime keys as count.py and scripts/run.py write them.
test("Dream's schedule hides its eps; other rules still print an eps param", () => {
  assert.equal(
    describePlanner("top-k-schedule-dream x co-reveal", { steps: 128, n_masked: 128, eps: 0.001 }),
    "top-k-schedule-dream 128 pasos",
  );
  assert.equal(describePlanner("custom", { eps: 0.001 }), "custom eps=0,001");
});

test("the sampling line names temperature, truncating top-p, alg and top-k", () => {
  const regime = { steps: 128, alg: "entropy", top_k: 50, eps: 0.001 };
  assert.equal(
    describeSampling({ temperature: 0.1, top_p: 0.9 }, regime),
    "T 0,1 · top-p 0,9 · alg entropy · top-k 50",
  );
  assert.equal(
    describeSampling({ temperature: 0.2, top_p: 1 }, { alg: "topk_margin" }),
    "T 0,2 · alg topk_margin",
  );
});

test("a greedy run shows only its alg, and nothing when the regime names none", () => {
  assert.equal(
    describeSampling({ temperature: 0, top_p: 0.9 }, { alg: "entropy", top_k: 50 }),
    "alg entropy",
  );
  assert.equal(describeSampling({ temperature: 0, top_p: null }, { steps: 64 }), null);
  assert.equal(describeSampling(undefined, {}), null);
});

test("runLabelParts splits the model off when models differ, without repeating it", () => {
  const planner = { planner_name: "top-k x co-reveal", planner_params: { k: 1 } };
  const parts = runLabelParts([
    { run_id: "20261020-235413-a", model_key: "nemotron-labs-diffusion-3b", ...planner },
    { run_id: "20261020-235414-b", model_key: "nemotron-labs-diffusion-3b-ft-m2", ...planner },
  ]);
  assert.equal(parts[0].model, "nemotron-labs-diffusion-3b");
  assert.equal(parts[1].model, "nemotron-labs-diffusion-3b-ft-m2");
  assert.ok(!parts[1].label.includes("ft-m2"), parts[1].label);
  assert.equal(parts[1].label, describePlanner(planner.planner_name, planner.planner_params));
});

test("runLabelParts has no model line for one model and equals runLabels", () => {
  const runs = [
    { run_id: "20261020-235413-a", model_key: "m", planner_name: "top-k x co-reveal", planner_params: { k: 1 } },
    { run_id: "20261020-235414-b", model_key: "m", planner_name: "top-k x co-reveal", planner_params: { k: 2 } },
  ];
  const parts = runLabelParts(runs);
  assert.deepEqual(parts.map((part) => part.model), [null, null]);
  assert.deepEqual(parts.map((part) => part.label), runLabels(runs));
});
