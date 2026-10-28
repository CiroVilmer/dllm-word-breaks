import { test } from "node:test";
import assert from "node:assert/strict";
import { AR_LABEL, isAutoregressive, markedText, modelParadigms, paradigmLabel } from "./label.ts";

test("ar_label_in_viewer: autoregressive gives AR, any other paradigm gives no mark", () => {
  assert.equal(paradigmLabel("autoregressive"), "AR");
  assert.equal(AR_LABEL, "AR");
  for (const other of ["full-diffusion", "block-diffusion", "", null, undefined]) {
    assert.equal(paradigmLabel(other), null);
    assert.equal(isAutoregressive(other), false);
  }
});

test("modelParadigms maps each model of the cells to its paradigm, keeping a known one", () => {
  const map = modelParadigms([
    { model: "dllm", paradigm: "full-diffusion" },
    { model: "ar", paradigm: null },
    { model: "ar", paradigm: "autoregressive" },
    { model: "unlisted" },
  ]);
  assert.equal(map.get("dllm"), "full-diffusion");
  assert.equal(map.get("ar"), "autoregressive");
  assert.equal(map.get("unlisted"), null);
  assert.equal(map.get("absent"), undefined);
});

test("markedText adds the AR mark after the text of an AR model and nothing else", () => {
  assert.equal(markedText("qwen3-0.6b-ar", "autoregressive"), "qwen3-0.6b-ar · AR");
  for (const other of ["full-diffusion", null, undefined]) {
    assert.equal(markedText("qwen3-0.6b-mdlm", other), "qwen3-0.6b-mdlm");
  }
});
