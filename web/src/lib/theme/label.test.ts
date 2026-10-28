import { test } from "node:test";
import assert from "node:assert/strict";
import { AR_LABEL, isAutoregressive, paradigmLabel } from "./label.ts";

test("ar_label_in_viewer: autoregressive gives AR, any other paradigm gives no mark", () => {
  assert.equal(paradigmLabel("autoregressive"), "AR");
  assert.equal(AR_LABEL, "AR");
  for (const other of ["full-diffusion", "block-diffusion", "", null, undefined]) {
    assert.equal(paradigmLabel(other), null);
    assert.equal(isAutoregressive(other), false);
  }
});
