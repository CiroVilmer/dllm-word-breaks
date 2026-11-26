/** Chat form helpers (phase 2): the decode settings a turn posts, and a request's state while the
 * page waits. The server validates again (`serving.types.validate_settings`); these checks only
 * show the first problems before posting. */

import type { components } from "@/lib/api/schema";

export type SettingsBody = components["schemas"]["SettingsBody"];
export type Planner = SettingsBody["planner"];

export type SettingsForm = {
  planner: Planner;
  tau: number | null;
  k: number | null;
  grouping: string;
  maxNewTokens: number;
  seed: number;
};

const THRESHOLD_PLANNERS: readonly Planner[] = ["threshold", "threshold-prefix"];

export function settingsFromForm(form: SettingsForm): SettingsBody | { error: string } {
  if (!Number.isInteger(form.maxNewTokens) || form.maxNewTokens < 1) {
    return { error: "max_new_tokens tiene que ser un entero mayor que 0" };
  }
  if (!Number.isInteger(form.seed)) return { error: "la semilla tiene que ser un entero" };
  const threshold = THRESHOLD_PLANNERS.includes(form.planner);
  if (threshold && (form.tau === null || !Number.isFinite(form.tau))) {
    return { error: `el planner ${form.planner} necesita tau` };
  }
  if (form.planner === "topk" && (form.k === null || !Number.isInteger(form.k) || form.k < 1)) {
    return { error: "el planner topk necesita k (un entero mayor que 0)" };
  }
  return {
    planner: form.planner,
    tau: threshold ? form.tau : null,
    k: form.planner === "topk" ? form.k : null,
    grouping: form.grouping,
    max_new_tokens: form.maxNewTokens,
    seed: form.seed,
  };
}

export type RequestState = "queued-or-running" | "ok" | "error";

export function requestState(record: "pending" | { status: string }): RequestState {
  if (record === "pending") return "queued-or-running";
  return record.status === "ok" ? "ok" : "error";
}
