/** Chat form helpers (phase 2): the decode settings a turn posts, and a request's state while the
 * page waits. The server validates again (`serving.types.validate_settings`); these checks only
 * show the first problems before posting. */

import type { components } from "@/lib/api/schema";

export type SettingsBody = components["schemas"]["SettingsBody"];
export type Planner = SettingsBody["planner"];

/** The form keeps what the user typed (strings): parsing on every keystroke would eat a half-typed
 * "0." in a controlled input. `settingsFromForm` parses at submit. */
export type SettingsForm = {
  planner: Planner;
  tau: string;
  k: string;
  grouping: string;
  maxNewTokens: string;
  seed: string;
};

/** A number from a field, or null when empty; NaN when it is not a number (a decimal comma is
 * accepted, as typed in Spanish). */
function parseNumber(text: string): number | null {
  const trimmed = text.trim().replace(",", ".");
  if (trimmed === "") return null;
  return Number(trimmed);
}

const THRESHOLD_PLANNERS: readonly Planner[] = ["threshold", "threshold-prefix"];

export function settingsFromForm(form: SettingsForm): SettingsBody | { error: string } {
  const maxNewTokens = parseNumber(form.maxNewTokens);
  if (maxNewTokens === null || !Number.isInteger(maxNewTokens) || maxNewTokens < 1) {
    return { error: "max_new_tokens tiene que ser un entero mayor que 0" };
  }
  const seed = parseNumber(form.seed);
  if (seed === null || !Number.isInteger(seed)) {
    return { error: "la semilla tiene que ser un entero" };
  }
  const threshold = THRESHOLD_PLANNERS.includes(form.planner);
  const tau = parseNumber(form.tau);
  if (threshold && (tau === null || !Number.isFinite(tau))) {
    return { error: `el planner ${form.planner} necesita tau (un número)` };
  }
  const k = parseNumber(form.k);
  if (form.planner === "topk" && (k === null || !Number.isInteger(k) || k < 1)) {
    return { error: "el planner topk necesita k (un entero mayor que 0)" };
  }
  return {
    planner: form.planner,
    tau: threshold ? tau : null,
    k: form.planner === "topk" ? k : null,
    grouping: form.grouping,
    max_new_tokens: maxNewTokens,
    seed,
  };
}

export type RequestState = "queued-or-running" | "ok" | "error";

export function requestState(record: "pending" | { status: string }): RequestState {
  if (record === "pending") return "queued-or-running";
  return record.status === "ok" ? "ok" : "error";
}

type TurnLike = { role: string; request_id: string | null; status: string | null };

/** The request a reloaded page should reattach to: the last user turn, when it has no assistant
 * reply and did not fail. Null when the conversation is settled. */
export function pendingRequestId(turns: readonly TurnLike[]): string | null {
  const last = turns.at(-1);
  if (!last || last.role !== "user" || last.request_id === null || last.status === "error") {
    return null;
  }
  const replied = turns.some((t) => t.role === "assistant" && t.request_id === last.request_id);
  return replied ? null : last.request_id;
}

/** What the page says when posting a turn fails. The server answers 409 while the conversation's
 * previous turn still runs (turns of one conversation never race). */
export function postErrorMessage(status: number | null, message: string): string {
  if (status === 409) {
    return "la conversación todavía tiene un turno en curso: esperá a que termine";
  }
  return message;
}
