/** The live reveal of a chat reply (engineering project, live streaming): the server's SSE events
 * (`serving/events.py`) folded into a canvas of output slots. Pure: the page only feeds events and
 * draws `liveSegments`. Every token's text and whether it is special come from the server; this
 * module only places them. Positions are absolute (prompt included). */

import type { Segment } from "../trace/segments.ts";

export type LiveEvent =
  | { type: "start"; prompt_len: number; live?: boolean; max_new_tokens?: number; n_tokens?: number }
  | {
      type: "step";
      step: number;
      positions: number[];
      tokens: number[];
      display?: string[];
      special?: boolean[];
      fwd?: number;
      role?: string;
      conf?: number[];
    }
  | { type: "done"; text: string; n_tokens?: number; totals?: unknown }
  | { type: "error"; detail: string };

type Slot = { text: string; step: number; special: boolean } | null;

export type LiveState = {
  /** idle: nothing yet; live: drawing; replay: the stream is a stored replay (the page shows the
   * viewer instead); done / error: the stream ended. */
  phase: "idle" | "live" | "replay" | "done" | "error";
  promptLen: number;
  slots: Slot[];
  steps: number;
  lastStep: number | null;
  error: string | null;
};

export function initialLive(): LiveState {
  return { phase: "idle", promptLen: 0, slots: [], steps: 0, lastStep: null, error: null };
}

export function liveReduce(state: LiveState, event: LiveEvent): LiveState {
  switch (event.type) {
    case "start":
      if (!event.live) return { ...initialLive(), phase: "replay" };
      return {
        ...initialLive(),
        phase: "live",
        promptLen: event.prompt_len,
        slots: Array.from({ length: event.max_new_tokens ?? 0 }, () => null),
      };
    case "step": {
      if (state.phase !== "live" || !event.display) return state;
      const slots = state.slots.slice();
      event.positions.forEach((pos, i) => {
        const index = pos - state.promptLen;
        if (index < 0 || index >= slots.length) return;
        slots[index] = {
          text: event.display?.[i] ?? "",
          step: event.step,
          special: event.special?.[i] ?? false,
        };
      });
      return { ...state, slots, steps: state.steps + 1, lastStep: event.step };
    }
    case "done": {
      if (state.phase !== "live") return { ...state, phase: "done" };
      const n = event.n_tokens ?? state.slots.length;
      return { ...state, phase: "done", slots: state.slots.slice(0, n) };
    }
    case "error":
      return { ...state, phase: "error", error: event.detail };
  }
}

export function liveSegments(state: LiveState): Segment[] {
  if (state.phase === "idle" || state.phase === "replay") return [];
  return state.slots.map((slot, i): Segment => {
    const pos = state.promptLen + i;
    if (slot === null) return { kind: "mask", pos };
    const fresh = slot.step === state.lastStep;
    return slot.special
      ? { kind: "special", pos, text: slot.text, fresh }
      : { kind: "text", pos, text: slot.text, fresh };
  });
}
