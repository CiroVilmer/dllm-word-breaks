// The token reveal of a generation step: the stored events plus the pace they play at (no React).
import type { SampleBundle } from "../api/client.ts";
import { replayEvents, type LiveEvent } from "../chat/live.ts";

export type RevealPlan = { events: LiveEvent[]; tickMs: number; totalMs: number; forwards: number };

/** Events of the reply's reveal and the time per event: `stepMs`, shortened so that the whole
 * reveal takes at most `maxMs` at 1x. A null bundle plans nothing. */
export function revealPlan(
  bundle: Pick<SampleBundle, "manifest" | "result" | "steps"> | null,
  opts: { stepMs: number; maxMs: number },
): RevealPlan {
  if (!bundle) return { events: [], tickMs: 0, totalMs: 0, forwards: 0 };
  const events = replayEvents(bundle);
  const tickMs = Math.min(opts.stepMs, opts.maxMs / events.length);
  const forwards = events.filter((e) => e.type === "step").length;
  return { events, tickMs, totalMs: tickMs * events.length, forwards };
}
