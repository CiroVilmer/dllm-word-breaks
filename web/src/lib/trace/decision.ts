import type { StepRow } from "../api/client.ts";

export type CandidateRow = {
  index: number;
  pos: number;
  conf: number;
  topId: number;
  chosen: boolean;
};
export type TopChoice = { id: number; text: string; p: number };
export type ChosenReason = { pos: number; reason: string; label: string; forced: boolean };
type Candidates = Pick<StepRow, "cand" | "conf" | "top_ids" | "chosen">;

// Labels for the `why` reasons (trace/0). Reasons come from the planners and the adapters
// (src/dllm_planners/decoding/planners/count.py, decoding/types.py).
const LABELS: Readonly<Record<string, string>> = {
  topk: "top-k",
  gt_tau: "confianza > τ",
  forced_min: "mínimo forzado (ninguna supera τ)",
  "forced:commit_argmax": "argmax forzado al cerrar bloque",
  "forced:prefill_argmax": "argmax forzado en prefill",
};

export function whyLabel(reason: string): string {
  return LABELS[reason] ?? reason;
}

/** Mirrors decoding.types.is_forced: adapter-forced reveals only (the `forced:` prefix). */
export function isForcedReason(reason: string): boolean {
  return reason.startsWith("forced:");
}

/** Candidates of one forward, most confident first. A candidate's predicted token is the top-1
 * id of its top-k list (the argmax the adapter reports). */
export function candidateRows(step: Candidates): CandidateRow[] {
  const rows = step.cand.map((pos, index) => ({
    index,
    pos,
    conf: step.conf[index],
    topId: step.top_ids[index][0],
    chosen: step.chosen.includes(pos),
  }));
  return rows.sort((a, b) => b.conf - a.conf || a.pos - b.pos);
}

/** Top-k of the candidate at `index` (its position in `cand`), with display text per id. */
export function topChoices(
  step: Pick<StepRow, "top_ids" | "top_p">,
  index: number,
  idDisplay: Readonly<Record<string, string>>,
): TopChoice[] {
  return step.top_ids[index].map((id, k) => ({
    id,
    text: idDisplay[String(id)] ?? "",
    p: step.top_p[index][k],
  }));
}

export function chosenReasons(step: Pick<StepRow, "chosen" | "why">): ChosenReason[] {
  return step.chosen.map((pos, j) => {
    const reason = step.why[j];
    return { pos, reason, label: whyLabel(reason), forced: isForcedReason(reason) };
  });
}

const TAU = new Intl.NumberFormat("es-AR", { minimumFractionDigits: 2, maximumFractionDigits: 3 });

/** The threshold as shown in a card title, for example "τ 0,30". */
export function thresholdLabel(tau: number): string {
  return `τ ${TAU.format(tau)}`;
}
