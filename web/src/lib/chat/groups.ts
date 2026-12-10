/** The Chat page's saved conversations, grouped by the planner of their first reply, so that the
 * same question can be read under different planners (top-k breaks words at a high k; PARD keeps
 * them). The planner comes from the run's manifest (API `planner_name`, `planner_params`). */

import { describePlanner } from "../trace/planner.ts";

type Conversation = {
  planner_name?: string | null;
  planner_params?: Readonly<Record<string, unknown>>;
};

export type PlannerGroup<C> = { key: string; label: string; conversations: C[] };

const NO_PLANNER = "Sin respuesta generada";

/** Groups in label order (natural, so "k=4" comes before "k=10"), with the conversations that have
 * no readable reply last. Each group keeps the order it was given (the API lists newest first). */
export function groupByPlanner<C extends Conversation>(conversations: readonly C[]): PlannerGroup<C>[] {
  const groups = new Map<string, PlannerGroup<C>>();
  for (const conversation of conversations) {
    const name = conversation.planner_name;
    const label = name ? describePlanner(name, conversation.planner_params ?? {}) : NO_PLANNER;
    const group = groups.get(label) ?? { key: plannerKey(label), label, conversations: [] };
    group.conversations.push(conversation);
    groups.set(label, group);
  }
  return [...groups.values()].sort((a, b) => {
    if ((a.label === NO_PLANNER) !== (b.label === NO_PLANNER)) return a.label === NO_PLANNER ? 1 : -1;
    return a.label.localeCompare(b.label, "es", { numeric: true, sensitivity: "base" });
  });
}

/** An id-safe anchor for a group heading ("planner-top-k-k-4-one-per-word"). */
function plannerKey(label: string): string {
  const slug = label
    .normalize("NFD")
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-|-$/g, "")
    .toLowerCase();
  return `planner-${slug || "otro"}`;
}
