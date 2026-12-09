// Pure player state for the "how it works" walkthrough (no React).
import type { NodeId, Scenario, ScenarioId, WalkStep, Walkthrough } from "../api/client.ts";

export type PlayerState = {
  scenario: ScenarioId;
  step: number;
  playing: boolean;
  speed: number;
  stand: boolean;
};

export const SPEEDS = [0.5, 1, 2, 4] as const;

function find(w: Walkthrough, id: ScenarioId): Scenario | undefined {
  return w.scenarios.find((s) => s.id === id);
}

export function standOrder(w: Walkthrough): ScenarioId[] {
  return w.scenarios.filter((s) => s.stand && s.steps.length > 0).map((s) => s.id);
}

export function initialState(
  w: Walkthrough,
  opts: { stand: boolean; scenario?: ScenarioId; step?: number },
): PlayerState {
  const first = w.scenarios.find((s) => s.steps.length > 0) ?? w.scenarios[0];
  const id = opts.scenario ?? first?.id ?? "agent";
  const len = find(w, id)?.steps.length ?? 0;
  const step = Math.max(0, Math.min(opts.step ?? 0, Math.max(0, len - 1)));
  return { scenario: id, step, playing: false, speed: 1, stand: opts.stand };
}

export function next(state: PlayerState, w: Walkthrough): PlayerState {
  const len = find(w, state.scenario)?.steps.length ?? 0;
  if (state.step < len - 1) return { ...state, step: state.step + 1 };
  if (state.stand) {
    const order = standOrder(w);
    if (order.length > 0) {
      // Booth loop: after the last scenario, wrap to the first.
      const i = order.indexOf(state.scenario);
      const target = order[(i + 1) % order.length];
      return { ...state, scenario: target, step: 0 };
    }
  }
  return { ...state, playing: false };
}

export function prev(state: PlayerState, _w: Walkthrough): PlayerState {
  return { ...state, step: Math.max(0, state.step - 1) };
}

// Needs `w` (4th argument) to know the scenario length and clamp the step.
export function jumpTo(
  state: PlayerState,
  scenario: ScenarioId,
  step: number,
  w: Walkthrough,
): PlayerState {
  const max = Math.max(0, (find(w, scenario)?.steps.length ?? 0) - 1);
  return { ...state, scenario, step: Math.max(0, Math.min(step, max)) };
}

function edgeOf(step: WalkStep): [NodeId, NodeId] | null {
  const e = step.edge as readonly NodeId[] | null | undefined;
  return e && e.length >= 2 ? [e[0], e[1]] : null;
}

export function usedNodes(s: Scenario): NodeId[] {
  const seen = new Set<NodeId>();
  for (const st of s.steps) {
    seen.add(st.node);
    const e = edgeOf(st);
    if (e) {
      seen.add(e[0]);
      seen.add(e[1]);
    }
  }
  return [...seen];
}

export function activeGraph(step: WalkStep): { nodes: NodeId[]; edge: [NodeId, NodeId] | null } {
  const edge = edgeOf(step);
  return { nodes: edge ? [edge[0], edge[1]] : [step.node], edge };
}

export function stepDelayMs(
  step: WalkStep,
  opts: { speed: number; revealMs: number; reduced: boolean },
): number {
  const textLen = step.text ? step.text.length : 0;
  const reveal = opts.reduced ? 0 : opts.revealMs;
  const base = Math.max(1600, 900 + 18 * textLen, reveal + 600);
  return Math.min(base, 12000) / opts.speed;
}
