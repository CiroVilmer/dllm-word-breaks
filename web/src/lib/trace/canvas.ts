import type { StepRow } from "../api/client.ts";

export type Reveal = { fwd: number; id: number };
export type StepSlice = Pick<StepRow, "fwd" | "chosen" | "tok">;

/**
 * Position -> the forward that revealed it and the token it got. Built from `steps` (the authority
 * for what was revealed when), so lazily opened blocks, forced commit reveals and positions past
 * the first stop all come out as the decode produced them. A position revealed twice is a
 * contract violation and throws.
 */
export function revealIndex(steps: readonly StepSlice[]): Map<number, Reveal> {
  const index = new Map<number, Reveal>();
  for (const step of steps) {
    step.chosen.forEach((pos, j) => {
      if (index.has(pos)) throw new Error(`position ${pos} revealed twice (forward ${step.fwd})`);
      index.set(pos, { fwd: step.fwd, id: step.tok[j] });
    });
  }
  return index;
}

export function lastFwd(steps: readonly Pick<StepRow, "fwd">[]): number {
  return steps.reduce((max, step) => Math.max(max, step.fwd), 0);
}

/** A forward index for a run whose last forward is `last`: never below 0, never above `last`. */
export function clampFwd(fwd: number, last: number): number {
  return Math.min(Math.max(0, fwd), Math.max(0, last));
}

/** Counts divided by the largest count: the heights of the timeline ticks, in [0, 1]. */
export function normalizedHeights(counts: readonly number[]): number[] {
  const max = Math.max(0, ...counts);
  return counts.map((count) => (max === 0 ? 0 : count / max));
}
