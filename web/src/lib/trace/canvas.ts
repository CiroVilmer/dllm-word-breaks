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

/** The shared forward index of a viewer, and whether the last change was a step (animates) or a
 * scrub (state only). */
export type Position = { fwd: number; animate: boolean };

/** The position after moving to `target`. When the clamped forward is the one already shown, the
 * very same object comes back, so a clamped step neither re-renders nor replays the reveal. */
export function moveTo(current: Position, target: number, last: number, animate: boolean): Position {
  const fwd = clampFwd(target, last);
  return fwd === current.fwd ? current : { fwd, animate };
}

/** The 1-based number shown for forward index `fwd`. */
export function forwardNumber(fwd: number): number {
  return fwd + 1;
}

/** "forward N de TOTAL", 1-based: TOTAL is the number of forwards (last + 1), as elsewhere. */
export function forwardLabel(fwd: number, last: number): string {
  return `forward ${forwardNumber(fwd)} de ${Math.max(0, last) + 1}`;
}

/** Tick heights in [0, 1], one per forward 0..last and placed by `step.fwd` (not by array index),
 * so a forward without a step row is a flat tick instead of shifting the ones after it. */
export function tickHeights(steps: readonly Pick<StepRow, "fwd" | "chosen">[], last: number): number[] {
  const counts = new Array<number>(Math.max(0, last) + 1).fill(0);
  for (const step of steps) {
    if (step.fwd >= 0 && step.fwd < counts.length) counts[step.fwd] = step.chosen.length;
  }
  return normalizedHeights(counts);
}
