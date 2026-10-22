/** The threshold (tau) of a threshold planner, read from manifest.planner.count.params. */
export function thresholdOf(params: Readonly<Record<string, unknown>>): number | null {
  const tau = params.tau;
  return typeof tau === "number" && Number.isFinite(tau) ? tau : null;
}

/** One line of the regime: steps, block size and canvas length, whichever the run recorded. */
export function describeRegime(regime: Readonly<Record<string, unknown>>): string {
  const parts: string[] = [];
  if (typeof regime.steps === "number") parts.push(`${regime.steps} pasos`);
  if (typeof regime.block_size === "number") parts.push(`bloques de ${regime.block_size}`);
  if (typeof regime.max_new_tokens === "number") {
    parts.push(`${regime.max_new_tokens} tokens máx.`);
  }
  return parts.length > 0 ? parts.join(" · ") : "régimen sin datos";
}
