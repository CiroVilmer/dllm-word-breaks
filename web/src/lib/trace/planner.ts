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

const DEFAULT_GROUPING = "co-reveal";
// Params that are derived or already shown by the regime line (block size, canvas length).
const HIDDEN_PARAMS = new Set(["n_masked", "block_size", "steps_per_block"]);
const PARAM_ORDER: Readonly<Record<string, number>> = { k: 0, tau: 1, steps: 2 };

type Scalar = number | string | boolean;

function isScalar(value: unknown): value is Scalar {
  return typeof value === "number" || typeof value === "string" || typeof value === "boolean";
}

function paramText(rule: string, key: string, value: Scalar): string {
  // Spanish decimal comma. Params are plain JSON numbers, so String() has no exponent for the
  // magnitudes a planner uses.
  const text = typeof value === "number" ? String(value).replace(".", ",") : String(value);
  if (key === "tau") return `τ ${text}`;
  if (key === "steps") return `${text} pasos`;
  if (key === rule) return text;
  return `${key}=${text}`;
}

/** A short label that tells planners apart: the count rule with its parameters, plus the
 * grouping rule when it is not the default co-reveal. `name` is the manifest's planner name
 * ("<count rule> x <grouping rule>"), `params` those of the count rule. Arrays and objects
 * (schedules) are left out. Examples: "top-k k=2", "threshold τ 0,3", "top-k-schedule 128
 * pasos". */
export function describePlanner(name: string, params: Readonly<Record<string, unknown>>): string {
  const [rule, grouping] = name.split(" x ").map((part) => part.trim());
  const parts = Object.entries(params)
    .filter((entry): entry is [string, Scalar] => isScalar(entry[1]) && !HIDDEN_PARAMS.has(entry[0]))
    .sort((a, b) => (PARAM_ORDER[a[0]] ?? 3) - (PARAM_ORDER[b[0]] ?? 3))
    .map(([key, value]) => paramText(rule, key, value));
  const label = [rule, ...parts].join(" ");
  return grouping && grouping !== DEFAULT_GROUPING ? `${label} · ${grouping}` : label;
}

const RUN_TIME = /^\d{8}-(\d{2})(\d{2})(\d{2})(?:-|$)/;

/** HH:MM:SS from a run id shaped YYYYMMDD-HHMMSS-..., or null for any other id. */
export function runTime(runId: string): string | null {
  const match = RUN_TIME.exec(runId);
  return match ? `${match[1]}:${match[2]}:${match[3]}` : null;
}

type Labelled = {
  run_id: string;
  planner_name: string;
  planner_params: Readonly<Record<string, unknown>>;
};

function countBy(values: readonly string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
  return counts;
}

/** One label per run, distinct inside the list: runs that still share a label get their start
 * time, and the full run id when even the second is the same. */
export function runLabels(runs: readonly Labelled[]): string[] {
  const base = runs.map((run) => describePlanner(run.planner_name, run.planner_params));
  const baseCounts = countBy(base);
  const timed = runs.map((run, index) => {
    if ((baseCounts.get(base[index]) ?? 0) < 2) return base[index];
    const time = runTime(run.run_id);
    return time ? `${base[index]} · ${time}` : `${base[index]} · ${run.run_id}`;
  });
  const timedCounts = countBy(timed);
  return timed.map((label, index) =>
    (timedCounts.get(label) ?? 0) < 2 ? label : `${base[index]} · ${runs[index].run_id}`,
  );
}
