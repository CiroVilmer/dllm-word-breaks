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

type Sampling = { temperature: number; top_p: number | null };

/** Spanish decimal comma for a plain JSON number (no exponent at these magnitudes). */
function decimalComma(value: number): string {
  return String(value).replace(".", ",");
}

/** One line for how tokens were sampled, or null for a greedy run (temperature 0) whose regime
 * names no ranking `alg`. With temperature > 0: "T 0,1 · top-p 0,9 · alg entropy · top-k 50"
 * (top-p only when it truncates, below 1; `alg` and `top_k` when the regime records them). With
 * temperature 0 only the `alg` is named, since top-p and top-k do not change an argmax. */
export function describeSampling(
  sampling: Sampling | null | undefined,
  regime: Readonly<Record<string, unknown>>,
): string | null {
  const parts: string[] = [];
  const sampled = sampling !== null && sampling !== undefined && sampling.temperature > 0;
  if (sampled) {
    parts.push(`T ${decimalComma(sampling.temperature)}`);
    if (sampling.top_p !== null && sampling.top_p < 1) {
      parts.push(`top-p ${decimalComma(sampling.top_p)}`);
    }
  }
  if (typeof regime.alg === "string") parts.push(`alg ${regime.alg}`);
  if (sampled && typeof regime.top_k === "number") parts.push(`top-k ${regime.top_k}`);
  return parts.length > 0 ? parts.join(" · ") : null;
}

const DEFAULT_GROUPING = "co-reveal";
// Params that are derived or already shown by the regime line (block size, canvas length).
const HIDDEN_PARAMS = new Set(["n_masked", "block_size", "steps_per_block"]);
// Params hidden for one count rule only: Dream's schedule epsilon is a fixed constant of the
// official schedule, not something that tells runs apart.
const RULE_HIDDEN_PARAMS: Readonly<Record<string, ReadonlySet<string>>> = {
  "top-k-schedule-dream": new Set(["eps"]),
};
const PARAM_ORDER: Readonly<Record<string, number>> = { k: 0, tau: 1, steps: 2 };

type Scalar = number | string | boolean;

function isScalar(value: unknown): value is Scalar {
  return typeof value === "number" || typeof value === "string" || typeof value === "boolean";
}

function paramText(rule: string, key: string, value: Scalar): string {
  // Spanish decimal comma. Params are plain JSON numbers, so String() has no exponent for the
  // magnitudes a planner uses.
  const text = typeof value === "number" ? decimalComma(value) : String(value);
  if (key === "tau") return `τ = ${text}`;
  if (key === "steps") return `${text} pasos`;
  if (key === rule) return text;
  return `${key}=${text}`;
}

// Count rules shown by their published name. The rule's id stays in the manifests and the API.
const RULE_NAMES: Readonly<Record<string, string>> = { "threshold-prefix": "PARD" };

/** The name of a count rule: the published one when it has one ("PARD"), else the rule's id. */
export function ruleName(rule: string): string {
  return RULE_NAMES[rule] ?? rule;
}

/** A short label that tells planners apart: the count rule with its parameters, plus the
 * grouping rule when it is not the default co-reveal. `name` is the manifest's planner name
 * ("<count rule> x <grouping rule>"), `params` those of the count rule. Arrays and objects
 * (schedules) are left out. Examples: "top-k k=2", "threshold τ = 0,3", "PARD τ = 0,9",
 * "top-k-schedule 128 pasos", "top-k-schedule-dream 128 pasos" (its eps is hidden). PARD with
 * τ = 1 reveals one token at a time from the left, so it is named L2R, as in Benchmarks. */
export function describePlanner(name: string, params: Readonly<Record<string, unknown>>): string {
  const [rule, grouping] = name.split(" x ").map((part) => part.trim());
  const ruleHidden = RULE_HIDDEN_PARAMS[rule];
  const parts = Object.entries(params)
    .filter(
      (entry): entry is [string, Scalar] =>
        isScalar(entry[1]) && !HIDDEN_PARAMS.has(entry[0]) && !ruleHidden?.has(entry[0]),
    )
    .sort((a, b) => (PARAM_ORDER[a[0]] ?? 3) - (PARAM_ORDER[b[0]] ?? 3))
    .map(([key, value]) => paramText(rule, key, value));
  const isL2R = rule === "threshold-prefix" && params.tau === 1;
  const label = isL2R ? "L2R (PARD τ = 1,0)" : [ruleName(rule), ...parts].join(" ");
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
  /** Registry key of the run's model; a missing key never triggers the model prefix. */
  model_key?: string;
};

function countBy(values: readonly string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
  return counts;
}

/** One label per run, distinct inside the list: runs that still share a label get their start
 * time, and the full run id when even the second is the same. When the runs carry two or more
 * distinct model keys (a base model and its LoRA adapter, say), every label starts with its
 * model key. */
export function runLabels(runs: readonly Labelled[]): string[] {
  const models = new Set(runs.flatMap((run) => (run.model_key ? [run.model_key] : [])));
  const prefix = (run: Labelled) => (models.size >= 2 && run.model_key ? `${run.model_key} · ` : "");
  const base = runs.map(
    (run) => `${prefix(run)}${describePlanner(run.planner_name, run.planner_params)}`,
  );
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

/** The same labels with the model split off: when the runs carry two or more distinct model keys,
 * `model` is the run's key and `label` has no model prefix (a view can give the model its own
 * line); otherwise `model` is null and `label` equals runLabels. */
export function runLabelParts(
  runs: readonly Labelled[],
): { model: string | null; label: string }[] {
  const models = new Set(runs.flatMap((run) => (run.model_key ? [run.model_key] : [])));
  const labels = runLabels(runs);
  return runs.map((run, index) => {
    if (models.size < 2 || !run.model_key) return { model: null, label: labels[index] };
    const prefix = `${run.model_key} · `;
    return { model: run.model_key, label: labels[index].slice(prefix.length) };
  });
}
