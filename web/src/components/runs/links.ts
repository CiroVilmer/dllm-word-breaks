import type { RunSummary } from "@/lib/api/client";

// Run ids match [A-Za-z0-9._-] and sample ids [A-Za-z0-9_-] (api/paths.py), so encoding leaves
// them unchanged; it stays as a guard in case the API pattern widens. Group keys do contain "#"
// and "@", but they never appear in a path.
export function runPrefix(runId: string): string {
  return `/runs/${encodeURIComponent(runId)}/`;
}

export function runHref(runId: string, sampleId: string): string {
  return `${runPrefix(runId)}${encodeURIComponent(sampleId)}`;
}

export function compareHref(runs: readonly Pick<RunSummary, "run_id">[]): string {
  return `/compare?runs=${runs.map((run) => encodeURIComponent(run.run_id)).join(",")}`;
}
