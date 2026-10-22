import Link from "next/link";
import type { GroupSummary, RunSummary } from "@/lib/api/client";
import { formatInt, shortRevision } from "@/lib/format";
import { describeRegime } from "@/lib/trace/planner";

// Run and sample ids can contain "#" and "@" (group keys do), so they are encoded in URLs.
function runHref(runId: string, sampleId: string): string {
  return `/runs/${encodeURIComponent(runId)}/${encodeURIComponent(sampleId)}`;
}

function compareHref(runs: readonly RunSummary[]): string {
  return `/compare?runs=${runs.map((run) => encodeURIComponent(run.run_id)).join(",")}`;
}

/** Runs grouped by prompt, model and revision. A group with two or more runs links to the
 * comparator. Runs are rows, not cards: the hierarchy comes from the group heading. */
export function GroupList({ groups }: { groups: GroupSummary[] }) {
  if (groups.length === 0) {
    return (
      <p className="empty">
        Todavía no hay corridas en runs/. Creá una con <code>scripts/run.py</code>.
      </p>
    );
  }
  return (
    <div className="group-list">
      {groups.map((group) => (
        <section key={group.group_key} className="group" aria-label={group.prompt_preview}>
          <header className="group-head">
            <h2 className="group-title">{group.prompt_preview}</h2>
            <p className="group-meta">
              {group.model_key} · revisión {shortRevision(group.revision)} · {group.runs.length}{" "}
              {group.runs.length === 1 ? "corrida" : "corridas"}
            </p>
            {group.runs.length >= 2 ? (
              <Link className="pill" href={compareHref(group.runs)} prefetch={false}>
                Comparar grupo
              </Link>
            ) : null}
          </header>
          <ul className="run-rows">
            {group.runs.map((run) => (
              <li key={run.run_id}>
                <RunRow run={run} />
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}

function RunRow({ run }: { run: RunSummary }) {
  const content = (
    <>
      <span className="run-planner">{run.planner_name}</span>
      <span className="run-regime">{describeRegime(run.regime)}</span>
      <span className="run-numbers">
        {run.totals
          ? `${formatInt(run.totals.nfe_total)} forwards · ${formatInt(run.totals.n_generated)} tokens`
          : "sin totales"}
      </span>
      <span className="run-date">{run.created_at.slice(0, 16).replace("T", " ")}</span>
    </>
  );
  if (run.sample_ids.length === 0) return <div className="run-row">{content}</div>;
  return (
    <Link className="run-row" href={runHref(run.run_id, run.sample_ids[0])} prefetch={false}>
      {content}
    </Link>
  );
}
