import Link from "next/link";
import type { GroupSummary, RunSummary } from "@/lib/api/client";
import { formatInt, shortRevision } from "@/lib/format";
import { MAX_COMPARE_RUNS, compareHrefForGroup, runHref } from "@/lib/routes";
import { describeRegime, runLabels } from "@/lib/trace/planner";

/** Runs grouped by prompt, model and revision. A group of two to four runs links to the
 * comparator (the API rejects other counts). Runs are rows, not cards: the hierarchy comes from
 * the group heading. */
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
        <GroupSection key={group.group_key} group={group} />
      ))}
    </div>
  );
}

function GroupSection({ group }: { group: GroupSummary }) {
  const labels = runLabels(group.runs);
  const count = group.runs.length;
  const compareLink = compareHrefForGroup(group.runs.map((run) => run.run_id));
  return (
    <section className="group" aria-label={group.prompt_preview}>
      <header className="group-head">
        <h2 className="group-title">{group.prompt_preview}</h2>
        <p className="group-meta">
          {group.model_key} · revisión {shortRevision(group.revision)} · {count}{" "}
          {count === 1 ? "corrida" : "corridas"}
        </p>
        {compareLink ? (
          <Link className="pill" href={compareLink} prefetch={false}>
            Comparar grupo
          </Link>
        ) : count > MAX_COMPARE_RUNS ? (
          <p className="group-meta">El comparador admite hasta {MAX_COMPARE_RUNS} corridas.</p>
        ) : null}
      </header>
      <ul className="run-rows">
        {group.runs.map((run, index) => (
          <li key={run.run_id}>
            <RunRow run={run} label={labels[index]} />
          </li>
        ))}
      </ul>
    </section>
  );
}

function RunRow({ run, label }: { run: RunSummary; label: string }) {
  const content = (
    <>
      <span className="run-planner">{label}</span>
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
