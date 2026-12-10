import Link from "next/link";
import type { GroupSummary } from "@/lib/api/client";
import { ParadigmMark } from "@/components/shell/ParadigmMark";
import { shortRevision } from "@/lib/format";
import { MAX_COMPARE_RUNS, MIN_COMPARE_RUNS, compareHrefForGroup } from "@/lib/routes";
import { comparableGroups, runsToCompare } from "@/lib/runs/selection";
import { runLabels } from "@/lib/trace/planner";
import pageStyles from "./RunsPage.module.css";
import styles from "./GroupChooser.module.css";

/** What /compare shows without run ids: every group with planners to compare, one row each, linked
 * to its runs without repeated planners (runsToCompare).
 * Server-rendered; the only interaction is a link. */
export function GroupChooser({ groups }: { groups: readonly GroupSummary[] }) {
  const choices = comparableGroups(groups);
  if (choices.length === 0) {
    return (
      <div className={pageStyles.empty}>
        <p className={pageStyles.emptyTitle}>
          Ningún grupo tiene entre {MIN_COMPARE_RUNS} y {MAX_COMPARE_RUNS} corridas con planners distintos.
        </p>
        <p className={pageStyles.emptyBody}>
          Un grupo son las corridas del mismo modelo, revisión y prompt. Corré otro planner sobre
          un prompt existente, o marcá corridas en <Link href="/">Corridas</Link>.
        </p>
      </div>
    );
  }
  return (
    <ul className={styles.list} aria-label="Grupos comparables">
      {choices.map((group) => {
        const runs = runsToCompare(group.runs);
        const href = compareHrefForGroup(runs.map((run) => run.run_id));
        const count = runs.length;
        return (
          <li key={group.group_key} className={styles.row}>
            <div className={styles.text}>
              <p className={styles.prompt} title={group.prompt_preview}>
                {group.prompt_preview}
              </p>
              <p className={styles.meta}>
                <span>
                  {group.model_key} · {shortRevision(group.revision)}
                </span>
                <ParadigmMark paradigm={runs[0]?.paradigm} />
                <span className={styles.planners}>{runLabels(runs).join(" · ")}</span>
              </p>
            </div>
            <span className={styles.count}>
              {count} corridas
            </span>
            {href ? (
              <Link
                className={styles.action}
                href={href}
                prefetch={false}
                aria-label={`Comparar ${count} corridas de «${group.prompt_preview}»`}
              >
                Comparar
              </Link>
            ) : null}
          </li>
        );
      })}
    </ul>
  );
}
