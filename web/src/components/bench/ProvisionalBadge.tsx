import type { Provisional, WebApproval } from "@/lib/api/client";
import { provisionalBadgeText } from "@/lib/bench/experiments";
import styles from "./ProvisionalBadge.module.css";

/** The label every metric of a report carries: which metric version, and who reviewed or approved
 * the results (nobody, when nothing is recorded). The notes of report.json go in the title.
 * Server Component. */
export function ProvisionalBadge({
  provisional,
  approval = null,
}: {
  provisional: Provisional | null | undefined;
  approval?: WebApproval | null;
}) {
  const text = provisionalBadgeText(provisional, approval);
  const reviewed = provisional?.reviewed === true || Boolean(approval);
  return (
    <span
      className={styles.badge}
      data-reviewed={reviewed}
      title={provisional?.notes?.length ? provisional.notes.join("\n") : undefined}
    >
      <span className={styles.mark} aria-hidden="true" />
      {text}
    </span>
  );
}
