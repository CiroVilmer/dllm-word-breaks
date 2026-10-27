import type { Provisional } from "@/lib/api/client";
import { provisionalBadgeText } from "@/lib/bench/experiments";
import styles from "./ProvisionalBadge.module.css";

/** The label every metric of a report carries: which metric version, and that no person reviewed
 * it. The notes of report.json go in the title. Server Component. */
export function ProvisionalBadge({ provisional }: { provisional: Provisional | null | undefined }) {
  const text = provisionalBadgeText(provisional);
  const reviewed = provisional?.reviewed === true;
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
