import Link from "next/link";
import type { FolderSummary, ReportFile } from "@/lib/api/client";
import { reportFilePath } from "@/lib/api/client";
import { folderTitle, formatSize, reviewLabel, reviewState } from "@/lib/bench/studies";
import { studyFolderHref } from "@/lib/routes";
import styles from "./Studies.module.css";

/** What a folder's markers say about review: a solid chip for a recorded human approval, a
 * dashed one otherwise (the same convention as ProvisionalBadge). Server Component. */
export function ReviewChip({
  folder,
}: {
  folder: Pick<FolderSummary, "approved" | "done" | "approval_note" | "web_approval">;
}) {
  const state = reviewState(folder);
  const title =
    folder.approval_note ??
    (state === "web" && folder.web_approval
      ? `${folder.web_approval.statement ?? folder.web_approval.scope} (${folder.web_approval.source})`
      : undefined);
  return (
    <span className={styles.review} data-state={state === "web" ? "approved" : state} title={title}>
      <span className={styles.reviewMark} aria-hidden="true" />
      {reviewLabel(folder)}
    </span>
  );
}

/** The checkpoints of a study, in order, each with its review state and a link to its page. */
export function CheckpointSteps({ study, folders }: { study: string; folders: readonly FolderSummary[] }) {
  const checkpoints = folders.filter((folder) => folder.kind === "checkpoint");
  if (checkpoints.length === 0) return <p className={styles.muted}>Sin checkpoints en results/.</p>;
  return (
    <ol className={styles.steps}>
      {checkpoints.map((folder) => (
        <li key={folder.name} className={styles.step} data-state={reviewState(folder) === "web" ? "approved" : reviewState(folder)}>
          <Link href={studyFolderHref(study, folder.name)} prefetch={false} className={styles.stepLink}>
            <span className={styles.stepDot} aria-hidden="true" />
            <span className={styles.stepName}>{folderTitle(folder)}</span>
            <span className={styles.stepState}>{reviewLabel(folder)}</span>
          </Link>
        </li>
      ))}
    </ol>
  );
}

export function ReportLinks({ reports }: { reports: readonly ReportFile[] }) {
  if (reports.length === 0) return <p className={styles.muted}>Sin informes en PDF.</p>;
  return (
    <ul className={styles.files}>
      {reports.map((report) => (
        <li key={report.path}>
          <a href={reportFilePath(report.path)} target="_blank" rel="noreferrer" className={styles.fileLink}>
            {report.title}.pdf
          </a>
          <span className={styles.fileMeta}>
            reports/{report.path} · {formatSize(report.size)}
          </span>
        </li>
      ))}
    </ul>
  );
}
