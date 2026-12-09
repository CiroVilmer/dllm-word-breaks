import Link from "next/link";
import type { FolderSummary, ReportFile, VaultNote } from "@/lib/api/client";
import { reportFilePath } from "@/lib/api/client";
import { folderTitle, formatSize, REVIEW_LABELS, reviewState } from "@/lib/bench/studies";
import { studyFolderHref } from "@/lib/routes";
import styles from "./Studies.module.css";

/** What a folder's markers say about review: a solid chip for a recorded human approval, a
 * dashed one otherwise (the same convention as ProvisionalBadge). Server Component. */
export function ReviewChip({ folder }: { folder: Pick<FolderSummary, "approved" | "done" | "approval_note"> }) {
  const state = reviewState(folder);
  return (
    <span className={styles.review} data-state={state} title={folder.approval_note ?? undefined}>
      <span className={styles.reviewMark} aria-hidden="true" />
      {REVIEW_LABELS[state]}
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
        <li key={folder.name} className={styles.step} data-state={reviewState(folder)}>
          <Link href={studyFolderHref(study, folder.name)} prefetch={false} className={styles.stepLink}>
            <span className={styles.stepDot} aria-hidden="true" />
            <span className={styles.stepName}>{folderTitle(folder)}</span>
            <span className={styles.stepState}>{REVIEW_LABELS[reviewState(folder)]}</span>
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

export function NoteList({ notes }: { notes: readonly VaultNote[] }) {
  if (notes.length === 0) return <p className={styles.muted}>Sin notas de experimento en el vault.</p>;
  return (
    <ul className={styles.notes}>
      {notes.map((note) => (
        <li key={note.path} className={styles.note}>
          <div className={styles.noteHead}>
            <span className={styles.noteTitle}>{note.title}</span>
            {note.declares_unreviewed ? (
              <span className={styles.review} data-state="open">
                <span className={styles.reviewMark} aria-hidden="true" />
                la nota dice «sin revisión humana»
              </span>
            ) : null}
          </div>
          {note.result ? <p className={styles.noteResult}>{note.result}</p> : null}
          <p className={styles.fileMeta}>
            <code>{note.path}</code>
            {note.status ? ` · estado ${note.status}` : ""}
            {note.created ? ` · ${note.created}` : ""}
          </p>
        </li>
      ))}
    </ul>
  );
}
