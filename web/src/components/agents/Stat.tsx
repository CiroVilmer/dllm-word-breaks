import styles from "./Sessions.module.css";

/** One labelled number (or text); a missing value shows as a dash, never as zero. */
export function Stat({ label, value }: { label: string; value: unknown }) {
  const shown =
    value === null || value === undefined
      ? "—"
      : typeof value === "number"
        ? Number.isInteger(value)
          ? String(value)
          : value.toFixed(3)
        : String(value);
  return (
    <div className={styles.stat}>
      <span className={styles.statLabel}>{label}</span>
      <span className={styles.statValue}>{shown}</span>
    </div>
  );
}
