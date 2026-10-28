import { Mascot } from "@/components/brand/Mascot";
import { ParadigmMark } from "@/components/shell/ParadigmMark";
import { formatDecimal, formatInt } from "@/lib/format";
import type { RunsSummary as Summary } from "@/lib/runs/summary";
import { markedText } from "@/lib/theme/label";
import styles from "./RunsSummary.module.css";

function plural(count: number, one: string, many: string): string {
  return count === 1 ? one : many;
}

/** The band above the table: three counts and the NFE/token of every run as a strip of bars, one
 * hue per model. Everything comes from the rows the page already loaded. Server Component. */
export function RunsSummary({ summary }: { summary: Summary }) {
  const { runs, models, prompts, largestGroup, newestWhen, bars, maxNfePerToken } = summary;
  return (
    <section className={styles.band} aria-label="Resumen de las corridas">
      <div className={styles.tile}>
        <p className={styles.label}>Corridas</p>
        <p className={styles.value}>{formatInt(runs)}</p>
        {newestWhen === null ? null : <p className={styles.note}>La última, {newestWhen}</p>}
      </div>
      <div className={styles.tile}>
        <p className={styles.label}>{plural(models.length, "Modelo", "Modelos")}</p>
        <p className={styles.value}>{formatInt(models.length)}</p>
        <ul className={styles.legend}>
          {models.map((model) => (
            <li key={model.name} className={styles.legendItem} title={`${model.runs} ${plural(model.runs, "corrida", "corridas")}`}>
              <span className={styles.swatch} style={{ background: `var(--run-${model.hue})` }} aria-hidden="true" />
              {model.name}
              <ParadigmMark paradigm={model.paradigm} />
            </li>
          ))}
        </ul>
      </div>
      <div className={styles.tile}>
        <p className={styles.label}>Prompts</p>
        <p className={styles.value}>{formatInt(prompts)}</p>
        <p className={styles.note}>
          {largestGroup > 1
            ? `Hasta ${largestGroup} corridas comparables`
            : "Ninguna corrida comparable todavía"}
        </p>
      </div>
      <div className={styles.stripColumn}>
        <div className={styles.perch}>
          <Mascot size={128} decorative />
        </div>
        <div className={`${styles.tile} ${styles.strip}`}>
          <div className={styles.stripHead}>
            <p className={styles.label}>NFE por token, por corrida</p>
            <p className={styles.note}>Máx. {formatDecimal(maxNfePerToken)}</p>
          </div>
          <ol className={styles.bars} aria-hidden="true">
            {bars.map((bar) => (
              <li
                key={bar.runId}
                className={styles.slot}
                title={`${bar.planner} · ${markedText(bar.model, bar.paradigm)} · ${formatDecimal(bar.nfePerToken)}`}
              >
                <span
                  className={styles.bar}
                  style={{ height: `${Math.max(bar.share * 100, 3)}%`, background: `var(--run-${bar.hue})` }}
                />
              </li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  );
}
