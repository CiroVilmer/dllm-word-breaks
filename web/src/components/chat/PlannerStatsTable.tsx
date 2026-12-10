import type { PlannerStat } from "@/lib/api/client";
import { formatCount, formatInterval, formatNumber, formatRate, MISSING, TOK_PER_FWD_LABEL } from "@/lib/bench/format";
import { statRows } from "@/lib/chat/stats";
import styles from "@/components/bench/SummaryTable.module.css";

const tokPerFwd = (value: number) => formatNumber(value, 2);
const per100 = (value: number) => formatNumber(value, 2);

function Cell({ stat, value, ci, format }: {
  stat: PlannerStat | null;
  value: (s: PlannerStat) => number | null | undefined;
  ci: (s: PlannerStat) => (number | null)[];
  format: (v: number) => string;
}) {
  const v = stat ? value(stat) : null;
  if (stat === null || v === null || v === undefined) {
    return <td className={styles.numeric}>{MISSING}</td>;
  }
  const [lo, hi] = ci(stat);
  return (
    <td className={styles.numeric}>
      <span className={styles.value}>{format(v)}</span>{" "}
      <span className={styles.muted}>{formatInterval(lo, hi, format)}</span>
    </td>
  );
}

/** Per planner: tokens kept per revealing forward (speed) and broken words per 100 words
 * (broken_words@2, the paper's word-integrity metric), Spanish and English persona replies apart,
 * with 95% bootstrap CIs over conversations. Server Component; the numbers come from the API. */
export function PlannerStatsTable({ stats }: { stats: readonly PlannerStat[] }) {
  const rows = statRows(stats);
  return (
    <div className={styles.scroller}>
      <table className={styles.table}>
        <caption className="sr-only">
          Tokens por forward y palabras rotas cada 100 palabras por planner, en español y en inglés,
          con intervalos de 95%.
        </caption>
        <thead>
          <tr>
            <th scope="col">Planner</th>
            <th scope="col" className={styles.numeric} title="Conversaciones (respuestas)">
              conv. (resp.)
            </th>
            <th scope="col" className={styles.numeric} title={`${TOK_PER_FWD_LABEL}, español`}>
              tok/fwd es
            </th>
            <th scope="col" className={styles.numeric} title={`${TOK_PER_FWD_LABEL}, inglés`}>
              tok/fwd en
            </th>
            <th scope="col" className={styles.numeric} title="Palabras rotas cada 100 palabras (broken_words@2), español">
              rotas/100 es
            </th>
            <th scope="col" className={styles.numeric} title="Palabras rotas cada 100 palabras (broken_words@2), inglés">
              rotas/100 en
            </th>
            <th scope="col" className={styles.numeric} title="Respuestas cortadas por el tope de tokens">
              cortadas
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key}>
              <th scope="row" className={`${styles.rowHead} ${styles.mono}`}>
                {row.label}
                {row.model ? <span className={styles.muted}> · {row.model}</span> : null}
              </th>
              <td className={styles.numeric}>
                {formatCount(row.all.n_conversations)} ({formatCount(row.all.n_replies)})
              </td>
              <Cell stat={row.es} value={(s) => s.tokens_per_forward} ci={(s) => s.tokens_per_forward_ci95} format={tokPerFwd} />
              <Cell stat={row.en} value={(s) => s.tokens_per_forward} ci={(s) => s.tokens_per_forward_ci95} format={tokPerFwd} />
              <Cell stat={row.es} value={(s) => s.broken_per_100} ci={(s) => s.broken_per_100_ci95} format={per100} />
              <Cell stat={row.en} value={(s) => s.broken_per_100} ci={(s) => s.broken_per_100_ci95} format={per100} />
              <td className={styles.numeric}>{formatRate(row.all.cut_at_limit, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
