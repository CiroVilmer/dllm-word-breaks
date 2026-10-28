import type { SummaryTableRow } from "@/lib/bench/experiments";
import {
  formatCount,
  formatInterval,
  formatRate,
  formatTokensPerStep,
  MISSING,
  TOK_PER_FWD_LABEL,
} from "@/lib/bench/format";
import { ParadigmMark } from "@/components/shell/ParadigmMark";
import { runHueVar } from "@/lib/theme/hues";
import styles from "./SummaryTable.module.css";

type Props = {
  rows: readonly SummaryTableRow[];
  /** Spanish label of the chosen rate. */
  rateLabel: string;
};

/** Model x setting (x seed): the chosen rate with its 95% CI, the scored samples n and the
 * realized tokens per revealing forward. Values come from summary.csv / report.json as served.
 * Server Component. */
export function SummaryTable({ rows, rateLabel }: Props) {
  const hasTags = rows.some((row) => row.tag !== null);
  const hasSeeds = new Set(rows.map((row) => row.seed)).size > 1;
  return (
    <div className={styles.scroller}>
      <table className={styles.table}>
        <caption className="sr-only">
          {rateLabel} por modelo y configuración, con su intervalo de 95%, n y tokens por forward.
        </caption>
        <thead>
          <tr>
            <th scope="col">Modelo</th>
            <th scope="col">Configuración</th>
            {hasTags ? <th scope="col">Etiqueta</th> : null}
            <th scope="col" className={styles.numeric}>
              Semilla
            </th>
            <th scope="col" className={styles.numeric}>
              {rateLabel}
            </th>
            <th scope="col" className={styles.numeric}>
              IC 95%
            </th>
            <th scope="col" className={styles.numeric} title="Muestras puntuadas de la celda">
              n
            </th>
            <th scope="col" className={styles.numeric} title={TOK_PER_FWD_LABEL}>
              tok/fwd
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key} data-outside={row.outsideSpec}>
              <th scope="row" className={styles.rowHead}>
                <span className={styles.model}>
                  <span
                    className={styles.swatch}
                    style={{ background: row.hue === null ? "var(--text-subtle)" : runHueVar(row.hue) }}
                    aria-hidden="true"
                  />
                  {row.model ?? "sin modelo"}
                  <ParadigmMark paradigm={row.paradigm} />
                </span>
              </th>
              <td className={styles.mono}>
                {row.setting ?? MISSING}
                {row.outsideSpec ? <span className={styles.outside}> · fuera del spec</span> : null}
              </td>
              {hasTags ? <td>{row.tag ?? MISSING}</td> : null}
              <td className={styles.numeric}>{row.seed ?? MISSING}</td>
              <td className={`${styles.numeric} ${styles.value}`}>{formatRate(row.value)}</td>
              <td className={`${styles.numeric} ${styles.muted}`}>{formatInterval(row.lo, row.hi)}</td>
              <td className={styles.numeric}>{formatCount(row.n)}</td>
              <td className={styles.numeric}>{formatTokensPerStep(row.x)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {hasSeeds ? (
        <p className={styles.foot}>Cada semilla es una fila: no se promedian.</p>
      ) : null}
    </div>
  );
}
