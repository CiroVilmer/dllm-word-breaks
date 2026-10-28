import Link from "next/link";
import type { CellProgress } from "@/lib/api/client";
import { doneSourceLabel, progressPercent } from "@/lib/bench/experiments";
import { formatCount } from "@/lib/bench/format";
import { compareGroup, compareText } from "@/lib/bench/rates";
import { runHref } from "@/lib/routes";
import { runHueVar } from "@/lib/theme/hues";
import { AR_TITLE, paradigmLabel } from "@/lib/theme/label";
import styles from "./SummaryTable.module.css";

type Props = {
  progress: readonly CellProgress[];
  hues: ReadonlyMap<string, number>;
  /** A sample id every cell has, for the link to the run viewer; null hides the links. */
  firstSample: string | null;
};

/** Live progress of every cell of the spec: done / total, where the count comes from, a run
 * directory that belongs to another cell, and whether the cell has metric rows. Server Component. */
export function ProgressTable({ progress, hues, firstSample }: Props) {
  const cells = [...progress].sort(
    (a, b) => compareGroup(a, b) || compareText(a.setting, b.setting),
  );
  const hasTags = cells.some((cell) => cell.tag !== null);
  const fromReport = cells.some((cell) => cell.done_source === "report");
  return (
    <div className={styles.scroller}>
      <table className={styles.table}>
        <caption className="sr-only">Progreso de cada celda del spec.</caption>
        <thead>
          <tr>
            <th scope="col">Modelo</th>
            <th scope="col">Configuración</th>
            {hasTags ? <th scope="col">Etiqueta</th> : null}
            <th scope="col" className={styles.numeric}>
              Semilla
            </th>
            <th scope="col" className={styles.numeric}>
              Hechas / total
            </th>
            <th scope="col">Métricas</th>
            <th scope="col">Corrida</th>
          </tr>
        </thead>
        <tbody>
          {cells.map((cell) => {
            // Only "report" needs saying per row; "none" already shows as 0 done.
            const source = cell.done_source === "report" ? "conteo de results/" : null;
            const linkable = cell.run_present && firstSample !== null && cell.done > 0;
            return (
              <tr key={cell.cell_id}>
                <th scope="row" className={styles.rowHead}>
                  <span className={styles.model}>
                    <span
                      className={styles.swatch}
                      style={{ background: runHueVar(hues.get(cell.model) ?? 0) }}
                      aria-hidden="true"
                    />
                    {cell.model}
                    {paradigmLabel(cell.paradigm) !== null ? (
                      <span className="chip" title={AR_TITLE}>
                        {paradigmLabel(cell.paradigm)}
                      </span>
                    ) : null}
                  </span>
                </th>
                <td className={styles.mono}>{cell.setting}</td>
                {hasTags ? <td>{cell.tag ?? "—"}</td> : null}
                <td className={styles.numeric}>{cell.seed}</td>
                <td className={styles.numeric}>
                  <span className={styles.miniBar} aria-hidden="true">
                    <span
                      className={styles.miniFill}
                      style={{ width: `${progressPercent(cell.done, cell.total)}%` }}
                      data-complete={cell.total > 0 && cell.done >= cell.total}
                    />
                  </span>
                  {formatCount(cell.done)} / {formatCount(cell.total)}
                </td>
                <td>
                  {cell.scored ? (
                    <span>
                      {formatCount(cell.n_scored)} puntuadas
                    </span>
                  ) : (
                    <span className={styles.subtle}>sin puntuar</span>
                  )}
                </td>
                <td className={styles.wrap}>
                  {cell.run_mismatch ? (
                    <span className={styles.flag} title={`runs/${cell.run_id}/ tiene el manifiesto de otra celda`}>
                      runs/ de otra celda
                    </span>
                  ) : linkable ? (
                    <Link
                      href={runHref(cell.run_id, firstSample)}
                      prefetch={false}
                      className={styles.mono}
                    >
                      {cell.run_id}
                    </Link>
                  ) : (
                    <span className={`${styles.mono} ${styles.subtle}`}>{cell.run_id}</span>
                  )}
                  {source ? <span className={styles.subtle}> · {source}</span> : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {fromReport ? (
        <p className={styles.foot}>
          «conteo de results/»: {doneSourceLabel("report")}; el número es el que registró el reporte.
        </p>
      ) : null}
    </div>
  );
}
