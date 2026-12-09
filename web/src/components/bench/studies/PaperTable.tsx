import type { StudyChart, WebApproval } from "@/lib/api/client";
import {
  bestShown,
  cellText,
  cellNumber,
  decimalsNote,
  nRange,
  panelMeta,
  rowN,
  seriesOrder,
} from "@/lib/bench/paper";
import { CHART_COPY, rowLabel, seriesLabel } from "@/lib/bench/studies";
import styles from "./Paper.module.css";

export type SourceStatus = { approved: boolean; folderPath: string; webApproval?: WebApproval | null };

/** The review status of a source folder: its HUMAN_APPROVED marker when there is one, else the
 * approval recorded for the web's results (api/approvals.yaml), else "sin revisión humana". */
export function statusText(status: SourceStatus): string {
  if (status.approved) return `aprobado por una persona (${status.folderPath}/HUMAN_APPROVED)`;
  if (status.webApproval) {
    return `aprobado por ${status.webApproval.approved_by} (${status.webApproval.date}), registrado en ${status.webApproval.source}`;
  }
  return `sin revisión humana (${status.folderPath}/ no tiene HUMAN_APPROVED)`;
}

function headerUnit(chart: StudyChart): string {
  if (chart.panels.length !== 1) return "";
  const meta = panelMeta(chart.panels[0].key);
  return meta.unit ? ` (${meta.unit})` : "";
}

/** A numbered table in paper format: caption above, booktabs rules, numbers right-aligned with
 * fixed decimals and their 95% interval, the best value per column in bold where higher is
 * better, and a footnote with the source file, n, rounding and review status. Server Component. */
export function PaperTable({ chart, number, status }: { chart: StudyChart; number: number; status: SourceStatus }) {
  const copy = CHART_COPY[chart.id];
  const series = seriesOrder(chart);
  const single = chart.panels.length === 1;
  const unit = headerUnit(chart);
  const bold = copy?.bestPerColumn ?? false;
  const directions = [...new Set(chart.panels.map((panel) => panelMeta(panel.key).direction).filter(Boolean))];
  return (
    <figure className={styles.table} aria-labelledby={`tabla-${number}`}>
      <figcaption className={styles.caption} id={`tabla-${number}`}>
        <span className={styles.label}>Tabla {number}.</span> {copy?.title ?? chart.id}. {copy?.setup ?? ""}
        {copy?.setup ? ". " : ""}
        Cada celda: valor [IC 95 %]; {nRange(chart)} por celda.
        {directions.length > 0 ? ` Dirección: ${directions.join("; ")}.` : ""}
      </figcaption>
      <div className={styles.scroll} tabIndex={0} role="region" aria-label={`Tabla ${number}`}>
        <table className={styles.booktabs}>
          <thead>
            <tr>
              <th scope="col">Configuración</th>
              {series.map((name) => (
                <th key={name} scope="col" className={styles.num}>
                  {seriesLabel(name)}
                  {unit}
                </th>
              ))}
              <th scope="col" className={styles.num}>
                n
              </th>
            </tr>
          </thead>
          <tbody>
            {chart.panels.map((panel) => {
              const meta = panelMeta(panel.key);
              const best = new Map(series.map((name) => [name, bold ? bestShown(panel, name) : null]));
              return [
                single ? null : (
                  <tr key={`${panel.key}-group`} className={styles.group}>
                    <th scope="colgroup" colSpan={series.length + 2}>
                      {meta.label}
                      {meta.unit ? ` (${meta.unit})` : ""}
                      {meta.direction === "↑" ? " ↑" : ""}
                    </th>
                  </tr>
                ),
                ...panel.rows.map((row) => {
                  const reading = rowLabel(row.label);
                  return (
                    <tr key={`${panel.key}-${row.label}`}>
                      <th scope="row" className={styles.rowHead}>
                        {reading ?? row.label}
                        {reading ? <span className={styles.sub}>{row.label}</span> : null}
                      </th>
                      {series.map((name) => {
                        const point = row.points.find((p) => p.series === name);
                        if (!point) return <td key={name} className={styles.num} />;
                        const isBest = best.get(name) !== null && cellNumber(point.value, panel.unit) === best.get(name);
                        return (
                          <td
                            key={name}
                            className={`${styles.num} ${isBest ? styles.best : ""}`}
                            title={point.value !== null ? `valor en el archivo: ${point.value}` : undefined}
                          >
                            {cellText(point, panel.unit)}
                            {point.note ? ` (${point.note})` : ""}
                          </td>
                        );
                      })}
                      <td className={styles.num}>{rowN(row.points)}</td>
                    </tr>
                  );
                }),
              ];
            })}
          </tbody>
        </table>
      </div>
      <p className={styles.footnote}>
        Fuente: <code>{chart.source}</code>. {decimalsNote(chart)}
        {bold ? " En negrita, el valor más alto de cada columna dentro de cada bloque (estimación puntual; los intervalos pueden solaparse)." : ""}
        {copy?.caveat ? ` Advertencia de método: ${copy.caveat}` : ""} Estado: {statusText(status)}.
      </p>
    </figure>
  );
}
