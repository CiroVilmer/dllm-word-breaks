import type { CSSProperties } from "react";
import type { CompareRow } from "@/lib/api/client";
import { bestIndices, compareRows, formatMetric, wallTimeNote } from "@/lib/compare/metrics";
import { runLabels } from "@/lib/trace/planner";

/** One column per run (headed by its colour and label), one row per metric. The best value of
 * each ranked row is violet; rows with no agreed best direction are never highlighted. */
export function TelemetryTable({ rows }: { rows: CompareRow[] }) {
  const labels = runLabels(rows);
  const note = wallTimeNote(rows);
  return (
    <div className="glass-table">
      <table className="telemetry">
        <caption className="sr-only">Telemetría de las corridas comparadas</caption>
        <thead>
          <tr>
            <th scope="col">Métrica</th>
            {rows.map((row, index) => (
              <th key={row.run_id} scope="col">
                <span
                  className="run-head"
                  style={{ "--run-color": `var(--run-${index})` } as CSSProperties}
                >
                  <span className="swatch" aria-hidden="true" />
                  {labels[index]}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {compareRows(rows).map((metric) => {
            const values = rows.map((row) => metric.read(row));
            const best = bestIndices(values, metric.direction);
            return (
              <tr key={metric.key}>
                <th scope="row">{metric.label}</th>
                {values.map((value, index) => (
                  <td
                    key={rows[index].run_id}
                    className={best.includes(index) ? "num best" : "num"}
                  >
                    {value === null ? "—" : formatMetric(metric.key, value)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
      {note ? <p className="telemetry-note">{note}</p> : null}
    </div>
  );
}
