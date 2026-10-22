import type { CompareRow } from "@/lib/api/client";
import { COMPARE_ROWS, bestIndices, formatMetric } from "@/lib/compare/metrics";

/** One column per run, one row per metric. The best value of each row is violet. */
export function TelemetryTable({ rows }: { rows: CompareRow[] }) {
  return (
    <div className="glass-table">
      <table className="telemetry">
        <caption className="sr-only">Telemetría de las corridas comparadas</caption>
        <thead>
          <tr>
            <th scope="col">Métrica</th>
            {rows.map((row) => (
              <th key={row.run_id} scope="col">
                {row.planner_name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {COMPARE_ROWS.map((metric) => {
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
    </div>
  );
}
