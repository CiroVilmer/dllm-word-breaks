import { plainTicks, rateTicks } from "@/lib/bench/experiments";
import { formatInterval, formatRate, formatTokensPerStep, formatCount } from "@/lib/bench/format";
import { seriesLabel, type RateChart as Chart } from "@/lib/bench/rateChart";
import { linearScale } from "@/lib/bench/scale";
import { runHueVar } from "@/lib/theme/hues";
import tables from "./SummaryTable.module.css";
import styles from "./RateChart.module.css";

// Drawn at its own size (viewBox units = CSS px up to the max width), so the 11px labels stay
// 11px on a desktop; narrower screens scroll the figure sideways instead of shrinking the text.
const WIDTH = 880;
const HEIGHT = 340;
const MARGIN = { top: 18, right: 24, bottom: 52, left: 64 };
const CAP = 4;

/** Dash patterns that tell apart several series of one model (tags, seeds); the hue is the model. */
const DASHES = ["", "6 4", "2 4", "10 4 2 4"];

/** Minimum horizontal room (px) between two setting labels on the same row. */
const LABEL_ROOM = 48;

/** Where each point's setting label goes: above, below when the previous label above is too
 * close, or nowhere when both rows are taken (the table and the tooltip still name it). */
function labelPlacement(xs: readonly number[]): ("above" | "below" | null)[] {
  let lastAbove = -Infinity;
  let lastBelow = -Infinity;
  return xs.map((cx) => {
    if (cx - lastAbove >= LABEL_ROOM) {
      lastAbove = cx;
      return "above";
    }
    if (cx - lastBelow >= LABEL_ROOM) {
      lastBelow = cx;
      return "below";
    }
    return null;
  });
}

type Props = {
  chart: Chart;
  rateLabel: string;
  /** "Tokens conservados por forward que revela" or the like. */
  xLabel: string;
};

/** Rate against realized parallelism: one line per (model, tag, seed), 95% CI whiskers, a legend
 * that names every series, and the same numbers as a table. Hand-written SVG. Server Component. */
export function RateChart({ chart, rateLabel, xLabel }: Props) {
  const { series, xDomain, yDomain } = chart;
  if (!xDomain || !yDomain || series.length === 0) {
    return <p className={styles.empty}>No hay puntos con tasa y tokens por forward definidos.</p>;
  }
  const xTicks = plainTicks(xDomain[0], xDomain[1], 6);
  const yTicks = rateTicks(yDomain[0], yDomain[1], 5);
  const x = linearScale(
    [xTicks[0].value, xTicks[xTicks.length - 1].value],
    [MARGIN.left, WIDTH - MARGIN.right],
  );
  const y = linearScale(
    [yTicks[0].value, yTicks[yTicks.length - 1].value],
    [HEIGHT - MARGIN.bottom, MARGIN.top],
  );
  const dashIndex = new Map<string, number>();
  const perModel = new Map<string, number>();
  for (const entry of series) {
    const model = entry.model ?? "";
    const index = perModel.get(model) ?? 0;
    perModel.set(model, index + 1);
    dashIndex.set(entry.key, index % DASHES.length);
  }

  return (
    <figure className={styles.figure}>
      <div className={styles.plotScroll}>
        <svg
          className={styles.svg}
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          role="img"
          aria-label={`${rateLabel} contra ${xLabel.toLowerCase()}, una línea por modelo y semilla. Los datos están en la tabla de abajo.`}
        >
          <g className={styles.grid}>
            {yTicks.map((tick) => (
              <g key={`y${tick.value}`}>
                <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick.value)} y2={y(tick.value)} />
                <text x={MARGIN.left - 8} y={y(tick.value)} dy="0.32em" textAnchor="end">
                  {tick.label}
                </text>
              </g>
            ))}
            {xTicks.map((tick) => (
              <g key={`x${tick.value}`}>
                <line
                  className={styles.xTick}
                  x1={x(tick.value)}
                  x2={x(tick.value)}
                  y1={HEIGHT - MARGIN.bottom}
                  y2={HEIGHT - MARGIN.bottom + 5}
                />
                <text x={x(tick.value)} y={HEIGHT - MARGIN.bottom + 18} textAnchor="middle">
                  {tick.label}
                </text>
              </g>
            ))}
          </g>
          <line
            className={styles.axis}
            x1={MARGIN.left}
            x2={WIDTH - MARGIN.right}
            y1={HEIGHT - MARGIN.bottom}
            y2={HEIGHT - MARGIN.bottom}
          />
          <text className={styles.axisLabel} x={(MARGIN.left + WIDTH - MARGIN.right) / 2} y={HEIGHT - 10} textAnchor="middle">
            {xLabel} (tok/fwd)
          </text>
          <text
            className={styles.axisLabel}
            transform={`translate(14 ${(MARGIN.top + HEIGHT - MARGIN.bottom) / 2}) rotate(-90)`}
            textAnchor="middle"
          >
            {rateLabel}
          </text>

          {series.map((entry) => {
            const color = runHueVar(entry.hue);
            const dash = DASHES[dashIndex.get(entry.key) ?? 0];
            const path = entry.points
              .map((point, index) => `${index === 0 ? "M" : "L"}${x(point.x).toFixed(1)} ${y(point.y).toFixed(1)}`)
              .join(" ");
            return (
              <g key={entry.key} style={{ color }}>
                <path className={styles.line} d={path} strokeDasharray={dash || undefined} />
                {entry.points.map((point, index, points) => {
                  const cx = x(point.x);
                  const place = labelPlacement(points.map((p) => x(p.x)))[index];
                  return (
                    <g key={`${point.cellId}-${point.setting}`}>
                      <title>
                        {`${seriesLabel(entry)} · ${point.setting ?? "?"}: ${formatRate(point.y)} ${formatInterval(point.lo, point.hi)} a ${formatTokensPerStep(point.x)}, n = ${formatCount(point.nSamples)}`}
                      </title>
                      {point.lo !== null && point.hi !== null ? (
                        <g className={styles.whisker}>
                          <line x1={cx} x2={cx} y1={y(point.lo)} y2={y(point.hi)} />
                          <line x1={cx - CAP} x2={cx + CAP} y1={y(point.lo)} y2={y(point.lo)} />
                          <line x1={cx - CAP} x2={cx + CAP} y1={y(point.hi)} y2={y(point.hi)} />
                        </g>
                      ) : null}
                      <circle className={styles.dot} cx={cx} cy={y(point.y)} r={4.5} />
                      {place ? (
                        <text
                          className={styles.pointLabel}
                          x={cx + 7}
                          y={y(point.y) + (place === "above" ? -8 : 16)}
                        >
                          {point.setting ?? ""}
                        </text>
                      ) : null}
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>
      </div>

      <figcaption className={styles.caption}>
        <ul className={styles.legend} aria-label="Series">
          {series.map((entry) => (
            <li key={entry.key}>
              <svg className={styles.legendKey} viewBox="0 0 24 10" aria-hidden="true" style={{ color: runHueVar(entry.hue) }}>
                <line x1="1" x2="23" y1="5" y2="5" strokeDasharray={DASHES[dashIndex.get(entry.key) ?? 0] || undefined} />
                <circle cx="12" cy="5" r="3" />
              </svg>
              {seriesLabel(entry)}
            </li>
          ))}
        </ul>
        <p className={styles.note}>
          Barras: intervalo de 95% de cada celda. Las semillas son series separadas; no se promedian.
          {chart.skipped > 0
            ? ` ${chart.skipped} ${chart.skipped === 1 ? "fila sin tasa o sin tokens por forward" : "filas sin tasa o sin tokens por forward"} no se dibujan.`
            : ""}
          {chart.outsideSpec > 0
            ? ` ${chart.outsideSpec} ${chart.outsideSpec === 1 ? "fila fuera del spec" : "filas fuera del spec"} no se dibujan.`
            : ""}
        </p>
      </figcaption>

      <details className={styles.fallback}>
        <summary>Datos del gráfico como tabla</summary>
        <div className={tables.scroller}>
          <table className={tables.table}>
            <caption className="sr-only">
              {rateLabel} y tokens por forward de cada punto del gráfico.
            </caption>
            <thead>
              <tr>
                <th scope="col">Serie</th>
                <th scope="col">Configuración</th>
                <th scope="col" className={tables.numeric}>tok/fwd</th>
                <th scope="col" className={tables.numeric}>{rateLabel}</th>
                <th scope="col" className={tables.numeric}>IC 95%</th>
                <th scope="col" className={tables.numeric}>n</th>
              </tr>
            </thead>
            <tbody>
              {series.flatMap((entry) =>
                entry.points.map((point) => (
                  <tr key={`${entry.key}-${point.cellId}-${point.setting}`}>
                    <th scope="row" className={`${tables.rowHead} ${tables.mono}`}>
                      {seriesLabel(entry)}
                    </th>
                    <td className={tables.mono}>{point.setting ?? "—"}</td>
                    <td className={tables.numeric}>{formatTokensPerStep(point.x)}</td>
                    <td className={`${tables.numeric} ${tables.value}`}>{formatRate(point.y)}</td>
                    <td className={`${tables.numeric} ${tables.muted}`}>{formatInterval(point.lo, point.hi)}</td>
                    <td className={tables.numeric}>{formatCount(point.nSamples)}</td>
                  </tr>
                )),
              )}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
