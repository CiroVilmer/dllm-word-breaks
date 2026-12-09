import type { ChartPanel, StudyChart } from "@/lib/api/client";
import {
  CHART_COPY,
  formatValue,
  panelLabel,
  panelScale,
  position,
  rowLabel,
  seriesHues,
  seriesLabel,
  type Scale,
} from "@/lib/bench/studies";
import { runHueVar } from "@/lib/theme/hues";
import styles from "./StudyChartView.module.css";

type Props = {
  chart: StudyChart;
  /** Heading level of the chart title. */
  level?: 2 | 3;
  /** Show only the first panel (the overview's teaser). */
  firstPanelOnly?: boolean;
};

/** One featured chart: a bar per value with its 95% interval as a thin line, one panel per
 * benchmark or metric, values exactly as the CSV holds them (only formatted). The source file is
 * printed under it. Server Component. */
export function StudyChartView({ chart, level = 3, firstPanelOnly = false }: Props) {
  const copy = CHART_COPY[chart.id];
  const Heading = `h${level}` as const;
  const hues = seriesHues(chart);
  const panels = firstPanelOnly ? chart.panels.slice(0, 1) : chart.panels;
  return (
    <figure className={styles.figure}>
      <figcaption className={styles.caption}>
        <Heading className={styles.title}>{copy?.title ?? chart.id}</Heading>
        {copy?.reading ? <p className={styles.reading}>{copy.reading}</p> : null}
      </figcaption>

      {chart.error ? (
        <p className={styles.error}>
          No se pudo leer el archivo: <code>{chart.error}</code>
        </p>
      ) : (
        <>
          <ul className={styles.legend} aria-label="Series">
            {[...hues].map(([series, slot]) => (
              <li key={series}>
                <span className={styles.swatch} style={{ background: runHueVar(slot) }} aria-hidden="true" />
                {seriesLabel(series)}
              </li>
            ))}
            <li className={styles.legendCi}>
              <span className={styles.ciSample} aria-hidden="true" />
              intervalo del 95 %
            </li>
          </ul>
          {panels.map((panel) => (
            <Panel key={panel.key} panel={panel} hues={hues} showSeries={hues.size > 1} />
          ))}
          {firstPanelOnly && chart.panels.length > 1 ? (
            <p className={styles.more}>
              y {chart.panels.length - 1} {chart.panels.length - 1 === 1 ? "panel más" : "paneles más"} en la
              página del experimento
            </p>
          ) : null}
        </>
      )}

      <footer className={styles.foot}>
        {copy?.caveat ? <p className={styles.caveat}>{copy.caveat}</p> : null}
        <p className={styles.source}>
          Fuente: <code>{chart.source}</code>
        </p>
      </footer>
    </figure>
  );
}

function Panel({ panel, hues, showSeries }: { panel: ChartPanel; hues: Map<string, number>; showSeries: boolean }) {
  const scale = panelScale(panel);
  const zero = scale.min < 0 ? position(0, scale) : null;
  return (
    <section className={styles.panel} aria-label={panelLabel(panel.key)}>
      <header className={styles.panelHead}>
        <h4 className={styles.panelTitle}>{panelLabel(panel.key)}</h4>
        {panel.metric ? (
          <span className={styles.metric} title="La métrica como la nombra el archivo">
            {panel.metric}
          </span>
        ) : null}
        <span className={styles.axis} aria-hidden="true">
          {formatValue(scale.min, panel.unit)} – {formatValue(scale.max, panel.unit)}
        </span>
      </header>
      <div className={styles.rows} role="list">
        {panel.rows.map((row) => {
          const reading = rowLabel(row.label);
          return (
            <div key={row.label} className={styles.row} role="listitem">
              <div className={styles.rowLabel}>
                <span className={styles.rowName}>{reading ?? row.label}</span>
                {reading ? <code className={styles.rowCode}>{row.label}</code> : null}
              </div>
              <div className={styles.bars}>
                {row.points.map((point, index) => (
                  <Bar
                    key={`${point.series}-${index}`}
                    scale={scale}
                    zero={zero}
                    unit={panel.unit}
                    hue={hues.get(point.series) ?? 0}
                    series={point.series}
                    value={point.value}
                    lo={point.lo}
                    hi={point.hi}
                    n={point.n}
                    note={point.note}
                    showSeries={showSeries}
                  />
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

type BarProps = {
  scale: Scale;
  zero: number | null;
  unit: ChartPanel["unit"];
  hue: number;
  series: string;
  value: number | null;
  lo: number | null;
  hi: number | null;
  n: number | null;
  note: string | null | undefined;
  /** Print the series name before the bar (off when the chart has one series: the legend says it). */
  showSeries: boolean;
};

function Bar({ scale, zero, unit, hue, series, value, lo, hi, n, note, showSeries }: BarProps) {
  const base = zero ?? 0;
  const at = value === null ? null : position(value, scale);
  const left = at === null ? base : Math.min(base, at);
  const width = at === null ? 0 : Math.abs(at - base);
  const hasCi = lo !== null && hi !== null;
  const interval = hasCi ? `, intervalo ${formatValue(lo, unit)} a ${formatValue(hi, unit)}` : "";
  const label = `${seriesLabel(series)}: ${formatValue(value, unit)}${interval}${n !== null ? `, n = ${n}` : ""}${note ? `, etiqueta ${note}` : ""}`;
  return (
    <div className={styles.bar} aria-label={label} title={value !== null ? `valor en el archivo: ${value}` : undefined}>
      <span className={styles.series} aria-hidden={!showSeries}>{showSeries ? seriesLabel(series) : ""}</span>
      <span className={styles.track}>
        {zero !== null ? <span className={styles.zero} style={{ left: `${zero}%` }} aria-hidden="true" /> : null}
        <span
          className={styles.fill}
          style={{ left: `${left}%`, width: `${width}%`, background: runHueVar(hue) }}
          aria-hidden="true"
        />
        {hasCi ? (
          <span
            className={styles.ci}
            style={{ left: `${position(lo, scale)}%`, width: `${Math.max(0, position(hi, scale) - position(lo, scale))}%` }}
            aria-hidden="true"
          />
        ) : null}
      </span>
      <span className={styles.value}>
        {formatValue(value, unit)}
        {note ? <span className={styles.note}> · {note}</span> : null}
      </span>
    </div>
  );
}
