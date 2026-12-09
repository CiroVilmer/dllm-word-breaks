import type { ChartPanel, StudyChart } from "@/lib/api/client";
import { axisTitle, cellNumber, figureAxis, nRange, seriesOrder } from "@/lib/bench/paper";
import { CHART_COPY, panelLabel, position, rowLabel, seriesHues, seriesLabel } from "@/lib/bench/studies";
import { runHueVar } from "@/lib/theme/hues";
import styles from "./Paper.module.css";
import { statusText, type SourceStatus } from "./PaperTable";

const WIDTH = 720;
const LABEL_W = 178;
const RIGHT = 28;
const PLOT_W = WIDTH - LABEL_W - RIGHT;
const LEGEND_H = 26;
const TITLE_H = 22;
const POINT_GAP = 13;
const ROW_PAD = 9;
const AXIS_H = 44;
const PANEL_GAP = 18;

type Layout = { panel: ChartPanel; top: number; height: number };

function layoutPanels(panels: readonly ChartPanel[], nSeries: number, showTitles: boolean): { items: Layout[]; height: number } {
  let y = LEGEND_H;
  const items: Layout[] = [];
  for (const panel of panels) {
    const rowsH = panel.rows.length * (nSeries * POINT_GAP + ROW_PAD);
    const height = (showTitles ? TITLE_H : 4) + rowsH + AXIS_H;
    items.push({ panel, top: y, height });
    y += height + PANEL_GAP;
  }
  return { items, height: y - PANEL_GAP };
}

/** A numbered figure in paper format: a dot per value with its 95% interval as an error bar,
 * one small multiple per benchmark, axes with ticks and a titled unit, a legend, and the caption
 * below (with the source file and review status). Server Component. */
export function PaperFigure({
  chart,
  number,
  status,
  compact = false,
}: {
  chart: StudyChart;
  number: number;
  status: SourceStatus;
  /** Only the first panel (the overview's teaser). */
  compact?: boolean;
}) {
  const copy = CHART_COPY[chart.id];
  const series = seriesOrder(chart);
  const hues = seriesHues(chart);
  const panels = compact ? chart.panels.slice(0, 1) : chart.panels;
  const showTitles = panels.length > 1 || compact;
  const { items, height } = layoutPanels(panels, series.length, showTitles);
  const titleId = `figura-${chart.id}-${number}`;
  return (
    <figure className={styles.figure} aria-labelledby={titleId}>
      <svg className={styles.svg} viewBox={`0 0 ${WIDTH} ${height}`} role="img" aria-labelledby={titleId}>
        <g aria-hidden="true">
          {series.map((name, index) => {
            const x = LABEL_W + index * 120;
            return (
              <g key={name} transform={`translate(${x}, 10)`}>
                <line x1={0} x2={16} y1={0} y2={0} stroke={runHueVar(hues.get(name) ?? 0)} strokeWidth={1.4} />
                <circle cx={8} cy={0} r={3.6} fill={runHueVar(hues.get(name) ?? 0)} />
                <text x={22} y={4} className={styles.legendText}>
                  {seriesLabel(name)}
                </text>
              </g>
            );
          })}
          <text x={WIDTH - RIGHT} y={14} textAnchor="end" className={styles.legendText}>
            barras: IC 95 %
          </text>
        </g>
        {items.map(({ panel, top, height: h }) => (
          <Panel key={panel.key} panel={panel} top={top} height={h} series={series} hues={hues} showTitle={showTitles} />
        ))}
      </svg>
      <figcaption className={styles.caption} id={titleId}>
        <span className={styles.label}>Figura {number}.</span> {copy?.title ?? chart.id}. {copy?.setup ?? ""}
        {copy?.setup ? ". " : ""}
        {copy?.reading ?? ""} Puntos: estimación; barras: IC 95 %; {nRange(chart)} por punto.
        {compact && chart.panels.length > 1 ? ` Se muestra 1 de ${chart.panels.length} paneles.` : ""} Fuente:{" "}
        <code>{chart.source}</code>. Estado: {statusText(status)}.
      </figcaption>
    </figure>
  );
}

function Panel({
  panel,
  top,
  height,
  series,
  hues,
  showTitle,
}: {
  panel: ChartPanel;
  top: number;
  height: number;
  series: readonly string[];
  hues: Map<string, number>;
  showTitle: boolean;
}) {
  const axis = figureAxis(panel);
  const x = (value: number) => LABEL_W + (position(value, axis.scale) / 100) * PLOT_W;
  const plotTop = top + (showTitle ? TITLE_H : 4);
  const band = series.length * POINT_GAP + ROW_PAD;
  const axisY = top + height - AXIS_H + 6;
  const zero = axis.scale.min < 0 && axis.scale.max > 0 ? x(0) : null;
  return (
    <g>
      {showTitle ? (
        <text x={0} y={top + 14} className={styles.panelTitle}>
          {panelLabel(panel.key)}
        </text>
      ) : null}
      {axis.ticks.map((tick) => (
        <line key={`g${tick.value}`} x1={x(tick.value)} x2={x(tick.value)} y1={plotTop} y2={axisY} className={styles.grid} />
      ))}
      {zero !== null ? <line x1={zero} x2={zero} y1={plotTop} y2={axisY} className={styles.zero} /> : null}
      {panel.rows.map((row, r) => {
        const rowTop = plotTop + r * band + ROW_PAD / 2;
        const reading = rowLabel(row.label);
        return (
          <g key={row.label}>
            <text x={LABEL_W - 10} y={rowTop + (series.length * POINT_GAP) / 2 + 4} textAnchor="end" className={styles.rowLabel}>
              {reading ?? row.label}
            </text>
            {series.map((name, s) => {
              const point = row.points.find((p) => p.series === name);
              if (!point || point.value === null) return null;
              const cy = rowTop + s * POINT_GAP + POINT_GAP / 2;
              const color = runHueVar(hues.get(name) ?? 0);
              const label = `${reading ?? row.label}, ${seriesLabel(name)}: ${cellNumber(point.value, panel.unit)}`;
              return (
                <g key={name}>
                  <title>{label}</title>
                  {point.lo !== null && point.hi !== null ? (
                    <>
                      <line x1={x(point.lo)} x2={x(point.hi)} y1={cy} y2={cy} stroke={color} strokeWidth={1.3} />
                      <line x1={x(point.lo)} x2={x(point.lo)} y1={cy - 3.5} y2={cy + 3.5} stroke={color} strokeWidth={1.3} />
                      <line x1={x(point.hi)} x2={x(point.hi)} y1={cy - 3.5} y2={cy + 3.5} stroke={color} strokeWidth={1.3} />
                    </>
                  ) : null}
                  <circle cx={x(point.value)} cy={cy} r={3.6} fill={color} />
                </g>
              );
            })}
          </g>
        );
      })}
      <line x1={LABEL_W} x2={LABEL_W + PLOT_W} y1={axisY} y2={axisY} className={styles.axisLine} />
      {axis.ticks.map((tick) => (
        <g key={`t${tick.value}`}>
          <line x1={x(tick.value)} x2={x(tick.value)} y1={axisY} y2={axisY + 4} className={styles.tickLine} />
          <text x={x(tick.value)} y={axisY + 16} textAnchor="middle" className={styles.tickLabel}>
            {tick.label}
          </text>
        </g>
      ))}
      <text x={LABEL_W + PLOT_W / 2} y={axisY + 34} textAnchor="middle" className={styles.axisTitle}>
        {axisTitle(panel)}
      </text>
    </g>
  );
}
