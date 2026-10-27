import { deltaTicks } from "@/lib/bench/experiments";
import { formatCount, formatInterval, formatRate, formatRateDelta, formatTokensPerStep } from "@/lib/bench/format";
import type { Forest, ForestRow } from "@/lib/bench/forest";
import { linearScale } from "@/lib/bench/scale";
import { runHueVar } from "@/lib/theme/hues";
import tables from "./SummaryTable.module.css";
import styles from "./ForestPlot.module.css";

const WIDTH = 1080;
const LABEL_W = 280;
const VALUE_W = 170;
const PLOT = { left: LABEL_W + 12, right: WIDTH - VALUE_W - 12 };
const HEAD = 30;
const ROW = 38;
const LINE = 14;
const CAP = 4;
/** Characters of reason text per line in the plot and value columns (11px sans). */
const WRAP = 88;

function wrap(text: string, width: number): string[] {
  const lines: string[] = [];
  let line = "";
  for (const word of text.split(/\s+/)) {
    if (line && line.length + 1 + word.length > width) {
      lines.push(line);
      line = word;
    } else {
      line = line ? `${line} ${word}` : word;
    }
  }
  if (line) lines.push(line);
  return lines;
}

/** Vertical position of every row: a text row grows with its wrapped reason. */
function layoutRows(rows: readonly ForestRow[]) {
  const layout: { row: ForestRow; lines: string[]; top: number; height: number }[] = [];
  let offset = HEAD;
  for (const row of rows) {
    const lines = row.kind === "text" ? wrap(row.reason, WRAP) : [];
    const height = row.kind === "text" ? Math.max(ROW, 12 + lines.length * LINE + 6) : ROW;
    layout.push({ row, lines, top: offset, height });
    offset += height;
  }
  return { layout, height: offset + 8 };
}

function rowLabel(row: ForestRow): string {
  const parts = [row.model ?? "sin modelo"];
  if (row.tag !== null) parts.push(row.tag);
  parts.push(`s${row.seed ?? "?"}`);
  return parts.join(" · ");
}

function contrastLabel(row: ForestRow): string {
  return `${row.parallelSetting ?? "?"} − ${row.referenceSetting ?? "?"}`;
}

type Props = {
  forest: Forest;
  hues: ReadonlyMap<string, number>;
  rateLabel: string;
};

/** Paired differences, parallel minus reference, with their 95% CI and a zero line. A row that is
 * not paired, or whose difference is undefined, is text with the reason. No row is coloured as
 * better or worse: the CI is not a test of H-001. Hand-written SVG. Server Component. */
export function ForestPlot({ forest, hues, rateLabel }: Props) {
  const { rows, domain } = forest;
  const ticks = domain ? deltaTicks(domain[0], domain[1], 5) : [];
  const x =
    ticks.length > 0
      ? linearScale([ticks[0].value, ticks[ticks.length - 1].value], [PLOT.left, PLOT.right])
      : null;

  const { layout, height } = layoutRows(rows);

  return (
    <figure className={styles.figure}>
      <div className={styles.plotScroll}>
        <svg
          className={styles.svg}
          viewBox={`0 0 ${WIDTH} ${height}`}
          role="img"
          aria-label={`Diferencia pareada de ${rateLabel.toLowerCase()}, paralela menos referencia, por modelo. Los datos están en la tabla de abajo.`}
        >
          <text className={styles.colHead} x={0} y={18}>
            Modelo · paralela − referencia
          </text>
          <text className={styles.colHead} x={WIDTH} y={18} textAnchor="end">
            Diferencia · IC 95%
          </text>
          {x
            ? ticks.map((tick) => (
                <g key={tick.value} className={styles.grid}>
                  <line x1={x(tick.value)} x2={x(tick.value)} y1={HEAD - 4} y2={height - 8} />
                  <text x={x(tick.value)} y={18} textAnchor="middle">
                    {tick.label}
                  </text>
                </g>
              ))
            : null}
          {x ? (
            <line className={styles.zero} x1={x(0)} x2={x(0)} y1={HEAD - 4} y2={height - 8} />
          ) : null}

          {layout.map(({ row, lines, top, height: rowHeight }) => {
            const mid = top + ROW / 2;
            const color = row.model === null ? "var(--text-subtle)" : runHueVar(hues.get(row.model) ?? 0);
            return (
              <g key={row.key}>
                <line className={styles.rowRule} x1={0} x2={WIDTH} y1={top + rowHeight} y2={top + rowHeight} />
                <circle cx={5} cy={top + 13} r={4} style={{ fill: color }} />
                <text className={styles.label} x={16} y={top + 13} dy="0.32em">
                  {rowLabel(row)}
                </text>
                <text className={styles.sublabel} x={16} y={top + 28} dy="0.32em">
                  {contrastLabel(row)}
                </text>
                {row.kind === "text" ? (
                  <text className={styles.reason} x={PLOT.left} y={top + 13}>
                    {lines.map((line, index) => (
                      <tspan key={index} x={PLOT.left} dy={index === 0 ? "0.32em" : LINE}>
                        {line}
                      </tspan>
                    ))}
                  </text>
                ) : x ? (
                  <g style={{ color }}>
                    <title>
                      {`${rowLabel(row)}, ${contrastLabel(row)}: ${formatRateDelta(row.estimate)} ${formatInterval(row.lo, row.hi, (v) => formatRateDelta(v))}, n = ${formatCount(row.n)} de ${formatCount(row.nPrompts)} prompts`}
                    </title>
                    {row.lo !== null && row.hi !== null ? (
                      <g className={styles.whisker}>
                        <line x1={x(row.lo)} x2={x(row.hi)} y1={mid} y2={mid} />
                        <line x1={x(row.lo)} x2={x(row.lo)} y1={mid - CAP} y2={mid + CAP} />
                        <line x1={x(row.hi)} x2={x(row.hi)} y1={mid - CAP} y2={mid + CAP} />
                      </g>
                    ) : null}
                    <circle
                      className={styles.dot}
                      data-partial={row.partial}
                      cx={x(row.estimate)}
                      cy={mid}
                      r={4.5}
                    />
                  </g>
                ) : null}
                {row.kind === "point" ? (
                  <>
                    <text className={styles.value} x={WIDTH} y={top + 13} dy="0.32em" textAnchor="end">
                      {formatRateDelta(row.estimate)}
                      {row.partial ? ` · n ${row.n}/${row.nPrompts}` : ""}
                    </text>
                    <text className={styles.sublabel} x={WIDTH} y={top + 28} dy="0.32em" textAnchor="end">
                      {row.lo !== null && row.hi !== null
                        ? formatInterval(row.lo, row.hi, (v) => formatRateDelta(v))
                        : "IC no definido"}
                    </text>
                  </>
                ) : null}
              </g>
            );
          })}
        </svg>
      </div>
      <figcaption className={styles.note}>
        Cada fila: la diferencia media por prompt de la celda paralela menos la de referencia (mismo
        modelo y semilla), con su intervalo de 95%. A la derecha de la línea del cero, la paralela
        tiene una tasa más alta. Punto hueco: calculada sobre menos prompts que los comunes.
      </figcaption>

      <details className={styles.fallback}>
        <summary>Datos del gráfico como tabla</summary>
        <div className={tables.scroller}>
          <table className={tables.table}>
            <caption className="sr-only">Diferencias pareadas de {rateLabel.toLowerCase()}.</caption>
            <thead>
              <tr>
                <th scope="col">Modelo</th>
                <th scope="col">Paralela − referencia</th>
                <th scope="col" className={tables.numeric}>Diferencia</th>
                <th scope="col" className={tables.numeric}>IC 95%</th>
                <th scope="col" className={tables.numeric}>n / prompts</th>
                <th scope="col" className={tables.numeric}>Ref.</th>
                <th scope="col" className={tables.numeric}>Par.</th>
                <th scope="col" className={tables.numeric}>tok/fwd par.</th>
                <th scope="col" className={tables.numeric}>Salidas idénticas</th>
                <th scope="col">Nota</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.key}>
                  <th scope="row" className={`${tables.rowHead} ${tables.mono}`}>
                    {rowLabel(row)}
                  </th>
                  <td className={tables.mono}>{contrastLabel(row)}</td>
                  {row.kind === "point" ? (
                    <>
                      <td className={`${tables.numeric} ${tables.value}`}>{formatRateDelta(row.estimate)}</td>
                      <td className={`${tables.numeric} ${tables.muted}`}>
                        {formatInterval(row.lo, row.hi, (v) => formatRateDelta(v))}
                      </td>
                      <td className={tables.numeric}>
                        {formatCount(row.n)} / {formatCount(row.nPrompts)}
                      </td>
                      <td className={tables.numeric}>{formatRate(row.ref)}</td>
                      <td className={tables.numeric}>{formatRate(row.par)}</td>
                      <td className={tables.numeric}>{formatTokensPerStep(row.xPar)}</td>
                      <td className={tables.numeric}>{formatCount(row.identicalOutputs)}</td>
                      <td className={tables.wrap}>{row.note ?? ""}</td>
                    </>
                  ) : (
                    <td colSpan={8} className={tables.wrap}>
                      {row.reason}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
