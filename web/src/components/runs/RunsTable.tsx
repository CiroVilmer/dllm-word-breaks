"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useMemo, useState, type MouseEvent } from "react";
import { ParadigmMark } from "@/components/shell/ParadigmMark";
import { formatDecimal, formatInt, formatSeconds, shortRevision } from "@/lib/format";
import { runHref } from "@/lib/routes";
import { modelHues } from "@/lib/runs/summary";
import { compareState, toggleSelection } from "@/lib/runs/selection";
import {
  DEFAULT_SORT,
  NO_FILTERS,
  filterOptions,
  filterRows,
  isFiltered,
  nextSort,
  shareOfMax,
  sortRows,
  type Filters,
  type RunRow,
  type Sort,
  type SortKey,
} from "@/lib/runs/table";
import { RunsToolbar } from "./RunsToolbar";
import styles from "./RunsTable.module.css";

type Column = { key: SortKey; label: string; numeric?: boolean; className?: string };

const COLUMNS: readonly Column[] = [
  { key: "createdAt", label: "Fecha", className: styles.colDate },
  { key: "model", label: "Modelo", className: styles.colModel },
  { key: "planner", label: "Planner", className: styles.colPlanner },
  { key: "prompt", label: "Prompt", className: styles.colPrompt },
  { key: "nfe", label: "NFE", numeric: true },
  { key: "tokens", label: "Tokens", numeric: true },
  { key: "nfePerToken", label: "NFE/token", numeric: true, className: styles.colCost },
  { key: "wallS", label: "Tiempo", numeric: true },
];

/** Every run as one dense row: sortable headers, client-side filters and a selection that opens
 * the comparator. Data arrives as props from the Server Component; nothing is fetched here. */
export function RunsTable({ rows }: { rows: readonly RunRow[] }) {
  const [sort, setSort] = useState<Sort>(DEFAULT_SORT);
  const [filters, setFilters] = useState<Filters>(NO_FILTERS);
  const [selection, setSelection] = useState<string[]>([]);

  const options = useMemo(() => filterOptions(rows), [rows]);
  const visible = useMemo(() => sortRows(filterRows(rows, filters), sort), [rows, filters, sort]);
  const costShare = useMemo(() => shareOfMax(rows.map((row) => row.nfePerToken)), [rows]);
  const shareById = useMemo(
    () => new Map(rows.map((row, index) => [row.runId, costShare[index]])),
    [rows, costShare],
  );
  const hues = useMemo(() => modelHues(rows), [rows]);
  const selectedRows = useMemo(
    () => rows.filter((row) => selection.includes(row.runId)),
    [rows, selection],
  );
  const state = compareState(selectedRows);
  const selectedGroup = selectedRows[0]?.groupKey ?? null;

  return (
    <div className={styles.root}>
      <RunsToolbar
        filters={filters}
        options={options}
        onFilters={setFilters}
        total={rows.length}
        shown={visible.length}
        selected={selectedRows.length}
        state={state}
        onClearSelection={() => setSelection([])}
      />
      <div className={styles.scroller}>
        <table className={styles.table}>
          <caption className="sr-only">
            Corridas, una por fila. Las columnas se ordenan con sus encabezados.
          </caption>
          <thead>
            <tr>
              <th scope="col" className={styles.colSelect}>
                <span className="sr-only">Seleccionar para comparar</span>
              </th>
              {COLUMNS.map((column) => (
                <SortHeader
                  key={column.key}
                  column={column}
                  sort={sort}
                  onSort={() => setSort(nextSort(sort, column.key))}
                />
              ))}
            </tr>
          </thead>
          <tbody>
            {visible.map((row) => (
              <Row
                key={row.runId}
                row={row}
                share={shareById.get(row.runId) ?? 0}
                hue={hues.get(row.model) ?? 0}
                selected={selection.includes(row.runId)}
                dimmed={selectedGroup !== null && row.groupKey !== selectedGroup}
                onToggle={() => setSelection((current) => toggleSelection(current, row.runId))}
              />
            ))}
            {visible.length === 0 ? (
              <tr>
                <td colSpan={COLUMNS.length + 1} className={styles.noMatch}>
                  Ninguna corrida coincide con los filtros.{" "}
                  {isFiltered(filters) ? (
                    <button type="button" className={styles.inlineAction} onClick={() => setFilters(NO_FILTERS)}>
                      Quitar filtros
                    </button>
                  ) : null}
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function SortHeader({ column, sort, onSort }: { column: Column; sort: Sort; onSort: () => void }) {
  const active = sort.key === column.key;
  return (
    <th
      scope="col"
      aria-sort={active ? sort.direction : "none"}
      className={[column.className, column.numeric ? styles.numeric : ""].join(" ")}
    >
      <button type="button" className={styles.sortButton} onClick={onSort}>
        <span>{column.label}</span>
        <svg
          className={styles.sortIcon}
          data-active={active}
          data-direction={active ? sort.direction : "descending"}
          viewBox="0 0 10 10"
          aria-hidden="true"
        >
          <path d="M2.5 4l2.5 2.5L7.5 4" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>
    </th>
  );
}

type RowProps = {
  row: RunRow;
  share: number;
  hue: number;
  selected: boolean;
  dimmed: boolean;
  onToggle: () => void;
};

const INTERACTIVE = "a, button, input, label, select";

function Row({ row, share, hue, selected, dimmed, onToggle }: RowProps) {
  const router = useRouter();
  const href = row.sampleId === null ? null : runHref(row.runId, row.sampleId);

  // The planner link is the keyboard and assistive-tech path; a click anywhere else on the row is
  // a pointer shortcut to the same page. Text selection and modified clicks are left alone.
  function onRowClick(event: MouseEvent<HTMLTableRowElement>) {
    if (href === null || event.defaultPrevented) return;
    if ((event.target as Element).closest(INTERACTIVE)) return;
    if (window.getSelection()?.toString()) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey) {
      window.open(href, "_blank", "noopener");
      return;
    }
    router.push(href);
  }

  return (
    <tr
      className={styles.row}
      data-selected={selected}
      data-dimmed={dimmed}
      data-link={href !== null}
      onClick={onRowClick}
    >
      <td className={styles.colSelect}>
        <input
          type="checkbox"
          className={styles.check}
          checked={selected}
          onChange={onToggle}
          aria-label={`Seleccionar ${row.planner}, ${row.when}`}
        />
      </td>
      <td className={styles.muted} title={row.whenExact}>
        <time dateTime={row.createdAt}>{row.when}</time>
      </td>
      <td className={styles.muted} title={`${row.model} · revisión ${shortRevision(row.revision)}`}>
        <span className={styles.modelName}>
          <span className={styles.modelDot} style={{ background: `var(--run-${hue})` }} aria-hidden="true" />
          <span className={styles.truncate}>{row.model}</span>
          <ParadigmMark paradigm={row.paradigm} />
        </span>
      </td>
      <td className={styles.colPlanner}>
        {href === null ? (
          <span className={styles.truncate} title={`${row.runId} (sin muestras)`}>{row.planner}</span>
        ) : (
          <Link className={styles.primaryLink} href={href} prefetch={false} title={row.runId}>
            {row.planner}
          </Link>
        )}
      </td>
      <td className={`${styles.colPrompt} ${styles.muted}`} title={row.prompt}>
        <span className={styles.truncate}>{row.prompt}</span>
      </td>
      <td className={styles.numeric}>{formatInt(row.nfe)}</td>
      <td className={styles.numeric}>{formatInt(row.tokens)}</td>
      <td className={`${styles.numeric} ${styles.colCost}`}>
        <span className={styles.cost}>
          <span className={styles.bar} aria-hidden="true">
            <span className={styles.barFill} style={{ transform: `scaleX(${share})` }} />
          </span>
          <span>{formatDecimal(row.nfePerToken)}</span>
        </span>
      </td>
      <td className={`${styles.numeric} ${styles.muted}`}>{formatSeconds(row.wallS)}</td>
    </tr>
  );
}
