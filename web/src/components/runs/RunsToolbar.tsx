"use client";

import Link from "next/link";
import { MAX_COMPARE_RUNS } from "@/lib/routes";
import type { CompareState } from "@/lib/runs/selection";
import { NO_FILTERS, isFiltered, type Filters } from "@/lib/runs/table";
import { ruleName } from "@/lib/trace/planner";
import styles from "./RunsToolbar.module.css";

type Props = {
  filters: Filters;
  options: { models: string[]; planners: string[] };
  onFilters: (filters: Filters) => void;
  total: number;
  shown: number;
  selected: number;
  state: CompareState;
  onClearSelection: () => void;
};

const HINTS: Record<Exclude<CompareState["kind"], "ready">, string> = {
  empty: "Marcá 2 a 4 corridas del mismo prompt para compararlas.",
  "too-few": "Marcá al menos una corrida más del mismo prompt.",
  "too-many": `El comparador admite hasta ${MAX_COMPARE_RUNS} corridas.`,
  "mixed-groups": "Solo se comparan corridas del mismo modelo, revisión y prompt.",
};

/** Filters, the run count and the one primary action of the page: compare the selection. */
export function RunsToolbar(props: Props) {
  const { filters, options, onFilters, total, shown, selected, state, onClearSelection } = props;
  return (
    <div className={styles.toolbar}>
      <div className={styles.filters} role="search" aria-label="Filtrar corridas">
        <label className={styles.search}>
          <svg className={styles.searchIcon} viewBox="0 0 16 16" aria-hidden="true">
            <circle cx="7" cy="7" r="4.5" fill="none" stroke="currentColor" strokeWidth="1.4" />
            <path d="M10.5 10.5L13.5 13.5" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
          </svg>
          <span className="sr-only">Buscar en los prompts</span>
          <input
            type="search"
            className={styles.searchInput}
            placeholder="Buscar prompt"
            value={filters.query}
            onChange={(event) => onFilters({ ...filters, query: event.target.value })}
          />
        </label>
        <FilterPill
          label="Modelo"
          value={filters.model}
          values={options.models}
          onChange={(model) => onFilters({ ...filters, model })}
        />
        <FilterPill
          label="Planner"
          value={filters.planner}
          values={options.planners}
          labelOf={ruleName}
          onChange={(planner) => onFilters({ ...filters, planner })}
        />
        {isFiltered(filters) ? (
          <button type="button" className={styles.ghost} onClick={() => onFilters(NO_FILTERS)}>
            Limpiar
          </button>
        ) : null}
      </div>
      <div className={styles.actions}>
        <p
          id="compare-hint"
          className={state.kind === "empty" ? "sr-only" : styles.hint}
          data-warn={state.kind === "mixed-groups" || state.kind === "too-many"}
          aria-live="polite"
        >
          {state.kind === "ready" ? "" : HINTS[state.kind]}
        </p>
        <p className={styles.count} aria-live="polite">
          {shown === total ? total : `${shown} de ${total}`} {total === 1 ? "corrida" : "corridas"}
          {selected > 0 ? (
            <>
              {" · "}
              <button type="button" className={styles.clear} onClick={onClearSelection}>
                {selected} {selected === 1 ? "marcada" : "marcadas"}
                <span className="sr-only">: desmarcar todas</span>
              </button>
            </>
          ) : null}
        </p>
        {state.kind === "ready" ? (
          <Link className={styles.primary} href={state.href} prefetch={false}>
            Comparar ({selected})
          </Link>
        ) : (
          <button
            type="button"
            className={styles.primary}
            disabled
            aria-describedby="compare-hint"
          >
            Comparar{selected > 0 ? ` (${selected})` : ""}
          </button>
        )}
      </div>
    </div>
  );
}

type FilterPillProps = {
  label: string;
  value: string | null;
  values: string[];
  /** How a value is shown; as it is by default. */
  labelOf?: (value: string) => string;
  onChange: (value: string | null) => void;
};

/** A native select dressed as a ghost pill: keyboard, screen reader and mobile pickers for free. */
function FilterPill({ label, value, values, labelOf = String, onChange }: FilterPillProps) {
  return (
    <label className={styles.pill} data-active={value !== null}>
      <span className={styles.pillLabel}>{label}</span>
      <span className={styles.pillValue} aria-hidden="true">
        {value === null ? "Todos" : labelOf(value)}
      </span>
      <select
        className={styles.select}
        aria-label={label}
        value={value ?? ""}
        onChange={(event) => onChange(event.target.value === "" ? null : event.target.value)}
      >
        <option value="">Todos</option>
        {values.map((option) => (
          <option key={option} value={option}>
            {labelOf(option)}
          </option>
        ))}
      </select>
      <svg className={styles.chevron} viewBox="0 0 10 10" aria-hidden="true">
        <path d="M2.5 4l2.5 2.5L7.5 4" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </label>
  );
}
