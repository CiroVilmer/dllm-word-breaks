import Link from "next/link";
import type { ExperimentSummary } from "@/lib/api/client";
import {
  doneSourceLabel,
  progressPercent,
  statusLabel,
  statusTone,
} from "@/lib/bench/experiments";
import { formatCount } from "@/lib/bench/format";
import { benchmarkHref } from "@/lib/routes";
import { hueSlots, runHueVar } from "@/lib/theme/hues";
import styles from "./ExperimentsList.module.css";

function plural(count: number, one: string, many: string): string {
  return count === 1 ? one : many;
}

/** One card per experiment (a spec in configs/experiments/ or a results/ folder): status,
 * description, dataset, models, cells and done/total. Server Component. */
export function ExperimentsList({ experiments }: { experiments: readonly ExperimentSummary[] }) {
  return (
    <ul className={styles.list}>
      {experiments.map((exp) => (
        <li key={exp.name}>
          <ExperimentCard exp={exp} />
        </li>
      ))}
    </ul>
  );
}

function ExperimentCard({ exp }: { exp: ExperimentSummary }) {
  // Same model list (sorted) as the experiment page's hue slots, so a model keeps its colour.
  const hues = hueSlots(exp.models);
  const percent = progressPercent(exp.done, exp.total);
  const source = doneSourceLabel(exp.done_source);
  const tone = statusTone(exp.status);
  const openable = exp.status !== "error";
  return (
    <article className={styles.card} aria-labelledby={`exp-${exp.name}`}>
      <div className={styles.head}>
        <h2 className={styles.name} id={`exp-${exp.name}`}>
          {openable ? (
            <Link href={benchmarkHref(exp.name)} prefetch={false} className={styles.link}>
              {exp.name}
            </Link>
          ) : (
            exp.name
          )}
        </h2>
        <span className={styles.status} data-tone={tone}>
          <span className={styles.statusDot} aria-hidden="true" />
          {statusLabel(exp.status)}
        </span>
        {exp.stale ? (
          <span className={styles.flag} data-tone="error">
            reporte desactualizado
          </span>
        ) : null}
        {exp.report_available ? (
          <span className={styles.flag}>report.json</span>
        ) : exp.scored > 0 ? (
          <span className={styles.flag}>solo CSV</span>
        ) : null}
        {exp.has_paired ? <span className={styles.flag}>con pareados</span> : null}
      </div>

      {exp.description ? <p className={styles.description}>{exp.description}</p> : null}

      {exp.spec_error ? (
        <p className={styles.error}>
          <span className={styles.errorLabel}>Error del spec:</span> {exp.spec_error}
        </p>
      ) : null}
      {exp.error ? (
        <p className={styles.error}>
          <span className={styles.errorLabel}>Error:</span> {exp.error}
        </p>
      ) : null}

      <dl className={styles.facts}>
        <div>
          <dt>Dataset</dt>
          <dd>
            {exp.dataset_name ? <code>{exp.dataset_name}</code> : "—"}
            {exp.n_items !== null ? (
              <span className={styles.muted}>
                {" "}
                · {formatCount(exp.n_items)} {plural(exp.n_items, "ítem", "ítems")}
              </span>
            ) : null}
          </dd>
        </div>
        <div>
          <dt>Celdas</dt>
          <dd className={styles.num}>{formatCount(exp.n_cells)}</dd>
        </div>
        <div className={styles.models}>
          <dt>{plural(exp.models.length, "Modelo", "Modelos")}</dt>
          <dd>
            {exp.models.length === 0 ? (
              "—"
            ) : (
              <ul className={styles.legend}>
                {exp.models.map((model) => (
                  <li key={model}>
                    <span
                      className={styles.swatch}
                      style={{ background: runHueVar(hues.get(model) ?? 0) }}
                      aria-hidden="true"
                    />
                    {model}
                  </li>
                ))}
              </ul>
            )}
          </dd>
        </div>
      </dl>

      <div className={styles.progress}>
        <div className={styles.progressHead}>
          <span className={styles.progressLabel}>Muestras</span>
          <span className={styles.num}>
            {formatCount(exp.done)} / {formatCount(exp.total)}
            {exp.scored > 0 ? (
              <span className={styles.muted}> · {formatCount(exp.scored)} puntuadas</span>
            ) : null}
          </span>
        </div>
        <div
          className={styles.bar}
          role="progressbar"
          aria-label={`Muestras de ${exp.name}`}
          aria-valuemin={0}
          aria-valuemax={exp.total}
          aria-valuenow={exp.done}
          aria-valuetext={`${exp.done} de ${exp.total}`}
        >
          <span className={styles.barFill} style={{ width: `${percent}%` }} data-complete={exp.status === "complete"} />
        </div>
        {source ? <p className={styles.source}>{source}</p> : null}
      </div>
    </article>
  );
}
