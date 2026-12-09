import Link from "next/link";
import type { ExperimentSummary } from "@/lib/api/client";
import {
  doneSourceLabel,
  progressPercent,
  statusLabel,
  statusTone,
} from "@/lib/bench/experiments";
import { formatCount } from "@/lib/bench/format";
import { ParadigmMark } from "@/components/shell/ParadigmMark";
import { benchmarkHref } from "@/lib/routes";
import { hueSlots, runHueVar } from "@/lib/theme/hues";
import styles from "./ExperimentsList.module.css";

function plural(count: number, one: string, many: string): string {
  return count === 1 ? one : many;
}

/** One card per experiment (a spec in configs/experiments/ or a results/ folder): status,
 * description, dataset, models, cells and done/total. Server Component. */
export function ExperimentsList({
  experiments,
  idPrefix = "exp",
}: {
  experiments: readonly ExperimentSummary[];
  /** Prefix of the card heading ids; distinct per list when a page shows several lists. */
  idPrefix?: string;
}) {
  return (
    <ul className={styles.list}>
      {experiments.map((exp, index) => (
        <li key={exp.name}>
          <ExperimentCard exp={exp} headingId={`${idPrefix}-${index}`} />
        </li>
      ))}
    </ul>
  );
}

function ExperimentCard({ exp, headingId }: { exp: ExperimentSummary; headingId: string }) {
  // The experiment page slots its hues from the models of its cells (progress plus report.json
  // cells); this card uses the spec's models. The lists normally match; a stale report.json that
  // still has a dropped model can shift the slots there (DESIGN.md allows hues to differ by page).
  const hues = hueSlots(exp.models);
  const percent = progressPercent(exp.done, exp.total);
  const source = doneSourceLabel(exp.done_source);
  const tone = statusTone(exp.status);
  const openable = exp.status !== "error";
  return (
    <article className={styles.card} aria-labelledby={headingId}>
      <div className={styles.head}>
        <h2 className={styles.name} id={headingId}>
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
          <span className={styles.errorLabel}>Error del spec:</span> <span lang="en">{exp.spec_error}</span>
        </p>
      ) : null}
      {exp.error ? (
        <p className={styles.error}>
          <span className={styles.errorLabel}>Error:</span> <span lang="en">{exp.error}</span>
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
                    <ParadigmMark paradigm={exp.model_paradigms[model]} />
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
