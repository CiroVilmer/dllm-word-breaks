import Link from "next/link";
import { notFound, redirect } from "next/navigation";
import { ForestPlot } from "@/components/bench/ForestPlot";
import { ProgressTable } from "@/components/bench/ProgressTable";
import { ProvisionalBadge } from "@/components/bench/ProvisionalBadge";
import { RateChart } from "@/components/bench/RateChart";
import { RateSelector } from "@/components/bench/RateSelector";
import { SummaryTable } from "@/components/bench/SummaryTable";
import styles from "@/components/bench/ExperimentPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { TopBar } from "@/components/shell/TopBar";
import { apiForServer, load, type ExperimentReport } from "@/lib/api/client";
import {
  experimentNotices,
  pairedState,
  parseRate,
  sharedSample,
  statusLabel,
  statusTone,
  summaryTableRows,
} from "@/lib/bench/experiments";
import { buildForest } from "@/lib/bench/forest";
import { formatCount, TOK_PER_FWD_LABEL } from "@/lib/bench/format";
import { buildRateChart, experimentHues } from "@/lib/bench/rateChart";
import { rateInfo, type RateKey } from "@/lib/bench/rates";
import { shortRevision } from "@/lib/format";
import { benchmarkPromptHref, decodeSegment, studyFolderHref, studyHref } from "@/lib/routes";

const X_LABEL = TOK_PER_FWD_LABEL;

/** "2026-10-26T22:21:54+00:00" -> "2026-10-26 22:21 UTC"; other shapes are shown as they come. */
function shortTimestamp(value: string): string {
  const match = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/.exec(value);
  return match && /(\+00:00|Z)$/.test(value) ? `${match[1]} ${match[2]} UTC` : value;
}

function DirtyNote({ dirty }: { dirty: boolean | null }) {
  if (dirty === true) return <span className={styles.subtle}> · con cambios sin commitear</span>;
  if (dirty === null) return <span className={styles.subtle}> · estado del árbol desconocido</span>;
  return null;
}

function Header({ report, rate }: { report: ExperimentReport; rate: RateKey }) {
  const { experiment, provenance, definitions } = report;
  const rateDefinition = definitions.columns.summary[rate];
  const pairedDefinition = definitions.columns.paired[`d_${rate}`];
  const dirtyCells = provenance?.cells.filter((cell) => cell.dirty === true).length ?? 0;
  return (
    <header className={styles.head}>
      <div className={styles.titleRow}>
        <h1 className={`page-title ${styles.title}`}>{report.name}</h1>
        <span className={styles.status} data-tone={statusTone(report.status)}>
          {statusLabel(report.status)}
        </span>
        <ProvisionalBadge provisional={report.provisional} approval={report.summary.length > 0 ? report.web_approval : null} />
      </div>
      {experiment?.description ? <p className={styles.description}>{experiment.description}</p> : null}
      <dl className={styles.meta}>
        <div>
          <dt>Dataset</dt>
          <dd>
            {experiment ? (
              <>
                <code>{experiment.dataset_name}</code>
                <span className={styles.subtle}>
                  {" "}
                  · sha <code>{shortRevision(experiment.dataset_sha)}</code> ·{" "}
                  {formatCount(experiment.n_items)} ítems · hasta {formatCount(experiment.max_new_tokens)}{" "}
                  tokens nuevos · dtype {experiment.dtype}
                </span>
              </>
            ) : (
              "—"
            )}
          </dd>
        </div>
        <div>
          <dt>Spec</dt>
          <dd>
            {experiment ? (
              <>
                <code>{experiment.spec_path}</code>
                <span className={styles.subtle}>
                  {" "}
                  · sha <code title={experiment.spec_sha}>{shortRevision(experiment.spec_sha)}</code>
                </span>
              </>
            ) : (
              "sin spec"
            )}
          </dd>
        </div>
        <div>
          <dt>Procedencia</dt>
          <dd>
            {provenance ? (
              <>
                <code>{provenance.scorer}</code>
                <span className={styles.subtle}>
                  {" "}
                  · agregado {shortTimestamp(provenance.generated_at)} · git{" "}
                  <code>{provenance.git_sha ? shortRevision(provenance.git_sha) : "?"}</code>
                </span>
                <DirtyNote dirty={provenance.dirty} />
                {dirtyCells > 0 ? (
                  <span className={styles.subtle}>
                    {" "}
                    · {dirtyCells} de {provenance.cells.length} corridas decodificadas con cambios sin
                    commitear
                  </span>
                ) : null}
              </>
            ) : (
              <span className={styles.subtle}>sin report.json: no hay procedencia registrada</span>
            )}
          </dd>
        </div>
      </dl>
      <div className={styles.ci}>
        <p>
          <strong>Intervalos de 95%.</strong> Las tasas usan{" "}
          <span className={styles.quote} lang="en">{rateDefinition?.ci ?? "—"}</span>; las diferencias
          pareadas,{" "}
          <span className={styles.quote} lang="en">{pairedDefinition?.ci ?? "—"}</span>. Describen la
          variación entre prompts de este conjunto y semilla; no son una prueba de H-001.
        </p>
        {report.provisional.notes.length > 0 ? (
          <details className={styles.details}>
            <summary>Notas del reporte</summary>
            <ul lang="en">
              {report.provisional.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          </details>
        ) : null}
      </div>
    </header>
  );
}

export default async function ExperimentPage(props: PageProps<"/benchmarks/[exp]">) {
  // params arrives still percent-encoded (lib/routes.ts); the client encodes the name itself.
  const params = await props.params;
  const search = await props.searchParams;
  const exp = decodeSegment(params.exp);
  const rate = parseRate(search.rate);
  const info = rateInfo(rate);

  // Both in parallel; the prompts are optional (the endpoint answers 409 for an invalid spec).
  const [loaded, prompts] = await Promise.all([
    load(() => apiForServer().getExperiment(exp)),
    load(() => apiForServer().listExperimentPrompts(exp)),
  ]);
  const topBar = (
    <TopBar back={{ href: "/benchmarks", label: "Benchmarks" }} crumbs={[{ label: "Benchmarks", href: "/benchmarks" }, { label: exp }]} />
  );
  if (!loaded.ok) {
    if (loaded.status === 404) notFound();
    return (
      <div className="page page-wide">
        {topBar}
        <LoadFailure failure={loaded} level={1} />
      </div>
    );
  }
  const report = loaded.data;
  if (report.status === "orphan") {
    // A results/ folder of a research study (or one of its extra folders) has its own page.
    const studies = await load(() => apiForServer().listStudies());
    if (studies.ok) {
      const study = studies.data.find((entry) => entry.id === exp);
      if (study) redirect(studyHref(study.id));
      for (const entry of studies.data) {
        const folder = entry.folders.find((f) => f.path === `results/${exp}`);
        if (folder) redirect(studyFolderHref(entry.id, folder.name));
      }
    }
  }

  const hues = experimentHues(report);
  const notices = experimentNotices(report);
  const hasSummary = report.summary.length > 0;
  const rows = summaryTableRows(report, rate, hues);
  const chart = buildRateChart(report, rate, hues);
  const paired = pairedState(report.paired);
  const forest = buildForest(report.paired, rate, report);
  const rateDefinition = report.definitions.columns.summary[rate];
  const donePrompts = prompts.ok ? prompts.data.filter((entry) => entry.n_cells_done > 0) : [];
  const allCells = report.progress.length;
  const linkSample = prompts.ok ? sharedSample(report.progress, prompts.data) : null;

  return (
    <div className="page page-wide">
      {topBar}
      <Header report={report} rate={rate} />

      {notices.length > 0 ? (
        <div className={styles.notices}>
          {notices.map((notice) => (
            <Notice key={notice.kind} title={notice.title} tone={notice.tone}>
              <p lang={notice.bodyLang}>{notice.body}</p>
              {notice.items ? (
                <ul className={styles.reasons} lang={notice.itemsLang}>
                  {notice.items.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              ) : null}
              {notice.command ? <p className={styles.command}><code>{notice.command}</code></p> : null}
            </Notice>
          ))}
        </div>
      ) : null}

      {hasSummary ? (
        <section className={styles.section} aria-labelledby="sec-rates">
          <div className={styles.sectionHead}>
            <h2 id="sec-rates" className={styles.sectionTitle}>
              Tasas por modelo y configuración
            </h2>
            <ProvisionalBadge provisional={report.provisional} approval={hasSummary ? report.web_approval : null} />
          </div>
          <RateSelector exp={exp} rate={rate} />
          {rateDefinition ? (
            <p className={styles.definition}>
              <strong>{info.label}:</strong>{" "}
              <span lang="en">
                {rateDefinition.numerator} / {rateDefinition.denominator}; {rateDefinition.aggregation}
              </span>
              .
            </p>
          ) : null}
          <SummaryTable rows={rows} rateLabel={info.label} />
          <h3 className={styles.subTitle}>{info.label} contra paralelismo realizado</h3>
          <RateChart
            chart={chart}
            rateLabel={info.label}
            xLabel={X_LABEL}
            ci={rateDefinition?.ci ?? null}
          />
        </section>
      ) : null}

      {hasSummary ? (
        <section className={styles.section} aria-labelledby="sec-paired">
          <div className={styles.sectionHead}>
            <h2 id="sec-paired" className={styles.sectionTitle}>
              Diferencias pareadas · {info.label}
            </h2>
            <ProvisionalBadge provisional={report.provisional} approval={hasSummary ? report.web_approval : null} />
          </div>
          {paired === "empty" ? (
            <p className={styles.emptyLine}>
              Sin filas pareadas: paired.csv no tiene filas. Pasa cuando todas las celdas son de
              referencia (no hay una celda paralela que comparar) o cuando paired.csv todavía no existe.
            </p>
          ) : (
            <>
              {paired === "none_ok" ? (
                <p className={styles.emptyLine}>Ninguna fila está pareada; abajo, el motivo de cada una.</p>
              ) : null}
              <ForestPlot
                forest={forest}
                hues={hues}
                rateLabel={info.label}
                ci={report.definitions.columns.paired[`d_${rate}`]?.ci ?? null}
              />
            </>
          )}
        </section>
      ) : null}

      {report.progress.length > 0 ? (
        <section className={styles.section} aria-labelledby="sec-progress">
          <h2 id="sec-progress" className={styles.sectionTitle}>
            Progreso por celda
          </h2>
          <ProgressTable progress={report.progress} hues={hues} firstSample={linkSample} />
        </section>
      ) : null}

      <section className={styles.section} aria-labelledby="sec-prompts">
        <h2 id="sec-prompts" className={styles.sectionTitle}>
          Prompts
        </h2>
        {report.status === "dataset_missing" ? (
          <p className={styles.emptyLine}>
            La vista por prompt lee el dataset y las salidas de runs/; el dataset no está en esta máquina.
          </p>
        ) : !prompts.ok ? (
          <p className={styles.emptyLine}>
            No se pudo leer la lista de prompts ({prompts.status ?? "sin conexión"}).
          </p>
        ) : donePrompts.length === 0 && report.progress.length > 0 && report.progress.every((cell) => cell.done_source === "report") ? (
          <p className={styles.emptyLine}>
            Las salidas de cada prompt viven en runs/, que no se commitea y no está en esta máquina; los
            números de arriba salen del report.json commiteado.
          </p>
        ) : donePrompts.length === 0 ? (
          <p className={styles.emptyLine}>Ningún prompt tiene salidas todavía.</p>
        ) : (
          <>
            <p className={styles.definition}>
              {donePrompts.length} de {prompts.data.length} prompts tienen al menos una salida. Abrí uno
              para comparar las salidas de todas las celdas.
            </p>
            <ol className={styles.prompts}>
              {donePrompts.map((entry) => (
                <li key={entry.sample_id}>
                  <Link
                    href={benchmarkPromptHref(exp, entry.sample_id)}
                    prefetch={false}
                    className={styles.promptLink}
                  >
                    <code className={styles.promptId}>{entry.sample_id}</code>
                    <span className={styles.promptPreview}>{entry.preview}</span>
                    <span className={styles.promptCells}>
                      {entry.n_cells_done}/{allCells} celdas
                    </span>
                  </Link>
                </li>
              ))}
            </ol>
          </>
        )}
      </section>
    </div>
  );
}
