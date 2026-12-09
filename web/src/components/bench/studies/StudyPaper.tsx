import type { FolderSummary, StudyChart, StudyOut } from "@/lib/api/client";
import { CHART_COPY, folderTitle, reviewLabel, STUDY_COPY } from "@/lib/bench/studies";
import { InlineMarkdown } from "./Markdown";
import { PaperFigure } from "./PaperFigure";
import { PaperTable, statusText, type SourceStatus } from "./PaperTable";
import styles from "./Paper.module.css";

/** The review status of the folder a chart reads from. */
export function sourceStatus(study: Pick<StudyOut, "folders" | "path">, chart: Pick<StudyChart, "folder">): SourceStatus {
  const folder = study.folders.find((f) => f.name === chart.folder);
  return {
    approved: folder?.approved ?? false,
    folderPath: folder?.path ?? `${study.path}/${chart.folder}`,
    webApproval: folder?.web_approval ?? null,
  };
}

type Numbered = { chart: StudyChart; figure: number | null; table: number };

/** Figure and table numbers in page order: a figure chart gets a figure and its table of values;
 * a table chart only a table. Charts that could not be read are left out (listed apart). */
export function numberCharts(charts: readonly StudyChart[]): Numbered[] {
  let figures = 0;
  let tables = 0;
  return charts
    .filter((chart) => !chart.error && chart.panels.length > 0)
    .map((chart) => {
      const isFigure = CHART_COPY[chart.id]?.form === "figure";
      return { chart, figure: isFigure ? ++figures : null, table: ++tables };
    });
}

function lowerFirst(text: string): string {
  return text.charAt(0).toLowerCase() + text.slice(1);
}

function checkpointSentence(folders: readonly FolderSummary[]): string {
  const checkpoints = folders.filter((folder) => folder.kind === "checkpoint");
  if (checkpoints.length === 0) return "";
  const parts = checkpoints.map(
    (folder) => `${folderTitle(folder).replace("Checkpoint ", "")} (${lowerFirst(reviewLabel(folder))})`,
  );
  return `Estado de los checkpoints: ${parts.join(", ")}.`;
}

/** The study as a paper section on a light sheet: title, question, configuration, numbered
 * figures and tables, then a reading made only of quoted, attributed sentences. */
export function StudyPaper({ study }: { study: StudyOut }) {
  const copy = STUDY_COPY[study.id];
  const numbered = numberCharts(study.charts);
  const unreadable = study.charts.filter((chart) => chart.error || chart.panels.length === 0);
  const headlines = study.folders.filter((folder) => folder.kind === "checkpoint" && folder.headline);
  const notes = study.notes.filter((note) => note.result && note.result.trim());
  const approval = study.folders.find((folder) => folder.web_approval)?.web_approval ?? null;
  return (
    <article className={styles.sheet} aria-labelledby="paper-title">
      <header className={styles.block}>
        <h1 className={styles.paperTitle} id="paper-title">
          {copy?.title ?? study.id}
        </h1>
      </header>

      <section className={styles.block} aria-labelledby="sec-pregunta">
        <h2 className={styles.h2} id="sec-pregunta">
          Pregunta
        </h2>
        <p className={styles.para}>{copy?.question ?? "—"}</p>
      </section>

      <section className={styles.block} aria-labelledby="sec-config">
        <h2 className={styles.h2} id="sec-config">
          Configuración
        </h2>
        <p className={styles.para}>
          {copy?.setup ?? ""} {checkpointSentence(study.folders)} Fuentes: specs de{" "}
          <code>configs/experiments/</code> y carpeta <code>{study.path}/</code>.
        </p>
      </section>

      <section className={styles.block} aria-labelledby="sec-resultados">
        <h2 className={styles.h2} id="sec-resultados">
          Resultados
        </h2>
        <p className={styles.para}>
          Valores leídos de los CSV commiteados al abrir la página; no se recalcula nada. Todo es descriptivo salvo
          donde la tabla dice «decisión».
        </p>
        {numbered.map(({ chart, figure, table }) => {
          const status = sourceStatus(study, chart);
          return (
            <div key={chart.id} className={styles.block}>
              {figure !== null ? <PaperFigure chart={chart} number={figure} status={status} /> : null}
              <PaperTable chart={chart} number={table} status={status} />
            </div>
          );
        })}
        {unreadable.length > 0 ? (
          <p className={styles.footnote}>
            No se pudieron leer:{" "}
            {unreadable.map((chart) => (
              <span key={chart.id}>
                <code>{chart.source}</code> ({chart.error ?? "sin filas"}){" "}
              </span>
            ))}
          </p>
        ) : null}
      </section>

      <section className={styles.block} aria-labelledby="sec-lectura">
        <h2 className={styles.h2} id="sec-lectura">
          Lectura
        </h2>
        <p className={styles.para}>
          Solo citas textuales de los archivos, con su fuente y su estado de revisión. Los informes del worker están
          en inglés y no se traducen, para no cambiar sus números. Una cita puede decir que algo no se revisó: es
          el texto tal como se escribió; el estado vigente es el de cada pie.
        </p>
        {headlines.map((folder) => (
          <blockquote key={folder.name} className={styles.quote}>
            <p lang="en">
              <InlineMarkdown source={folder.headline ?? ""} />
            </p>
            <footer className={styles.quoteSource}>
              {folderTitle(folder)}: primer párrafo de <code>{folder.path}/RESULT.md</code>, escrito por el worker
              autónomo. Estado:{" "}
              <span className={styles.status}>
                {statusText({ approved: folder.approved, folderPath: folder.path, webApproval: folder.web_approval })}
              </span>
              .
            </footer>
          </blockquote>
        ))}
        {notes.map((note) => (
          <blockquote key={note.path} className={styles.quote}>
            <p>{note.result}</p>
            <footer className={styles.quoteSource}>
              Campo <code>result</code> de <code>{note.path}</code> ({note.title}).{" "}
              {note.declares_unreviewed ? "La nota decía «sin revisión humana» al escribirse. " : ""}
              {approval ? (
                <span className={styles.status}>Estado: {statusText({ approved: false, folderPath: note.path, webApproval: approval })}.</span>
              ) : note.declares_unreviewed ? null : (
                "La nota no declara su estado de revisión."
              )}
            </footer>
          </blockquote>
        ))}
        {headlines.length === 0 && notes.length === 0 ? (
          <p className={styles.para}>No hay resúmenes escritos para citar.</p>
        ) : null}
      </section>
    </article>
  );
}
