import Link from "next/link";
import { notFound } from "next/navigation";
import { ExperimentsList } from "@/components/bench/ExperimentsList";
import { ReportLinks, ReviewChip } from "@/components/bench/studies/parts";
import { StudyPaper } from "@/components/bench/studies/StudyPaper";
import styles from "@/components/bench/studies/Studies.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { TopBar } from "@/components/shell/TopBar";
import { apiForServer, load, type FolderSummary } from "@/lib/api/client";
import { belongsTo, folderTitle, hasResults, plannedNote, STUDY_COPY } from "@/lib/bench/studies";
import { decodeSegment, studyFolderHref } from "@/lib/routes";

function plural(count: number, one: string, many: string): string {
  return `${count} ${count === 1 ? one : many}`;
}

function FolderCard({ study, folder }: { study: string; folder: FolderSummary }) {
  return (
    <article className={styles.folder}>
      <div className={styles.folderHead}>
        <h3 className={styles.folderName}>
          <Link href={studyFolderHref(study, folder.name)} prefetch={false}>
            {folderTitle(folder)}
          </Link>
        </h3>
        <ReviewChip folder={folder} />
        <span className={styles.folderMeta}>
          {plural(folder.n_tables, "tabla", "tablas")} · {plural(folder.n_images, "gráfico", "gráficos")}
        </span>
      </div>
      {folder.approval_note ? (
        <p className={styles.fileMeta}>
          <code>HUMAN_APPROVED</code>: <span lang="en">{folder.approval_note}</span>
        </p>
      ) : null}
    </article>
  );
}

export default async function StudyPage(props: PageProps<"/benchmarks/estudios/[study]">) {
  const params = await props.params;
  const studyId = decodeSegment(params.study);
  const [loaded, experiments] = await Promise.all([
    load(() => apiForServer().getStudy(studyId)),
    load(() => apiForServer().listExperiments()),
  ]);
  const copy = STUDY_COPY[studyId];
  const topBar = (
    <TopBar
      back={{ href: "/benchmarks", label: "Benchmarks" }}
      crumbs={[{ label: "Benchmarks", href: "/benchmarks" }, { label: copy?.short ?? studyId }]}
    />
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
  const study = loaded.data;
  const checkpoints = study.folders.filter((folder) => folder.kind === "checkpoint");
  const auxiliaryAll = study.folders.filter((folder) => folder.kind === "auxiliary");
  // Folders with only scripts or worker logs have nothing the folder page can show.
  const auxiliary = auxiliaryAll.filter((folder) => folder.n_tables + folder.n_images + folder.n_texts > 0);
  const scriptsOnly = auxiliaryAll.filter((folder) => folder.n_tables + folder.n_images + folder.n_texts === 0);
  const specs = experiments.ok ? experiments.data.filter((exp) => belongsTo(exp.name, study.spec_prefixes)) : [];
  const withResults = specs.filter(hasResults);
  const planned = specs.filter((exp) => !hasResults(exp));
  return (
    <div className="page page-wide">
      {topBar}
      <StudyPaper study={study} />

      <section className={styles.section} aria-labelledby="checkpoints-title">
        <h2 className={styles.sectionTitle} id="checkpoints-title">
          Material del experimento: checkpoints
        </h2>
        <p className={styles.sectionSub}>
          Cada checkpoint es una tanda de corridas en GPU con su informe (<code>RESULT.md</code>), escrito por el
          worker autónomo. «Aprobado por una persona» quiere decir que la carpeta tiene un archivo{" "}
          <code>HUMAN_APPROVED</code>. Franco aprobó el 2026-12-09 todos los resultados que muestra esta sección
          («todo esto está aprobado por humanos»); los checkpoints sin ese archivo lo indican así.
        </p>
        {checkpoints.length === 0 ? (
          <p className={styles.muted}>Sin checkpoints en {study.path}/.</p>
        ) : (
          <ul className={styles.folders}>
            {checkpoints.map((folder) => (
              <li key={folder.name}>
                <FolderCard study={study.id} folder={folder} />
              </li>
            ))}
          </ul>
        )}
        {auxiliary.length > 0 ? (
          <>
            <p className={styles.sectionSub}>Otras carpetas del experimento (pruebas previas, velocidad, datos, análisis):</p>
            <ul className={styles.aux}>
              {auxiliary.map((folder) => (
                <li key={folder.path}>
                  <Link href={studyFolderHref(study.id, folder.name)} prefetch={false}>
                    {folder.name}
                    {folder.approved || folder.web_approval ? " · aprobado" : ""}
                  </Link>
                </li>
              ))}
            </ul>
          </>
        ) : null}
        {scriptsOnly.length > 0 ? (
          <p className={styles.fileMeta}>
            Solo scripts de lanzamiento o registros del worker, sin tablas ni textos para mostrar:{" "}
            {scriptsOnly.map((folder) => folder.path).join(", ")}.
          </p>
        ) : null}
      </section>

      <section className={styles.section} aria-labelledby="reports-title">
        <h2 className={styles.sectionTitle} id="reports-title">
          Informes en PDF
        </h2>
        <p className={styles.sectionSub}>
          Armados a partir de los CSV; cada carpeta de <code>reports/</code> dice en su README qué revisó una persona
          al armarlos.
        </p>
        <ReportLinks reports={study.reports} />
      </section>

      <section className={styles.section} aria-labelledby="specs-title">
        <h2 className={styles.sectionTitle} id="specs-title">
          Corridas por spec
        </h2>
        {!experiments.ok ? (
          <LoadFailure failure={experiments} />
        ) : withResults.length === 0 ? (
          <p className={styles.muted}>Ningún spec de este experimento tiene resultados commiteados.</p>
        ) : (
          <ExperimentsList experiments={withResults} idPrefix="spec" />
        )}
        {planned.length > 0 ? (
          <details className={styles.details}>
            <summary>
              Planificados, sin resultados todavía · {planned.length} {planned.length === 1 ? "spec" : "specs"}
            </summary>
            <ul className={styles.plannedList}>
              {planned.map((exp) => (
                <li key={exp.name}>
                  <code>{exp.name}</code>
                  {exp.description ? <span className={styles.plannedDesc}> · {exp.description}</span> : null}
                  {plannedNote(exp.name) ? <span className={styles.plannedNote}>{plannedNote(exp.name)}</span> : null}
                </li>
              ))}
            </ul>
          </details>
        ) : null}
      </section>
    </div>
  );
}
