import Link from "next/link";
import { notFound } from "next/navigation";
import { ExperimentsList } from "@/components/bench/ExperimentsList";
import { InlineMarkdown } from "@/components/bench/studies/Markdown";
import { StudyChartView } from "@/components/bench/studies/StudyChartView";
import { NoteList, ReportLinks, ReviewChip } from "@/components/bench/studies/parts";
import styles from "@/components/bench/studies/Studies.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { TopBar } from "@/components/shell/TopBar";
import { apiForServer, load, type FolderSummary } from "@/lib/api/client";
import { belongsTo, folderTitle, STUDY_COPY } from "@/lib/bench/studies";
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
      {folder.headline ? (
        <p className={styles.headlineText} lang="en">
          <InlineMarkdown source={folder.headline} />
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
  const auxiliary = study.folders.filter((folder) => folder.kind === "auxiliary");
  const specs = experiments.ok ? experiments.data.filter((exp) => belongsTo(exp.name, study.spec_prefixes)) : [];
  return (
    <div className="page page-wide">
      {topBar}
      <header className={styles.head}>
        <h1 className="page-title">{copy?.title ?? study.id}</h1>
        {copy ? <p className={styles.question}>{copy.question}</p> : null}
        {copy ? <p className={styles.setup}>{copy.setup}</p> : null}
        <p className={styles.fileMeta}>
          Carpeta de resultados: <code>{study.path}/</code>
        </p>
      </header>

      <section className={styles.section} aria-labelledby="checkpoints-title">
        <h2 className={styles.sectionTitle} id="checkpoints-title">
          Checkpoints
        </h2>
        <p className={styles.sectionSub}>
          Cada checkpoint es una tanda de corridas en GPU con su informe (<code>RESULT.md</code>), escrito por el
          worker autónomo. «Aprobado por una persona» quiere decir que la carpeta tiene un archivo{" "}
          <code>HUMAN_APPROVED</code>; el informe mismo puede seguir diciendo qué partes nadie revisó. El texto en
          inglés es el primer párrafo del informe, sin traducir.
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
            <p className={styles.sectionSub}>Otras carpetas del experimento (pruebas previas, velocidad, datos):</p>
            <ul className={styles.aux}>
              {auxiliary.map((folder) => (
                <li key={folder.name}>
                  <Link href={studyFolderHref(study.id, folder.name)} prefetch={false}>
                    {folder.name}
                    {folder.approved ? " · aprobado" : ""}
                  </Link>
                </li>
              ))}
            </ul>
          </>
        ) : null}
      </section>

      <section className={styles.section} aria-labelledby="charts-title">
        <h2 className={styles.sectionTitle} id="charts-title">
          Resultados destacados
        </h2>
        <p className={styles.sectionSub}>
          Columnas leídas de los CSV del worker en el momento de abrir la página. Los porcentajes y decimales se
          redondean solo para mostrarlos; pasá el cursor por una barra para ver el valor exacto del archivo.
        </p>
        {study.charts.length === 0 ? (
          <p className={styles.muted}>Sin gráficos destacados.</p>
        ) : (
          <div className={styles.charts}>
            {study.charts.map((chart) => (
              <StudyChartView key={chart.id} chart={chart} level={3} />
            ))}
          </div>
        )}
      </section>

      <div className={styles.columns}>
        <section className={styles.section} aria-labelledby="notes-title">
          <h2 className={styles.sectionTitle} id="notes-title">
            Notas del vault
          </h2>
          <p className={styles.sectionSub}>
            El campo <code>result</code> de cada nota, tal como está escrito.
          </p>
          <NoteList notes={study.notes} />
        </section>
        <section className={styles.section} aria-labelledby="reports-title">
          <h2 className={styles.sectionTitle} id="reports-title">
            Informes en PDF
          </h2>
          <p className={styles.sectionSub}>
            Armados a partir de los CSV; cada carpeta de <code>reports/</code> dice en su README qué revisó una
            persona.
          </p>
          <ReportLinks reports={study.reports} />
        </section>
      </div>

      <section className={styles.section} aria-labelledby="specs-title">
        <h2 className={styles.sectionTitle} id="specs-title">
          Corridas por spec
        </h2>
        {!experiments.ok ? (
          <LoadFailure failure={experiments} />
        ) : specs.length === 0 ? (
          <p className={styles.muted}>Ningún spec de configs/experiments/ pertenece a este experimento.</p>
        ) : (
          <ExperimentsList experiments={specs} idPrefix="spec" />
        )}
      </section>
    </div>
  );
}
