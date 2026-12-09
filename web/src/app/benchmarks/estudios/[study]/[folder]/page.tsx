import { notFound } from "next/navigation";
import { FolderFiles } from "@/components/bench/studies/FolderFiles";
import { InlineMarkdown, Markdown } from "@/components/bench/studies/Markdown";
import { ReviewChip } from "@/components/bench/studies/parts";
import styles from "@/components/bench/studies/Studies.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { TopBar } from "@/components/shell/TopBar";
import { apiForServer, load, studyFilePath } from "@/lib/api/client";
import { folderTitle, STUDY_COPY } from "@/lib/bench/studies";
import { decodeSegment, studyHref } from "@/lib/routes";

export default async function StudyFolderPage(props: PageProps<"/benchmarks/estudios/[study]/[folder]">) {
  const params = await props.params;
  const studyId = decodeSegment(params.study);
  const folderName = decodeSegment(params.folder);
  const loaded = await load(() => apiForServer().getStudyFolder(studyId, folderName));
  const copy = STUDY_COPY[studyId];
  const title = /^checkpoint-\d+$/.test(folderName)
    ? folderTitle({ name: folderName, checkpoint: Number(folderName.split("-")[1]) })
    : folderName;
  const topBar = (
    <TopBar
      back={{ href: studyHref(studyId), label: copy?.short ?? studyId }}
      crumbs={[
        { label: "Benchmarks", href: "/benchmarks" },
        { label: copy?.short ?? studyId, href: studyHref(studyId) },
        { label: title },
      ]}
    />
  );
  if (!loaded.ok) {
    if (loaded.status === 404 || loaded.status === 400) notFound();
    return (
      <div className="page page-wide">
        {topBar}
        <LoadFailure failure={loaded} level={1} />
      </div>
    );
  }
  const { summary, files, document_text: documentText } = loaded.data;
  const images = files.filter((file) => file.kind === "image");
  const others = files.filter((file) => file.kind !== "image");
  return (
    <div className="page page-wide">
      {topBar}
      <header className={styles.head}>
        <div className={styles.titleRow}>
          <h1 className="page-title">
            {copy?.short ? `${copy.short} · ` : ""}
            {folderTitle(summary)}
          </h1>
          <ReviewChip folder={summary} />
        </div>
        <p className={styles.fileMeta}>
          Carpeta: <code>{summary.path}/</code>
          {summary.done ? " · tiene marca DONE (el worker terminó)" : ""}
        </p>
        {summary.approval_note ? (
          <p className={styles.setup}>
            <code>HUMAN_APPROVED</code>: <span lang="en">{summary.approval_note}</span>
          </p>
        ) : (
          <p className={styles.setup}>No hay un archivo HUMAN_APPROVED: ninguna persona registró su aprobación.</p>
        )}
        {summary.headline ? (
          <div className={styles.headline}>
            <span className={styles.headlineLabel}>
              Primer párrafo de <code>RESULT.md</code> (textual, en inglés)
            </span>
            <p className={styles.headlineText} lang="en">
              <InlineMarkdown source={summary.headline} />
            </p>
          </div>
        ) : null}
      </header>

      {summary.not_reviewed ? (
        <section className={styles.unreviewed} aria-labelledby="unreviewed-title">
          <h2 className={styles.sectionTitle} id="unreviewed-title">
            Lo que el informe dice que nadie revisó
          </h2>
          <p className={styles.sectionSub}>
            Sección «Not reviewed by a human» de <code>RESULT.md</code>, textual. Puede ser anterior a la aprobación
            humana de arriba.
          </p>
          <Markdown source={summary.not_reviewed} headingBase={3} />
        </section>
      ) : null}

      {images.length > 0 ? (
        <section className={styles.section} aria-labelledby="plots-title">
          <h2 className={styles.sectionTitle} id="plots-title">
            Gráficos
          </h2>
          <p className={styles.sectionSub}>Las figuras que generó el worker, tal cual (rótulos en inglés).</p>
          <div className={styles.gallery}>
            {images.map((image) => {
              const src = studyFilePath(studyId, folderName, "image", image.path);
              return (
                <figure key={image.path} className={styles.plot}>
                  <a href={src} target="_blank" rel="noreferrer">
                    {/* eslint-disable-next-line @next/next/no-img-element -- served by the local API, sizes unknown */}
                    <img src={src} alt={`Gráfico ${image.path}`} loading="lazy" />
                  </a>
                  <figcaption>{image.path}</figcaption>
                </figure>
              );
            })}
          </div>
        </section>
      ) : null}

      <section className={styles.section} aria-labelledby="files-title">
        <h2 className={styles.sectionTitle} id="files-title">
          Tablas y textos
        </h2>
        <p className={styles.sectionSub}>
          Abrí un archivo para verlo acá mismo. Las carpetas de registros del worker (jobs, logs, sesiones) no se
          listan.
          {loaded.data.files_truncated ? " La lista está cortada: la carpeta tiene más archivos." : ""}
        </p>
        <FolderFiles study={studyId} folder={folderName} files={others} />
      </section>

      {documentText ? (
        <details className={styles.details}>
          <summary>Informe completo: {summary.document} (en inglés)</summary>
          <Markdown source={documentText} headingBase={3} />
        </details>
      ) : null}
    </div>
  );
}
