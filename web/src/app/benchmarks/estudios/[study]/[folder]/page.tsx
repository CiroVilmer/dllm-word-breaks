import { notFound } from "next/navigation";
import { FolderFiles } from "@/components/bench/studies/FolderFiles";
import { InlineMarkdown, Markdown } from "@/components/bench/studies/Markdown";
import paper from "@/components/bench/studies/Paper.module.css";
import { statusText } from "@/components/bench/studies/PaperTable";
import { ReviewChip } from "@/components/bench/studies/parts";
import styles from "@/components/bench/studies/Studies.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { TopBar } from "@/components/shell/TopBar";
import { apiForServer, load, studyFilePath } from "@/lib/api/client";
import { approvalLabel, folderTitle, STUDY_COPY } from "@/lib/bench/studies";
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
  const status = statusText({
    approved: summary.approved,
    folderPath: summary.path,
    webApproval: summary.web_approval,
  });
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
        ) : summary.web_approval ? (
          <p className={styles.setup}>
            {approvalLabel(summary.web_approval)}: «{summary.web_approval.statement ?? summary.web_approval.scope}»,
            registrado en <code>{summary.web_approval.source}</code>. La carpeta no tiene un archivo{" "}
            <code>HUMAN_APPROVED</code> (el marcador que lee el worker autónomo).
          </p>
        ) : (
          <p className={styles.setup}>No hay un archivo HUMAN_APPROVED: ninguna persona registró su aprobación.</p>
        )}
      </header>

      {summary.not_reviewed ? (
        <section className={styles.unreviewed} aria-labelledby="unreviewed-title">
          <h2 className={styles.sectionTitle} id="unreviewed-title">
            Lo que el informe marcaba como pendiente de revisión
          </h2>
          <p className={styles.sectionSub}>
            Sección «Not reviewed by a human» de <code>RESULT.md</code>, textual, tal como la escribió el worker. Es
            anterior a la aprobación de arriba, que es el estado vigente.
          </p>
          <Markdown source={summary.not_reviewed} headingBase={3} />
        </section>
      ) : null}

      <article className={paper.sheet} aria-labelledby="folder-paper-title">
        <h2 className={paper.paperTitle} id="folder-paper-title">
          {copy?.short ? `${copy.short}, ` : ""}
          {folderTitle(summary).toLowerCase()}
        </h2>
        {summary.headline ? (
          <section className={paper.block} aria-labelledby="folder-summary">
            <h3 className={paper.h2} id="folder-summary">
              Resumen
            </h3>
            <blockquote className={paper.quote}>
              <p lang="en">
                <InlineMarkdown source={summary.headline} />
              </p>
              <footer className={paper.quoteSource}>
                Primer párrafo de <code>{summary.path}/RESULT.md</code>, escrito por el worker autónomo, en inglés y
                sin traducir. Estado: <span className={paper.status}>{status}</span>.
              </footer>
            </blockquote>
          </section>
        ) : null}

        {images.length > 0 ? (
          <section className={paper.block} aria-labelledby="plots-title">
            <h3 className={paper.h2} id="plots-title">
              Figuras
            </h3>
            <div className={paper.plots}>
              {images.map((image, index) => {
                const src = studyFilePath(studyId, folderName, "image", image.path);
                return (
                  <figure key={image.path} className={paper.plot}>
                    <a href={src} target="_blank" rel="noreferrer">
                      {/* eslint-disable-next-line @next/next/no-img-element -- served by the local API, sizes unknown */}
                      <img src={src} alt={`Figura ${index + 1}: ${image.path}`} loading="lazy" />
                    </a>
                    <figcaption className={paper.caption}>
                      <span className={paper.label}>Figura {index + 1}.</span> Gráfico generado por el worker, tal cual
                      (rótulos en inglés); qué muestra lo explica <code>RESULT.md</code> o el README de su carpeta. Fuente:{" "}
                      <code>
                        {summary.path}/{image.path}
                      </code>
                      . Estado: {status}.
                    </figcaption>
                  </figure>
                );
              })}
            </div>
          </section>
        ) : null}

        <section className={paper.block} aria-labelledby="files-title">
          <h3 className={paper.h2} id="files-title">
            Tablas y textos
          </h3>
          <p className={paper.footnote}>
            Abrí un archivo para verlo acá mismo; las tablas muestran cada celda tal como está en el CSV. Las carpetas de
            registros del worker (jobs, logs, sesiones) no se listan.
            {loaded.data.files_truncated ? " La lista está cortada: la carpeta tiene más archivos." : ""}
          </p>
          <FolderFiles study={studyId} folder={folderName} files={others} />
        </section>

        {documentText ? (
          <details>
            <summary>Informe completo: {summary.document} (en inglés)</summary>
            <Markdown source={documentText} headingBase={4} />
          </details>
        ) : null}
      </article>
    </div>
  );
}
