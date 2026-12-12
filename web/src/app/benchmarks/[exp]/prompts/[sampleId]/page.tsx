import Link from "next/link";
import { notFound } from "next/navigation";
import styles from "@/components/bench/ExperimentPage.module.css";
import { HighlightLegend, PromptCompare } from "@/components/bench/PromptCompare";
import nav from "@/components/bench/PromptPage.module.css";
import { ProvisionalBadge } from "@/components/bench/ProvisionalBadge";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { TopBar } from "@/components/shell/TopBar";
import { apiForServer, load } from "@/lib/api/client";
import { compareRunIds, groupByModel, outputCount, promptColumns, promptNav } from "@/lib/bench/prompt";
import { experimentHues } from "@/lib/bench/rateChart";
import { MAX_COMPARE_RUNS, benchmarkHref, benchmarkPromptHref, compareHref, decodeSegment } from "@/lib/routes";
import { hueSlots } from "@/lib/theme/hues";

export default async function PromptPage(props: PageProps<"/benchmarks/[exp]/prompts/[sampleId]">) {
  // params arrive still percent-encoded (lib/routes.ts); the client encodes the ids itself.
  const params = await props.params;
  const exp = decodeSegment(params.exp);
  const sampleId = decodeSegment(params.sampleId);

  // The prompt is required; the report (hues, provisional label) and the prompts list
  // (previous / next) are optional, so their failure never blanks the page.
  const [loaded, report, prompts] = await Promise.all([
    load(() => apiForServer().getExperimentPrompt(exp, sampleId)),
    load(() => apiForServer().getExperiment(exp)),
    load(() => apiForServer().listExperimentPrompts(exp)),
  ]);
  const topBar = (
    <TopBar
      back={{ href: benchmarkHref(exp), label: exp }}
      crumbs={[
        { label: "Benchmarks", href: "/benchmarks" },
        { label: exp, href: benchmarkHref(exp) },
        { label: sampleId },
      ]}
    />
  );
  if (!loaded.ok) {
    // 400 is a malformed experiment or sample id in the URL: as unknown as a missing one.
    if (loaded.status === 404 || loaded.status === 400) notFound();
    return (
      <div className="page page-wide">
        {topBar}
        <LoadFailure failure={loaded} level={1} />
      </div>
    );
  }
  const prompt = loaded.data;
  // Same hues as the experiment page (the report's cells); the prompt's own cells otherwise.
  const hues = report.ok ? experimentHues(report.data) : hueSlots(prompt.cells.map((cell) => cell.model));
  const columns = promptColumns(prompt.cells, hues);
  const groups = groupByModel(columns);
  const position = prompts.ok ? promptNav(prompts.data, prompt.sample_id) : null;
  const done = outputCount(columns);
  // The comparator replays up to four of these outputs step by step on this very item.
  const compareIds = compareRunIds(columns);
  const scored = columns.filter((column) => column.state === "scored").length;

  return (
    <div className="page page-wide">
      {topBar}
      <header className={styles.head}>
        <div className={styles.titleRow}>
          <h1 className={`page-title ${styles.title}`}>{prompt.sample_id}</h1>
          {prompt.tags.map((tag) => (
            <span key={tag} className="chip">
              {tag}
            </span>
          ))}
          <ProvisionalBadge provisional={report.ok ? report.data.provisional : null} approval={report.ok ? report.data.web_approval : null} />
        </div>
        <nav className={nav.nav} aria-label="Prompts del experimento">
          {position?.prev ? (
            <Link className="pill" href={benchmarkPromptHref(exp, position.prev)} prefetch={false}>
              ‹ Anterior
            </Link>
          ) : (
            <span className={`pill ${nav.off}`} aria-disabled="true">
              ‹ Anterior
            </span>
          )}
          <span className={nav.position}>
            {position
              ? `Prompt ${position.position} de ${position.total} con salidas`
              : "Sin la lista de prompts: no hay anterior ni siguiente"}
          </span>
          {position?.next ? (
            <Link className="pill" href={benchmarkPromptHref(exp, position.next)} prefetch={false}>
              Siguiente ›
            </Link>
          ) : (
            <span className={`pill ${nav.off}`} aria-disabled="true">
              Siguiente ›
            </span>
          )}
          {compareIds.length >= 2 ? (
            <>
              <Link className="pill" href={compareHref(compareIds, prompt.sample_id)} prefetch={false}>
                Comparar en el tiempo
              </Link>
              {done > compareIds.length ? (
                <span className={nav.position}>(las primeras {MAX_COMPARE_RUNS} celdas del spec con salida)</span>
              ) : null}
            </>
          ) : null}
        </nav>
        <div className={nav.item}>
          <span className={nav.itemLabel}>Texto del ítem</span>
          <p className={nav.itemText}>{prompt.text}</p>
        </div>
      </header>

      <section className={styles.section} aria-labelledby="sec-outputs">
        <div className={styles.sectionHead}>
          <h2 id="sec-outputs" className={styles.sectionTitle}>
            Salida de cada celda
          </h2>
          <ProvisionalBadge provisional={report.ok ? report.data.provisional : null} approval={report.ok ? report.data.web_approval : null} />
        </div>
        <p className={styles.definition}>
          {done} de {columns.length} celdas tienen salida para este prompt; {scored} tienen palabras
          puntuadas. El texto es lo conservado antes del primer token de parada. Los resaltados vienen
          del scorer provisorio y los conteos son de fragmentos resaltados, no de palabras distintas.
        </p>
        <HighlightLegend />
        {columns.length === 0 ? (
          <p className={styles.emptyLine}>El spec no tiene celdas.</p>
        ) : (
          <PromptCompare groups={groups} sampleId={prompt.sample_id} />
        )}
      </section>
    </div>
  );
}
