import Link from "next/link";
import { ExperimentsList } from "@/components/bench/ExperimentsList";
import { InlineMarkdown } from "@/components/bench/studies/Markdown";
import paper from "@/components/bench/studies/Paper.module.css";
import { PaperFigure } from "@/components/bench/studies/PaperFigure";
import { PaperTable } from "@/components/bench/studies/PaperTable";
import { CheckpointSteps } from "@/components/bench/studies/parts";
import { sourceStatus } from "@/components/bench/studies/StudyPaper";
import studyStyles from "@/components/bench/studies/Studies.module.css";
import styles from "@/components/runs/RunsPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load, type ExperimentSummary, type StudyOut } from "@/lib/api/client";
import { belongsTo, CHART_COPY, folderTitle, hasResults, plannedNote, STUDY_COPY } from "@/lib/bench/studies";
import { studyFolderHref, studyHref } from "@/lib/routes";

const OTHER_KEY = "otros";

/** Result folders under results/ that a study page already covers (the study folders and their
 * extra folders): they are not listed again as experiments. */
function coveredByStudies(studies: readonly StudyOut[]): Set<string> {
  const covered = new Set<string>();
  for (const study of studies) {
    covered.add(study.id);
    for (const folder of study.folders) {
      const match = /^results\/([^/]+)$/.exec(folder.path);
      if (match) covered.add(match[1]);
    }
  }
  return covered;
}

/** The spec experiments with committed results, grouped by study (by name prefix), plus the
 * ones of no study; and, apart, the specs with nothing committed yet. */
function groupSpecs(studies: readonly StudyOut[], experiments: readonly ExperimentSummary[]) {
  const covered = coveredByStudies(studies);
  const shown = experiments.filter((exp) => !covered.has(exp.name));
  const withResults = shown.filter(hasResults);
  const planned = shown.filter((exp) => !hasResults(exp) && exp.status !== "orphan");
  const groups = studies.map((study) => ({
    key: study.id,
    title: STUDY_COPY[study.id]?.short ?? study.id,
    items: withResults.filter((exp) => belongsTo(exp.name, study.spec_prefixes)),
  }));
  const claimed = new Set(groups.flatMap((group) => group.items.map((exp) => exp.name)));
  groups.push({
    key: OTHER_KEY,
    title: "Otras corridas (smoke de H-001)",
    items: withResults.filter((exp) => !claimed.has(exp.name)),
  });
  return { groups: groups.filter((group) => group.items.length > 0), planned };
}

function Teaser({ study, number }: { study: StudyOut; number: { figure: number; table: number } }) {
  const chart = study.charts.find((c) => !c.error && c.panels.length > 0);
  if (!chart) return <p className={studyStyles.muted}>Sin resultados destacados.</p>;
  const status = sourceStatus(study, chart);
  const isFigure = CHART_COPY[chart.id]?.form === "figure";
  return (
    <div className={studyStyles.teaser}>
      <article className={paper.sheet}>
        {isFigure ? (
          <PaperFigure chart={chart} number={number.figure} status={status} compact />
        ) : (
          <PaperTable chart={chart} number={number.table} status={status} />
        )}
      </article>
    </div>
  );
}

function StudyBlock({ study, index, number }: { study: StudyOut; index: number; number: { figure: number; table: number } }) {
  const copy = STUDY_COPY[study.id];
  const latest = [...study.folders].reverse().find((folder) => folder.kind === "checkpoint" && folder.headline);
  const headingId = `study-${index}`;
  return (
    <article className={studyStyles.study} aria-labelledby={headingId}>
      <div className={studyStyles.studyText}>
        <h3 className={studyStyles.studyName} id={headingId}>
          <Link href={studyHref(study.id)} prefetch={false}>
            {copy?.title ?? study.id}
          </Link>
        </h3>
        {copy ? <p className={studyStyles.question}>{copy.question}</p> : null}
        {copy ? <p className={studyStyles.setup}>{copy.setup}</p> : null}
        <CheckpointSteps study={study.id} folders={study.folders} />
        {latest ? (
          <div className={studyStyles.headline}>
            <span className={studyStyles.headlineLabel}>
              Resumen del{" "}
              <Link href={studyFolderHref(study.id, latest.name)} prefetch={false}>
                {folderTitle(latest).toLowerCase()}
              </Link>
              , primer párrafo de <code>{latest.path}/RESULT.md</code> (textual, en inglés)
            </span>
            <p className={studyStyles.headlineText} lang="en">
              <InlineMarkdown source={latest.headline ?? ""} />
            </p>
          </div>
        ) : null}
        <div className={studyStyles.actions}>
          <Link href={studyHref(study.id)} prefetch={false} className="pill">
            Leer el experimento completo
          </Link>
        </div>
      </div>
      <Teaser study={study} number={number} />
    </article>
  );
}

/** Figure and table numbers of the teasers, in page order. */
function teaserNumbers(studies: readonly StudyOut[]) {
  let figures = 0;
  let tables = 0;
  return studies.map((study) => {
    const chart = study.charts.find((c) => !c.error && c.panels.length > 0);
    const isFigure = chart ? CHART_COPY[chart.id]?.form === "figure" : false;
    if (chart && isFigure) figures += 1;
    if (chart && !isFigure) tables += 1;
    return { figure: figures, table: tables };
  });
}

export default async function BenchmarksPage() {
  const [studies, experiments] = await Promise.all([
    load(() => apiForServer().listStudies()),
    load(() => apiForServer().listExperiments()),
  ]);
  const grouped = experiments.ok ? groupSpecs(studies.ok ? studies.data : [], experiments.data) : null;
  const numbers = studies.ok ? teaserNumbers(studies.data) : [];
  return (
    <div className="page page-wide">
      <header className={`page-head ${studyStyles.intro}`}>
        <h1 className="page-title">Benchmarks</h1>
        <p className={studyStyles.lede}>
          Los resultados de los tres experimentos del proyecto. Cada número sale de un archivo del repositorio que se
          nombra al lado, y ninguno está copiado a mano. Franco aprobó estos resultados el 2026-12-09; los
          checkpoints que además tienen su propio archivo de aprobación lo indican.
        </p>
        <dl className={studyStyles.glossary}>
          <div>
            <dt>Modelo de difusión (dLLM)</dt>
            <dd>
              Escribe completando posiciones tapadas (máscaras) en varias pasadas, en lugar de producir una palabra
              tras otra.
            </dd>
          </div>
          <div>
            <dt>Planificador</dt>
            <dd>
              La regla que decide qué posiciones destapar en cada pasada: de a una, de a k, o las que superan un
              umbral de confianza τ.
            </dd>
          </div>
          <div>
            <dt>Benchmarks</dt>
            <dd>
              MGSM: problemas de matemática escolar. FLORES+: traducción. IFEval: seguir instrucciones. Los ítems
              están en español y en inglés; MGSM, también en otros nueve idiomas.
            </dd>
          </div>
          <div>
            <dt>Intervalo del 95 %</dt>
            <dd>
              Las barras de error y los corchetes [ ; ]. Muestran cuánto podría moverse el puntaje con otra muestra de
              ítems: si dos intervalos se pisan, la diferencia puede ser ruido.
            </dd>
          </div>
        </dl>
      </header>

      <section className={studyStyles.section} aria-labelledby="studies-title">
        <h2 className={studyStyles.sectionTitle} id="studies-title">
          Experimentos
        </h2>
        {!studies.ok ? (
          <LoadFailure failure={studies} />
        ) : (
          <ul className={studyStyles.studies}>
            {studies.data.map((study, index) => (
              <li key={study.id}>
                <StudyBlock study={study} index={index} number={numbers[index]} />
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className={studyStyles.section} aria-labelledby="specs-title">
        <h2 className={studyStyles.sectionTitle} id="specs-title">
          Todas las corridas con resultados, por spec
        </h2>
        <p className={studyStyles.sectionSub}>
          Para quien quiera el detalle: cada tarjeta es un experimento de <code>configs/experiments/</code> con
          resultados commiteados en <code>results/</code>, con sus tasas por modelo y configuración. Las métricas son
          provisorias.
        </p>
        {!experiments.ok || grouped === null ? (
          experiments.ok ? null : <LoadFailure failure={experiments} />
        ) : grouped.groups.length === 0 ? (
          <div className={styles.empty}>
            <p className={styles.emptyTitle}>Todavía no hay resultados commiteados.</p>
            <p className={styles.emptyBody}>
              Escribí un spec en <code>configs/experiments/&lt;nombre&gt;.yaml</code> y validalo con{" "}
              <code>uv run python scripts/bench.py plan &lt;spec&gt;</code>.
            </p>
          </div>
        ) : (
          grouped.groups.map((group) => (
            <details key={group.key} className={studyStyles.details}>
              <summary>
                {group.title} · {group.items.length} {group.items.length === 1 ? "spec" : "specs"}
              </summary>
              <ExperimentsList experiments={group.items} idPrefix={`exp-${group.key}`} />
            </details>
          ))
        )}
        {grouped && grouped.planned.length > 0 ? (
          <details className={studyStyles.details}>
            <summary>
              Planificados, sin resultados todavía · {grouped.planned.length}{" "}
              {grouped.planned.length === 1 ? "spec" : "specs"}
            </summary>
            <ul className={studyStyles.plannedList}>
              {grouped.planned.map((exp) => (
                <li key={exp.name}>
                  <code>{exp.name}</code>
                  {exp.description ? <span className={studyStyles.plannedDesc}> · {exp.description}</span> : null}
                  {plannedNote(exp.name) ? <span className={studyStyles.plannedNote}>{plannedNote(exp.name)}</span> : null}
                </li>
              ))}
            </ul>
          </details>
        ) : null}
      </section>
    </div>
  );
}
