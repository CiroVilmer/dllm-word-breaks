import Link from "next/link";
import { ExperimentsList } from "@/components/bench/ExperimentsList";
import { InlineMarkdown } from "@/components/bench/studies/Markdown";
import { StudyChartView } from "@/components/bench/studies/StudyChartView";
import { CheckpointSteps } from "@/components/bench/studies/parts";
import studyStyles from "@/components/bench/studies/Studies.module.css";
import styles from "@/components/runs/RunsPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load, type ExperimentSummary, type StudyOut } from "@/lib/api/client";
import { belongsTo, folderTitle, STUDY_COPY } from "@/lib/bench/studies";
import { studyFolderHref, studyHref } from "@/lib/routes";

const OTHER_KEY = "otros";

/** The spec experiments grouped by study (by name prefix), plus the ones of no study. */
function groupSpecs(studies: readonly StudyOut[], experiments: readonly ExperimentSummary[]) {
  const groups = studies.map((study) => ({
    key: study.id,
    title: STUDY_COPY[study.id]?.short ?? study.id,
    items: experiments.filter((exp) => belongsTo(exp.name, study.spec_prefixes)),
  }));
  const claimed = new Set(groups.flatMap((group) => group.items.map((exp) => exp.name)));
  groups.push({
    key: OTHER_KEY,
    title: "Otras corridas (smoke de H-001, compuertas AR, corridas pendientes del paper)",
    items: experiments.filter((exp) => !claimed.has(exp.name)),
  });
  return groups.filter((group) => group.items.length > 0);
}

function StudyBlock({ study, index }: { study: StudyOut; index: number }) {
  const copy = STUDY_COPY[study.id];
  const latest = [...study.folders].reverse().find((folder) => folder.kind === "checkpoint" && folder.headline);
  const chart = study.charts.find((c) => !c.error && c.panels.length > 0);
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
            Ver todos los resultados
          </Link>
        </div>
      </div>
      <div className={studyStyles.studyChart}>
        {chart ? (
          <StudyChartView chart={chart} level={3} firstPanelOnly />
        ) : (
          <p className={studyStyles.muted}>Sin gráfico destacado.</p>
        )}
      </div>
    </article>
  );
}

export default async function BenchmarksPage() {
  const [studies, experiments] = await Promise.all([
    load(() => apiForServer().listStudies()),
    load(() => apiForServer().listExperiments()),
  ]);
  return (
    <div className="page page-wide">
      <header className={`page-head ${studyStyles.intro}`}>
        <h1 className="page-title">Benchmarks</h1>
        <p className={studyStyles.lede}>
          Los resultados de los tres experimentos del proyecto. Cada número sale de un archivo
          del repositorio que se nombra al lado, y ninguno está copiado a mano. Cada checkpoint dice si una persona
          aprobó sus resultados o si nadie los revisó todavía.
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
              La línea fina sobre cada barra. Muestra cuánto podría moverse el puntaje con otra muestra de ítems:
              si dos intervalos se pisan, la diferencia puede ser ruido.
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
                <StudyBlock study={study} index={index} />
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className={studyStyles.section} aria-labelledby="specs-title">
        <h2 className={studyStyles.sectionTitle} id="specs-title">
          Todas las corridas, por spec
        </h2>
        <p className={studyStyles.sectionSub}>
          Para quien quiera el detalle: cada tarjeta es un experimento de <code>configs/experiments/</code> (o una
          carpeta de <code>results/</code>), con sus tasas por modelo y configuración. Las métricas son provisorias.
        </p>
        {!experiments.ok ? (
          <LoadFailure failure={experiments} />
        ) : experiments.data.length === 0 ? (
          <div className={styles.empty}>
            <p className={styles.emptyTitle}>Todavía no hay experimentos.</p>
            <p className={styles.emptyBody}>
              Escribí un spec en <code>configs/experiments/&lt;nombre&gt;.yaml</code> y validalo con{" "}
              <code>uv run python scripts/bench.py plan &lt;spec&gt;</code>.
            </p>
          </div>
        ) : (
          groupSpecs(studies.ok ? studies.data : [], experiments.data).map((group) => (
            <details key={group.key} className={studyStyles.details}>
              <summary>
                {group.title} · {group.items.length} {group.items.length === 1 ? "spec" : "specs"}
              </summary>
              <ExperimentsList experiments={group.items} idPrefix={`exp-${group.key}`} />
            </details>
          ))
        )}
      </section>
    </div>
  );
}
