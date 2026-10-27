import { ExperimentsList } from "@/components/bench/ExperimentsList";
import styles from "@/components/runs/RunsPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load } from "@/lib/api/client";

export default async function BenchmarksPage() {
  const experiments = await load(() => apiForServer().listExperiments());
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Benchmarks</h1>
        <p className="page-sub">
          Cada tarjeta es un experimento de <code>configs/experiments/</code> (o una carpeta de{" "}
          <code>results/</code>). Abrí uno para ver sus tasas por modelo y configuración. Las métricas
          son provisorias.
        </p>
      </header>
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
        <ExperimentsList experiments={experiments.data} />
      )}
    </div>
  );
}
