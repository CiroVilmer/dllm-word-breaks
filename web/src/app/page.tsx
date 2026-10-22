import { RunsTable } from "@/components/runs/RunsTable";
import styles from "@/components/runs/RunsPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load, type RunSummary } from "@/lib/api/client";
import { describeRows, toRow } from "@/lib/runs/table";

// Relative dates are computed on the server, once per request, so the browser hydrates the same
// text. Outside the component: a render must stay pure.
function rowsAtRequestTime(runs: readonly RunSummary[]) {
  const now = Date.now();
  return runs.map((run) => toRow(run, now));
}

export default async function Home() {
  const runs = await load(() => apiForServer().listRuns());
  const rows = runs.ok ? rowsAtRequestTime(runs.data) : [];
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Corridas</h1>
        {runs.ok && rows.length > 0 ? <p className="page-sub">{describeRows(rows)}</p> : null}
      </header>
      {!runs.ok ? (
        <LoadFailure failure={runs} />
      ) : runs.data.length === 0 ? (
        <div className={styles.empty}>
          <p className={styles.emptyTitle}>Todavía no hay corridas en runs/.</p>
          <p className={styles.emptyBody}>
            Creá una con <code>uv run python scripts/run.py --model &lt;key&gt; --prompt …</code> y
            recargá esta página.
          </p>
        </div>
      ) : (
        <RunsTable rows={rows} />
      )}
    </div>
  );
}
