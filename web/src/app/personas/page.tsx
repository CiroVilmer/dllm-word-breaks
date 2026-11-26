import Link from "next/link";
import styles from "@/components/agents/Sessions.module.css";
import empty from "@/components/runs/RunsPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load } from "@/lib/api/client";
import { personaSessionHref } from "@/lib/routes";

export default async function PersonasPage() {
  const sessions = await load(() => apiForServer().listPersonaSessions());
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Personas</h1>
        <p className="page-sub">
          Corridas de usuarios simulados (fase 5, multiagente): varias personas charlan con el
          servidor por rondas. Cada corrida muestra las conversaciones y la carga que generaron. Son
          corridas exploratorias, no datos del paper.
        </p>
      </header>
      {!sessions.ok ? (
        <LoadFailure failure={sessions} />
      ) : sessions.data.length === 0 ? (
        <div className={empty.empty}>
          <p className={empty.emptyTitle}>Todavía no hay corridas de personas.</p>
          <p className={empty.emptyBody}>
            Se crean con <code>uv run python scripts/personas.py run</code> (carga el modelo de
            personas en la GPU: preguntá al grupo antes).
          </p>
        </div>
      ) : (
        <ul className={styles.list}>
          {sessions.data.map((s) => {
            const failed = s.stop_reason !== "all_ended" || (s.missing ?? 0) > 0;
            return (
              <li key={s.id} className={styles.card} data-tone={failed ? "error" : undefined}>
                <div className={styles.head}>
                  <Link href={personaSessionHref(s.id)} prefetch={false} className={`${styles.id} ${styles.link}`}>
                    {s.id}
                  </Link>
                </div>
                <p className={styles.meta}>
                  <span>fin: {s.stop_reason ?? "sin fin registrado"}</span>
                  <span>rondas: {s.rounds ?? "—"}</span>
                  <span>personas: {s.n_personas}</span>
                  <span>respuestas: {s.answered ?? "—"}</span>
                  <span>sin respuesta: {s.missing ?? "—"}</span>
                </p>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
