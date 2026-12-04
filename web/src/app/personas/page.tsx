import Link from "next/link";
import styles from "@/components/agents/Sessions.module.css";
import empty from "@/components/runs/RunsPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { formatStamp, stopInfo } from "@/lib/agents/stops";
import { apiForServer, load } from "@/lib/api/client";
import { personaSessionHref } from "@/lib/routes";

export default async function PersonasPage() {
  const sessions = await load(() => apiForServer().listPersonaSessions());
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Personas</h1>
        <p className="page-sub">
          Corridas de usuarios simulados (multiagente): varias personas, cada una con su idioma, tema
          y estilo, charlan con el servidor de dLLMs por rondas. Entrá a una corrida para ver sus
          conversaciones y reproducirlas paso a paso. Son corridas exploratorias, no datos del paper.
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
            const stop = stopInfo("persona", s.stop_reason);
            const when = formatStamp(s.id);
            return (
              <li key={s.id} className={styles.card} data-tone={stop.tone === "error" ? "error" : undefined}>
                <div className={styles.head}>
                  <Link href={personaSessionHref(s.id)} prefetch={false} className={`${styles.title} ${styles.link}`}>
                    {when ? `Corrida del ${when}` : s.id}
                  </Link>
                  <span className={styles.flag} data-tone={stop.tone}>
                    {stop.label}
                  </span>
                  {s.stub ? (
                    <span className={styles.flag} data-tone="stub" title="serve.py --chat-stub: sin modelo">
                      stub: texto de ruido
                    </span>
                  ) : null}
                </div>
                <p className={styles.help}>{stop.help}</p>
                {stop.tone === "error" && s.warnings.length > 0 ? (
                  <p className={styles.text}>{s.warnings[s.warnings.length - 1]}</p>
                ) : null}
                <p className={styles.meta}>
                  <span>{s.n_personas} personas</span>
                  <span>{s.rounds ?? "—"} rondas</span>
                  <span>{s.answered ?? "—"} respuestas</span>
                  {(s.missing ?? 0) > 0 ? <span>{s.missing} sin respuesta</span> : null}
                  {s.flagged != null && s.scored != null ? (
                    <span title="Detectores automáticos, sin revisión humana">
                      {s.flagged} de {s.scored} con marcas de los detectores
                    </span>
                  ) : null}
                  <span>servidor: {s.server_model ?? "—"}</span>
                  <span>personas con: {s.persona_model ?? "—"}</span>
                </p>
                <span className={styles.sub}>{s.id}</span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
