import Link from "next/link";
import styles from "@/components/agents/Sessions.module.css";
import c from "@/components/chat/Conversation.module.css";
import { IconArrowRight } from "@/components/shell/icons";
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
          y estilo, charlan con el servidor de dLLMs por rondas. Abrí una corrida para ver sus
          conversaciones y reproducirlas como un chat, con cada respuesta revelándose paso a paso. Son corridas exploratorias, no datos del paper.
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
        <ul className={c.cards}>
          {sessions.data.map((s) => {
            const stop = stopInfo("persona", s.stop_reason);
            const when = formatStamp(s.id);
            const title = when ? `Corrida del ${when}` : s.id;
            return (
              <li key={s.id} className={c.card} data-tone={stop.tone === "error" ? "error" : undefined}>
                <div className={c.body}>
                  <h2 className={c.cardTitle}>{title}</h2>
                  <p className={c.cardText}>
                    responde {s.server_model ?? "—"} · personas con {s.persona_model ?? "—"}
                  </p>
                </div>
                <div className={c.chips}>
                  <span className={styles.flag} data-tone={stop.tone} title={stop.help}>
                    {stop.label}
                  </span>
                  {s.stub ? (
                    <span className={styles.flag} data-tone="stub" title="serve.py --chat-stub: sin modelo">
                      stub: texto de ruido
                    </span>
                  ) : null}
                </div>
                <dl className={c.counts}>
                  <div className={c.count}>
                    <dt>personas</dt>
                    <dd>{s.n_personas}</dd>
                  </div>
                  <div className={c.count}>
                    <dt>rondas</dt>
                    <dd>{s.rounds ?? "—"}</dd>
                  </div>
                  <div className={c.count}>
                    <dt>respuestas</dt>
                    <dd>{s.answered ?? "—"}</dd>
                  </div>
                  {s.flagged != null && s.scored != null ? (
                    <div className={c.count} title="Detectores automáticos, sin revisión humana">
                      <dt>con marcas de detectores</dt>
                      <dd>
                        {s.flagged}
                        <span className={c.cardText}> de {s.scored}</span>
                      </dd>
                    </div>
                  ) : null}
                </dl>
                {(s.missing ?? 0) > 0 ? <p className={c.cardText}>{s.missing} pedido(s) sin respuesta</p> : null}
                {stop.tone === "error" && s.warnings.length > 0 ? (
                  <p className={styles.text}>{s.warnings[s.warnings.length - 1]}</p>
                ) : null}
                <div className={c.cardActions}>
                  <Link
                    href={personaSessionHref(s.id)}
                    prefetch={false}
                    className={c.primary}
                    aria-label={`Abrir la ${title}`}
                  >
                    Abrir
                    <IconArrowRight />
                  </Link>
                  <span className={c.sub}>{s.id}</span>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
