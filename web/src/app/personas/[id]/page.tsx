import { notFound } from "next/navigation";
import { EventList } from "@/components/agents/EventList";
import { LoadCard } from "@/components/agents/LoadCard";
import { Stat } from "@/components/agents/Stat";
import styles from "@/components/agents/Sessions.module.css";
import { FailureCard } from "@/components/personas/FailureCard";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { apiForServer, load } from "@/lib/api/client";
import Link from "next/link";
import { formatStamp, personaEndInfo, stopInfo } from "@/lib/agents/stops";
import { flaggedReplies, summarize } from "@/lib/personas/failures";
import { decodeSegment, personaReplayHref } from "@/lib/routes";

export default async function PersonaSessionPage(props: PageProps<"/personas/[id]">) {
  const params = await props.params;
  const sessionId = decodeSegment(params.id);
  const api = apiForServer();
  const [session, concepts] = await Promise.all([
    load(() => api.getPersonaSession(sessionId)),
    load(() => api.listConcepts()),
  ]);
  if (!session.ok) {
    if (session.status === 404) notFound();
    return <LoadFailure failure={session} level={1} />;
  }
  const s = session.data;
  const conceptList = concepts.ok ? concepts.data : [];
  const missing = (s.run?.missing as unknown[] | undefined) ?? [];
  const stop = stopInfo("persona", s.summary.stop_reason);
  const when = formatStamp(s.summary.id);
  const failureSummary = summarize(s.failures);
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Corrida de personas{when ? ` del ${when}` : ""}</h1>
        <p className="page-sub">
          {stop.help} Servidor: {s.summary.server_model ?? "—"} · personas con:{" "}
          {s.summary.persona_model ?? "—"} · <span className={styles.id}>{s.summary.id}</span>
        </p>
      </header>
      {s.summary.stub ? (
        <Notice title="Corrida contra el stub" tone="info">
          <p>
            El servidor corría con <code>--chat-stub</code>: sin modelo, el texto de las respuestas es
            ruido. Sirve para ver la página, no es un dato.
          </p>
        </Notice>
      ) : null}
      {stop.tone === "error" && s.summary.warnings.length > 0 ? (
        <Notice title={stop.label} tone="info">
          <ul>
            {s.summary.warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </Notice>
      ) : null}
      {s.corrupt_lines > 0 ? (
        <Notice title="Hay líneas ilegibles en la sesión" tone="info">
          <p>{s.corrupt_lines} línea(s) no se pudieron leer y se saltearon.</p>
        </Notice>
      ) : null}
      {missing.length > 0 ? (
        <Notice title="Respuestas que nunca llegaron" tone="info">
          <p>
            {missing.length} pedido(s) no recibieron respuesta en esta corrida:{" "}
            <code>{missing.map(String).join(", ")}</code>. Pueden estar igual en el chat store del
            servidor.
          </p>
        </Notice>
      ) : null}
      <div className={styles.grid}>
        <Stat label="Fin" value={stop.label} />
        <Stat label="Rondas" value={s.summary.rounds} />
        <Stat label="Personas" value={s.summary.n_personas} />
      </div>
      {failureSummary ? <FailureCard summary={failureSummary} /> : null}
      {s.load ? <LoadCard load={s.load} /> : null}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Conversaciones</h2>
        {s.threads.map((thread) => (
          <details key={thread.id} className={styles.card}>
            <summary className={styles.head}>
              <span className={styles.id}>{thread.id}</span>
              {thread.lang ? <span className={styles.flag}>{thread.lang}</span> : null}
              {thread.topic ? <span className={styles.meta}>{thread.topic}</span> : null}
              <span className={styles.flag} data-tone={personaEndInfo(thread.ended).tone}>
                {personaEndInfo(thread.ended).label}
              </span>
              {failureSummary ? (
                <span
                  className={styles.flag}
                  data-tone={flaggedReplies(s.failures, thread.id) > 0 ? "limit" : "ok"}
                  title="Respuestas con alguna marca de los detectores automáticos"
                >
                  {flaggedReplies(s.failures, thread.id)} respuesta(s) marcadas
                </span>
              ) : null}
              <Link href={personaReplayHref(sessionId, thread.id)} prefetch={false} className={styles.chip}>
                ▶ Reproducir la conversación
              </Link>
            </summary>
            <EventList events={thread.events} concepts={conceptList} />
          </details>
        ))}
      </section>
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Eventos de la corrida</h2>
        <EventList events={s.events} concepts={conceptList} />
      </section>
    </div>
  );
}
