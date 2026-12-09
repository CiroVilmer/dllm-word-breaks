import { notFound } from "next/navigation";
import Link from "next/link";
import c from "@/components/chat/Conversation.module.css";
import { IconPlay } from "@/components/shell/icons";
import { TopBar } from "@/components/shell/TopBar";
import { EventList } from "@/components/agents/EventList";
import { LoadCard } from "@/components/agents/LoadCard";
import { Stat } from "@/components/agents/Stat";
import styles from "@/components/agents/Sessions.module.css";
import { FailureCard } from "@/components/personas/FailureCard";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { apiForServer, load } from "@/lib/api/client";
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
  const sessionLabel = when ? `Corrida del ${when}` : s.summary.id;
  return (
    <div className="page page-wide">
      <TopBar
        back={{ href: "/personas", label: "Todas las corridas", ariaLabel: "Volver a todas las corridas de personas" }}
        crumbs={[{ label: "Personas", href: "/personas" }, { label: sessionLabel }]}
      />
      <header className="page-head">
        <h1 className="page-title">Corrida de personas{when ? ` del ${when}` : ""}</h1>
        <p className="page-sub">
          {stop.help} Elegí una conversación y tocá «Reproducir» para verla como un chat, con cada
          respuesta revelándose paso a paso. Servidor: {s.summary.server_model ?? "—"} · personas con:{" "}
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
      <section className={styles.section} aria-labelledby="conversaciones">
        <h2 className={styles.sectionTitle} id="conversaciones">
          Conversaciones ({s.threads.length})
        </h2>
        <ul className={c.cards}>
          {s.threads.map((thread) => {
            const end = personaEndInfo(thread.ended);
            const messages = thread.events.filter((e) => e.kind === "message").length;
            const replies = thread.events.filter((e) => e.kind === "reply").length;
            const flagged = flaggedReplies(s.failures, thread.id);
            return (
              <li key={thread.id} className={c.card} data-tone={end.tone === "error" ? "error" : undefined}>
                <div className={c.body}>
                  <h3 className={c.cardTitle}>{thread.id}</h3>
                  {thread.topic ? <p className={c.cardText}>{thread.topic}</p> : null}
                </div>
                <div className={c.chips}>
                  {thread.lang ? <span className={c.chip}>{thread.lang}</span> : null}
                  <span className={styles.flag} data-tone={end.tone}>
                    {end.label}
                  </span>
                </div>
                <dl className={c.counts}>
                  <div className={c.count}>
                    <dt>mensajes de la persona</dt>
                    <dd>{messages}</dd>
                  </div>
                  <div className={c.count}>
                    <dt>respuestas del dLLM</dt>
                    <dd>{replies}</dd>
                  </div>
                  {failureSummary ? (
                    <div className={c.count} title="Respuestas con alguna marca de los detectores automáticos (sin revisión humana)">
                      <dt>con marcas</dt>
                      <dd>{flagged}</dd>
                    </div>
                  ) : null}
                </dl>
                <div className={c.cardActions}>
                  <Link
                    href={personaReplayHref(sessionId, thread.id)}
                    prefetch={false}
                    className={c.primary}
                    aria-label={`Reproducir la conversación de ${thread.id}`}
                  >
                    <IconPlay />
                    Reproducir
                  </Link>
                  <Link
                    href={`${personaReplayHref(sessionId, thread.id)}?vista=completa`}
                    prefetch={false}
                    className={c.secondary}
                    aria-label={`Ver completa, sin animación, la conversación de ${thread.id}`}
                  >
                    Ver completa
                  </Link>
                </div>
                <details className={styles.details}>
                  <summary>Eventos crudos de esta persona</summary>
                  <EventList events={thread.events} concepts={conceptList} />
                </details>
              </li>
            );
          })}
        </ul>
      </section>
      <div className={styles.grid}>
        <Stat label="Fin" value={stop.label} />
        <Stat label="Rondas" value={s.summary.rounds} />
        <Stat label="Personas" value={s.summary.n_personas} />
      </div>
      {failureSummary ? <FailureCard summary={failureSummary} /> : null}
      {s.load ? <LoadCard load={s.load} /> : null}
      <details className={`${styles.section} ${styles.details}`}>
        <summary>Eventos de la corrida ({s.events.length})</summary>
        <EventList events={s.events} concepts={conceptList} />
      </details>
    </div>
  );
}
