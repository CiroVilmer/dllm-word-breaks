import Link from "next/link";
import { notFound } from "next/navigation";
import c from "@/components/chat/Conversation.module.css";
import { ConversationReplay } from "@/components/personas/ConversationReplay";
import { IconArrowLeft, IconArrowRight } from "@/components/shell/icons";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { TopBar } from "@/components/shell/TopBar";
import { formatStamp, personaEndInfo } from "@/lib/agents/stops";
import { apiForServer, load, type SampleBundle } from "@/lib/api/client";
import { flaggedReplies, forPersona } from "@/lib/personas/failures";
import { buildTurns, endMark, neighbors, personaPlannerLabel } from "@/lib/personas/replay";
import { decodeSegment, personaReplayHref, personaSessionHref } from "@/lib/routes";

const LANGS: Record<string, string> = { es: "español", en: "inglés" };

/** One persona's conversation of a simulated-users run, replayed turn by turn from the stored
 * session and the chat store's traces: works with no model loaded (design 2026-12-04). Laid out
 * as a chat (2026-12-05): a way out to the session, the neighbouring personas, a sticky header
 * with who, language and model, and the playback controls. */
export default async function PersonaReplayPage(props: PageProps<"/personas/[id]/[persona]">) {
  const params = await props.params;
  const search = await props.searchParams;
  const complete = search.vista === "completa";
  const sessionId = decodeSegment(params.id);
  const personaId = decodeSegment(params.persona);
  const api = apiForServer();
  const session = await load(() => api.getPersonaSession(sessionId));
  if (!session.ok) {
    if (session.status === 404) notFound();
    return <LoadFailure failure={session} level={1} />;
  }
  const thread = session.data.threads.find((t) => t.id === personaId);
  if (!thread) notFound();
  const settings = (session.data.run?.settings ?? {}) as { max_new_tokens?: unknown };
  const maxNewTokens = typeof settings.max_new_tokens === "number" ? settings.max_new_tokens : null;
  const turns = buildTurns(thread.events, maxNewTokens);
  const ids = turns.flatMap((t) => (t.role === "model" && t.status === "ok" && t.requestId ? [t.requestId] : []));
  const loaded = await Promise.all(ids.map((rid) => load(() => api.getChatBundle(rid))));
  const bundles: Record<string, SampleBundle | null> = {};
  ids.forEach((rid, i) => {
    const b = loaded[i];
    bundles[rid] = b.ok ? b.data : null;
  });
  const absent = ids.filter((rid) => bundles[rid] === null);
  const persona = (session.data.run?.personas as { id?: string; style?: string }[] | undefined)?.find(
    (p) => p.id === personaId,
  );
  const s = session.data.summary;
  const when = formatStamp(sessionId);
  const sessionLabel = when ? `Corrida del ${when}` : sessionId;
  const { prev, next } = neighbors(
    session.data.threads.map((t) => t.id),
    thread.id,
  );
  const end = personaEndInfo(thread.ended);
  const planner = personaPlannerLabel(session.data.run as Record<string, unknown> | null, thread.id);
  const failures = session.data.failures;
  const view = complete ? "?vista=completa" : "";
  return (
    <div className="page page-wide">
      <TopBar
        back={{
          href: personaSessionHref(sessionId),
          label: "Salir de la conversación",
          ariaLabel: `Salir de la conversación y volver a la ${sessionLabel.toLowerCase()}`,
        }}
        crumbs={[
          { label: "Personas", href: "/personas" },
          { label: sessionLabel, href: personaSessionHref(sessionId) },
          { label: thread.id },
        ]}
      >
        {prev ? (
          <Link
            className={c.navButton}
            href={`${personaReplayHref(sessionId, prev)}${view}`}
            prefetch={false}
            aria-label={`Persona anterior: ${prev}`}
          >
            <IconArrowLeft />
            Anterior
          </Link>
        ) : null}
        {next ? (
          <Link
            className={c.navButton}
            href={`${personaReplayHref(sessionId, next)}${view}`}
            prefetch={false}
            aria-label={`Persona siguiente: ${next}`}
          >
            Siguiente
            <IconArrowRight />
          </Link>
        ) : null}
      </TopBar>
      {absent.length > 0 ? (
        <Notice title="Faltan trazas en el chat store local" tone="info">
          <p>
            {absent.length} respuesta(s) no tienen su traza en el chat store que lee esta API (¿falta
            copiar <code>runs/chat</code> de la máquina donde se grabó?): <code>{absent.join(", ")}</code>.
          </p>
        </Notice>
      ) : null}
      <ConversationReplay
        key={`${thread.id}-${complete ? "c" : "a"}`}
        turns={turns}
        bundles={bundles}
        endMark={endMark(thread.ended)}
        personaLabel={`Persona ${thread.id}`}
        modelLabel={s.server_model ?? null}
        failures={forPersona(failures, thread.id)}
        startComplete={complete}
        header={
          <div className={c.headTop}>
            <div className={c.headWho}>
              <h1 className={c.headTitle}>Conversación de la persona {thread.id}</h1>
              <span className={c.headSub}>
                {thread.topic ?? "sin tema registrado"}
                {persona?.style ? ` · ${persona.style}` : ""}
              </span>
            </div>
            <div className={c.chips}>
              {thread.lang ? (
                <span className={c.chip}>
                  idioma <strong>{LANGS[thread.lang] ?? thread.lang}</strong>
                </span>
              ) : null}
              <span className={c.chip}>
                responde <strong>{s.server_model ?? "—"}</strong>
              </span>
              {planner ? (
                <span className={c.chip} title="El planner que pidió esta persona">
                  planner <strong>{planner}</strong>
                </span>
              ) : null}
              <span className={c.chip} title="El modelo que hace de usuario simulado">
                persona con <strong>{s.persona_model ?? "—"}</strong>
              </span>
              <span className={c.chip}>{end.label}</span>
              {failures ? (
                <span className={c.chip} title="Detectores automáticos, sin revisión humana">
                  <strong>{flaggedReplies(failures, thread.id)}</strong> respuesta(s) con marcas
                </span>
              ) : null}
              <Link href={complete ? "?" : "?vista=completa"} prefetch={false} className={c.link}>
                {complete ? "ver la animación" : "ver toda la conversación sin animación"}
              </Link>
            </div>
          </div>
        }
      />
    </div>
  );
}
