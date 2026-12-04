import Link from "next/link";
import { notFound } from "next/navigation";
import { ConversationReplay } from "@/components/personas/ConversationReplay";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { apiForServer, load, type SampleBundle } from "@/lib/api/client";
import { forPersona } from "@/lib/personas/failures";
import { buildTurns, endMark } from "@/lib/personas/replay";
import { decodeSegment, personaSessionHref } from "@/lib/routes";

/** One persona's conversation of a simulated-users run, replayed turn by turn from the stored
 * session and the chat store's traces: works with no model loaded (design 2026-12-04). */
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
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Conversación de {thread.id}</h1>
        <p className="page-sub">
          {thread.lang ? `${thread.lang} · ` : ""}
          {thread.topic ?? ""}
          {persona?.style ? ` · ${persona.style}` : ""} ·{" "}
          <Link href={personaSessionHref(sessionId)} prefetch={false}>
            corrida {sessionId}
          </Link>{" "}
          ·{" "}
          <Link href={complete ? "?" : "?vista=completa"} prefetch={false}>
            {complete ? "ver la animación" : "ver toda la conversación sin animación"}
          </Link>
        </p>
      </header>
      {absent.length > 0 ? (
        <Notice title="Faltan trazas en el chat store local" tone="info">
          <p>
            {absent.length} respuesta(s) no tienen su traza en el chat store que lee esta API (¿falta
            copiar <code>runs/chat</code> de la máquina donde se grabó?): <code>{absent.join(", ")}</code>.
          </p>
        </Notice>
      ) : null}
      <ConversationReplay
        turns={turns}
        bundles={bundles}
        endMark={endMark(thread.ended)}
        personaLabel={`Persona ${thread.id}`}
        failures={forPersona(session.data.failures, thread.id)}
        startComplete={complete}
      />
    </div>
  );
}
