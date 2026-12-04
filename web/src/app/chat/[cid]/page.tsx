import { notFound } from "next/navigation";
import styles from "@/components/agents/Sessions.module.css";
import { ChatView } from "@/components/chat/ChatView";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { apiForServer, load } from "@/lib/api/client";
import { decodeSegment } from "@/lib/routes";
import { ServerNotice, StubNotice } from "../ServerNotice";

export default async function ConversationPage(props: PageProps<"/chat/[cid]">) {
  const params = await props.params;
  const conversationId = decodeSegment(params.cid);
  const api = apiForServer();
  const [conversation, info] = await Promise.all([
    load(() => api.getChatConversation(conversationId)),
    load(() => api.chatInfo()),
  ]);
  if (!conversation.ok) {
    if (conversation.status === 404) notFound();
    return <LoadFailure failure={conversation} level={1} />;
  }
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">{conversation.data.title}</h1>
        <p className="page-sub">
          <span className={styles.id}>{conversationId}</span>
          {info.ok ? ` · modelo ${info.data.model_key}` : ""}
        </p>
      </header>
      {info.ok ? null : <ServerNotice />}
      {info.ok && info.data.stub ? <StubNotice /> : null}
      {conversation.data.corrupt_lines > 0 ? (
        <Notice title="Hay líneas ilegibles en el chat store" tone="info">
          <p>
            {conversation.data.corrupt_lines} línea(s) de esta conversación o de los registros no se
            pudieron leer (por ejemplo, un servidor cortado mientras escribía) y se saltearon.
          </p>
        </Notice>
      ) : null}
      <ChatView
        conversationId={conversationId}
        initialTurns={conversation.data.turns}
        serverReady={info.ok}
        userLabel={
          conversation.data.origin?.kind === "persona"
            ? `Persona ${conversation.data.origin.label}`
            : conversation.data.origin?.kind === "agent"
              ? "Agente"
              : "Vos"
        }
      />
    </div>
  );
}
