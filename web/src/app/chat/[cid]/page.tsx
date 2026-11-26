import { notFound } from "next/navigation";
import styles from "@/components/agents/Sessions.module.css";
import { ChatView } from "@/components/chat/ChatView";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load } from "@/lib/api/client";
import { decodeSegment } from "@/lib/routes";
import { ServerNotice } from "../ServerNotice";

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
        <h1 className="page-title">Conversación</h1>
        <p className="page-sub">
          <span className={styles.id}>{conversationId}</span>
          {info.ok ? ` · modelo ${info.data.model_key}` : ""}
        </p>
      </header>
      {info.ok ? null : <ServerNotice />}
      <ChatView
        conversationId={conversationId}
        initialTurns={conversation.data.turns}
        serverReady={info.ok}
      />
    </div>
  );
}
