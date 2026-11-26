"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { apiForBrowser } from "@/lib/api/client";
import { chatConversationHref } from "@/lib/routes";
import styles from "./Chat.module.css";

/** Starts a conversation on the chat server, then opens it. Needs `serve.py --chat-model`. */
export function NewConversationButton() {
  const router = useRouter();
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  async function start() {
    setBusy(true);
    setError(null);
    try {
      const { conversation_id } = await apiForBrowser().newConversation();
      router.push(chatConversationHref(conversation_id));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }
  return (
    <div className={styles.row}>
      <button type="button" className={styles.button} onClick={start} disabled={busy}>
        Nueva conversación
      </button>
      {error ? <p className={styles.error}>{error}</p> : null}
    </div>
  );
}
