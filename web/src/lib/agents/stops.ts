/** How an agent or persona session ended, in words for the lists: a label, a tone (ended by
 * itself, a budget limit cut it, or it failed) and one line of help. Presentation only: the stop
 * reasons are the ones `agents/loop.py` and `agents/orchestrator.py` write. */

export type StopTone = "ok" | "limit" | "error";
export type StopInfo = { label: string; tone: StopTone; help: string };

const PERSONA: Record<string, StopInfo> = {
  all_ended: {
    label: "Completa",
    tone: "ok",
    help: "Todas las personas terminaron su conversación.",
  },
  max_rounds: {
    label: "Cortada por el límite de rondas",
    tone: "limit",
    help: "Se cumplió el número de rondas pedido; las conversaciones abiertas quedaron a mitad.",
  },
  max_turns_total: {
    label: "Cortada por el límite de turnos",
    tone: "limit",
    help: "Se enviaron todos los turnos que permitía el presupuesto.",
  },
  persona_token_limit: {
    label: "Cortada por el límite de tokens de las personas",
    tone: "limit",
    help: "El modelo de personas generó todos los tokens que permitía el presupuesto.",
  },
  max_wall_s: {
    label: "Cortada por tiempo",
    tone: "limit",
    help: "Se cumplió el tiempo máximo de la corrida.",
  },
  interrupted: {
    label: "Interrumpida a mano",
    tone: "limit",
    help: "Alguien la cortó con Ctrl-C; lo que se envió quedó guardado.",
  },
  invalid_settings: {
    label: "No arrancó: configuración inválida",
    tone: "error",
    help: "El servidor rechazó la configuración de decodificación antes de enviar nada.",
  },
  server_unavailable: {
    label: "Falló: no se pudo conectar al servidor",
    tone: "error",
    help: "El servidor de chat no respondía (¿estaba corriendo serve.py --chat-model?).",
  },
  server_error: {
    label: "Falló: error del servidor",
    tone: "error",
    help: "El servidor de chat respondió con un error.",
  },
  swap_failed: {
    label: "Falló: no se pudo cargar o liberar un modelo",
    tone: "error",
    help: "Falló el turno de los modelos en la GPU (por ejemplo, sin memoria).",
  },
};

const AGENT: Record<string, StopInfo> = {
  answered: { label: "Respondió", tone: "ok", help: "El agente dio su respuesta final." },
  max_turns: {
    label: "Cortada por el límite de turnos",
    tone: "limit",
    help: "El agente usó todos los turnos sin dar una respuesta final.",
  },
  max_agent_tokens: {
    label: "Cortada por el límite de tokens",
    tone: "limit",
    help: "El agente generó todos los tokens que permitía el presupuesto.",
  },
  max_prompt_tokens: {
    label: "Cortada: el contexto se llenó",
    tone: "limit",
    help: "La conversación del agente superó el tamaño máximo de prompt.",
  },
};

export function stopInfo(kind: "agent" | "persona", reason: string | null | undefined): StopInfo {
  if (!reason) return { label: "Sin fin registrado", tone: "error", help: "La sesión no escribió su fin (¿se cortó?)." };
  return (kind === "agent" ? AGENT : PERSONA)[reason] ?? { label: reason, tone: "error", help: "" };
}

/** "2026-12-04 13:31 UTC" from a session id that starts with a `YYYYMMDDTHHMMSS...Z` stamp. */
export function formatStamp(sessionId: string): string | null {
  const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})/.exec(sessionId);
  return m ? `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]} UTC` : null;
}

/** How one persona's conversation ended (the orchestrator's `persona_end` reasons). */
export function personaEndInfo(reason: string | null | undefined): { label: string; tone: StopTone } {
  switch (reason) {
    case "ended":
      return { label: "la persona cerró la charla", tone: "ok" };
    case "max_turns":
      return { label: "llegó a su máximo de turnos", tone: "ok" };
    case "prompt_limit":
      return { label: "se llenó el contexto de la persona", tone: "limit" };
    case null:
    case undefined:
      return { label: "quedó abierta (la corrida terminó antes)", tone: "limit" };
    default:
      return { label: `falló: ${reason}`, tone: "error" };
  }
}
