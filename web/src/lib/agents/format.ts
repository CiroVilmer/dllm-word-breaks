/** Presentation helpers for agent and persona session events (phase 2). The API already tags
 * each event with its concepts; these only pick labels and flag failures for display. */

type Data = Record<string, unknown>;

/** Stop reasons of a session that ended normally (phase 4 agent, phase 5 personas). */
const NORMAL_STOPS = new Set(["answered", "all_ended"]);
/** Persona end reasons that are not failures. */
const NORMAL_PERSONA_ENDS = new Set(["ended", "max_turns"]);

export function conceptLabel(id: string, concepts: readonly { id: string; name_es: string }[]): string {
  return concepts.find((concept) => concept.id === id)?.name_es ?? id;
}

function text(value: unknown): string {
  return value === null || value === undefined ? "" : String(value);
}

function errorOf(result: unknown): unknown {
  return result && typeof result === "object" && "error" in result
    ? (result as { error: unknown }).error
    : undefined;
}

export function eventHeadline(kind: string, data: Data): string {
  switch (kind) {
    case "start":
      return "Inicio";
    case "model_output":
      return `Respuesta del modelo (turno ${text(data.turn)})`;
    case "plan":
      return "Plan";
    case "tool_call":
      return `Llamada a tool: ${text(data.tool)}`;
    case "tool_result":
      return data.malformed ? "Llamada mal formada" : `Resultado de ${text(data.tool)}`;
    case "guard":
      if ("gate" in data) {
        const verb = data.approved ? "concedida" : "denegada";
        return `Aprobación ${verb}: ${text(data.gate)} #${text(data.number)}`;
      }
      return `Límite alcanzado: ${text(data.stop_reason)}`;
    case "end":
      return `Fin: ${text(data.stop_reason)}`;
    case "message":
      return "Mensaje de la persona";
    case "posted":
      return "Turno enviado al servidor";
    case "reply":
      return "Respuesta del servidor";
    case "persona_end":
      return `La persona terminó: ${text(data.reason)}`;
    case "warning":
      return "Aviso";
    case "interrupt":
      return "Interrupción (Ctrl-C)";
    default:
      return kind;
  }
}

/** The chat request id of a generation the event points to, so its reveal can be replayed: a
 * persona session's server reply, or an agent's `generate` tool result. */
export function replayRequestId(kind: string, data: Data): string | null {
  const candidate =
    kind === "reply"
      ? data.request_id
      : kind === "tool_result" && data.result && typeof data.result === "object"
        ? (data.result as { request_id?: unknown }).request_id
        : undefined;
  return typeof candidate === "string" && candidate.length > 0 ? candidate : null;
}

/** True for an event a reader must not miss: a denied approval, a limit, an error, a run that did
 * not end normally. */
export function isFailure(kind: string, data: Data): boolean {
  switch (kind) {
    case "guard":
      return "gate" in data ? data.approved === false : true;
    case "end":
      return !NORMAL_STOPS.has(text(data.stop_reason));
    case "tool_result":
      return Boolean(data.malformed) || errorOf(data.result) !== undefined;
    case "reply": {
      const record = data.record as { status?: unknown } | undefined;
      return record?.status !== "ok";
    }
    case "persona_end":
      return !NORMAL_PERSONA_ENDS.has(text(data.reason));
    case "warning":
    case "interrupt":
      return true;
    default:
      return false;
  }
}
