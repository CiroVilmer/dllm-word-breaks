/** One persona conversation of a simulated-users run as a list of turns to replay: the persona's
 * messages and the server's replies, each reply with its latency and failure marks read from the
 * stored records (design 2026-12-04). Pure: the page fetches the bundles and animates them. */

import { describePlanner } from "../trace/planner.ts";

/** `index`: the event's number in the session (the sessions API's), keys persona flags. */
export type ThreadEvent = { kind: string; data: Record<string, unknown>; index?: number };

export type MarkKind = "error" | "missing" | "limit" | "truncated" | "empty" | "ended";
export type Mark = { kind: MarkKind; label: string };

export type TurnStats = {
  /** seconds in the server queue (started_at - submitted_at) */
  queueS: number;
  /** seconds of the job that decoded it (finished_at - started_at, the whole batch) */
  runS: number;
  /** requests decoded together in that job */
  batchSize: number;
  tokens: number | null;
  /** tokens over runS: this reply's share of a batched job, not the server's throughput */
  tokPerS: number | null;
};

export type PersonaTurn = { role: "persona"; text: string; index: number | null };
export type ModelTurn = {
  role: "model";
  requestId: string | null;
  status: "ok" | "error" | "missing";
  text: string | null;
  stats: TurnStats | null;
  marks: Mark[];
};
export type ReplayTurn = PersonaTurn | ModelTurn;

const NORMAL_ENDS = new Set(["ended", "max_turns"]);

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);

function stats(record: Record<string, unknown>, tokens: number | null): TurnStats | null {
  const submitted = num(record.submitted_at);
  const started = num(record.started_at);
  const finished = num(record.finished_at);
  if (submitted === null || started === null || finished === null) return null;
  const runS = finished - started;
  const peers = Array.isArray(record.batch_peers) ? record.batch_peers.length : 0;
  return {
    queueS: started - submitted,
    runS,
    batchSize: peers + 1,
    tokens,
    tokPerS: tokens !== null && runS > 0 ? tokens / runS : null,
  };
}

export function buildTurns(events: ThreadEvent[], maxNewTokens: number | null): ReplayTurn[] {
  const turns: ReplayTurn[] = [];
  const byRequest = new Map<string, ModelTurn>();
  for (const { kind, data, index } of events) {
    if (kind === "message") {
      const text = str(data.text);
      if (text !== null) turns.push({ role: "persona", text, index: index ?? null });
    } else if (kind === "posted") {
      const rid = str(data.request_id);
      const turn: ModelTurn = {
        role: "model",
        requestId: rid,
        status: "missing",
        text: null,
        stats: null,
        marks: [{ kind: "missing", label: "El servidor nunca respondió este turno" }],
      };
      turns.push(turn);
      if (rid !== null) byRequest.set(rid, turn);
    } else if (kind === "reply") {
      const rid = str(data.request_id);
      const record = (data.record ?? {}) as Record<string, unknown>;
      let turn = rid !== null ? byRequest.get(rid) : undefined;
      if (turn === undefined) {
        turn = { role: "model", requestId: rid, status: "missing", text: null, stats: null, marks: [] };
        turns.push(turn);
      }
      const tokens = num(data.n_generated);
      const text = str(data.text);
      turn.text = text;
      turn.stats = stats(record, tokens);
      turn.marks = [];
      if (record.status === "ok") {
        turn.status = "ok";
        if (maxNewTokens !== null && tokens !== null && tokens >= maxNewTokens) {
          turn.marks.push({
            kind: "limit",
            label: `Llegó al límite de ${maxNewTokens} tokens: la respuesta puede estar cortada`,
          });
        }
        if (text !== null && text.trim() === "") {
          turn.marks.push({ kind: "empty", label: "Respuesta vacía" });
        }
      } else {
        turn.status = "error";
        const error = str(record.error) ?? "sin detalle";
        turn.marks.push({ kind: "error", label: `Falló en el servidor: ${error}` });
      }
    }
  }
  return turns;
}

/** True when the reply has no stop token: the decoder stopped at the limit, not by itself. */
export function truncated(bundle: {
  manifest: { model: { stop_ids: number[] } };
  result: { output_ids: number[] };
}): boolean {
  const stops = new Set(bundle.manifest.model.stop_ids);
  return !bundle.result.output_ids.some((id) => stops.has(id));
}

/** The persona before and after `id` in the session's order, for the replay's prev/next buttons
 * (null at either end, both null when `id` is not in the list). */
export function neighbors(ids: readonly string[], id: string): { prev: string | null; next: string | null } {
  const i = ids.indexOf(id);
  if (i < 0) return { prev: null, next: null };
  return { prev: i > 0 ? ids[i - 1] : null, next: i < ids.length - 1 ? ids[i + 1] : null };
}

/** The mark of how a persona's conversation ended, or null for a normal end. */
export function endMark(reason: string | null | undefined): Mark | null {
  if (!reason || NORMAL_ENDS.has(reason)) return null;
  return { kind: "ended", label: `La conversación terminó por: ${reason}` };
}

// The settings' count rule as the run manifests name it (`top-k`, not the chat API's `topk`).
const RULE_OF_SETTING: Readonly<Record<string, string>> = { topk: "top-k" };

/** The planner a persona asked for, as the viewer labels it ("top-k k=8 · one-per-word",
 * "PARD τ = 0,9"): its own (run.json `persona_settings`, personas.py --planners) or else the
 * run's `settings`. Null when neither names a planner. */
export function personaPlannerLabel(run: Readonly<Record<string, unknown>> | null | undefined, personaId: string): string | null {
  const own = (run?.persona_settings as Record<string, Record<string, unknown>> | null | undefined)?.[personaId];
  const settings = own ?? (run?.settings as Record<string, unknown> | undefined);
  const planner = settings?.planner;
  if (typeof planner !== "string") return null;
  const rule = RULE_OF_SETTING[planner] ?? planner;
  const grouping = typeof settings?.grouping === "string" ? settings.grouping : "co-reveal";
  const params: Record<string, unknown> = {};
  if (rule === "top-k" && settings?.k !== undefined) params.k = settings.k;
  if (rule !== "top-k" && settings?.tau !== undefined) params.tau = settings.tau;
  return describePlanner(`${rule} x ${grouping}`, params);
}
