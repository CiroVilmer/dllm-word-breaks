/**
 * Next hands dynamic route params still percent-encoded [measured: next start, Next 16.4.2,
 * `/runs/a%23b%401/s0` gave runId "a%23b%401", n = 1]. The API client encodes ids itself, so the
 * page decodes once first. A malformed sequence is returned unchanged (the API will answer 404).
 */
export function decodeSegment(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

/** The viewer page of one sample. Ids are encoded here; the page decodes them once. */
export function runHref(runId: string, sampleId: string): string {
  return `/runs/${encodeURIComponent(runId)}/${encodeURIComponent(sampleId)}`;
}

/** The comparator page for these runs (`/compare?runs=id1,id2`), on one sample when given
 * (`&sample=<id>`); without it the API picks the sample. */
export function compareHref(runIds: readonly string[], sampleId?: string): string {
  const query = new URLSearchParams({ runs: runIds.join(",") });
  if (sampleId) query.set("sample", sampleId);
  return `/compare?${query.toString()}`;
}

export const MIN_COMPARE_RUNS = 2;
export const MAX_COMPARE_RUNS = 4;

/** The comparator link for a whole group, or null when the group cannot be compared (the
 * comparator takes two to four runs). */
export function compareHrefForGroup(runIds: readonly string[]): string | null {
  if (runIds.length < MIN_COMPARE_RUNS || runIds.length > MAX_COMPARE_RUNS) return null;
  return compareHref(runIds);
}

/** The Benchmarks page of one experiment, optionally with the chosen rate (`?rate=`). */
export function benchmarkHref(exp: string, rate?: string): string {
  const base = `/benchmarks/${encodeURIComponent(exp)}`;
  return rate ? `${base}?${new URLSearchParams({ rate }).toString()}` : base;
}

/** The prompt view of an experiment: every cell's output for one dataset item. */
export function benchmarkPromptHref(exp: string, sampleId: string): string {
  return `/benchmarks/${encodeURIComponent(exp)}/prompts/${encodeURIComponent(sampleId)}`;
}

/** The overview of one research study (experiment 1, 2 or 3) on the Benchmarks section. */
export function studyHref(study: string): string {
  return `/benchmarks/estudios/${encodeURIComponent(study)}`;
}

/** One folder (a checkpoint, or an auxiliary folder such as smoke/) of a study. */
export function studyFolderHref(study: string, folder: string): string {
  return `${studyHref(study)}/${encodeURIComponent(folder)}`;
}

/** One agent session (phase 4): its id is one segment, or `<stamp>-eval/<task>` for an eval task;
 * each segment is encoded and the slash kept, so the catch-all page gets the segments back. */
export function agentSessionHref(sessionId: string): string {
  return `/agents/${sessionId.split("/").map(encodeURIComponent).join("/")}`;
}

/** One simulated-users session (phase 5). */
export function personaSessionHref(sessionId: string): string {
  return `/personas/${encodeURIComponent(sessionId)}`;
}

/** One persona's conversation of a simulated-users session, replayed turn by turn. */
export function personaReplayHref(sessionId: string, personaId: string): string {
  return `/personas/${encodeURIComponent(sessionId)}/${encodeURIComponent(personaId)}`;
}

/** One chat reply, replayed from the local chat store. */
export function chatRequestHref(requestId: string): string {
  return `/chat/requests/${encodeURIComponent(requestId)}`;
}

/** One chat conversation. */
export function chatConversationHref(conversationId: string): string {
  return `/chat/${encodeURIComponent(conversationId)}`;
}
