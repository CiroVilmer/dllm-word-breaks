import type { components } from "./schema";

export type RunSummary = components["schemas"]["RunSummary"];
export type GroupSummary = components["schemas"]["GroupSummary"];
export type CompareResponse = components["schemas"]["CompareResponse"];
export type CompareRow = components["schemas"]["CompareRow"];
export type Manifest = components["schemas"]["Manifest"];
export type SampleBundle = components["schemas"]["SampleBundle"];
export type SampleResult = components["schemas"]["SampleResult"];
export type StepRow = components["schemas"]["StepRow"];
export type TokenRow = components["schemas"]["TokenRow"];
export type Totals = components["schemas"]["Totals"];
export type Summary = components["schemas"]["Summary"];
export type ExperimentSummary = components["schemas"]["ExperimentSummary"];
export type ExperimentReport = components["schemas"]["ExperimentReport"];
export type CellProgress = components["schemas"]["CellProgress"];
export type ReportCell = components["schemas"]["ReportCell"];
export type SummaryRow = components["schemas"]["SummaryRow"];
export type PairedRow = components["schemas"]["PairedRow"];
export type PerSampleRow = components["schemas"]["PerSampleRow"];
export type RateDefinitions = components["schemas"]["RateDefinitions"];
export type RateDefinition = components["schemas"]["RateDefinition"];
export type Provisional = components["schemas"]["Provisional"];
export type PromptEntry = components["schemas"]["PromptEntry"];
export type PromptCompare = components["schemas"]["PromptCompare"];
export type PromptCell = components["schemas"]["PromptCell"];
export type PromptCellTotals = components["schemas"]["PromptCellTotals"];
export type PromptWord = components["schemas"]["PromptWord"];
export type SessionEvent = components["schemas"]["SessionEvent"];
export type AgentSessionSummary = components["schemas"]["AgentSessionSummary"];
export type AgentSessionDetail = components["schemas"]["AgentSessionDetail"];
export type PersonaSessionSummary = components["schemas"]["PersonaSessionSummary"];
export type PersonaSessionDetail = components["schemas"]["PersonaSessionDetail"];
export type PersonaThread = components["schemas"]["PersonaThread"];
export type ConceptOut = components["schemas"]["ConceptOut"];
export type ConversationSummary = components["schemas"]["ConversationSummary"];
export type ConversationDetail = components["schemas"]["ConversationDetail"];
export type ApprovalOut = components["schemas"]["ApprovalOut"];
export type ChatTurn = components["schemas"]["ChatTurn"];
export type PlannerStat = components["schemas"]["PlannerStat"];
export type ChatInfo = components["schemas"]["ChatInfo"];
export type PlannersOut = components["schemas"]["PlannersOut"];
export type ServerRecordOut = components["schemas"]["ServerRecordOut"];
export type ChatSettings = components["schemas"]["SettingsBody"];
export type StudyOut = components["schemas"]["StudyOut"];
export type StudyChart = components["schemas"]["StudyChart"];
export type ChartPanel = components["schemas"]["ChartPanel"];
export type ChartRow = components["schemas"]["ChartRow"];
export type ChartPoint = components["schemas"]["ChartPoint"];
export type FolderSummary = components["schemas"]["FolderSummary"];
export type WebApproval = components["schemas"]["WebApproval"];
export type FolderDetail = components["schemas"]["FolderDetail"];
export type StudyFile = components["schemas"]["StudyFile"];
export type ReportFile = components["schemas"]["ReportFile"];
export type VaultNote = components["schemas"]["VaultNote"];
export type CsvTable = components["schemas"]["CsvTable"];
export type TextFile = components["schemas"]["TextFile"];

// Same default as next.config.ts (API_ORIGIN). Used only by Server Components.
export const DEFAULT_API_ORIGIN = "http://127.0.0.1:8000";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** The `detail` of the documented ErrorBody (`{detail: string}`); the raw text when the body is
 * not that JSON (FastAPI's 422 list shape, a proxy's HTML page, an empty body). */
async function errorDetail(response: Response): Promise<string> {
  const text = await response.text();
  try {
    const body: unknown = JSON.parse(text);
    if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    // not JSON: fall through to the raw text
  }
  return text;
}

/** The API path of one file of a study folder: a CSV as rows (`table`), a markdown or text file
 * (`text`) or a PNG (`image`, usable as an <img> src in the browser through the rewrite). */
export function studyFilePath(
  study: string,
  folder: string,
  kind: "table" | "text" | "image",
  path: string,
): string {
  const base = `/api/studies/${encodeURIComponent(study)}/folders/${encodeURIComponent(folder)}`;
  return `${base}/${kind}?${new URLSearchParams({ path }).toString()}`;
}

/** The API path of a PDF (or PNG) under reports/. */
export function reportFilePath(path: string): string {
  return `/api/reports/file?${new URLSearchParams({ path }).toString()}`;
}

export type FetchLike = (url: string, init?: RequestInit) => Promise<Response>;

export function createApiClient(
  baseUrl: string,
  fetchImpl: FetchLike = (url, init) => fetch(url, init),
) {
  async function get<T>(path: string): Promise<T> {
    const response = await fetchImpl(`${baseUrl}${path}`, { cache: "no-store" });
    if (!response.ok) {
      const detail = await errorDetail(response);
      throw new ApiError(response.status, `${path}: HTTP ${response.status} ${detail}`);
    }
    return (await response.json()) as T;
  }

  async function post<T>(path: string, body?: unknown): Promise<T> {
    const response = await fetchImpl(`${baseUrl}${path}`, {
      method: "POST",
      cache: "no-store",
      headers: { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!response.ok) {
      const detail = await errorDetail(response);
      throw new ApiError(response.status, `${path}: HTTP ${response.status} ${detail}`);
    }
    return (await response.json()) as T;
  }

  return {
    listRuns: () => get<RunSummary[]>("/api/runs"),
    listGroups: () => get<GroupSummary[]>("/api/groups"),
    getSample: (runId: string, sampleId: string) =>
      get<SampleBundle>(
        `/api/runs/${encodeURIComponent(runId)}/samples/${encodeURIComponent(sampleId)}`,
      ),
    // An empty `sample=` is a 400, so the param is left out when there is no sample.
    compare: (runIds: readonly string[], sampleId?: string) => {
      const query = new URLSearchParams({ run_ids: runIds.join(",") });
      if (sampleId) query.set("sample", sampleId);
      return get<CompareResponse>(`/api/compare?${query.toString()}`);
    },
    listExperiments: () => get<ExperimentSummary[]>("/api/experiments"),
    getExperiment: (exp: string) =>
      get<ExperimentReport>(`/api/experiments/${encodeURIComponent(exp)}`),
    listExperimentPrompts: (exp: string) =>
      get<PromptEntry[]>(`/api/experiments/${encodeURIComponent(exp)}/prompts`),
    getExperimentPrompt: (exp: string, sampleId: string) =>
      get<PromptCompare>(
        `/api/experiments/${encodeURIComponent(exp)}/prompts/${encodeURIComponent(sampleId)}`,
      ),
    listStudies: () => get<StudyOut[]>("/api/studies"),
    getStudy: (study: string) => get<StudyOut>(`/api/studies/${encodeURIComponent(study)}`),
    getStudyFolder: (study: string, folder: string) =>
      get<FolderDetail>(
        `/api/studies/${encodeURIComponent(study)}/folders/${encodeURIComponent(folder)}`,
      ),
    getStudyTable: (study: string, folder: string, path: string) =>
      get<CsvTable>(studyFilePath(study, folder, "table", path)),
    getStudyText: (study: string, folder: string, path: string) =>
      get<TextFile>(studyFilePath(study, folder, "text", path)),
    listAgentSessions: () => get<AgentSessionSummary[]>("/api/agent-sessions"),
    getAgentSession: (sessionId: string) =>
      get<AgentSessionDetail>(
        `/api/agent-sessions/${sessionId.split("/").map(encodeURIComponent).join("/")}`,
      ),
    listPersonaSessions: () => get<PersonaSessionSummary[]>("/api/persona-sessions"),
    getPersonaSession: (sessionId: string) =>
      get<PersonaSessionDetail>(`/api/persona-sessions/${encodeURIComponent(sessionId)}`),
    listConcepts: () => get<ConceptOut[]>("/api/concepts"),
    listChatConversations: () => get<ConversationSummary[]>("/api/chat-store/conversations"),
    chatPlannerStats: () => get<PlannerStat[]>("/api/chat-store/planner-stats"),
    getChatConversation: (conversationId: string) =>
      get<ConversationDetail>(
        `/api/chat-store/conversations/${encodeURIComponent(conversationId)}`,
      ),
    chatInfo: () => get<ChatInfo>("/api/chat/info"),
    chatPlanners: () => get<PlannersOut>("/api/chat/planners"),
    newConversation: () => post<{ conversation_id: string }>("/api/chat/conversations"),
    postTurn: (conversationId: string, content: string, settings: ChatSettings) =>
      post<{ request_id: string }>(
        `/api/chat/conversations/${encodeURIComponent(conversationId)}/turns`,
        { content, settings, isolated: false },
      ),
    /** The request's record, or "pending" while the server answers 202 (queued or running). */
    getRequest: async (requestId: string): Promise<ServerRecordOut | "pending"> => {
      const path = `/api/chat/requests/${encodeURIComponent(requestId)}`;
      const response = await fetchImpl(`${baseUrl}${path}`, { cache: "no-store" });
      if (response.status === 202) return "pending";
      if (!response.ok) {
        const detail = await errorDetail(response);
        throw new ApiError(response.status, `${path}: HTTP ${response.status} ${detail}`);
      }
      return (await response.json()) as ServerRecordOut;
    },
    /** The chat server's approval queue (agents/guards.py `web_approval`). */
    listApprovals: (status?: string) =>
      get<ApprovalOut[]>(
        `/api/chat/approvals${status ? `?${new URLSearchParams({ status }).toString()}` : ""}`,
      ),
    decideApproval: (approvalId: string, approved: boolean) =>
      post<ApprovalOut>(`/api/chat/approvals/${encodeURIComponent(approvalId)}/decision`, {
        approved,
      }),
    getChatBundle: (requestId: string) =>
      get<SampleBundle>(`/api/chat-store/requests/${encodeURIComponent(requestId)}/bundle`),
    getWalkthrough: () => get<Walkthrough>("/api/walkthrough"),
    getWalkthroughBundle: (scenario: ScenarioId, requestId: string) =>
      get<SampleBundle>(
        `/api/walkthrough/bundle/${encodeURIComponent(scenario)}/${encodeURIComponent(requestId)}`,
      ),
  };
}

export type ApiClient = ReturnType<typeof createApiClient>;

/** For Server Components: absolute URL, because a relative URL has no origin on the server. */
export function apiForServer(): ApiClient {
  return createApiClient(process.env.DLLM_API_URL ?? DEFAULT_API_ORIGIN);
}

/** For browser code: relative URLs, which the Next.js rewrite sends to the API. */
export function apiForBrowser(): ApiClient {
  return createApiClient("");
}

export type Loaded<T> =
  | { ok: true; data: T }
  | { ok: false; status: number | null; message: string };

/** Runs a request and returns a result instead of throwing. `status` is null when the API was
 * not reachable at all. */
export async function load<T>(request: () => Promise<T>): Promise<Loaded<T>> {
  try {
    return { ok: true, data: await request() };
  } catch (error) {
    if (error instanceof ApiError) {
      return { ok: false, status: error.status, message: error.message };
    }
    return { ok: false, status: null, message: error instanceof Error ? error.message : String(error) };
  }
}
export type Walkthrough = components["schemas"]["Walkthrough"];
export type Scenario = components["schemas"]["Scenario"];
export type WalkStep = components["schemas"]["WalkStep"];
export type StepBatch = components["schemas"]["StepBatch"];
export type ConceptStops = components["schemas"]["ConceptStops"];
export type NodeId = WalkStep["node"];
export type ScenarioId = Scenario["id"];
