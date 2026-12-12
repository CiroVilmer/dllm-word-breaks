import { test } from "node:test";
import assert from "node:assert/strict";
import { ApiError, createApiClient, load } from "./client.ts";

const BASE = "http://api.test";

function fakeFetch(status: number, body: unknown) {
  const calls: { url: string; init?: RequestInit }[] = [];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    return new Response(JSON.stringify(body), {
      status,
      headers: { "content-type": "application/json" },
    });
  };
  return { calls, fetchImpl };
}

test("lists runs from the base url without caching", async () => {
  const { calls, fetchImpl } = fakeFetch(200, []);
  const client = createApiClient(BASE, fetchImpl);
  assert.deepEqual(await client.listRuns(), []);
  assert.equal(calls[0].url, `${BASE}/api/runs`);
  assert.equal(calls[0].init?.cache, "no-store");
});

test("sample paths encode their ids", async () => {
  const { calls, fetchImpl } = fakeFetch(200, {});
  await createApiClient(BASE, fetchImpl).getSample("run/one", "s0");
  assert.equal(calls[0].url, `${BASE}/api/runs/run%2Fone/samples/s0`);
});

test("compare joins the run ids with a comma inside one parameter", async () => {
  const { calls, fetchImpl } = fakeFetch(200, { runs: [], differing: [] });
  await createApiClient(BASE, fetchImpl).compare(["a", "b"]);
  assert.equal(calls[0].url, `${BASE}/api/compare?run_ids=a%2Cb`);
});

test("compare adds the sample only when one is given", async () => {
  const { calls, fetchImpl } = fakeFetch(200, { runs: [], differing: [] });
  const client = createApiClient(BASE, fetchImpl);
  await client.compare(["a", "b"], "mgsm-es-0171");
  await client.compare(["a", "b"], "");
  assert.equal(calls[0].url, `${BASE}/api/compare?run_ids=a%2Cb&sample=mgsm-es-0171`);
  assert.equal(calls[1].url, `${BASE}/api/compare?run_ids=a%2Cb`);
});

test("a non-2xx response throws an ApiError with its status", async () => {
  const { fetchImpl } = fakeFetch(422, { detail: "invalid run id" });
  await assert.rejects(createApiClient(BASE, fetchImpl).listGroups(), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, 422);
    return true;
  });
});

test("the error message uses the ErrorBody detail, not the raw JSON", async () => {
  const { fetchImpl } = fakeFetch(404, { detail: "run not found" });
  await assert.rejects(createApiClient(BASE, fetchImpl).listRuns(), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.message, "/api/runs: HTTP 404 run not found");
    return true;
  });
});

test("the error message falls back to the raw text when the body is not an ErrorBody", async () => {
  const fetchImpl = async () => new Response("<html>bad gateway</html>", { status: 502 });
  await assert.rejects(createApiClient(BASE, fetchImpl).listRuns(), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.message, "/api/runs: HTTP 502 <html>bad gateway</html>");
    return true;
  });
});

test("load() turns an ApiError into a failed result that keeps the status", async () => {
  const { fetchImpl } = fakeFetch(404, { detail: "not found" });
  const client = createApiClient(BASE, fetchImpl);
  const result = await load(() => client.getSample("x", "s0"));
  assert.equal(result.ok, false);
  if (!result.ok) assert.equal(result.status, 404);
});

test("load() reports a network failure with a null status", async () => {
  const offline = async () => {
    throw new TypeError("fetch failed");
  };
  const result = await load(() => createApiClient(BASE, offline).listRuns());
  assert.equal(result.ok, false);
  if (!result.ok) assert.equal(result.status, null);
});

test("run ids and group-key characters are percent-encoded in paths and queries", async () => {
  const key = "qwen3-mdlm@c8d24a3f#9f2c";
  const { calls, fetchImpl } = fakeFetch(200, { runs: [], differing: [] });
  const client = createApiClient(BASE, fetchImpl);
  await client.getSample(key, "s#0");
  await client.compare([key, "b@x"]);
  assert.equal(calls[0].url, `${BASE}/api/runs/qwen3-mdlm%40c8d24a3f%239f2c/samples/s%230`);
  assert.equal(calls[1].url, `${BASE}/api/compare?run_ids=qwen3-mdlm%40c8d24a3f%239f2c%2Cb%40x`);
});

test("lists experiments from the base url without caching", async () => {
  const { calls, fetchImpl } = fakeFetch(200, []);
  assert.deepEqual(await createApiClient(BASE, fetchImpl).listExperiments(), []);
  assert.equal(calls[0].url, `${BASE}/api/experiments`);
  assert.equal(calls[0].init?.cache, "no-store");
});

test("experiment, prompt list and prompt paths encode the experiment and sample ids", async () => {
  const { calls, fetchImpl } = fakeFetch(200, {});
  const client = createApiClient(BASE, fetchImpl);
  await client.getExperiment("h001/smoke#1");
  await client.listExperimentPrompts("h001/smoke#1");
  await client.getExperimentPrompt("h001-smoke", "es/0#a b");
  assert.equal(calls[0].url, `${BASE}/api/experiments/h001%2Fsmoke%231`);
  assert.equal(calls[1].url, `${BASE}/api/experiments/h001%2Fsmoke%231/prompts`);
  assert.equal(calls[2].url, `${BASE}/api/experiments/h001-smoke/prompts/es%2F0%23a%20b`);
});

test("an experiment error keeps its status and ErrorBody detail", async () => {
  const { fetchImpl } = fakeFetch(409, { detail: "invalid spec" });
  const result = await load(() => createApiClient(BASE, fetchImpl).listExperimentPrompts("bad"));
  assert.equal(result.ok, false);
  if (!result.ok) {
    assert.equal(result.status, 409);
    assert.equal(result.message, "/api/experiments/bad/prompts: HTTP 409 invalid spec");
  }
});

test("agent session id keeps its slash but encodes segments", async () => {
  const { calls, fetchImpl } = fakeFetch(200, {});
  await createApiClient(BASE, fetchImpl).getAgentSession("20261126T1-eval/cp4 x");
  assert.equal(calls[0].url, `${BASE}/api/agent-sessions/20261126T1-eval/cp4%20x`);
});

test("session, concept and chat store paths", async () => {
  const { calls, fetchImpl } = fakeFetch(200, []);
  const client = createApiClient(BASE, fetchImpl);
  await client.listAgentSessions();
  await client.listPersonaSessions();
  await client.getPersonaSession("2026 1");
  await client.listConcepts();
  await client.listChatConversations();
  await client.getChatConversation("c1");
  await client.getChatBundle("abc");
  assert.deepEqual(
    calls.map((c) => c.url),
    [
      `${BASE}/api/agent-sessions`,
      `${BASE}/api/persona-sessions`,
      `${BASE}/api/persona-sessions/2026%201`,
      `${BASE}/api/concepts`,
      `${BASE}/api/chat-store/conversations`,
      `${BASE}/api/chat-store/conversations/c1`,
      `${BASE}/api/chat-store/requests/abc/bundle`,
    ],
  );
});

test("postTurn posts JSON to the conversation", async () => {
  const { calls, fetchImpl } = fakeFetch(202, { request_id: "r1" });
  const settings = { planner: "topk", tau: null, k: 1, grouping: "co-reveal", max_new_tokens: 8, seed: 0 } as const;
  const out = await createApiClient(BASE, fetchImpl).postTurn("c1", "hola", settings);
  assert.equal(out.request_id, "r1");
  assert.equal(calls[0].url, `${BASE}/api/chat/conversations/c1/turns`);
  assert.equal(calls[0].init?.method, "POST");
  assert.deepEqual(JSON.parse(String(calls[0].init?.body)), { content: "hola", settings, isolated: false });
});

test("getRequest is pending on 202", async () => {
  const { fetchImpl } = fakeFetch(202, { status: "pending" });
  assert.equal(await createApiClient(BASE, fetchImpl).getRequest("r1"), "pending");
});

test("newConversation posts", async () => {
  const { calls, fetchImpl } = fakeFetch(200, { conversation_id: "c9" });
  assert.equal((await createApiClient(BASE, fetchImpl).newConversation()).conversation_id, "c9");
  assert.equal(calls[0].init?.method, "POST");
});
