import { test } from "node:test";
import assert from "node:assert/strict";
import { conceptLabel, eventHeadline, isFailure, replayRequestId } from "./format.ts";

const CONCEPTS = [{ id: "planning", name_es: "Planificación" }];

test("concept chip label falls back to the id", () => {
  assert.equal(conceptLabel("planning", CONCEPTS), "Planificación");
  assert.equal(conceptLabel("zzz", CONCEPTS), "zzz");
});

test("event headline per kind", () => {
  assert.equal(eventHeadline("tool_call", { tool: "read_results" }), "Llamada a tool: read_results");
  assert.equal(
    eventHeadline("guard", { gate: "generate", number: 4, approved: false }),
    "Aprobación denegada: generate #4",
  );
  assert.equal(
    eventHeadline("guard", { gate: "generate", number: 1, approved: true }),
    "Aprobación concedida: generate #1",
  );
  assert.equal(eventHeadline("guard", { stop_reason: "max_turns" }), "Límite alcanzado: max_turns");
  assert.equal(eventHeadline("reply", {}), "Respuesta del servidor");
  assert.equal(eventHeadline("model_output", { turn: 2 }), "Respuesta del modelo (turno 2)");
  assert.equal(eventHeadline("tool_result", { tool: null, malformed: "x" }), "Llamada mal formada");
  assert.equal(eventHeadline("persona_end", { reason: "ended" }), "La persona terminó: ended");
  assert.equal(eventHeadline("zzz", {}), "zzz");
});

test("failures are flagged", () => {
  assert.equal(isFailure("guard", { gate: "generate", approved: false }), true);
  assert.equal(isFailure("guard", { gate: "generate", approved: true }), false);
  assert.equal(isFailure("guard", { stop_reason: "max_turns" }), true);
  assert.equal(isFailure("end", { stop_reason: "answered" }), false);
  assert.equal(isFailure("end", { stop_reason: "all_ended" }), false);
  assert.equal(isFailure("end", { stop_reason: "max_rounds" }), true);
  assert.equal(isFailure("tool_result", { result: { error: "boom" } }), true);
  assert.equal(isFailure("tool_result", { result: { rows: [] } }), false);
  assert.equal(isFailure("reply", { record: { status: "error" } }), true);
  assert.equal(isFailure("persona_end", { reason: "timeout" }), true);
  assert.equal(isFailure("persona_end", { reason: "max_turns" }), false);
  assert.equal(isFailure("warning", {}), true);
});

test("events that point to a replayable generation", () => {
  assert.equal(replayRequestId("reply", { request_id: "r1" }), "r1");
  assert.equal(replayRequestId("tool_result", { tool: "generate", result: { request_id: "r2" } }), "r2");
  assert.equal(replayRequestId("tool_result", { tool: "generate", result: { error: "x" } }), null);
  assert.equal(replayRequestId("tool_call", { arguments: { request_id: "r3" } }), null);
});
