import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { CellProgress, ExperimentReport, SummaryRow } from "../api/client.ts";
import {
  DEFAULT_RATE,
  deltaTicks,
  doneSourceLabel,
  experimentNotices,
  pairedState,
  parseRate,
  plainTicks,
  progressPercent,
  provisionalBadgeText,
  rateTicks,
  statusLabel,
  statusTone,
  summaryTableRows,
} from "./experiments.ts";
import { experimentHues } from "./rateChart.ts";

const plain = (text: string) => text.replace(/[   ]/g, "");

function cell(fields: Partial<CellProgress> = {}): CellProgress {
  return {
    cell_id: "c0",
    run_id: "r0",
    model: "m",
    revision: null,
    setting: "s",
    seed: 0,
    tag: null,
    limit: null,
    total: 10,
    done: 10,
    done_source: "runs",
    run_present: true,
    run_mismatch: false,
    report_done: 10,
    scored: true,
    n_scored: 10,
    ...fields,
  };
}

type NoticeInput = Parameters<typeof experimentNotices>[0];

function report(fields: Partial<NoticeInput> = {}): NoticeInput {
  return {
    name: "exp",
    status: "complete",
    spec_error: null,
    stale: false,
    stale_reasons: [],
    report_available: true,
    summary: [{ cell_id: "c0" } as SummaryRow],
    progress: [cell()],
    experiment: null,
    ...fields,
  };
}

const kinds = (input: NoticeInput) => experimentNotices(input).map((notice) => notice.kind);

test("the rate comes from ?rate= and falls back to the default", () => {
  assert.equal(parseRate("dup_rate"), "dup_rate");
  assert.equal(parseRate(["combined_type_rate", "dup_rate"]), "combined_type_rate");
  assert.equal(parseRate(undefined), DEFAULT_RATE);
  assert.equal(parseRate("oov_rate_lo"), DEFAULT_RATE);
  assert.equal(parseRate(""), DEFAULT_RATE);
});

test("status labels and tones", () => {
  assert.equal(statusLabel("not_started"), "Sin empezar");
  assert.equal(statusLabel("orphan"), "Sin spec");
  assert.equal(statusTone("invalid_spec"), "error");
  assert.equal(statusTone("error"), "error");
  assert.equal(statusTone("complete"), "done");
  assert.equal(statusTone("in_progress"), "neutral");
});

test("the done source is named only when it is not runs/", () => {
  assert.equal(doneSourceLabel("runs"), null);
  assert.match(doneSourceLabel("report") ?? "", /results\//);
  assert.match(doneSourceLabel("mixed") ?? "", /mixto/);
  assert.match(doneSourceLabel("none") ?? "", /sin datos/);
});

test("progress percent is guarded for a zero total and clamped", () => {
  assert.equal(progressPercent(0, 0), 0);
  assert.equal(progressPercent(5, 10), 50);
  assert.equal(progressPercent(12, 10), 100);
});

test("the provisional badge has the plan's exact wording and never claims a review", () => {
  assert.equal(
    provisionalBadgeText({ metric: "broken_words@1", reviewed: false, notes: [] }),
    "métrica provisoria broken_words@1 · sin revisión humana",
  );
  assert.equal(provisionalBadgeText(null), "métrica provisoria · sin revisión humana");
  assert.equal(
    provisionalBadgeText({ metric: "broken_words@2", reviewed: true, notes: [] }),
    "métrica broken_words@2 · revisada por una persona",
  );
});

test("a complete, fresh report needs no notice", () => {
  assert.deepEqual(kinds(report()), []);
});

test("not started: one notice with the run command", () => {
  const notices = experimentNotices(
    report({ status: "not_started", summary: [], report_available: false, progress: [cell({ done: 0, n_scored: 0, scored: false })] }),
  );
  assert.deepEqual(notices.map((n) => n.kind), ["not_started"]);
  assert.match(notices[0].command ?? "", /bench\.py run configs\/experiments\/exp\.yaml/);
});

test("in progress and unscored apply together", () => {
  const input = report({
    status: "in_progress",
    summary: [],
    report_available: false,
    progress: [cell({ done: 4, n_scored: 0, scored: false })],
  });
  assert.deepEqual(kinds(input), ["in_progress", "unscored"]);
});

test("stale stays next to the numbers and lists its reasons", () => {
  const notices = experimentNotices(report({ stale: true, stale_reasons: ["spec_sha differs"] }));
  assert.deepEqual(notices.map((n) => n.kind), ["stale"]);
  assert.equal(notices[0].tone, "error");
  assert.deepEqual(notices[0].items, ["spec_sha differs"]);
});

test("in progress with a partial summary, partly scored, CSV only", () => {
  const input = report({
    status: "in_progress",
    report_available: false,
    progress: [cell({ total: 10, done: 6, n_scored: 3 })],
  });
  assert.deepEqual(kinds(input), ["in_progress", "partly_scored", "csv_only"]);
});

test("invalid spec, orphan and read error", () => {
  assert.deepEqual(kinds(report({ status: "invalid_spec", spec_error: "bad", summary: [], progress: [] })), [
    "invalid_spec",
  ]);
  assert.deepEqual(kinds(report({ status: "orphan" })), ["orphan"]);
  assert.deepEqual(kinds(report({ status: "error", summary: [], progress: [] })), ["read_error"]);
});

test("complete with an empty summary is unscored", () => {
  assert.deepEqual(kinds(report({ summary: [], report_available: false })), ["unscored"]);
});

test("paired state: empty, none ok, ok", () => {
  assert.equal(pairedState([]), "empty");
  assert.equal(pairedState([{ status: "no_reference" }]), "none_ok");
  assert.equal(pairedState([{ status: "no_reference" }, { status: "ok" }]), "ok");
});

test("rate ticks are percentages with a decimal comma", () => {
  const ticks = rateTicks(0, 0.5, 5);
  assert.deepEqual(ticks.map((t) => plain(t.label)), ["0%", "10%", "20%", "30%", "40%", "50%"]);
  const fine = rateTicks(0, 0.025, 5);
  assert.equal(plain(fine[1].label), "0,5%");
});

test("delta ticks are signed percentage points", () => {
  const ticks = deltaTicks(-0.01, 0.02, 3);
  assert.ok(ticks.some((t) => t.value === 0 && plain(t.label) === "0pp"));
  assert.ok(ticks.every((t) => t.label.endsWith("pp")));
  assert.ok(ticks.some((t) => plain(t.label).startsWith("+")));
});

test("plain ticks use the step's decimals", () => {
  assert.deepEqual(plainTicks(1, 2, 4).map((t) => t.label), ["1,0", "1,2", "1,4", "1,6", "1,8", "2,0"]);
  assert.deepEqual(plainTicks(0, 4, 4).map((t) => t.label), ["0", "1", "2", "3", "4"]);
});

test("summary rows: x from definitions, CI both or none, unknown cells flagged", () => {
  const input = {
    summary: [
      { cell_id: "c1", model: "b", seed: 0, setting: "fast", run_id: "r1", n_samples: 5, kept_tokens_per_reveal_fwd: 2, oov_rate: 0.2, oov_rate_lo: 0.1, oov_rate_hi: null } as SummaryRow,
      { cell_id: "c0", model: "b", seed: 0, setting: "slow", run_id: "r0", n_samples: 5, kept_tokens_per_reveal_fwd: 1, oov_rate: 0.1, oov_rate_lo: 0.05, oov_rate_hi: 0.15 } as SummaryRow,
      { cell_id: "zz", model: "a", seed: 0, setting: "x", run_id: null, n_samples: 1, kept_tokens_per_reveal_fwd: null, oov_rate: null } as SummaryRow,
    ],
    progress: [cell({ cell_id: "c0", model: "b" }), cell({ cell_id: "c1", model: "b", tag: "t" })],
    cells: [],
    definitions: { chart_x_axis: "kept_tokens_per_reveal_fwd", chart_x_axis_note: "", columns: { summary: {}, paired: {}, per_sample: {} } },
  };
  const rows = summaryTableRows(input, "oov_rate", experimentHues(input));
  assert.deepEqual(rows.map((r) => r.cellId), ["zz", "c0", "c1"]);
  assert.equal(rows[0].outsideSpec, true);
  assert.equal(rows[1].lo, 0.05);
  assert.equal(rows[2].lo, null);
  assert.equal(rows[2].hi, null);
  assert.equal(rows[2].tag, "t");
  assert.equal(rows[1].x, 1);
});

test("the committed smoke report gives six summary rows, none outside the spec", () => {
  const path = fileURLToPath(new URL("../../../../results/h001-smoke/report.json", import.meta.url));
  const smoke = JSON.parse(readFileSync(path, "utf8")) as ExperimentReport;
  const withProgress = { ...smoke, progress: smoke.progress ?? [] };
  const rows = summaryTableRows(withProgress, "oov_type_rate", experimentHues(withProgress));
  assert.equal(rows.length, 6);
  assert.ok(rows.every((row) => !row.outsideSpec));
  assert.ok(rows.every((row) => row.value !== null && row.x !== null));
});
