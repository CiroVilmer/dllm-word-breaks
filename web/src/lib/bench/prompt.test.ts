import { test } from "node:test";
import assert from "node:assert/strict";
import type { PromptCell, PromptEntry, PromptWord } from "../api/client.ts";
import {
  columnStateLabel,
  columnStateNote,
  compareRunIds,
  groupByModel,
  highlightSummary,
  outputCount,
  promptColumns,
  promptNav,
  revealedOf,
  highlightTitle,
} from "./prompt.ts";

function entry(sample_id: string, n_cells_done: number): PromptEntry {
  return { sample_id, n_cells_done, preview: sample_id, tags: [] };
}

const TEXT = "uno dos dos";

function word(start: number, end: number, fields: Partial<PromptWord> = {}): PromptWord {
  return {
    char_start: start,
    char_end: end,
    word: Array.from(TEXT).slice(start, end).join(""),
    oov: false,
    dup: false,
    co_revealed: false,
    pair_co_revealed: null,
    excluded: false,
    min_conf: null,
    pieces: 2,
    ...fields,
  };
}

function cell(fields: Partial<PromptCell> = {}): PromptCell {
  return {
    cell_id: "c",
    run_id: "r",
    model: "m",
    paradigm: "full-diffusion",
    setting: "tau0.9",
    seed: 0,
    tag: null,
    included: true,
    done: true,
    error: null,
    kept_text: TEXT,
    totals: { n_generated: 4, n_kept: 3, nfe_decode: 2, kept_tokens_per_reveal_fwd: 1.5 },
    words: [word(0, 3, { oov: true, co_revealed: null }), word(8, 11, { dup: true, co_revealed: true })],
    words_status: "scored",
    ...fields,
  };
}

test("prompt navigation steps through prompts with outputs, in served order", () => {
  const entries = [entry("a", 2), entry("b", 0), entry("c", 1), entry("d", 3)];
  assert.deepEqual(promptNav(entries, "c"), { position: 2, total: 3, prev: "a", next: "d" });
  assert.deepEqual(promptNav(entries, "a"), { position: 1, total: 3, prev: null, next: "c" });
  assert.deepEqual(promptNav(entries, "d")?.next, null);
});

test("a prompt without outputs opened directly still has neighbours", () => {
  const entries = [entry("a", 2), entry("b", 0), entry("c", 1)];
  assert.deepEqual(promptNav(entries, "b"), { position: 2, total: 3, prev: "a", next: "c" });
});

test("an unknown prompt or no list gives no navigation", () => {
  assert.equal(promptNav([entry("a", 1)], "z"), null);
  assert.equal(promptNav(null, "a"), null);
  assert.equal(promptNav([], "a"), null);
});

test("a scored cell is highlighted from its word rows; counts are spans", () => {
  const [column] = promptColumns([cell()], new Map([["m", 3]]));
  assert.equal(column.state, "scored");
  assert.equal(column.hue, 3);
  assert.equal(column.linkable, true);
  assert.deepEqual(column.segmentation?.counts, { oov: 1, dup: 1, both: 0 });
  assert.equal(column.highlighted, 2);
  const flagged = column.segmentation!.spans.filter((span) => span.flag !== null);
  assert.deepEqual(
    flagged.map((span) => [span.flag, span.text, span.flag !== null ? span.coRevealed : undefined]),
    [
      ["oov", "uno", null],
      ["dup", "dos", true],
    ],
  );
  assert.equal(highlightSummary(column.segmentation!.counts), "1 OOV · 1 dup · 0 ambas");
});

test("words null renders plain text as sin puntuar, never a crash", () => {
  const [column] = promptColumns([cell({ words: null, words_status: "unscored" })], new Map());
  assert.equal(column.state, "unscored");
  assert.equal(columnStateLabel(column.state), "sin puntuar");
  assert.deepEqual(
    column.segmentation?.spans.map((span) => [span.flag, span.text]),
    [[null, TEXT]],
  );
  assert.equal(column.highlighted, 0);
  assert.equal(column.hue, 0);
});

test("stale rows are not drawn even if words came along, and are labelled apart from unscored", () => {
  const [column] = promptColumns([cell({ words_status: "stale" })], new Map());
  assert.equal(column.state, "stale");
  assert.equal(column.highlighted, 0);
  assert.notEqual(columnStateLabel("stale"), columnStateLabel("unscored"));
});

test("pending and excluded cells have no text and no link", () => {
  const columns = promptColumns(
    [
      cell({ cell_id: "p", done: false, kept_text: null, totals: null, words: null, words_status: "unscored" }),
      cell({ cell_id: "x", included: false, done: false, kept_text: null, totals: null, words: null, words_status: "unscored" }),
    ],
    new Map(),
  );
  const byId = Object.fromEntries(columns.map((column) => [column.cellId, column]));
  assert.equal(byId.p.state, "pending");
  assert.equal(byId.x.state, "excluded");
  for (const column of columns) {
    assert.equal(column.segmentation, null);
    assert.equal(column.linkable, false);
  }
});

// The two shapes the API serves for a failed read (api/bench.py, _prompt_cell): `error` is set
// only after `done`. An unreadable result.json leaves no text; an unreadable metrics file leaves
// the text and totals with words_status "unscored".
test("an unreadable result.json is an error with no viewer link", () => {
  const [column] = promptColumns(
    [
      cell({
        done: true,
        kept_text: null,
        totals: null,
        words: null,
        words_status: "unscored",
        error: "result.json is unreadable (JSONDecodeError: boom)",
      }),
    ],
    new Map(),
  );
  assert.equal(column.state, "error");
  assert.equal(column.error, "result.json is unreadable (JSONDecodeError: boom)");
  assert.equal(column.segmentation, null);
  assert.equal(column.linkable, false);
  assert.equal(columnStateNote(column.state), null);
});

test("unreadable metrics are an error that keeps the text, not 'sin puntuar'", () => {
  const [column] = promptColumns(
    [
      cell({
        done: true,
        words: null,
        words_status: "unscored",
        error: "r.jsonl is unreadable (PermissionError: busy)",
      }),
    ],
    new Map(),
  );
  assert.equal(column.state, "error");
  assert.equal(column.error, "r.jsonl is unreadable (PermissionError: busy)");
  assert.equal(column.keptText, TEXT);
  assert.equal(column.highlighted, 0);
  assert.deepEqual(
    column.segmentation?.spans.map((span) => [span.flag, span.text]),
    [[null, TEXT]],
  );
  assert.equal(column.linkable, true, "the sample exists, so its viewer link is fine");
  assert.notEqual(columnStateLabel("error"), columnStateLabel("unscored"));
  assert.equal(columnStateNote("error"), null);
});

test("a sample dir outside the run is an error with no link", () => {
  const [column] = promptColumns(
    [cell({ kept_text: null, totals: null, words: null, error: "sample 'x' resolves outside run 'r'" })],
    new Map(),
  );
  assert.equal(column.state, "error");
  assert.equal(column.linkable, false);
});

test("outputCount counts the cells with a usable output", () => {
  const columns = promptColumns(
    [
      cell({ cell_id: "a" }),
      cell({ cell_id: "b", kept_text: null, totals: null, words: null, error: "result.json is unreadable (X: y)" }),
      cell({ cell_id: "c", words: null, error: "m.jsonl is unreadable (X: y)" }),
      cell({ cell_id: "d", done: false, kept_text: null, totals: null, words: null }),
    ],
    new Map(),
  );
  assert.equal(outputCount(columns), 2);
});

test("compareRunIds keeps the first four with output", () => {
  const columns = promptColumns(
    [
      cell({ cell_id: "a", run_id: "ra", setting: "s1" }),
      cell({ cell_id: "b", run_id: "rb", setting: "s2", done: false, kept_text: null, totals: null, words: null }),
      cell({ cell_id: "c", run_id: "rc", setting: "s3" }),
      cell({ cell_id: "d", run_id: "rd", setting: "s4" }),
      cell({ cell_id: "e", run_id: "re", setting: "s5", kept_text: null, totals: null, words: null, error: "x" }),
      cell({ cell_id: "f", run_id: "rf", setting: "s6" }),
    ],
    new Map(),
  );
  assert.equal(outputCount(columns), 4);
  assert.deepEqual(compareRunIds(columns), ["ra", "rc", "rd", "rf"]);
  assert.deepEqual(compareRunIds(columns, 2), ["ra", "rc"]);
});

test("compareRunIds stops at four when more columns have output", () => {
  const columns = promptColumns(
    ["1", "2", "3", "4", "5", "6"].map((n) => cell({ cell_id: n, run_id: `r${n}`, setting: `s${n}` })),
    new Map(),
  );
  assert.deepEqual(compareRunIds(columns), ["r1", "r2", "r3", "r4"]);
});

test("compareRunIds follows spec order, not the model-sorted display order", () => {
  // Spec order: base, two LoRA arms, then more base cells. Display order sorts by model, so the
  // base's three cells come first and would push the LoRA arms out of the first four.
  const spec = [
    cell({ cell_id: "m0", run_id: "r-base-1", model: "zz-base", setting: "s1" }),
    cell({ cell_id: "m1", run_id: "r-lora-1", model: "aa-lora", setting: "s1" }),
    cell({ cell_id: "m2", run_id: "r-lora-2", model: "aa-lora", setting: "s2", done: false, kept_text: null, totals: null, words: null }),
    cell({ cell_id: "m3", run_id: "r-lora-3", model: "bb-lora", setting: "s1" }),
    cell({ cell_id: "m4", run_id: "r-base-2", model: "zz-base", setting: "s2" }),
    cell({ cell_id: "m5", run_id: "r-base-3", model: "zz-base", setting: "s3" }),
  ];
  const columns = promptColumns(spec, new Map());
  assert.deepEqual(
    columns.map((column) => column.runId),
    ["r-lora-1", "r-lora-2", "r-lora-3", "r-base-1", "r-base-2", "r-base-3"],
  );
  assert.deepEqual(compareRunIds(columns), ["r-base-1", "r-lora-1", "r-lora-3", "r-base-2"]);
});

test("21 cells are ordered by model, tag, seed and setting, and grouped by model", () => {
  const models = ["qwen", "dream", "llada"];
  const settings = ["tau0.7", "tau0.9", "tau1.0", "steps64", "steps128", "steps256", "tau0.5"];
  const cells: PromptCell[] = [];
  for (const model of models) {
    for (const setting of settings) {
      cells.push(cell({ cell_id: `${model}-${setting}`, run_id: `run-${model}-${setting}`, model, setting }));
    }
  }
  cells.reverse();
  const hues = new Map([
    ["dream", 0],
    ["llada", 1],
    ["qwen", 2],
  ]);
  const columns = promptColumns(cells, hues);
  assert.equal(columns.length, 21);
  const groups = groupByModel(columns);
  assert.deepEqual(
    groups.map((group) => [group.model, group.hue, group.columns.length]),
    [
      ["dream", 0, 7],
      ["llada", 1, 7],
      ["qwen", 2, 7],
    ],
  );
  // Numeric collation: steps64 before steps128.
  assert.deepEqual(
    groups[0].columns.map((column) => column.setting),
    ["steps64", "steps128", "steps256", "tau0.5", "tau0.7", "tau0.9", "tau1.0"],
  );
});

test("seeds of one model stay separate columns, ordered by seed", () => {
  const columns = promptColumns(
    [cell({ cell_id: "s1", seed: 1 }), cell({ cell_id: "s0", seed: 0 })],
    new Map(),
  );
  assert.deepEqual(
    columns.map((column) => column.cellId),
    ["s0", "s1"],
  );
});

test("the co-reveal fill follows the flag: own pieces for OOV, the pair for a duplicate", () => {
  assert.equal(revealedOf({ flag: "oov", coRevealed: true, pairCoRevealed: false }), true);
  assert.equal(revealedOf({ flag: "oov", coRevealed: null, pairCoRevealed: true }), null);
  assert.equal(revealedOf({ flag: "dup", coRevealed: null, pairCoRevealed: true }), true);
  assert.equal(revealedOf({ flag: "dup", coRevealed: true, pairCoRevealed: false }), false);
  assert.equal(revealedOf({ flag: "both", coRevealed: false, pairCoRevealed: true }), true);
  assert.equal(revealedOf({ flag: "both", coRevealed: false, pairCoRevealed: null }), false);
  assert.equal(revealedOf({ flag: "both", coRevealed: null, pairCoRevealed: null }), null);
});

test("a highlight title names the flag and the co-reveal field it uses", () => {
  assert.equal(
    highlightTitle({ flag: "dup", coRevealed: null, pairCoRevealed: false }),
    "Palabra duplicada: par con la anterior no co-revelado",
  );
  assert.equal(
    highlightTitle({ flag: "oov", coRevealed: true, pairCoRevealed: null, clipped: true }),
    "Palabra fuera de vocabulario: piezas co-reveladas (recortada: se superpone con la anterior)",
  );
  assert.match(highlightTitle({ flag: "both", coRevealed: null, pairCoRevealed: true }), /una sola pieza\); par con la anterior co-revelado$/);
});

test("an AR cell keeps its paradigm and its underlines but never a co-reveal fill", () => {
  const ar = cell({
    model: "qwen3-0.6b-ar",
    paradigm: "autoregressive",
    kept_text: TEXT,
    words_status: "scored",
    words: [word(4, 7, { dup: true, co_revealed: null, pair_co_revealed: false })],
  });
  const [column] = promptColumns([ar], new Map([["qwen3-0.6b-ar", 0]]));
  assert.equal(column.paradigm, "autoregressive");
  assert.equal(column.coReveal, false);
  assert.equal(column.highlighted, 1);
  const [other] = promptColumns([cell()], new Map());
  assert.equal(other.coReveal, true);
});
