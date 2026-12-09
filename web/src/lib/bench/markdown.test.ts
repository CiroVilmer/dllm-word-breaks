import { test } from "node:test";
import assert from "node:assert/strict";
import { parseInline, parseMarkdown } from "./markdown.ts";

test("inline code, bold and links (kept as text)", () => {
  assert.deepEqual(parseInline("a `b|c` **d `e`** [f](g.md) h"), [
    { kind: "text", text: "a " },
    { kind: "code", text: "b|c" },
    { kind: "text", text: " " },
    { kind: "strong", children: [{ kind: "text", text: "d " }, { kind: "code", text: "e" }] },
    { kind: "text", text: " f h" },
  ]);
});

test("unclosed markers stay as text", () => {
  assert.deepEqual(parseInline("x ` y ** z"), [{ kind: "text", text: "x ` y ** z" }]);
});

test("blocks: heading, paragraph, table, list, quote, code", () => {
  const blocks = parseMarkdown(
    [
      "First line",
      "second line.",
      "",
      "## Tables",
      "",
      "| a | `b|c` |",
      "|---|:---:|",
      "| 1 | 2 |",
      "",
      "- one",
      "  continued",
      "- two",
      "",
      "> quoted",
      "",
      "```",
      "raw | text",
      "```",
    ].join("\n"),
  );
  assert.deepEqual(
    blocks.map((b) => b.kind),
    ["paragraph", "heading", "table", "list", "quote", "code"],
  );
  assert.deepEqual(blocks[0], {
    kind: "paragraph",
    inline: [{ kind: "text", text: "First line second line." }],
  });
  const table = blocks[2];
  assert.equal(table.kind, "table");
  if (table.kind === "table") {
    assert.equal(table.header.length, 2);
    assert.deepEqual(table.header[1], [{ kind: "code", text: "b|c" }]);
    assert.deepEqual(table.rows, [[[{ kind: "text", text: "1" }], [{ kind: "text", text: "2" }]]]);
  }
  const list = blocks[3];
  if (list.kind === "list") {
    assert.equal(list.ordered, false);
    assert.deepEqual(list.items[0], [{ kind: "text", text: "one continued" }]);
  }
  assert.deepEqual(blocks[5], { kind: "code", text: "raw | text" });
});
