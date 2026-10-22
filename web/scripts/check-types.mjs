// Regenerates the API types in memory from web/openapi.json and fails when the committed
// src/lib/api/schema.d.ts differs (drift test 3 of the plan). Line endings are normalised, so a
// Windows checkout with CRLF compares equal. Generated output is produced by the same library
// function the CLI uses (openapi-typescript 7.13: COMMENT_HEADER + astToString), verified equal.
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import openapiTS, { astToString, COMMENT_HEADER } from "openapi-typescript";

const SCHEMA = fileURLToPath(new URL("../openapi.json", import.meta.url));
const TARGET = fileURLToPath(new URL("../src/lib/api/schema.d.ts", import.meta.url));

const normalize = (text) => text.replace(/\r\n/g, "\n");

const schema = JSON.parse(await readFile(SCHEMA, "utf8"));
const generated = COMMENT_HEADER + astToString(await openapiTS(schema));
const committed = await readFile(TARGET, "utf8");

if (normalize(generated) !== normalize(committed)) {
  console.error(
    "src/lib/api/schema.d.ts is out of date with openapi.json. Run: pnpm --dir web gen:types",
  );
  process.exit(1);
}
console.log("API types are up to date.");
