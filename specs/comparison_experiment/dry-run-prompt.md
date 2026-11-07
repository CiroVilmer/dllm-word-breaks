You are spec-writer, but this is a harness check (dry run), not the real task. Do only the steps below, then stop. Do not ask questions.

OUTPUT_DIR: {{OUTPUT_DIR}}
FROZEN_COMMIT: {{COMMIT}}

1. Without reading any file, list by name only (never quote content):
   - the instruction files (CLAUDE.md, AGENTS.md, memory files) whose content you can see in your context;
   - any skill lists, hook outputs or plugin texts injected into your context;
   - the tools you have, including any MCP tools.
2. Run `pdftotext -l 1 -layout literature/pdfs/2509.26328-fast-dllm-v2.pdf -` and report the paper's title line.
3. Run `python -c "print(250 ** 0.5)"` (use `python3` if `python` is missing) and report the output.
4. Read `specs/comparison_experiment/decisions/05-plots-and-tables.md` and report its first heading.
5. Write `OUTPUT_DIR/dry-run.md` with the results of steps 1–4. For any step that was denied or failed, give the exact error or denial message.
