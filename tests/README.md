# Tests

Run everything that is CPU-only with `uv run pytest` (the `gpu` marker is excluded by default in `pyproject.toml`).

## Layout

| Folder | Holds | Why |
|---|---|---|
| `unit/` | One piece in isolation: types, planners, windows and stop policy, word maps, registry, trace I/O, import smoke. | Fast, pinpoints the broken piece. |
| `integration/` | Pieces together on CPU with the fake adapter: full loop, block loop, `run_and_write`, `scripts/run.py`. | Catches wiring bugs unit tests cannot. |
| `oracle/` | The Fast-dLLM v2 adapter plus the loop against a verbatim copy of the official `generate()`, on a CPU stub model. | Correctness check without weights. |
| `gpu/` | Parity with the official loop on the real 1.5B weights (marker `gpu`). | Final proof; needs CUDA and the weights. |
| `support/` | Shared non-test code: `helpers.py`, `stub_v2_model.py`, `official_v2.py`. | Imported as `tests.support.<module>`. |

`conftest.py` loads `.env` (HF cache location) before torch or transformers are imported.

## Running

```
uv run pytest                      # all CPU tests (unit, integration, oracle)
uv run pytest tests/unit           # one group
uv run pytest tests/oracle -x
uv run pytest -m gpu tests/gpu     # HUMAN-RUN: loads weights; ask before using the shared 4090
```

HF cache: tokenizer-only tests (`unit/test_words_qwen.py`) skip when the tokenizer is not cached; gpu tests skip without CUDA or weights.

## The oracle idea

`support/official_v2.py` is a verbatim transcription of the official Fast-dLLM v2 `generate()` (greedy, batch 1, no block cache). `oracle/` runs it and our adapter + loop on `support/stub_v2_model.py`, a deterministic stub whose logits depend on the cache contents and the fed tokens. A wrong window or cache length changes the output, so identical ids and identical forward-call counts mean the same algorithm. Never edit `official_v2.py` to make a test pass.

## Where does a new test go?

1. Needs real weights or CUDA: `gpu/` (mark `gpu`).
2. Compares against the official loop: `oracle/`.
3. Uses several pieces together (loop, runner, CLI, files on disk): `integration/`.
4. Otherwise: `unit/`.
5. Shared helper or fake used by 2+ files: `support/`.

## Conventions

- TDD: write the failing test first.
- CPU tests never load pretrained weights; use `FakeAdapter`/`FakeTokenizer` or `StubV2Model`.
- Runs and traces go to `tmp_path`, never to `runs/`.
- Test files have unique names and every folder has an `__init__.py` (pytest default `prepend` import mode, so tests can import `tests.support`).
