"""Local chat server over the decoding loops (ADR-0012 stage 2, extended by ADR-0015, proposed).

One worker thread owns the model and is the only caller of `decode()` / `decode_batch()`;
compatible requests share one batched job; every generation is a normal trace run plus a server
record. Design: specs/engineering_project/2026-11-25-dllm-agent-server-design.md."""
