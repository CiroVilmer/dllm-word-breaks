"""Planned model adapters.

Each adapter will own the model internals of one dLLM family (LLaDA, Dream, Fast-dLLM): mask
token ids (verified per model), forward pass and cache handling, with HF revisions pinned by SHA.
"""
