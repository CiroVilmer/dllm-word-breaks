"""Decoding: core types, the single decode loop, window and stop policies.

`loop.decode` owns every adapter forward call and the NFE counters at batch 1;
`batch_loop.decode_batch` does the same for batched Fast-dLLM v2. Planners live in
`decoding.planners` and never call the model. Snapshot/restore for counterfactual branching is
planned, not implemented.
"""
