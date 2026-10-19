"""Decoding: core types, the single decode loop, window and stop policies.

`loop.decode` owns every adapter forward call and the NFE counters. Planners live in
`decoding.planners` and never call the model. Snapshot/restore for counterfactual branching is
planned, not implemented.
"""
