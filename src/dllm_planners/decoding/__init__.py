"""Planned single generation loop.

It will own the forward pass, KV cache, block schedule and the real NFE counter, and expose a
DecodeState with snapshot() and restore() (including RNG) for counterfactual branching.
Planners plug in here but never call the model.
"""
