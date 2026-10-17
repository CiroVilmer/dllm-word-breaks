"""Planned pluggable planners.

A planner is a pure policy, select(state) -> positions, composed of a count rule (top-k,
threshold, factor) and a grouping rule (co-reveal, one-per-word, word-serial, word-gated,
random-paced). Naming is provisional, see ADR-0001.
"""
