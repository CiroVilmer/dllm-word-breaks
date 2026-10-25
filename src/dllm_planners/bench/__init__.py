"""Bench: run a prompt dataset through a grid of models x planner settings x seeds.

`spec` reads experiment specs and expands cells, `plan` validates and estimates before any model
loads, `execute` runs the cells resumably.
"""
