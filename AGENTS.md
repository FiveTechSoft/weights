# C:\weights — AGENTS.md

Repo-local rules (project scope: wsplang / wsp).

- New CI ruff gates in this repo MUST lint only `scripts tests` (`ruff check scripts tests`). Note: the existing workflows' `ruff check .` became green again in round 60 (2026-12-14, after fixing the two F821s in `engine/wsplang_ops.py`); do not weaken those gates, fix the code instead.
- PyYAML parses a bare `on:` key at the top level of a workflow YAML as boolean `True` (YAML 1.1), not the string `"on"`. In validators use `key = "on" if "on" in doc else True`.