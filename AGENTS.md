# C:\weights — AGENTS.md

Repo-local rules (project scope: wsplang / wsp).

- New CI ruff gates in this repo MUST lint only `scripts tests` (`ruff check scripts tests`): `ruff check .` is NOT green here (180 errors across 622 tracked Python files, mostly legacy).
- PyYAML parses a bare `on:` key at the top level of a workflow YAML as boolean `True` (YAML 1.1), not the string `"on"`. In validators use `key = "on" if "on" in doc else True`.