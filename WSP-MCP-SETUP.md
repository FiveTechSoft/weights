# MCP setup for WSPLang

Updated 2026-12-21 (MCP models side experiment: real-model review over stdio; before that, 2026-12-20, two rounds of real use + verified improvements).
This document previously promised 5 tools of which 2 did not exist
(`validate_syntax`, `get_manifest`) and described an MVP parser that has since been superseded.

## Servers

- **Active: `wsplang`** — `engine/wsplang_mcp_server.py`, config in
  `opencode.json` (`./.venv/bin/python3 engine/wsplang_mcp_server.py`, stdio).
  27 tools. Tests: `tests/test_wsplang_mcp_server.py`.
- **Disabled: `wsp-challenge`** — `engine/wsp_mcp_server.py` (run_challenge,
  peek/poke_weight, probes...). It is not in `opencode.json`; its tests are
  `tests/test_mcp_server.py` and its reference `docs/mcp_server.md` describes
  that old server, not the active one.

## Response contract

Every tool returns a dict with `ok` (bool). If the subprocess
(`engine/wsplang.py` or `wsp.py`) emits JSON, its keys are merged into the dict;
if it emits text, it goes in `output` bounded to 8000 characters keeping head and
tail, with `output_bytes` and `truncated`. On failure, `error` is a readable
line, with `returncode` and `stderr_tail` as detail.

Input paths are checked before launching the subprocess: a missing file
returns a clear error without consuming journal budget (before:
truncated traceback and a `read` charged even on failure). `budget_status`
reads `journal/journal.jsonl` directly: querying no longer consumes
budget (before, `wsp.py budget` journalised itself as a `read`).

## Tools (27)

Weight inspection (via `wsp.py`, consume `read` budget):
`wsp_info`, `wsp_tensors`, `wsp_stats`, `wsp_rows`, `wsp_delta`, `wsp_diff`,
`wsp_sha`. Without `gguf`, they use
`hf_cache/mimo-gguf/MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf`; if it is not on the
machine, a clear error asking for an explicit `gguf=`.

Model review (in the server, no budget):
- `model_summary(path)` — safetensors (file, HF directory or index
  with shards) or GGUF: tensors, parameters, dtypes, config, norms by
  layer and component, and measured patterns (byte-identical tensors,
  uniform norms, norm growth with depth, top maxabs).
- `model_diff(a, b)` — two safetensors tensor by tensor: which ones change,
  changed entries, relative norm of the delta and maxabs.

  They were born on 2026-12-21 because the real models on the machine
  (Qwen2.5-0.5B, its perturbed copy, nanowsp3) are safetensors and the
  `wsp_*` tools only read GGUF: `wsp_info` on safetensors
  returned the `wsp.py` traceback. Now `wsp_*` checks the GGUF
  magic before launching the subprocess and returns a clean error with the
  hint toward `model_summary`, without consuming budget.

Budget: `budget_status` (free, see above).

`.wspl` programs (via `engine/wsplang.py`):
- `check_program(program_path, model="")` — validates without running; `valid`.
- `validate_syntax(text, model="")` — the same from text, without a file;
  returns `valid` and `errors` (list).
- `compile_program(program_path, model="", out="")` — JSON plan.
- `dry_run(program_path, model="")`, `run_program(program_path, model="", out="")`.
- `list_programs()` — 90 in `programs/`, 1 in `retos/wsplang/`, and
  `_manifests` with the 26 from `challenges/wsplang/` (before they were looked up in
  `retos/wsplang/` and always came out 0).
- `get_program_source(name)` — by name, confined to the program
  directories (no path traversal).
- `get_manifest(program_name)` — manifest from `challenges/wsplang/`.
- `get_spec(section="", full=False, doc="")` — with no arguments it returns
  the index of `WSP-LANG.md` (~206 KB) in ~0,8 KB and a summary of the
  0.7 spec; `section="2"` searches in `WSP-LANG.md`, `section="9.114"`
  automatically finds the round note in
  `docs/wsplang_0.7_spec.md` (before it did not find it: it only indexed
  `WSP-LANG.md`), `doc="0.7"` forces the 0.7 spec and its index of §9.N
  notes, `doc="wsp-lang"` forces the main document and `full=True`
  returns the chosen document in full. If the section does not exist, the
  error is bounded (total, last sections and, for a `9.N` note
  not yet written, the last note that does exist), without dumping
  the whole index; the hints name the last existing note,
  not a fixed one.
- `server_info()` — diagnostics: root, directories, default GGUF, counts.

Round work (read-only, no budget):
- `round_status()` — last §9.N note of the 0.7 spec, next section and
  last round test in `tests/`, round of the last note,
  next round and whether note and test match (`consistent`), so as not to
  guess the next number or leave a round half done.
- `validate_plan(text, kind="round"|"lateral", profile="", base_note="")` — checks that a round
  PLAN declares a gate,
  controls, a base that reproduces, an honest verdict, MCP use,
  no commit or push, exclusion of `nanowsp_key`, prior smoke test,
  risks, full suite, clean ruff, dated note in the 0.7 spec,
  entry in `WSP-LANG.md`, remote HEAD verified at the start and
  at the close, new tests, clean `git diff --check`, fresh
  arm, 4096 byte budget, level 5, long drift,
  inverted, the gate of 77, inheritance, level 4, class x
  side, changing law, twice, old drift, berries,
  base107, law born inverted, gradient only,
  counted dose, no new op and no new bytes,
  previous classes intact and the numeric
  gate thresholds (survival ≥ 90 %,
  meals ≥ 60, hurts ≤ 10), the protocol
  (60 seeds, 1000 heartbeats per world) and the
  level 4 ≥ 100 and level 5 ≥ 90 thresholds,
  no new bytes separately, the
  bytes ≤ 4096 threshold, the valor200 of the inheritance and
  its comidas200 and dolores200 guards,
  the protocol epsilon, the 0,02 epsilon of
  heir and fresh separately, mixed
  training, the fitness of the inverted
  over gradient only, inversion at 500, the gate unmoved,
  declared before measuring, full attributions,
  the demo checkpoint, the switched-off parameter,
  identical bytes, training the same as the base,
  counted signs and fresh in berries,
  dose counted in heartbeats, remote HEAD
  at the start and at the close, the whole old gate
  as non-regression, the 7080-test demo,
  variants only in evaluation, the
  whole smoke candidate and the unrelated file
  that is not touched, and in side-experiment mode
  numeric threshold, arms and retained/OOD
  (round 185: a hollow plan of keywords alone
  no longer validates), and constant, checkpoint and
  secondary metric (round 186: the JEPA side experiments
  declared them and they were not checked)
  of the changing law and changes 333 and 666
  of the one that changes twice, and the
  350-650 and 400-600 ranges of the long and old drifts,
  the mixed training sequence
  2/berries/3/berries/4/5 and the byte heir,
  nothing queued with the chain choosing, the
  prior smoke test of 20 seeds without a measured gate,
  the preserved history, no inert class,
  frozen does not enter and nothing new travels in the
  bytes,
  each one separately (round 156: saying "spec" or "ruff" alone is no longer
  enough; round 157: nor "controls" or "base" alone, the three
  controls and the figure-by-figure reproduction are required one by one;
  round 158: remote HEAD, new tests and diff --check, which the
  plan declared and were not checked; round 159: fresh and 4096
  bytes, for the same reason; round 160: level 5, long
  drift, inverted and the gate of 77, ditto; round 161:
  inheritance, level 4, class x side, changing law, twice
  and old drift, ditto; round 162: berries, base107
  and law born inverted, ditto; round 163: gradient
  only, counted dose, no new op and previous classes
  intact, ditto; round 164: the numeric thresholds
  survival ≥ 90 %, meals ≥ 60 and hurts ≤ 10,
  which the gate always declares and only whether
  the gate was declared was checked, not with which numbers;
  round 165: the 60-seed and 1000-heartbeats-per-world
  protocol and the level 4 ≥ 100 threshold, ditto;
  round 167: level 5 ≥ 90 and no new bytes
  separately, ditto; round 168: bytes ≤ 4096 and
  valor200, which saying "4096" or "inheritance"
  alone did not declare; round 169: comidas200 and
  dolores200 guards, ditto; round 170:
  protocol epsilon and fitness of the inverted
  over gradient only, ditto; the whitespace is
  normalised before searching, so that a phrase split
  across two lines of the plan still counts); it says what is missing.
  With `kind="lateral"` it requires only the common core of a
  side-experiment plan (gate, controls with shuffled control, byte
  budget, risks, declared stop, verdict, MCP, no
  commit or push, nothing queued and without touching the chain) and
  not the chain gate clauses (round 166:
  five side experiments in a row came out invalid with dozens of
  missing chain checks on complete side-experiment
  plans).

Editing and evaluation: `apply_edit(gguf, program, out="")`,
`serve_model(gguf, port, ..., stop=False)`,
`eval_alias(alias, port=8950, n=10, offset=0)` (consumes `fwd` only if it
evaluates: with no endpoint it returns `ok: false` and does not journalise),
`compare_runs(run_a, run_b)` (accepts stem, file or `rig_runs/x.json` path;
old rig runs in dict form without `results` give a readable error, not KeyError),
`list_rig_runs()`.

## Manual use

```bash
python3 engine/wsplang_mcp_server.py   # stdio JSON-RPC; opencode launches it
python -m pytest tests/test_wsplang_mcp_server.py -q
```

- Side-experiment profiles (1.0 closure, proposal 2026-12-26):
  `profile` opt-in combinable by commas (`externo`, `formula`,
  `entrenamiento`, `comparacion`, `edicion`) adds mandatory checks
  according to the type of side experiment; an unknown profile or one with
  `kind="round"` is a clean error. Without a profile the side-experiment verdict
  is the usual one (17/17) plus universal `warnings` that do not
  invalidate. `base_note="9.N"` warns `base_note_stale` without
  invalidating if it fell behind the last note. `wsp_stats`/
  `wsp_rows`/`wsp_delta` require an exact name: a glob (`*`,
  `blk.*`) returns a clean error with a hint without launching a subprocess
  (`wsp_tensors` lists names, `wsp_diff` accepts `*`).

## Known limits (measured 2026-12-20)

Fixed in the second pass of the MCP side experiment, reproduced beforehand over
stdio and pinned down with a test:

- `retos/wsplang/example.wspl` was 0.1 syntax and `check_program`
  rejected it with 6 "ignored line". Now it is a minimal 1.0.0 example:
  `check_program` and `compile_program` return ok. Running it
  (`--run`/`dry_run`) still needs the model GGUF.
- `wsp.py stats` crashed with `IndexError` on 1D tensors
  (`direction.0`); now it prints the whole shape and gives the norms.
- `wsp.py vs` crashed with `KeyError: 0` comparing old rig runs in
  dict form (`b0-orig-code-code`); now a readable non-comparable-format error,
  and the current dict+`results` format does compare.
- `wsp.py eval` exited with code 0 even if the endpoint rejected the
  connection; the probe exits non-zero if any prompt errors and `eval` does not
  journalise the `fwd` that evaluated nothing.

