# WSPLang 1.0.0

**Parser, compiler and runtime for programming the weight space.** Implementation: `engine/wsplang.py`
(`__version__ = "1.0.0"`; CLI `python -m engine.wsplang <program.wspl> [--check | --run]`).

**Canonical spec: [`docs/wsplang_specification.md`](docs/wsplang_specification.md)**, with the table of ops that the runtime
accepts and a test that compares it with the engine (`tests/test_wsplang_spec.py`: version, each op with its type, and no
documented `step` that the runtime rejects). This file summarizes and points there. Scientific foundation of what is done
with the runtime: [`FOUNDATIONS.md`](FOUNDATIONS.md).

The engine incorporates three verified operations for NanoGPT: `repair_columns`, `compose_verified` and `compile_parity`. [Usage, formats, results and reproduction](docs/verified_edits.md).

## 1. Model and program

M = (A, W, t): architecture, weights, intention. Program P = (o1..on): W' = P(W).
The program describes the experimental intention; the runtime resolves paths, validates, authorizes writes and executes
with a manifest. The original checkpoint is immutable (write guard: the source model is never overwritten).

## 2. Syntax (two forms, both real)

A) metadata + steps with arguments (the production one):
```
experiment transplant_jackrong_math:
steps:
    step delta_to_lora base=hf_cache/qwen35-9b-hf model=hf_cache/dp_keep_dsv4_distill rank=16 out=hf_cache/close_lora/demo_jack_r16 gguf=hf_cache/close_lora/demo_jack_r16.gguf
```
B) style E (semantic primitives, see the spec): inspect / observe / compare / hypothesize / localize / intervene /
evaluate / confirm / record / select_candidate, resolved by the runtime.

## 3. Checks (2026-11-10, repeatable)

1. `--check` on a real program (`programs/taskvec_mult.wspl`, 4 steps): `[PASS]` syntax, budgets and
   safety boundaries.
2. Invented op (`step teleport_weights`): `[FAIL] step operation not allowed`.
3. Write op without safetensors `--model`: rejected (GGUFs are edited with `wsp.py`).
4. Ops without an executor: `distributed_memit` was listed as implemented with no code to execute it; in HEAD a program
   with it validated and was "skipped" silently. Removed from the lists and from the spec; the validator rejects it
   (`tests/test_wsplang_phantom_ops.py`). `leace_erase` and `surprise_fwp` are declared STUBs (`STUB_OPS`): they return
   `stub_result`, with no causal claim.
5. Runtime tests: `tests/test_wsplang*.py`, 356 passing and 1 skipped (357 collected, 112 subtests;
   pytest 2026-12-10, 308 s under load, venv with torch CPU 2.15.0, transformers 5.27.0, safetensors, gguf and mcp; the skipped one is the JEPA test
   that requires `models/nanowsp/model.safetensors`, local and gitignored). The new tests from round 5
   (`tests/test_wsplang_check_matrix.py`: the `--check` matrix lists all programs and their counts
   add up; `tests/test_wsplang_spec.py`: the plan example in spec §9 is the real output of
   `plan_run()`) are the 191st-193rd; those from round 7
   (`tests/test_wsplang_regenerate_matrix.py`: the script regenerates the matrix with 94 programs, 69 PASS,
   25 FAIL, and the reason counts 14 artifact / 8 `--model`; updated in round 12, which removed
   class D, in round 21, which adds `delta=` to the keys the validator checks, and in
   round 25, which adds `provenance=` from `bench_run`: 62 PASS, 32 FAIL, 21 artifact, and in
   round 26, which adds `control_vector=` and `lora=` from `bench_run`: 58 PASS, 36 FAIL, 25 artifact) are the 194th-196th; those from round 9
   (`tests/test_wsplang_singleton_fails.py`: `probe_columns` and `bench_compare` are implemented, the
   5 inputs of `quant_compare` are the `out=` of the `quant_rank_*`, the qwen35 `direction=` exists in
   the repo, and the matrix explains the two singleton FAILs) are the 197th-202nd; those from round 10
   (`tests/test_wsplang_artefact_fails.py`: the 16 FAILs due to a nonexistent artifact classified — `out=`
   of another program, `out=` of a repo script, external, or non-portable Windows path (class D, removed
   in round 12: 14 remain; round 25 adds the 7 `provenance=` from `bench_run`: 21 remain; the
   round 26 adds the 4 `control_vector=`/`lora=` from `bench_run`: 25 remain) — and the matrix explains each one) are the 203rd-214th; the one from round 11
   (`tests/test_wsplang_artefact_fails.py`: `bench_band9b_apply` passes `--check` with the 5 imported ones
   versioned in the repo) is the 215th; those from round 12 (`tests/test_wsplang_artefact_fails.py` and
   `tests/test_wsplang_regenerate_matrix.py`: no step of any program uses an absolute Windows
   path, the two programs of the old class D omit `base=` and pass `--check` with the runtime's default
   paths) add no new tests: the count stays at 214 passing and 1 skipped;
   those from round 13 (`tests/test_wsplang_model_fails.py`: the 8 `--model` FAILs audited one
   by one — 5 pass `--check` with `--model` pointing to an empty directory in a clean checkout (round 20
   removes `transfer_mimo_to_tinyllama` from there, which passed due to a validator bug); the sixth,
   `nanowsp_architecture`, only where the key `data/nanowsp_key.npz` exists — deterministic, but
   pending versioning since round 13, not versioned as the matrix claimed until
   round 17 —, `test_memit_experiment` blocked by the gitignored `.safetensors` baseline,
   and the qwen35 e2e `model=` that prevails over the CLI) are the 216th-223rd; the
   count ends at 222 passing and 1 skipped. Those from round 14
   (`tests/test_wsplang_canonical.py` and `tests/test_wsplang_artefact_fails.py`: the example spec
   `spec_example.json` versioned — canonical 02 passes `--check` — and `skill2.py calib` deterministic
   but not versioned because `skill2_compile` would still fail due to the scaled vector) are the
   224th-225th; the count ends at 224 passing and 1 skipped. Those from round 15
   (`tests/test_wsplang_canonical.py`: the 01 gate pinned down — an empty file at
   `hf_cache/cc/cc_v2.gguf` already gives `[PASS]`, Steps: 1, and the GGUF model and base do not substitute
   for the vector) are the 226th-227th; the count ends at 226 passing and 1 skipped. In an interpreter without torch the `--dry-run`/`--run` ones are skipped instead of failing (see "Canonical reproducibility"). Those from round 16
   (`tests/test_wsplang_full_suite.py`: `transformers` importable and version >= 5,
   the precondition that blocked running the whole suite — `requirements.txt` already
   asked for `transformers>=5.0` but the venv did not have it) are the 228th; the count
   ends at 227 passing and 1 skipped. Those from round 17
   (`tests/test_wsplang_model_fails.py`: audit of the matrix's accuracy —
   the key `data/nanowsp_key.npz` was NOT versioned despite the matrix,
   its template and the header of `nanowsp_architecture` claiming so, so in a
   clean checkout only 5 of the 9 pass `--check` with `--model` (round 20
   removes `transfer_mimo_to_tinyllama` from there, which passed due to a
   validator bug); the header count of this item and an obsolete phrase about
   "215 collected tests" were also corrected) are the 229th-230th; the count ends at 229
   passing and 1 skipped. Those from round 18
   (`tests/test_wsplang_model_fails.py`: the baseline of `test_memit_experiment`
   IS producible in a clean checkout and deterministic — `create_nanowsp.wspl
   --run` writes `model.safetensors`, SHA-256 `0f1a2e57…`, and copying it to
   `model_baseline.safetensors` leaves `--check --model` at PASS, Steps: 3; the
   row stays at FAIL because nothing runs the producer before `--check` and the
   `.safetensors` cannot be versioned) are the 231st; the count ends at
   230 passing and 1 skipped. Those from round 19
   (`tests/test_wsplang_model_fails.py`: the manifest
   `create_nanowsp_from_scratch.manifest.json` regenerated — it was obsolete
   since 0.4.0 with 17 steps counting the `budgets` lines, and now it is
   1.0.0 with 12 steps and matches a fresh `--run` except for `ts`, times
   and the absolute checkout path, stored relative; incidentally, `--dry-run`
   of the program requires the model on disk, so it fails in a clean checkout
   until `--run` is run first) are the 232nd; the count ends at 231
   passing and 1 skipped. Those from round 20
   (`tests/test_wsplang_model_fails.py`: the validator did not check the
   `rosetta=` key of `cross_project` — `--check --model` gave PASS on empty
   even if `data/rosetta_mimo_to_tinyllama.npz` was missing, gitignored and only
   producible by `rig/cross_model_transfer.py` with the two real models;
   adding `rosetta` to the artifact keys of `check_feasibility` makes it
   FAIL with 1 error naming it, and with a minimal rosetta the
   `--dry-run` simulates ok; the stored manifest of the transfer remains
   at 0.6.0 with 5 steps and cannot be regenerated without the rosetta) are the
   233rd-236th; the count ends at 235 passing and 1 skipped. Those from round 21
   (`tests/test_wsplang_feasibility_keys.py`: `rosetta_align` `source=`/`target=`,
   `key=` and `delta=` were not in the artifact keys of `check_feasibility` —
   a test program with the anchors absent gave PASS with `--model` and
   `ternary_cc9b.wspl` passed with its nonexistent `delta=` even in the main
   checkout; now the four keys are checked, the matrix moves to 69 PASS /
   25 FAIL with 14 artifact, and the model keys remain unchecked by
   design) are the 237th-243rd; the count ends at 242 passing and 1 skipped. Those from round 22
   (`tests/test_wsplang_subspace_feasibility.py`: `subspace_transfer` — its `source=` is a model
   directory and its `basis=`/`norm_like=` are `sig:`/`shared:`/`random` specs, invisible to the generic
   key loop; the H4 probes gave PASS with `--model` with the source model and signatures absent,
   while `--dry-run` failed loading the source; the special case in `check_feasibility` checks
   the source directory and the files after `sig:`/`shared:`, and rejects unknown specs — the matrix does not
   move, 69 PASS / 25 FAIL, because no program in `programs/` uses the op) are the 244th-249th;
   the count ends at 248 passing and 1 skipped. Those from round 25
   (`tests/test_wsplang_sweep_keys.py`: systematic sweep of the 109 `key=value` keys used in the
   steps of `programs/` and `lab/probes/` against `file_keys` plus the special cases — five holes
   demonstrated in a clean isolated copy and fixed with special cases in `check_feasibility`:
   `bench_table` `add=`/`add_compare=` (the record reads them in `--run`), `bench_run` `suite=` (the
   nonexistent suite fails in `--dry-run`) and `provenance=` (the manifest is read at the end of `--run`),
   `compile_control_vector` `placebo=` (the placebo GGUF is read in `--run`, like `vector=`) and
   `uncompile_knowledge`/`apply_knowledge_delta` `delta=` (the bundle is a directory with
   `knowledge_deltas.json`, invisible to the generic loop); the seven programs that passed
   `--check` with an absent `provenance=` now FAIL, and the matrix moves to 62 PASS / 32 FAIL with 21
   artifact; the rest of the keys remain documented key by key in the report: covered, special
   cases, outputs, model by design or reviewed with no hole) are the 250th-262nd, and the one from the
   same round in `tests/test_wsplang_artefact_fails.py` (the 7 `provenance=` manifests classified
   — A: those of `quant_build` and `cc_compile_v2`; C: those of `wsp.py` in `servidos/` — and the matrix
   explains the 21) is the 263rd; the count ends at 262 passing and 1 skipped. Those from round 26
   (`tests/test_wsplang_bench_run_keys.py`: `control_vector=`/`lora=` of `bench_run` were not in
   the artifact keys of `check_feasibility` — the round 15 rationale did not hold for
   `control_vector=` in the llm-logits class, where `run_dist_shift` hands it to llama-perplexity
   as `--control-vector-scaled` and the binary opens it, and in the server class both name
   files that the server had to load at startup; four programs passed `--check` with
   those files absent and now FAIL naming them, and the matrix moves to 58 PASS / 36 FAIL with 25
   artifact; the `lora=` of `compile_control_vector` is a flag (`0`/`1`), not a path, and the
   suffix filter leaves it out, and the model keys remain unchecked by design) are
   the 264th-271st, and the one from the same round in `tests/test_wsplang_artefact_fails.py` (the 4
   `control_vector=`/`lora=` files classified — A: the `cc_v2.gguf` vector, `out=` of
   `cc_vector_v2`; C: the LoRA adapter, external — and the matrix explains the 25) is the 272nd; the
   count ends at 271 passing and 1 skipped. Those from round 27
   (`tests/test_wsplang_model_fails.py`: audit of the 26 manifests stored in
   `challenges/wsplang/` — 25 obsolete due to the round 3 bug, which counted the
   `budgets` lines as steps, and due to versions 0.2.0-0.7.0; only 3 regenerable in a clean checkout:
   `build_karpathy_nanogpt` (0.7.0/7 steps → 1.0.0/3 steps, `--run` rc 0, manifest
   deterministic except for clock and path) and `test_memit_imprint` (0.6.0/7 → 1.0.0/3, with the chain
   `create_nanowsp --run` + copy to `model_baseline.safetensors` + `--run --model` + `--out`,
   because 1.0.0 no longer overwrites the input model in place), both pinned down with tests that
   compare against a fresh execution with tolerance 1e-5 / 1e-3 due to the numerical noise of the
   spectral floats; `create_nanowsp2` is not regenerable (deterministic but rc 1: step 7
   exceeds `max_delta_norm=100.0` with 170.734, as its own header warns, and the stored
   manifest that says 13/13 ok is not reproduced; round 28 found the root cause: the manifest
   is from 2026-11-04, when `imprint_association` applied no budget, and the unified
   write guard arrived the next day with commit `07f01a9` — the program, the model and the
   imprint mathematics did not change: the `delta_frobenius` of steps 2-6 match the
   stored manifest to 1e-6 relative and the model is bit-identical between executions, and the
   `max |delta|` grows ~x3,5 per imprint because each one writes into the same MLP matrix of
   layer 2 and the MEMIT residual scales with ||W0||), and the other 22 need the MiMo model, the
   llama server, `sig_*.pt` artifacts, the HF download or CUDA, demonstrated with `--run` in
   an isolated copy) are the 273rd-274th; the count ends at 273 passing and 1 skipped. The one from
   round 28 (`tests/test_wsplang_model_fails.py`: the non-reproducibility of `create_nanowsp2`
   pinned down with a test — `--run` in an isolated copy gives rc 1 with step 7 in error due to the write guard
   and the remaining 6 skipped, the resulting model is SHA `5d733d4a…` and the `delta_frobenius`
   of steps 2-6 match the 0.5.0 manifest to 1e-6; neither the program nor its budget
   is touched — the variant `create_nanowsp2_batch.wspl` already exists to fit the budget —
   nor is the stored manifest overwritten with a failed execution) is the 275th; the count
   ends at 274 passing and 1 skipped (275 collected), suite time 171 s → 297 s (machine load;
   times vary between rounds). Round 29 re-verified the figures of the
   `TinyLlama-WSP-v1` dossier (`docs/tinyllama_upgrade.md`) against the repo reports and scripts in
   an isolated copy: the figures hold up arithmetically — factual 14/20 → 18/20 (70% → 90%),
   PPL 18,3117 → 18,3569 (×1,0025), Δmargin 7,8261, t = 6,624, placebo 10/14 and 0,0% false on
   unknowns — and the Qwen-v2 and R1-8B rows of the dossier match their reports, but the
   promotion does NOT hold up under the current admission rule: the stored report records
   `nullspace_verdict: "NOT_SUPPORTED"` (the margin over placebo is 1,0 − 0,7143 = 0,2857, below
   the 0,50 required by `promotion_guard.unseen_margin_ge_50pp`), the veto was added on
   2026-12-04 (`a4500f9`) and the dossier was written that same day afterwards, without mentioning it; with
   the current code, re-running the pipeline would not promote stage 1. In a clean checkout nothing can be
   re-run end to end: the base model is missing (HF download, ~2,2 GB), the
   WikiText-2 text (gitignored but documented with URL and SHA in `data/bench/README.md`) and the
   promoted model (author's Windows path, not downloadable). The correction is only documentary
   — a dated note in the dossier that preserves the historical verdict and the figures — pinned down with 4
   new tests in `tests/test_tinyllama_upgrade_admission.py` (`TestSavedV1ReportAdmission`,
   11/11 in that file with 56 subtests); the count of `tests/test_wsplang*.py` ends at 274
   passing and 1 skipped (275 collected, 110 subtests). Round 30 verified in the same way
   the claims of TinyLlama v2/v3, which the dossier does not mention: the compilation verdict
   of v2 is `SUPPORTED` with the 8 gates at `True` and margin 0,85 over the placebo (17/20 against
   0/20), so its promotion is consistent with the current rule in substance — unlike
   v1 — although the v2 pipeline never calls `stage1_compiler_supported` and the stored report
   does not record the base arm of the compilation step (the margin against max(base, placebo) is only
   attested by the verdict); the 99/200 → 152/200 row of the README is recomputed exactly from the
   200 per-item rows of `eval_200q_report.json` (McNemar 3,11e-10, 64 wins / 11 losses),
   and the cross-family rows add up (Qwen2.5-0.5B 91 → 142, not promoted; SmolLM2-1.7B 130 → 168,
   promoted). Three honest findings: the stored v2 report was not written by the current v2
   script (different keys, divergence from commit `e80c6bf` itself), the stored prompts
   of the 200q are truncated to 160 characters (the questions of blocks 2 and 3 cannot be identified
   from the JSON), and the README line "Area E (130 probes)" was actually the sum A+B+C+E
   (61/59/118), corrected in the README. Nothing re-runnable in a clean checkout (base and promoted models
   on the author's Windows paths, not downloaded). 14 new tests in
   `tests/test_tinyllama_upgrade_admission.py` (`TestSavedV2V3ReportAdmission`, 25/25 in that
   file with 56 subtests); the count of `tests/test_wsplang*.py` ends at 274 passing and 1
   skipped (275 collected, 110 subtests). Round 31 audited the admission path in the code,
   not in the reports: the verdict function is `compile_knowledge_hf`
   (`engine/nullspace_write.py`, `SUPPORTED` if all gates pass; the margin gate has existed
   since `df24f58`, 2026-12-02) and the guard `promotion_guard.stage1_compiler_supported`
   (`a4500f9`, 2026-12-04) is only wired up in the v1 pipeline — v2, v3 and cross-family never
   call it, and v3 does not even run `compile_knowledge`. The full report that the guard
   takes as input is not stored anywhere (each pipeline writes it in a
   temporary directory and deletes it), so no stored verdict can be passed through the guard as is:
   the four stored sub-reports are rejected by it on shape; reconstructed from the stored
   figures, v2 passes only if the unrecorded base arm stays ≤ 0,35, and SmolLM2 only if
   it stays ≤ 0,50; Qwen's `NOT_SUPPORTED` vetoes any reconstruction. The clearest
   case is v1: the report stores `passed_gate: true` and
   `promoted_stages: ["stage1_nullspace_compile_knowledge"]` alongside
   `nullspace_verdict: "NOT_SUPPORTED"` — the pre-veto pipeline promoted stage 1 on
   external scores despite the compiler veto. The stored stage 2 of v2 also carries the
   compiler gates dict plus `layers` and `perplexity_rel_drift`, which the committed script
   never writes there. A real bug, fixed: the `cold_reload_exact` gate of v2 mapped an absent cold
   diff (`None`) to 0.0 and passed — the opposite of the guard, which fails closed — fixed
   with the `_cold_reload_exact` helper, without changing any behavior with float values. The
   guard is also strictly stronger than the compiler verdict in a sense that
   no pipeline checks: the compiler can return `SUPPORTED` with fewer than eight gates
   (margin, PPL and cold are conditional, and cold is `True` by default if it was never measured),
   while the guard requires all eight plus a measured cold diff. 8 new tests in
   `tests/test_tinyllama_upgrade_admission.py` (`TestAdmissionPathAudit`, 33/33 in that file
   with 56 subtests); the count of `tests/test_wsplang*.py` ends at 274 passing and 1 skipped
   (275 collected, 110 subtests). Round 32 makes future promotions reproducible: v2 and
   cross-family now call `promotion_guard.stage1_compiler_supported` on the full
   in-memory report and add its result (`ck_guard_supported`) to their promotion gates,
   alongside the compiler verdict gate (v2); the three pipelines with `compile_knowledge`
   (v1, v2, cross-family) preserve the full report alongside the summary
   (`upgrade_v1_compile_knowledge_report.json`, `upgrade_v2_compile_knowledge_report.json`,
   `cross_family_<tag>_compile_knowledge_report.json`, via the new helper
   `promotion_guard.preserve_compile_knowledge_report`) before deleting the compiler
   directory, and record the file name and the guard result in the summary; v1
   also records the guard verdict separately from the combined `passed_gate`. v3 does not
   change and has no guard to call: it never runs `compile_knowledge`, so its promotion
   still rests only on its own 9 gates, with the inherited CK admission decided at
   v2 time — now re-checkable from the preserved v2 report. It only affects
   future executions: the historical reports are not touched and still do not pass the guard on
   shape. 6 new tests in `tests/test_tinyllama_upgrade_admission.py`
   (`TestReproduciblePromotionAdmission`, 39/39 in that file with 56 subtests); the count
   of `tests/test_wsplang*.py` ends at 274 passing and 1 skipped (275 collected, 110 subtests).
   Round 34 re-audited the 36 FAILs of the matrix in a clean isolated copy on `d51b3ab`:
   the documented classification (25 artifact / 8 `--model` / 1 `probe_columns` / 1
   `bench_compare` / 1 `poke`) remains exact — the fresh sweep gives 58 PASS / 36 FAIL with rows
   byte-identical to the document except for its header (which said verified on `d1d334d`,
   2026-12-09), the 31 documented artifacts remain absent in a clean checkout, and the
   `--model` audit repeats round 24 in detail (5 pass with `--model` pointing to an empty directory;
   `nanowsp_architecture` fails with 4 errors naming the key,
   `test_memit_experiment` with 1 naming the baseline, `transfer_mimo_to_tinyllama` with 1
   naming the rosetta, `qwen35_08b_wsplang_094_e2e` with 3). No FAIL changed its reason
   nor became producible in a clean checkout: since round 24 no program and no producer has changed
   (only rounds 25-26 touched `check_feasibility`, and 27-32 only
   manifests, TinyLlama pipelines, docs and tests). The only correction is the matrix header,
   regenerated on `d51b3ab`, and 1 new test in `tests/test_wsplang_check_matrix.py`
   that pins down the full 25/8/1/1/1 partition with the regenerator's own `classify()`; the
   count of `tests/test_wsplang*.py` ends at 275 passing and 1 skipped (276 collected,
   110 subtests). Round 35 audited the two declared stub ops: `leace_erase` already computes
   the exact LEACE when `covariance=`/`cov=` is passed, and without it uses Σ=I (exact zero
   leakage, optimal only under isotropic features; the weight-Gram proxy lives in
   `nanowsp2_runtime.leace_erase_concept`, not in the op); the hole was that a passed but
   absent covariance file was silently ignored in `--check` (the key was not
   in `file_keys`, same class as rounds 20-21/25-26) and in `--run` (output byte-identical
   to the execution without covariance) — now it fails in `--check` and errors in `--run`
   naming the file. `surprise_fwp` remains only a lexical repetition
   heuristic: without a model there is no neural surprisal to compute, the spec does not define the
   metric nor the threshold units (threshold ≥ 1.0 is pinned to 0,5; `metric=` is recorded
   but does not change the triggering) and there is no live inference loop to hook an
   overlay onto (`fwp_overlay` only exports a `.npz` artifact); its behavior is
   pinned down with tests, not reimplemented on undefined semantics. 7 new tests in
   `tests/test_wsplang_stub_ops.py`; the count of `tests/test_wsplang*.py` ends at 282
   passing and 1 skipped (283 collected, 110 subtests). Round 36 audited `jepa_steer`
   (experimental op, not stub) in the same way: its `covariance=` was already covered in
   `--check` by round 35, but the op silently ignored an absent file in
   `--run`, and the undocumented alias `bg_cov=` was not covered anywhere
   (`--check` passed and `--run` executed the fallback without covariance, output byte-identical
   to the execution without covariance, SHA `925de497…` in both, demonstrated in an isolated copy
   on `d9d2487`; with real covariance the output does differ, max |ΔW| = 0,0108). Closed
   with the same minimal pattern: `bg_cov` in `file_keys` and an explicit error in the op
   naming the file if the passed one does not exist; the fallback without covariance does not change.
   4 new tests in `tests/test_wsplang_jepa_steer_cov.py`; the count of
   `tests/test_wsplang*.py` ends at 286 passing and 1 skipped (287 collected,
   110 subtests). Round 37 did the systematic sweep of all ops that
   accept optional files: three silences in `--run` with a hole in
   `--check` (`audit` `u_path=` omitted the directional energy with a result
   byte-identical to that without a vector; `permute_align` `target_reference=`/`ref=`
   aligned W with itself, gain 0,0, with an absent file or with an unsupported
   format; `assert_behavioral_drift` `corpus=`/`anchor_corpus=` measured the
   fallback Alice text, same PPL as the execution without corpus, and the
   manifest recorded `corpus_evaluated=<absent name>`) and nine holes
   only in `--check` with `--run` already noisy (`decoupled_delta`
   `erase_vector=`/`erase_key=`/`write_key=`/`write_value=`,
   `export_control_vector` `in=`, `project_out` `u_path=`, `jepa_steer`
   `target_latent=` and `activations=`/`probe_activations=`,
   `evaluate_candidate` `rank_report=`/`previous_gate=`,
   `materialize_knowledge` `delta=`). Closed with the same minimal pattern:
   15 keys in `file_keys`, `materialize_knowledge` in the delta bundle
   special case, and an explicit error in the three silent ops naming the
   file; the fallbacks without a file do not change. 13 new tests in
   `tests/test_wsplang_file_keys_sweep.py`, including the sweep table that
   pins down that each optional file key fails in `--check` naming the
   file; the count of `tests/test_wsplang*.py` ends at 299 passing and
   1 skipped (300 collected, 110 subtests). Round 38 closed the two
   declared residues of round 37: `spectral_audit` asked for
   `assert_gap=`/`assert_davis_kahan=` without ever evaluating them when there was no
   intervention vector (with a real vector they are evaluated: gap 0,0353,
   bound 0,0367, Davis-Kahan 1,0388 in the fixture W [64, 128]; the GGUF branch
   never evaluated them either) — now they fail in `--check` and error in
   `--run` naming the file, and in GGUF they raise `NotImplementedError`
   when requested; the suffix filter, which let absent files without a suffix through in `--check`
   even though `--run` already failed loudly, is
   closed with a table of (op, key) pairs verified op by op, and the
   positional file arguments (`rosetta_align`, `cross_project`,
   `export_control_vector`, `leace_erase`,
   `assert_orthogonal_preservation`, `compare`/`evaluate`) are checked
   in `--check` respecting each op's runtime precedence. Two
   corrections to the previous note: `compare_evaluate` is not a step
   name (the steps are `compare`/`evaluate`) and `rosetta_align`/
   `cross_project` fail in validation before loading anything. 17 new tests
   in `tests/test_wsplang_round38_residues.py`, including the suffixless
   values table; the count of `tests/test_wsplang*.py` ends
   at 316 passing and 1 skipped (317 collected, 110 subtests). Round 39
   closed the last two file loads with `if <path>.exists():` in
   `engine/wsplang_ops.py`: `cov_imprint`/`memit_imprint` `file=` died in
   `torch.stack` with the opaque "stack expects a non-empty TensorList" without
   ever naming the file (even with `prompt=`/`target=` given, because
   the `elif` did not run), and `imprint_batch` `file=` fell back to the inline `pairs=`
   and ran to the end, byte-identical to the execution without a file
   (condition 1,5608, delta 7,7942 in all three cases; with a real `file=`
   `cov_imprint` gives `pairs_count` 2 and delta 1,5843). Now both ops
   raise `ValueError` naming the file when `file=` is passed and does not
   exist; the fallbacks without a file (`prompt`/`target` alone, `pairs=`
   alone) do not change, with the same numbers as before. The suffixless value is closed by the same round's accompaniment: the four
   (op, `file`) pairs — `cov_imprint`/`memit_imprint`/`imprint_batch`/
   `imprint_ternary` — enter the suffixless table of round 38, so
   `--check` fails the same with and without a suffix. Declared residue (not
   fixed): `quantize` `calib=` is only consumed with `imatrix=auto`;
   with a file `imatrix=` the manifest records `calib=<path>`
   with `calib_sha256=None`, an input that was never read. 7 new tests in
   `tests/test_wsplang_round39_imprint_file.py` and 3 in
   `tests/test_wsplang_round39_suffixless_file.py`; the count of
   `tests/test_wsplang*.py` ends at 326 passing and 1 skipped
   (327 collected, 110 subtests). Round 40 closed that residue:
   `calib=` with a file `imatrix=`, or without `imatrix=`, was silently
   ignored and the manifest recorded it anyway — even an absent
   `calib`, or a directory, returned ok — and `--check` passed
   the validated program, so it was the failure in the validated flow that
   round 39 asked for. Now `qo.quantize` raises `ValueError` naming
   the file when `calib=` is passed and `imatrix=` is not `auto`, and
   `--check` fails the program; `quantize` without `calib=` (the form in
   `programs/quant_build.wspl`) and with `imatrix=auto` do not change. 10
   new tests in `tests/test_wsplang_round40_quantize_calib.py` (6
   for `--run`, 4 for `--check`); the count of `tests/test_wsplang*.py`
   ends at 336 passing and 1 skipped (337 collected, 110 subtests). Round 41 built the missing covariance
   producer for the exact LEACE: the new op
   `activation_covariance` takes `activations=<file>` (sample-rows)
   and writes `out=<file>` with `covariance` as the first key, which
   `leace_erase` consumes directly as `covariance=`; by default
   Σ = (XᵀX)/n uncentered, as §2.1 of spec 0.5 defines, with
   optional `centered=true`. A program can now produce Σ and
   erase with it in two steps, and the produced Σ satisfies the LEACE condition PΣu = 0 (‖P_ΣΣu‖ ≈ 2·10⁻⁷ versus ‖P_IΣu‖ ≈ 0,96 with Σ = I),
   with leakage < 10⁻⁵ in both; the Frobenius distortion of W can be
   larger with the true Σ (12,3527 versus 11,3012), and so can the
   expected distortion (2,61 versus 2,19) — what the true Σ
   adds is decorrelation, not less distortion, and the optimality
   sentence of §2.1 is corrected in that sense. There is no
   activation extraction by forward pass of a real model: the
   activations are supplied as a file, as `jepa_steer` already does;
   `leace_erase` remains a declared stub. 10 new tests in
   `tests/test_wsplang_round41_activation_covariance.py`; the count
   of `tests/test_wsplang*.py` ends at 346 passing and 1 skipped
   (347 collected, 110 subtests).
   Round 42 (2026-12-10): the `discrete_edit` op brings the per-row bf16 discrete writer (roadmap gap 20)
   to the language — the CPU prototype already existed in `lab/probes/discrete_writer/` (exact threshold resolution +
   coupled greedy descent), measured Nov-18 on real weights; what was missing was invoking it from a program, with the
   file discipline of rounds 35–41 and measured readings. Main reference: Tree-Ising (Salloum and Ali,
   arXiv:2611.14210), same per-row decomposition and same alphabet (sign flips, exponent shifts, mantissa intact);
   the objective here is in weight space (reproducing a compiled dW, cos/α/noise), not behavioral as in Tree-Ising.
   Exponent shifts are bounded to a single step (±1: ×2 or ×½) — the exponent field dominates
   sensitivity to bit flips (Fault Robustness, Haripriya and Tudu, AdaptFM @ ICML 2026) — and the op reports `bit_flips`
   and `share_changed`. Measurements: real 9B compiled dW, dose 1, maximum cos 0,667 (layer 31), dose 5 maximum 0,693;
   real Exp 8 0,784/0,767; with the op on local fixtures: synthetic 9B regime cos 0,366 (dose 1, reachable
   4,04%), 0,606 (dose 5, 5%), 0,688 (dose 5, reachable); real Exp 8 edit on a calibrated base cos 0,677.
   **The cos ≥ 0,7 gate is NOT reached** with the threshold writer, so the GPU path is not unblocked by
   this op alone; the coupled objective with real X from a forward pass remains. The error-diffusion accumulator
   (Bonin, arXiv:2610.34566) remains as a future design, not implemented. 10 new tests in
   `tests/test_wsplang_round42_discrete_edit.py`; the count of `tests/test_wsplang*.py` ends at 356 passing and
   1 skipped (357 collected, 112 subtests).
   Round 43 (2026-12-10): the error-diffusion accumulator (Bonin, arXiv:2610.34566) as the third objective of
   `discrete_edit` (`objective=error_diffusion`, `steps=` default 8): the objective is delivered in equal installments
   to a per-entry residual buffer, a move fires when the accumulated demand exceeds half its size
   (threshold alignment rule, exact with a float64 buffer) and what was realized is subtracted from the buffer; at most one
   firing per entry and step; exponent shifts remain bounded to ±1 in total, so firing twice
   reaches the composite states -2w and -w/2, which the threshold cannot express. `frac=`/`lam=`/`activations=`
   do not apply to this mode and fail loudly, as `steps=` does with the other modes. Measurements (same fixtures as
   round 42): A dose 1 cos 0,366 → 0,372; A dose 5 cos 0,688 reachable → 0,701; B (real Exp 8 edit, synthetic
   base) dose 1 cos 0,684 → 0,720 — it crosses 0,7 in A dose 5 and in B dose 1, but in both cases with a synthetic
   base, so **the gate on real weights remains unreached** (without local 9B/0.8B weights; the recorded real
   reference remains at 0,667 maximum at dose 1 and 0,693 at dose 5) and the GPU path is not unblocked by this
   op alone; the coupled objective with real X remains. Cost: ~14–22% more bit flips at equal changed
   entries. 11 new tests in `tests/test_wsplang_round43_error_diffusion.py`; the count of
   `tests/test_wsplang*.py` ends at 367 passing and 1 skipped (368 collected, 112 subtests).
   Round 44 (2026-12-11): the live loop as the `surprisal_probe` op — per-token surprisal under a real model
   (one CPU forward pass): local SafeTensors `model=<directory>` (never downloaded by the op) + `tokens=<file>`
   of ids or `text=<file>` (tokenized with the model's own tokenizer, with no added specials), with
   `model_after=<directory>` for the before/after of an edit and optional `temperature=` (softmax(z/T), Parupudi et al.,
   arXiv:2606.01451) and `span=<start:end>`. Measured on a real model: Qwen2.5-0.5B (downloaded with curl,
   ~1 GB, outside the repo; `snapshot_download` is broken in this venv) over 21 tokens, mean 1,9405 nats (final span
   1,6475); after perturbing the layer-12 down_proj by 5%, mean 1,9315 nats, mean delta -0,0089 nats — the measure
   resolves a change of ~0,01 nats; at T=0,6 the mean rises to 2,2837 nats (sharpening punishes surprising tokens).
   `surprise_fwp` remains a declared stub: its spec defines no model, units or overlay, so it cannot be
   "implemented" with this op. 10 new tests in `tests/test_wsplang_round44_surprisal_probe.py`; the count of
   `tests/test_wsplang*.py` stands at 377 passing and 1 skipped (378 collected, 112 subtests).
   Round 45 (2026-12-11): the generating half of a WSP-Harness *pass* as op `generate_probe` — generating text
   under a real model (one forward per token on CPU) with explicit decoding (`max_new_tokens=`, `temperature=`
   with 0 = deterministic greedy, `top_p=`, `seed=`) and pass-budget accounting (JSON ledger `pass_record=`,
   512 generated / 1.024 read; the call that exceeds the budget is refused loudly without consuming; the count
   is only consumed after writing the artefact). The op also measures the per-token surprisal of what was generated (one
   extra forward at T=1,0, the same measure as `surprisal_probe`, with a consistency test between both ops), and
   `model_after=<directory>` generates the same prompt under the edited model and compares the two continuations.
   `surprisal_probe` accepts the same `pass_record=` and consumes one read per call. Measured on a real model:
   Qwen2.5-0.5B on CPU, prompt "The capital of France is" (5 tokens), greedy 16 tokens in 17,8 s: " Paris. It is the
   largest city in Europe and the second largest in the world", generated mean surprisal 0,7708 nats; with
   `model_after=` in a single call (15,6 s; the two models are loaded in sequence, one at a time) the same
   ×1,05 perturbation of layer 12 does not change the greedy continuation (identical) but moves its mean surprisal by
   +0,0017 nats; sampling T=0,7 top_p=0,9 seed=7: " Paris. It is the largest city in Europe. The population of Paris
   is about", generated mean 0,9267 nats. 13 new tests in `tests/test_wsplang_round45_generate_probe.py`; the
   count of `tests/test_wsplang*.py` stands at 390 passing and 1 skipped (391 collected, 114 subtests).
   Round 46 (2026-12-11): streaming Sigma via Welford, an improvement of the round-41 producer — the same op
   `activation_covariance` accepts `chunk_rows=` and/or `state=` and accumulates (n, mean, M2) chunk by chunk with the
   batch update of `LeaceFitter.update()` (EleutherAI concept-erasure; Reichel, arXiv:2605.00247),
   without retaining the whole (n, d) matrix and accumulable across files: the updated state is embedded in
   `out=` itself and the next call continues with `state=<previous out=>`. A single accumulator serves the
   two semantics (centred M2/n, uncentred M2/n + mean·meanᵀ, population divisor n as in round 41);
   without the new arguments the batch path remains intact. Measured equivalence: 5.000×64 fixture with
   mean shift 25, maximum absolute difference against batch 1,1·10⁻¹¹ uncentred and 1,7·10⁻¹⁴
   centred (chunk_rows 1/7/128/100.000), accumulation over 5 files 8,8·10⁻¹² / 1,6·10⁻¹⁴; memory over
   40.000×256: traced peak 133 MB (batch) versus 4,4 MB (chunk_rows=128), with `peak_rows_held` in the
   artefact. Real activations (layer-12 hidden states of Qwen2.5-0.5B, 361×896): 1,1·10⁻¹³ uncentred,
   6,4·10⁻¹² centred, identical traces and ‖PΣu‖ = 3,028·10⁻⁵ with the batch Sigma and with the streaming one.
   12 new tests in `tests/test_wsplang_round46_streaming_sigma.py`; the count of `tests/test_wsplang*.py`
   stands at 402 passing and 1 skipped (403 collected, 114 subtests).
   Round 47 (2026-12-11): direction editing inside a GGUF — `project_out`/`project_in` gain a GGUF
   backend (before: rejected in `--check` and `ok`/`unsupported_backend` without writing in `--run`), reusing
   `merge_deltas_gguf` (byte-by-byte copy, only the range of the named tensor is rewritten in its stored
   type; takanori-ishikawa `direction_edit.py` `verify_unchanged` pattern). Supported types
   F32/F16/BF16/Q8_0/Q6_K; any other fails loudly naming it. The realised error is measured by
   re-reading (cosine, norm ratio, maximum per-entry error, component residue) and what was untouched
   is verified byte-identical. Measured with real Qwen2.5-0.5B weights (`blk.12.ffn_down.weight` 896×4864,
   direction = dominant singular vector, α=1): F16 directional energy 4,90044 → 0,00020 (cosine
   0,999999); Q8_0 → 0,00682 (cosine 0,99906, relative error 0,043); Q6_K → 0,03636 (cosine 0,99197, relative
   error 0,127, component residue 0,0074). Perturbation probe, with no gain claimed. 21 new
   tests in `tests/test_wsplang_round47_gguf_direction_edit.py`; the count of `tests/test_wsplang*.py`
   stands at 423 passing and 1 skipped (424 collected, 114 subtests).
   Round 48 (2026-12-12): projection of a delta onto the null space (AlphaEdit, Fang et al.
   arXiv:2410.02355) — new op `nullspace_project`, a delta-file transformer in the
   precedent of `discrete_edit` (experimental, `READ_ONLY_OPS`): `delta=` (d_out×d_in) and
   exactly one of `keys=` (preserved samples) or `covariance=` (Σ, the K₀K₀ᵀ form, as
   produced by `activation_covariance`); the projector already existed in
   `engine/nullspace_write.py` but only inside `compile_knowledge`. Output: projected
   delta as first key in float64, with projector nullity, delta survival and
   perturbation on what is preserved before/after measured on the written array.
   Measured with real Qwen2.5-0.5B keys (layer-12 MLP input, 400 fitting tokens +
   179 held-out, synthetic rank-8 delta at 1 % of ‖down_proj‖): `variance_keep=0,99` →
   preserved rank 333/4864, survival 0,966, fitting perturbation ratio 0,129 but
   held-out 0,362; `variance_keep=0,999` barely moves the held-out (0,347) — the limit is the
   coverage of the preserved set, not the threshold; full span (1,0) → fitting to machine
   precision (5,9·10⁻¹⁵), survival 0,959. With no claim of preserving
   "knowledge" beyond the linear measure. 12 new tests in
   `tests/test_wsplang_round48_nullspace_project.py`; the count of `tests/test_wsplang*.py`
   stands at 435 passing and 1 skipped (436 collected, 115 subtests).
   Round 49 (2026-12-12): interference-free delta composition (TIES, Yadav et al.
   arXiv:2306.01708; DARE, Yu et al. arXiv:2311.03099) — new op `compose_deltas`,
   a delta-file transformer in the precedent of `discrete_edit`/`nullspace_project`
   (experimental, `READ_ONLY_OPS`); `compose_patches` already composed v1.0 column patches
   (`orthogonal|sum`), but delta files could only be summed crudely, cancelling
   sign conflicts. `deltas=<f1,f2,...>`, `method=sum|mean|ties|dare` (def. `ties`),
   explicit `density=`/`drop=`/`seed=`/`weights=`; output: composed delta as first
   key in float64, with sign-conflict rate, kept/surviving fractions,
   cosine against each input and norm ratio against the naive sum measured on the
   written array. Fixture with planted conflict (+1,0/−0,9): naive sum +0,101, TIES
   `density=0,5` recovers +1,001; without conflict, TIES at `density=1,0` is the exact disjoint
   mean; DARE deterministic by seed and E[composed] = sum verified over 200
   seeds. Measured with two real deltas on layer-12 `down_proj` of Qwen2.5-0.5B
   (896×4864; 0,05·W norm 1,9375 and −u(uᵀW) norm 4,9004, cosine between deltas −0,1264):
   per-entry sign conflict 0,5150 despite near-orthogonality; TIES `density=0,2`
   → surviving 0,354, norm ratio 1,0044, cosine against the dominant delta 0,9377
   (sum: 0,9243); DARE `drop=0,9` in one run inflates the norm ×3,36 and the cosine falls to
   0,076/0,288 — the expectation holds over seeds, variance rules at the scale of one
   tensor. No gain claimed. 12 new tests in
   `tests/test_wsplang_round49_compose_deltas.py`; the count of `tests/test_wsplang*.py`
   stands at 447 passing and 1 skipped (448 collected, 116 subtests).
   Round 50 (2026-12-12): spectral checks in GGUF — the gap declared on closing
   round 47. `spectral_decay`, `spectral_audit` (with assertions), `assert_weyl` and
   `assert_davis_kahan` were rejected in `--check` on GGUF; in `--run` the assertions
   raised `NotImplementedError` and the assertion-free audit and the decay returned `ok` without
   computing or writing anything, with `model=` silently ignored even if it did not exist.
   Now all four run in GGUF with the same mathematics as in SafeTensors on the
   tensor decoded from its stored type (F32/F16/BF16/Q8_0/Q6_K; another type fails
   naming it): `spectral_decay` writes as in round 47 (byte-by-byte copy, only the
   tensor range, verification of intact bytes, realised ratio by re-reading) and the
   other three move to `READ_ONLY_OPS` (they never wrote weights; the ops table is corrected).
   Measured on real layer-12 `down_proj` of Qwen2.5-0.5B (896×4864, σ₁ = 4,900440, gap
   1,757906): maximum spectral drift (first 16 σ, exact SVD) 0 in F16 (the bf16 source
   fits exactly), 0,000217 in Q8_0 and 0,000883 in Q6_K, two orders below the per-entry error
   (0,00576/0,01882); identical verdicts in SafeTensors and the three GGUFs (Weyl margin
   ≈ 0,04493 in all); decay 0,9 realised 0,900004/0,899997/0,899966. No gain
   claimed. 24 new tests in `tests/test_wsplang_round50_gguf_spectral.py` and the
   round-38 GGUF test updated; the count of `tests/test_wsplang*.py` stands at 471
   passing and 1 skipped (472 collected, 116 subtests).
   Round 51 (2026-12-12): retention gate for an edit candidate — candidate 1 of
   the 2026-12-12 search (DriveSurgeon arXiv:2612.16385, UnWSP, Patient World Models).
   The probes measured a text before/after but nothing conditioned acceptance on the
   inputs where no change was requested: in the perturbed Qwen2.5-0.5B the mean delta of a
   pool of 12 texts was −0,0008 nats while 4 degraded (worst +0,0404). New op
   `retention_gate` (experimental, `READ_ONLY_OPS`): local `model=`/`model_after=`,
   `target=`/`retention=` one text per line, mandatory `max_retention_delta=` and
   optional `max_retention_item_delta=`/`min_target_improvement=`; a failed verdict
   writes the artefact, consumes the ledger (one read per text) and stops the program
   (`guard_failed`). Measured on the real model (target 4 factual texts, retention 8
   ordinary ones): target delta −0,0016, mean retention delta −0,0003, worst text
   +0,0404 — the gate passes on the mean even with threshold 0 and fails on adding the per-
   text threshold 0,01, which is the failure the reference describes. No gain claimed. 14 new tests
   in `tests/test_wsplang_round51_retention_gate.py`; the count of
   `tests/test_wsplang*.py` stands at 485 passing and 1 skipped (486 collected, 117 subtests).
   Round 52 (2026-12-13): MoE top-k expansion with token-α calibration — candidate approved
   by Antonio after the X posts by ferosa888/AgentSparko. "Watch Your Norms" (EMNLP
   2026) Eq. 4: on activating r experts per token instead of the training k_train, the
   renormalised router weights are multiplied by α = Σ p(top-r) / Σ p(top-k_train)
   so that the residual norm does not drift; proposed to reduce k=8→4 and inverted by the
   community to expand k=8→16 without retraining (their figures, not claimed; SGLang issue
   57122). No op could express the change and editing `config.json` by hand has no
   guards (dense config or top_k > num_experts silently accepted). New op
   `moe_topk_calibrate` (experimental, `READ_ONLY_OPS`): detects the real HF MoE fields
   (`num_experts`/`num_local_experts`/`n_routed_experts` + `num_experts_per_tok`,
   also under `text_config`; dense or ambiguous fails naming the fields), copies the
   whole directory to a new `out=` and rewrites only `config.json` with the new top-k and
   the recorded calibration (`moe_topk_norm_calibration`, original k_train), verified
   by re-reading and byte-identity of the rest; input never overwritten, existing `out=`
   rejected, GGUF declared missing (the metadata cannot be rewritten with the
   byte-by-byte writers). α mathematics as a tested library in
   `engine/moe_topk_calibrate.py`. Measured on a synthetic router (E=128, d=256, 4.000
   tokens, k_train=8): output-norm ratio uncalibrated → with token-α: r=4,
   1,2407 → 0,9556; r=16, 0,8379 → 1,0225; r=32, 0,7347 → 1,0314; α=1 exact at r=k_train.
   No gain claimed: validation on a real MoE and serving-engine support are missing.
   13 new tests in `tests/test_wsplang_round52_moe_topk.py`; the count of
   `tests/test_wsplang*.py` stands at 498 passing and 1 skipped (499 collected, 118 subtests).
   Round 53 (2026-12-13): activation mapping between models with a cap on the outlier
   direction (Plato's Key, Latent One) — candidate queued by Antonio ("as you see fit").
   Their Qwen3-8B→1.7B rotation had a direction 12.551× stronger than any other,
   fixed by 8/155 facts with norms >100× and without transporting answers; limiting it to the
   size of the next one improved transfer 23,3 → 25,6/34. No op could
   fit a donor→recipient map from paired dumps. New op `activation_map`
   (experimental, `READ_ONLY_OPS`): row-paired `donor=`/`recipient=` dumps,
   centring by fitting medians, Procrustes rotation of the cross-covariance with
   optional `basis_dim=`, spectrum with dominance ratios and per-row leverage, and
   `cap_multiple=` which attenuates dominant gains $g_i=\min(1, m \cdot s_{i+1}/s_i)$;
   held-out residuals (every fifth row) without cap and with cap, plus a least-squares
   reference. Mathematics in `engine/activation_map.py`. Measured: synthetic with 6 planted
   rows >100×, dominance 144,4×, the planted ones are those with greatest leverage, held-out
   0,3482 → 0,3164 with cap ×1; real (Qwen2.5-0.5B layer-12 dump, 361×896, halves
   448/448): row 0 has norm 1631 against a median of 15,56 and retains 99,99 % of
   the dominant direction's energy, dominance 204,6×, held-out 0,9191 → 0,9055.
   No gain claimed: live patching in the harness, extraction in the
   language and validation between two real models are missing. 12 new tests in
   `tests/test_wsplang_round53_activation_map.py`; the count of
   `tests/test_wsplang*.py` stands at 510 passing and 1 skipped (511 collected, 119 subtests).
   Round 54 (2026-12-13): conditional gate for a low-rank delta (ALTER, Learn
   Then Edit, arXiv:2612.16706) — candidate 2 of the 2026-12-12 search. Their gradient-free
   programme keeps the transplanted delta active on the new task and suppresses it on the
   old one, trimming forgetting by 88–94 % in their protocol (their figures, not claimed).
   There was geometric preservation (round 48), composition (49) and retention measurement
   (51), but nothing conditional: without a gate, a rank-1 write perturbs the old keys
   at 0,908× of its effect on the new ones. New op `delta_gate` (experimental,
   `READ_ONLY_OPS`): `delta=` in the `compose_deltas` convention, `new=`/`old=` key
   dumps, gate direction = normalised class-median difference,
   $g(x)=\sigma((w\cdot x-\text{threshold})/\text{temperature})$, held-out every fifth
   row with AUC, accuracy, perturbation without/with gate by class and threshold sweep;
   `.npz` artefact with `gate_direction` first and the delta inside: the complete
   specification of the gated delta. Mathematics in `engine/delta_gate.py`. Measured:
   synthetic two-task (300+300 keys), held-out AUC 0,9733, effect retained on the
   new 0,9268 and residue on the old 0,0551; real illustration (layer-12
   hidden states of Qwen2.5-0.5B, 40 capital prompts against 40 ordinary phrases): AUC
   1,0000, retained 0,9816, residue 0,0296. No forgetting reduction claimed: per-input
   application in the serving engine is missing. 12 new tests in
   `tests/test_wsplang_round54_delta_gate.py`; the count of
   `tests/test_wsplang*.py` stands at 522 passing and 1 skipped (523 collected, 120 subtests).
   Round 55 (2026-12-13): paired evaluation with a same-size random control —
   candidate 3 of the 2026-12-12 search ("Can Weight-Space Programming Misalign
   LLMs?", arXiv:2612.15908: no edit was free where the target was
   absent and 1 of 36 random controls produced the effect, in a single prompt; their
   figures, not claimed). `retention_gate` measured the paired half without a control
   distribution. New op `paired_eval` (experimental, `READ_ONLY_OPS`): detects the tensors
   that differ between `model=` and `model_after=` by exact SafeTensors comparison,
   builds `random_controls=N` Gaussian deltas on exactly those tensors with
   the Frobenius norm of the real delta in each (`seed=` reproducible), applies them
   to the base model in memory restoring the originals, and reports per target/
   retention set the real mean delta, fraction improved, worst delta and where the real mean falls
   against the control means (percentile, $z$); ledger $(2+N)$ reads per
   text. Mathematics in `engine/paired_eval.py`. Measured (Qwen2.5-0.5B against its
   perturbed copy, one changed tensor of 290, $\|\Delta W\|_F=1{,}9375$, pool
   4+8, 8 controls): target −0,0016 nats against controls −0,0008 ± 0,0036,
   percentile 0,375 — indistinguishable from a random control; retention −0,0003 against
   controls −0,0053 ± 0,0019, percentile 1,0, $z=+2{,}61$ — the real edit comes out
   worse than the 8 controls, so a near-zero mean delta was not free. No
   gain claimed. 13 new tests in
   `tests/test_wsplang_round55_paired_eval.py`; the count of `tests/test_wsplang*.py`
   stands at 535 passing and 1 skipped (536 collected, 121 subtests).
   Round 56 (2026-12-13): serving the gated delta per input, three arms —
   closes the gap declared in round 54 (the `delta_gate` artefact was written by
   one op and read by none). New op `gated_delta_eval` (experimental,
   `READ_ONLY_OPS`): loads the artefact (`gate=`), hooks the serving hook
   (`engine/gated_delta.py`) onto the linear named by `tensor=` and adds
   $g(x)\,\Delta W x$ to its output, with $g$ per token position from the linear's
   input; gate forced to 0 reproduces the base exactly and to 1 the ungated delta
   exactly. It measures target/retention surprisal in three arms (base, ungated,
   gated) plus same-norm random controls served through the identical
   hook; ledger $(3+N)$ reads per text. Pre-registered rule: forgetting reduction is only
   claimed if gated retention beats the ungated arm and the control
   mean. Measured (Qwen2.5-0.5B, delta = ×1,05 perturbation of the layer-12
   `down_proj`, gate fitted on real inputs of that linear, 40+40 fitting
   texts and disjoint 20+20 evaluation ones, 8 controls): fitting held-out AUC
   1,0000 and per-token in evaluation 0,9971; mean applied gate 0,5428 on target and
   0,0325 on retention. Target: ungated +0,0146 nats, gated −0,0090,
   controls −0,0079 ± 0,0104 (percentile 0,5, indistinguishable from random).
   Retention: ungated +0,0149, gated +0,0014 — the side cost falls to a
   tenth —, but controls −0,0027 ± 0,0061 (percentile 0,75): the second
   comparison is not met and **no forgetting reduction is claimed**, as the
   rule dictates. 13 new tests in `tests/test_wsplang_round56_gated_delta_eval.py`; the
   count of `tests/test_wsplang*.py` stands at 548 passing and 1 skipped (549
   collected, 122 subtests).
   Round 57 (2026-12-13): three arms with a real delta, no new op —
   rank-1 directional construction (`engine/directional_delta.py`,
   $\Delta W = \text{dose} \cdot v k^\top/(k \cdot k)$ on the layer-12
   `down_proj`, without gradient) with a dose rule declared on fitting texts:
   positive doses worsen the target in both constructions (output
   contrast and answer unembedding); unembedding qualifies at dose −1
   (fitting target −0,0203, retention −0,0072, $\|\Delta W\|_F=0{,}1823$). Measured
   (gate as in 56, disjoint evaluation 20+20, 8 controls): ungated target
   −0,0205 nats against controls −0,0001 ± 0,0046 (percentile 0,0,
   $z=-4{,}41$) — the delta is real — and gated −0,0266 ($z=-5{,}72$);
   ungated retention −0,0013 (it already improves, there is no forgetting to trim),
   gated +0,0025 against controls −0,0015 ± 0,0020 (percentile 1,0): the pre-registered
   rule is not met and **no forgetting reduction is claimed**. The gate
   concentrates the effect on the target; the preservation claim needs a
   delta with a real side cost. 7 new tests in
   `tests/test_wsplang_round57_directional_delta.py`; the count of
   `tests/test_wsplang*.py` stands at 555 passing and 1 skipped (556 collected,
   122 subtests).
   Round 58 (2026-12-13): three arms with a fact-editing delta, no new
   op — the ingredient missing after rounds 56-57: gain on the
   target and real side cost at the same time. MEMIT-style multi-key imprint
   (`engine/fact_edit_delta.py`, $\Delta W = V^\top (K K^\top + \lambda I)^{-1} K$
   on the layer-12 `down_proj`, without gradient; one system row per
   fact, the locality of the sparse table of arXiv:2611.22055 approximated in a
   dense linear) teaching second cities as capitals in 40 fitting
   countries, with a dose rule declared on fitting texts that demands a retention
   cost **above** a floor ($\ge 0{,}01$ nats), not below a ceiling:
   $s=2$ qualifies (fitting target −0,1380, retention +0,0134, $\|\Delta W\|_F=9{,}863$).
   The rank-1 constructions and the last-token keys did not carry both
   things in fitting. Measured (gate as in 56, disjoint evaluation 20+20 with
   countries outside the fitting set, 8 controls): ungated target −0,0890 nats against
   controls −0,0130 ± 0,0261 (percentile 0,0, $z=-2{,}91$) and gated
   −0,0821 ($z=-2{,}65$, retains 92% of the gain); ungated retention
   +0,0095 (worst text +0,1712), gated −0,0055, controls +0,0019 ± 0,0134
   (percentile 0,375). The pre-registered rule is met for the first time in the
   ALTER line and **forgetting reduction is claimed in this setup**, with the
   declared caveats: percentile against controls not extreme, large delta norm
   (a quarter of the linear's), a single fact template and surprisal,
   not task accuracy. 6 new tests in
   `tests/test_wsplang_round58_fact_edit_delta.py`; the count of
   `tests/test_wsplang*.py` stands at 561 passing and 1 skipped (562 collected,
   122 subtests).
   Round 59 (2026-12-14): immune repertoire and clonal selection (roadmap
   §20.5.1), no new op. 64 candidate deltas for the task of 58
   recombining fitting pieces (ridge, key subsets, value variants,
   rank 1, recombinations, signs), matched in norm to that of the direct
   delta (9,863); selection only in fitting with a tolerance veto (retention
   $\le 0{,}02$; it rejected 26/64, including the best fitting target). Selected
   `imprint_r0.3` (fitting −0,1922/+0,0069 against direct −0,1380/+0,0134).
   Disjoint evaluation 20+20, 8 controls: selected ungated target
   −0,1428 (percentile 0,0, $z=-4{,}97$), gated −0,1512; direct −0,0890.
   Selected ungated retention −0,0187 and gated +0,0047 (with no
   forgetting to trim, the gate makes it worse). **Roadmap gate positive**:
   it beats the best control and the direct construction; the analogy is not withdrawn.
   Declared selection pressure: fitting→eval gap +0,0494 (the direct one
   +0,0490) and a Gaussian repertoire of 64 with the same rule manufactures an
   eval winner −0,0618, so the recombined repertoire's advantage is
   −0,1428 against −0,0618; and the winner is an imprint with another rescaled
   ridge, not a new form. 6 new tests in
   `tests/test_wsplang_round59_repertoire_select.py`; the count of
   `tests/test_wsplang*.py` stands at 567 passing and 1 skipped (568 collected,
   122 subtests).
   Round 61 (2026-12-14): replica of 58 in real correct answers on sealed
   questions (Antonio's task 2), no new op; sealing by SHA-256, forced
   choice and verdict rule in `engine/sealed_accuracy.py`. Sets
   frozen before loading the model: target 40 countries outside fitting,
   evaluation and gate of 58 (correct = second city, incorrect =
   true capital; SHA-256 `c98c03ee…`), retention 40 ordinary factual
   questions (SHA-256 `b5e460c2…`). Correct answer = mean per-
   token log-probability of the answer, the strictly greater one wins. Pre-declared rule:
   gated target $\ge$ base +4/40 and above the mean of 8 same-norm
   controls, and gated retention $\ge$ ungated and $\le$ 2/40
   loss against base. Measures: target base 5/40, ungated 5/40, gated
   5/40, controls 4,88/40; retention base 38/40, ungated 37/40,
   gated 38/40, controls 38,12/40. **Negative verdict**: retention is
   met, target is not — the edit does not move a single correct answer towards the taught
   answer in sealed countries, and the mean target margin does not even come close
   (−1,9371 base → −1,9920 gated). The surprisal replica on the
   texts of 58 is identical figure by figure (target −0,0890/−0,0821,
   retention +0,0095/−0,0055): the claim of 58 survives as
   surprisal, not as correct answers; lowering the absolute surprisal of the taught
   phrase is not making it win against the true capital. 7 new
   tests in `tests/test_wsplang_round61_sealed_accuracy.py`; the count of
   `tests/test_wsplang*.py` stands at 574 passing and 1 skipped (575 collected,
   122 subtests).
   Round 62 (2026-12-14): conditional protection as permanent weights
   (Antonio's task 3; roadmap §20.5.3), no new op; construction and
   verdict in `engine/permanent_delta.py`. Ridge algebraic repair
   $P x \approx g(x)\,\Delta W x$ fitted only on fitting activations of
   round 58 (598 rows, `ridge_fraction=0,01`, $\|P\|_F=8{,}287$ against
   $\|\Delta W\|_F=9{,}863$), written with the tree's guarded path
   (`engine/wsplpatch.py`: hash-bound patch, new directory,
   verified exact rollback; `engine/guarded_write.py` lives in PR #153
   and is not in the tree). Re-reading: delta norm 8,2721, maximum
   deviation 0,000968 from bf16 rounding, other 289 tensors byte-identical.
   Disjoint evaluation 20+20, 8 controls of $P$'s norm: written
   permanent target −0,0834 (hook −0,0825, ungated −0,0847) but retention
   +0,0120, worse than ungated (+0,0103) and than the controls (+0,0015,
   percentile 0,625). In fitting it seemed to work (retention +0,0019 against
   hook −0,0006); outside the fitting manifold, the linear map does not inherit the
   hook's conditional silence, although it does inherit the target gain. Relative RMS
   approximation error: fitting 0,0707/0,2479, evaluation
   0,2216/10,0642 (target/retention). Sealed regression 61 (seen
   sets): permanent 6/40 target, 38/40 retention. **Negative verdict**
   under the pre-declared rule; the null-space repair remains as an
   unevaluated fitting diagnostic (−0,1520/+0,0006). 8 new tests in
   `tests/test_wsplang_round62_permanent_delta.py`; the count of
   `tests/test_wsplang*.py` stands at 582 passing and 1 skipped (583 collected,
   122 subtests).
   Round 63 (2026-12-14): sparse fact index over the frozen
   model (roadmap §20.5.5, hippocampus), no new op; hard top-1
   selection, threshold, per-row correction and locality in
   `engine/sparse_fact_index.py`. 40 fitting rows, key = mean
   input of the layer-12 `down_proj` of the prompt, rank-1 correction per row
   applied alone in a second pass; below the threshold (0,6906, fitting
   only) the result is exactly the base. Dose 4 by a leave-one-out fitting
   rule (−0,0571). Disjoint evaluation 20+20: selection
   target 20/20, retention 0/20 (delta +0,0000 exact), but target
   −0,0014 nats against the gated hook −0,0825: the fitting gain
   does not generalise and selection concentrates on a few template rows.
   Sealed regression 61 (seen): target 8/40, margin −1,6568 (hook 5/40),
   retention 38/40 identical to the base. Locality: deleting the most
   selected rows changes 1, 1, 1 and 0 sealed answers of 80 (mean
   0,75, gate ~one met), although up to 4 evaluation texts of 40 change.
   **Negative verdict** under the pre-declared gate:
   retention and locality yes, target no; it is serving machinery, not
   permanent weights. 8 new tests in
   `tests/test_wsplang_round63_sparse_fact_index.py`; the count of
   `tests/test_wsplang*.py` stands at 590 passing and 1 skipped (591
   collected, 122 subtests).
   Round 64 (2026-12-14): epigenetic-mark layer over frozen
   weights (roadmap §20.5.2), no new op; parametrisation, closed
   fitting and verdict in `engine/epigenetic_marks.py`.
   $y=(1+o)\odot(W((1+m)\odot x))+b$ on layer-12 `down_proj`: 6656
   marks (4864+896+896) against 4.358.144 weights (0,15 %), fitted
   by ridge least squares in closed form only on fitting
   activations, without gradient. Fitting-only exploration: every variant
   leaves residual $\ge 0{,}92$ on fact keys; input gains
   and combined worsen the fitting target (+0,0090 and +0,0101 at
   scale 1); only output+bias (−0,0060 at scale 2) and bias
   alone (−0,0201 at scale 4) gain, and no scale reaches the pre-
   declared rule (gain $\ge 0{,}05$): the layer already fails in fitting.
   Disjoint evaluation 20+20: marks −0,0073/−0,0009, gated
   −0,0080/−0,0003; bias alone −0,0196/+0,0090, gated
   −0,0237/−0,0009; full delta −0,0847/+0,0103; controls of the
   marks' norm +0,0019. Locality: the marks move 19/20
   retention texts and the bias 20/20. Sealed 61 (seen): marks
   5/40, bias alone 9/40 target but 37/40 retention. **Negative
   verdict** under the roadmap gate (gain 9 % and 23 % of the
   full one, not $\ge$ 80 %): the layer is discarded as a substitute for the
   dense delta and the analogy is withdrawn in this form; the only thing that
   works a little, the constant bias, is the opposite of the
   promised locality. 8 new tests in
   `tests/test_wsplang_round64_epigenetic_marks.py`; the count of
   `tests/test_wsplang*.py` stands at 598 passing and 1 skipped (599
   collected, 122 subtests).
   Round 65 (2026-12-14): the first organism (roadmap section 21,
   Antonio's priority), no new op; `engine/seed_organism.py`:
   membrane, hunger that grows, eating satiates, damage hurts, a trace of
   each interaction, curiosity for the untried. Growing world
   levels, 1000 steps, 10 seeds: level 1 survives 9/10,
   132,7 meals, steps per meal 8,4 → 6,3; level 2, 7/10 and
   13,6 → 11,0; level 3, 8/10 and 8,1 → 6,4; at random it dies almost
   always. The memoryless reflex eats more without danger (166) but
   does itself much more damage at level 4 (83,5 hurts against 8,9);
   there the organism survives only 4/10 and at 5, lying smell,
   1/10: it breaks. **Positive verdict on the simple**, broken on the
   difficult, declared; it is not intelligence or language, it is observing,
   interacting, learning and repeating. 8 new tests in
   `tests/test_wsplang_round65_seed_organism.py`; the count of
   `tests/test_wsplang*.py` stands at 606 passing and 1 skipped (607
   collected, 122 subtests).
   Round 66 (2026-12-14): hunger teaches risk-taking (roadmap
   sections 21 and 21.5), no new op; `HungryOrganism` in
   `engine/seed_organism.py`: when hungry, smell pulls harder
   (moving towards the smell adds hunger × 0,1); satiated, the trace rules,
   hungry, the nose rules. The pull is a heritable and mutable
   trait (`smell_pull`, `mutate()`), so that it can
   evolve adaptively; selection not yet. First form (pain weighs in
   proportion to how satiated it is) declared mathematically inert: figures
   identical to 65. Same worlds and seeds: levels 1-3 survives
   10/10 and eats 154,8 / 152,6 / 155,1; level 4 survives 10/10 and
   eats 135,1 (65: 4/10 and 24,5) but with 63,6 hurts (reflex
   83,5); level 5 survives 8/10 and eats 29,8 (65: 1/10 and 10,3).
   Quarters of steps per meal flat next to danger (7,5 → 7,5):
   survival is bought by the smell pull, not by learning better.
   **Partial verdict, not positive** under the pre-declared gate:
   everything is met except level-4 hurts ≤25. It lives where it used to
   break, at almost reflex price. 8 new tests in
   `tests/test_wsplang_round66_hungry_organism.py`; the count of
   `tests/test_wsplang*.py` stands at 614 passing and 1 skipped (615
   collected, 122 subtests).
   Round 67 (2026-12-14): the winning basic algorithm of the 30
   verified ones enters the library, `GradientOrganism`: compare
   now with before, repeat if you got closer, turn if you moved away,
   flee danger; mutable traits. Worlds 1-5: survives 50/50,
   629,0 meals in total, 0 hurts (66: 48/50 with 63,6 hurts
   at level 4). New world without smell direction, only
   intensity that changes scale ×10 and ×0,1: absolute smell 0/10;
   one-step gradient 4/10 and 30,7 meals; with a methylation-type internal level
   5/10 but 22,4 meals. **Verdict: positive on the
   winner, negative on methylation**, which remains withdrawn as a
   default; removing direction costs a lot, declared. 8 new
   tests in `tests/test_wsplang_round67_gradient_organism.py`; the
   count of `tests/test_wsplang*.py` stands at 622 passing and 1
   skipped (623 collected, 122 subtests).
   Round 68 (2026-12-14): selection over mutable traits. Five
   heritable traits (how much smell pulls, how much it flees, how much it
   persists, adaptation, dead band), population of 16, 20
   generations, 30.720 lives in four scenarios with
   selection-without-mutation and mutation-without-selection controls. Where smell
   lies its pull falls to 0,03; where it tells the truth it rises to 0,78,
   outside the initial range; in intensity, risk-taking buys
   survival 0,99 against 0,57 for the static one. **Partial
   verdict**: in the changing world evolution only beats
   selection without mutation by 1 % (gate: 10 %); selecting
   does almost all the work in 20 generations and mutating only
   drifts. 6 new tests in
   `tests/test_wsplang_round68_evolution.py`.
   Round 69 (2026-12-14): first nano LLM of the seed,
   `engine/nano_store.py`: pruned int8 counts of contexts up to
   3 back plus a layer of editable rules, predicts only from the
   store, a rule written with evidence and deleted if the world
   refutes it, local manual editing. 1980 trials in 8 world
   families: structured surprise 1,064 bits (full memory
   0,971, rules alone 1,496), chance 3,381 without inventing order,
   1525 bytes mean per world, editing 100 % success and 0 damage in
   360 edits. **Partial verdict**: it does not meet surprise
   ≤ full +0,05, bytes ≤1500 or returning to world A after the
   change within +0,10; the changing world asks for longer
   context or smarter pruning. 8 new tests in
   `tests/test_wsplang_round69_nano_store.py`.
   Round 70 (2026-12-14): dormant store, `engine/nano_dormant.py`:
   the refuted rule is not deleted, it sleeps with its context signature
   (length >=2) and votes at 50 % if the pair returns; dormant bytes
   counted. 3000 trials, protocol of 69 plus a true return:
   structured surprise 1,064 identical to nano 69, bytes 1372,
   editing 100 % and 0 damage, but returning to A 4,323 against 3,648 of
   full memory. **Negative verdict under the gate**: the
   dormant analogy is withdrawn in this form; the true return was
   already remembered by the active memory (0,162 bits) and the real cost is the
   wrong confidence when the family returns with another law (5,58
   bits). Next: count decay or reset on surprise.
   7 new tests in `tests/test_wsplang_round70_dormant_store.py`.
   Round 71 (2026-12-14): forgetting that heals,
   `engine/nano_forgetting.py`: per-row decay with a ceiling of 32
   and reset on sustained surprise armed after a maturity of 200
   symbols, manual edits preserved. 3619 trials,
   protocol 69/70 with live prequential return: structured
   surprise 1,048 bits (nano 69: 1,064), bytes 1294, editing
   100 % and 0 damage. Live return with another law 0,559 against 0,461
   for full memory (within +0,10) and 0,903 for nano 69;
   true live return 0,522 against 0,146; chance 3,482.
   **Partial verdict under the gate**: forgetting heals the change
   of law and costs the true return and chance. Next:
   selective forgetting. 7 new tests in
   `tests/test_wsplang_round71_nano_forgetting.py`.
   Round 72 (2026-12-14): selective forgetting,
   `engine/nano_selective.py`: only what is contradicted decays (a confident
   row that is contradicted is halved, a contradicted rule loses
   half its confidence; what is not contradicted is preserved, manual
   edits do not decay). 4319 trials, protocol 69-71 with live
   return: structured surprise 1,032 bits (nano 69: 1,064), chance
   3,381 without inventing order, bytes 1349, editing 100 % and 0 damage.
   Live return with another law 0,665 against 0,461 for full
   memory (forgetting 71: 0,559, nano 69: 0,903); true
   return 0,248 against 0,146 (gate 0,246). **Partial verdict under the
   gate**: it heals without sharpening chance and almost preserves the true
   return, but it adapts more slowly than the reset because what is
   mixed from two epochs is no longer confident and does not decay. Next:
   decay what is mixed when surprise is sustained in that
   context. 7 new tests in
   `tests/test_wsplang_round72_nano_selective.py`.
   Round 73 (2026-12-14): decay what is mixed and sustained,
   `engine/nano_sustained.py`: a mixed row (support >=20,
   precision in [0,5, 0,8)) contradicted in a streak >=2 in that
   context halves only the count of the announced
   symbol; the other epoch is preserved and a confirmation
   resets the streak. 4319 trials, protocol 69-72 with live
   return: structured surprise 1,032 bits, chance 3,381 without
   inventing order, bytes 1349, editing 100 % and 0 damage. True
   return 0,220 against 0,146 for full memory (gate
   0,246: passes); return with another law 0,629 against 0,461
   (gate 0,561: does not pass; selective 72: 0,665, forgetting 71:
   0,559). **Partial verdict under the gate**: both returns
   move in the requested direction but adapting is still slow.
   Next: decay more strongly as the streak grows, or row
   confidence without touching counts. 8 new tests in
   `tests/test_wsplang_round73_nano_sustained.py`.
   Round 74 (2026-12-14): decay more strongly with the streak or
   row confidence, `engine/nano_adaptive.py`, the two routes from
   73 as arms with attribution. 4979 trials, protocol
   69-73 with live return: confidence candidate structured
   1,017 bits, chance 3,381, bytes 1428 with the confidence counted,
   editing 100 % and 0 damage; family change 0,502 against 0,595
   for the sustained one. But live return with another law 0,671 (gate
   0,561; sustained 0,629) and true 0,272 (gate 0,246).
   Strong barely moves (0,626 / 0,216), both together (0,628 /
   0,218). **Negative verdict under the gate** for the
   candidate, and no route passes: lowering the vote is no substitute for
   decaying counts while living through the return, and more strength on the
   same count was not the bottleneck. Next: attack the mixture
   of lengths or selective reset by context. 8 new tests
   in `tests/test_wsplang_round74_nano_adaptive.py`.
   Round 75 (2026-12-14): confidence by length,
   `engine/nano_length.py`, attack the mixture of lengths from
   74: the long looks (2 and 3) vote according to how well they have
   announced, the short one is the anchor that never loses its vote;
   attributions without anchor and selective reset by context.
   4319 trials, protocol 69-74: candidate structured 1,085
   bits, chance 3,381, bytes 1352, editing 100 % and 0 damage; true
   return 0,220 (gate 0,246: passes) but return with another
   law 0,725 (gate 0,561), worse than the sustained one (0,629): the
   short anchor is also from the old epoch and votes badly while protected.
   Without anchor: another law 0,588, true 0,176, structured
   1,040. Reset by context: 0,601 / 0,204 / 1,030.
   **Negative verdict under the gate** for the candidate, and
   no route passes: confidence by length only helps if
   no look is protected, and even then it is not enough against
   block forgetting (0,559). 10 new tests in
   `tests/test_wsplang_round75_nano_length.py`.
   Round 76 (2026-12-14): re-educate the short look,
   `engine/nano_relearn.py`, without anchor as the base and one piece that
   speeds up re-education: if length 1 has lost confidence,
   what is new weighs up to 4 times in its row; attributions weight at
   all lengths and ceiling 16. 4979 trials, protocol
   69-75: candidate structured 1,051 bits, chance 3,381, bytes
   1355, editing 100 % and 0 damage; true return 0,174 (gate
   0,246: passes) but return with another law 0,587 (gate 0,561),
   barely better than without anchor (0,588): the short row votes little
   in the mixture. Weight at all lengths: another law 0,442,
   true 0,181, structured 1,015, but bytes 1657 because of
   inflated support that keeps rows previously pruned. **Negative
   verdict under the gate** for the candidate, and no route
   passes whole: re-educating at all looks works, the
   price is in the bytes. Next: prune by visits and not
   by weighted support. 9 new tests in
   `tests/test_wsplang_round76_nano_relearn.py`.
   Round 77 (2026-12-14): prune by visits,
   `engine/nano_pruned.py`, fast_all from 76 with one piece: each
   row counts its real visits and pruning on serializing uses
   visits with the usual thresholds, not the weighted support; the
   weight speeds up learning, it does not buy space in the store.
   Attribution prune_strict without the precision clause. 4980
   trials, protocol 69-76: candidate structured 1,024 bits,
   chance 3,381, bytes 1408 against 1657 for fast_all, editing
   100 % and 0 damage; return with another law 0,442 (gate 0,561) and
   true 0,181 (gate 0,246), identical to fast_all.
   prune_strict 944 bytes but structured 1,197. **Positive
   verdict under the pre-declared gate: it passes whole.** 9 new tests
   in `tests/test_wsplang_round77_nano_pruned.py`.
   Round 78 (2026-12-14): the store learns to live,
   `engine/nano_organism.py`, StoreOrganism whose only memory is
   the store from 77: each heartbeat is three symbols (sense,
   action, outcome; alphabet 26), it acts by trying each action in
   its context and choosing the best announced outcome, without
   the trace from 65; what is learned by playing is serialized and a newborn
   inherits it in bytes. 2520 trials: it trains levels 2-5
   without deaths; newborn level 4 survives 100 % and eats
   119,5 per 1000 steps, more than the gradient (96,7), 2,55
   hurts; level 5 lying smell eats 43,3 (gate 60) with
   5,88 hurts, the store believes the smell and the gradient does not;
   immediate inheritance 1,23x (gate 1,5x), bytes 5763 (gate
   4096); the gate from 77 is repeated whole. **Partial
   verdict under the pre-declared gate.** 5 new tests in
   `tests/test_wsplang_round78_nano_organism.py`.
   Round 79 (2026-12-14): do not believe the sense when it lies,
   `engine/nano_trust.py`, confidence by sense (the step that
   confirms the smell doubles it, the one that contradicts it halves
   it; only if it exceeds 0,5 does the smell cross the membrane) and
   coarse alphabet without "near" (17 instead of 26), arms with
   attribution. 3240 trials, protocol from 78: candidate level
   4 survives 100 % and eats 120,1 with 3,12 hurts, it does not lose
   level 4 or the gate from 77 (structured 1,024, chance
   3,381, bytes 1408, editing 100 %, returns 0,442/0,181); the
   coarse alphabet lowers the bytes from 5763 to 3546 without losing
   meals. But level 5 candidate 44,5 meals (gate 60) and
   6,87 hurts (gate 5), bytes 4161 (gate 4096), immediate
   inheritance 1,21x (gate 1,5x). **Partial verdict under the
   pre-declared gate:** pruning the alphabet buys space; silencing
   the smell is not enough where it lies. 8 new tests in
   `tests/test_wsplang_round79_nano_trust.py`.
   Round 80 (2026-12-14): what has just happened weighs in the
   action, `engine/nano_gradient.py`, the bacterium rule from
   67 as an addend (0,1, scale of approaching) on the
   coarse alphabet without silencing the smell: repeat if I approached, turn
   if I moved away, flee from danger. 3960 trials, protocol from 79:
   candidate level 4 survives 100 % and eats 113,7 with 2,45
   hurts, it does not lose level 4 or the gate from 77
   (structured 1,024, chance 3,381, bytes 1408, editing 100 %,
   returns 0,442/0,181); trained bytes 3251. Level 5 rises from
   44,5 to 59,4 meals with 3,67 hurts, gate 60, it does not cross it
   by 0,6; immediate inheritance 0,83x (gate 1,5x) because the
   newborn with the same gradient already eats 89,9 at level 5.
   Strong attribution (0,3): level 5 98,0 meals and 2,35 hurts,
   level 4 100,2 and 2,97, it crosses the level clauses; without flight
   63,1 meals but 6,57 hurts. **Partial verdict under the
   pre-declared gate:** what has just happened does weigh and almost
   suffices at 0,1; at 0,3 the gradient rules and the store barely
   adds. 7 new tests in
   `tests/test_wsplang_round80_nano_gradient.py`.
   Round 81 (2026-12-14): the gradient weighs according to the doubt of the
   store, `engine/nano_doubt.py`: margin between the best and the
   second announced action; large margin weight 0,1, zero
   margin weight 0,3, linear in between, without new constants.
   3240 trials, protocol from 80: candidate level 5
   survives 100 % and eats 80,3 with 2,98 hurts (mean weight
   0,246), it crosses level 5 without reaching the strong one (98,0); it does not
   lose the gate from 77; trained bytes 3241. But
   level 4 stays at 99,5 meals (gate 100; mean weight
   0,207, the store also doubts where the smell tells the
   truth), sum 4+5 179,7 against 194,2 for the gradient alone
   and immediate inheritance 0,81x. The binary one preserves level 4
   (113,2) and does not cross 5 (59,5). **Partial verdict under the
   pre-declared gate:** linear doubt buys level 5 and
   charges at 4; the margin does not distinguish doubting because the world
   lies from doubting because it is not yet known. 8 new tests in
   `tests/test_wsplang_round81_nano_doubt.py`.
   Round 82 (2026-12-14): doubt what happened,
   `engine/nano_surprise.py`: sustained surprise of the announced
   outcome, s = (s + |step - announced|) / 2; weight 0,1 if
   s <= 0,1, 0,3 if s >= 0,3, linear in between. 2880
   trials, protocol from 81: candidate level 5 survives
   100 % and eats 68,1 with 3,38 hurts, it crosses level 5 without
   reaching doubt by margin (80,3); it does not lose the gate from
   77; trained bytes 3232. But level 4 stays at 99,5
   meals (gate 100), sum 4+5 167,6 against 194,2 for the
   gradient alone and immediate inheritance 0,79x. Mean
   surprise barely distinguishes the worlds (0,147 level 4 against
   0,158 level 5; weights 0,147 and 0,154 against 0,207 and 0,246
   for the margin). **Partial verdict under the
   pre-declared gate:** the error against what was announced is dominated by the
   outcome's own variance and does not say whether the world lies.
   6 new tests in
   `tests/test_wsplang_round82_nano_surprise.py`.
   Round 83 (2026-12-14): direction surprise,
   `engine/nano_direction.py`: what is announced is only approaching
   or moving away, (P(approaching) - P(moving away)) / (P(approaching) +
   P(moving away)), without the event of eating; error
   |approach - announced| / 2, surprise and weight as in 82.
   3600 trials, protocol from 82 with strong 0,3 as a declared
   arm: the candidate crosses both levels at once,
   level 4 eats 100,1 (gate 100) with 2,90 hurts and mean
   weight 0,186, level 5 eats 97,1 with 2,22 hurts and weight
   0,243, almost the strong one (100,2 and 98,0) without declaring it fixed.
   Direction surprise does distinguish worlds (0,187 level
   4 against 0,271 level 5; difference 0,084 against 0,011
   for the value one), it does not lose the gate from 77, trained
   bytes 3201 and the sum 4+5 (197,2) at last exceeds the
   gradient alone (194,2). **Partial verdict under the
   pre-declared gate by a single clause:** immediate inheritance
   0,92x (gate 1,0x), because the direction newborn with
   nothing already eats 110,1 and 95,9 learning quickly, although
   it hurts more (6,93 and 7,77 against 2,90 and 2,22). 8 new tests
   in `tests/test_wsplang_round83_nano_direction.py`.
   Round 84 (2026-12-14): inherit the doubt as well,
   `engine/nano_inheritance.py`: the parent's sustained surprise
   is stored in 1 counted byte and the newborn
   starts with that doubt; and inheritance is measured whole,
   declared before measuring, with the fitness from round 68:
   valor200 = comidas200 - 2*dolores200, with guards of
   eating at least 0,9x and not hurting more than the newborn
   with nothing. 2640 trials, protocol from 83 with direction
   and candidate sharing training: the candidate
   crosses both levels (100,1 and 97,1 meals, 2,90 and 2,18
   hurts), it does not lose the gate from 77, bytes 3202 and sum
   4+5 197,1 against 194,2 for the gradient alone. Whole
   inheritance: valor200 35,27 against 25,68 with nothing, with
   comidas200 0,92x visible and dolores200 1,88 against 8,32.
   **Positive verdict under the pre-declared gate, with
   honest attribution:** the byte contributes nothing (direction 83 gives
   valor200 35,30 against the same criterion; the doubt is halved
   at each heartbeat and is forgotten in a few steps);
   what crosses is measuring inheritance whole, inheriting already
   was worth it counting hurts. The gradient alone still wins
   in whole value (38,43, zero hurts). 8 new tests
   in `tests/test_wsplang_round84_nano_inheritance.py`.
   Round 85 (2026-12-14): pain is worth in the action what it
   is worth in fitness, `engine/nano_fitness.py`: hurting goes from
   -1 to -2 in the announced value, the fitness scale from
   68, without new constants. 2880 trials, protocol from
   84 with attributions dolor1/dolor3/hard flight/entrenado85:
   the candidate hurts 2,31 at levels 4+5 against 5,08 for
   84, eats 193,27 against 197,13 and fitness rises from
   286,96 to 288,63, but the gradient alone is still at 294,21
   with zero hurts and no attribution reaches it (dolor3
   289,06, hard flight 288,35). Level 4 stays at 97,65 meals
   (gate 100), level 5 at 95,62 with 1,38 hurts; it does not lose
   the gate from 77 or whole inheritance (valor200
   36,83 against 27,62). **Partial verdict under the
   pre-declared gate:** the price of pain heals half the
   hurts paying meals, but in these worlds the gradient
   alone is already almost optimal in fitness. Next: worlds where
   remembering must contribute fitness, danger with identity,
   epochs or routes. 8 new tests in
   `tests/test_wsplang_round85_nano_fitness.py`.
   Round 86 (2026-12-14): kind crosses the membrane, two
   berries, `engine/nano_identity.py`: simple world where what is
   sensed has identity (one berry feeds, one is
   poisonous, the kind is sensed the same for everyone and nobody says
   which is which) and the symbol of what is sensed stores the kind
   without danger (alphabet 20), on top of 85 without touching classes
   65-85. 3480 trials, mixed training levels/berries with
   arms candidate/dolor1/sin_clase/clase_revuelta/
   invertido/fresh/gradiente: kind is indeed the cause
   (candidate fitness -6,85 with 9,22 hurts against
   sin_clase -27,50 with 52,45 and clase_revuelta -31,58), but
   the organism starves avoiding (survival
   1,7 %, eats 10,75; staying announces 0 and moving away -0,1) and
   does not reach the gradient alone (-4,77, survival 0 %:
   the declared world is lethal for everyone). Inverted and
   inheritance in berries do not cross, level 4 stays at 97,67
   meals (gate 100) and bytes 5246 (gate 4096); it does not
   lose the gate from 77. **Negative verdict under the
   pre-declared gate:** remembering identity avoids
   hurts, but without hunger weighing in the action the
   organism prefers not to move and dies. Next: let
   hunger push when staying kills (round 66) or
   value moving away from the poisonous one as approaching the
   good one. 10 new tests in
   `tests/test_wsplang_round86_nano_identity.py`.
   Round 87 (2026-12-14): hunger pushes to move,
   `engine/nano_hunger.py`: on top of 86 without touching classes
   65-86, moving adds hambre * 0,3 to the value of the action
   (scale of the trace 65 / strong gradient 80), pushing
   to move and not towards the smell, because what is sensed may be
   the poisonous one. 3720 trials, protocol from 86 without softening
   the world, attributions base86/hambre_olor/alejarse_vale/
   sin_clase_hambre/clase_revuelta/invertido/fresh/gradiente:
   hunger moves but is not enough and charges in hurts; in berries
   survival 8,3 % (gate 90 %), 18,55 meals, 15,52
   hurts, fitness -8,32, below the gradient alone
   (-4,77) and base86 (-5,55). Identity still avoids
   hurts (15,52 against 61,32 without kind with hunger and
   57,07 shuffled), but the heir stays below the fresh one in
   berries (fitness 12,08, survival 40 %) and whole inheritance
   does not pass (valor200 -6,28 against -4,32).
   hambre_olor worse (-11,55), alejarse_vale hides
   dying soon (0 %, fitness -2,88), inverted does not cross,
   level 4 at 97,43 meals (gate 100) and bytes 5345
   (gate 4096); it does not lose the gate from 77. **Negative
   verdict under the pre-declared gate:** pushing to move
   without remembered direction does not turn caution into life.
   Next: let hunger push towards the kind remembered
   as good or lower the price of pain when staying
   kills. 10 new tests in
   `tests/test_wsplang_round87_nano_hunger.py`.
   Round 88 (2026-12-14): hunger pushes according to the remembered
   kind, `engine/nano_kind_hunger.py`: on top of 87 without
   touching classes 65-87, v = P(comer) - 2*P(doler) announced
   towards what is sensed and hunger amplifies it with direction
   (towards adds hambre * v, against -hambre * v), without
   new constants. 3720 trials, protocol from 86/87 without
   softening the world, attributions base87/base86/
   dolor_rebaja/sin_clase/clase_revuelta/invertido/fresh/
   gradiente: remembered direction is not enough and the candidate
   dies entirely in berries (survival 0 %, gate 90 %;
   9,28 meals, 7,28 hurts, fitness -5,28, below the
   gradient alone -4,77, above sin_clase -37,82 and shuffled
   -32,63). The dolor_rebaja attribution from the same bytes
   does move: survival 60 %, 38,52 meals, 33,10
   hurts, fitness 2,32. Heir below the fresh one (14,88),
   whole inheritance does not pass (valor200 -4,02 against -2,02),
   inverted does not cross, level 4 at 96,97 meals (gate 100)
   and bytes 5327 (gate 4096); it does not lose the gate from 77.
   **Negative verdict under the pre-declared gate:**
   amplifying v with hunger does not turn caution into
   life. Next: declare dolor_rebaja as candidate and
   train with the price of pain falling with hunger.
   12 new tests in
   `tests/test_wsplang_round88_nano_kind_hunger.py`.
   Round 89 (2026-12-14): the price of pain falls with
   hunger, `engine/nano_pain_discount.py`: dolor_rebaja from
   88 declared candidate and training with it as well, on top of
   87 without touching classes 65-88, price of pain in the
   action dolor * (1 - hambre), without push and without new
   constants. 4080 trials, protocol from 86-88 without softening
   the world, attributions rebaja_solo_eval/base88/sin_rebaja/
   sin_clase/clase_revuelta/invertido/fresh/gradiente:
   training with the discount improves the attribution's fitness
   (berries: survival 53,3 %, gate 90 %; 28,25 meals,
   24,35 hurts, fitness 6,22, above the gradient alone
   -4,77, sin_clase -32,37, shuffled -26,72 and
   rebaja_solo_eval 2,32 reproduced exactly from 88); without
   discount from the same bytes survival 0 %, the discount
   is the cause of the life bought. Whole inheritance does not pass
   (valor200 -6,77 against -3,28 for the fresh one), inverted does not
   cross (61,7 %), level 4 at 96,0 meals (gate 100) and
   bytes 5289 (gate 4096); it does not lose the gate from 77.
   **Negative verdict under the pre-declared gate:**
   discounting pain buys life and fitness, not whole life
   nor painless inherited life. Next: let waiting also
   cost according to hunger, or look beyond one step
   going around the poisonous one. 11 new tests in
   `tests/test_wsplang_round89_nano_pain_discount.py`.
   Round 90 (2026-12-14): waiting also costs according to
   hunger, `engine/nano_waiting.py`: on top of 89 without touching
   classes 65-89, the pain discount is preserved and staying
   subtracts hambre * 0,3 (in relative value, the form from 87
   combined at last with the discount from 89). 4080 trials,
   protocol from 86-89 without softening the world, attributions
   base89/espera_solo_eval/sin_espera/sin_clase/clase_revuelta/
   invertido/fresh/gradiente: in berries the candidate survives
   63,3 % (gate 90 %), 33,03 meals, 29,53 hurts,
   fitness 5,63, above the gradient alone -4,77, sin_clase
   -35,98 and shuffled -26,92, but below base89 (6,22) and
   sin_espera from the same bytes (8,05); waiting only
   when evaluating on the cautious store from 89 does buy
   (71,7 %, fitness 9,05, best heir arm). Whole inheritance
   does not pass (valor200 -6,73 against -5,22 for the fresh one),
   inverted does not cross (70 %), level 4 at 95,08 meals
   (gate 100) and bytes 5311 (gate 4096); it does not lose the
   gate from 77. **Negative verdict under the
   pre-declared gate:** waiting helps when acting on what was already
   learned with caution, not when learning while living with it.
   Next: look beyond one step going around the poisonous one
   towards the good one. 10 new tests in
   `tests/test_wsplang_round90_nano_waiting.py`.
   Round 91 (2026-12-14): look beyond one step,
   imagine from the store, `engine/nano_lookahead.py`:
   on top of 90 without touching classes 65-90, to the one-step value
   is added the imagined value of what will come, calculated
   from the store itself (it predicts outcome and next
   what is sensed; value of each sense repeating the calculation
   with discount 0,9, the only new declared constant;
   live table recalculated at birth and every 50 heartbeats, not
   serialized). 4080 trials, protocol from 86-90 without
   softening the world, attributions base90/mirar_solo_eval/
   sin_mirar/sin_clase/clase_revuelta/invertido/fresh/
   gradiente: in berries the candidate survives 81,7 %
   (gate 90 %; base90 63,3 % reproduced), 46,55 meals,
   36,72 hurts, fitness 13,95, above the gradient alone
   -4,77, sin_clase -33,15, shuffled -27,85 and sin_mirar
   from the same bytes (76,7 %, 11,95); mirar_solo_eval
   81,7 % and 13,55, training while looking no longer charges. The
   inverted one crosses for the first time (95 %, fitness 6,43).
   Whole inheritance does not pass (valor200 -8,57 against
   -5,12 for the fresh one), level 4 at 96,85 meals (gate 100)
   and bytes 5421 (gate 4096); it does not lose the gate from
   77. **Negative verdict under the pre-declared gate**,
   the closest so far in berries: imagining the detour
   works, but the heir hurts early and the alphabet
   with kind costs space. Next: a look that is born
   cautious, or prune the heartbeat alphabet without losing
   kind. 10 new tests in
   `tests/test_wsplang_round91_nano_lookahead.py`.
   Round 92 (2026-12-14): the look is born cautious until
   the world confirms it, `engine/nano_cautious.py`:
   on top of 91 without touching classes 65-91, what is imagined weighs
   according to a confidence that is born at 1/16 (floor from 79),
   is not inherited, and doubles or halves according to whether the imagined
   row of the next what is sensed gets at least the
   uniform right. 4080 trials, protocol from 86-91 without
   softening the world, attributions base91/
   cautelosa_solo_eval/sin_cautela/sin_clase/clase_revuelta/
   invertido/fresh/gradiente: caution does not buy, because
   the world confirms it too easily (mean confidence
   0,986 in berries; it is born cautious for a few heartbeats and soon
   rules whole). In berries the candidate survives 81,7 %
   (gate 90 %, equal to base91 reproduced), 45,27
   meals, 38,08 hurts, fitness 9,93, above the gradient
   alone -4,77, sin_clase -41,80 and shuffled -34,63, but
   below base91 (13,95) and cautelosa_solo_eval (85 %, 14,27,
   best heir: being born cautious buys something, training
   cautious charges for it). Whole inheritance does not pass and worsens
   (valor200 -9,78 against -5,27 for the fresh one), inverted
   crosses just barely (90 %, fitness 1,70), level 4 at 96,70
   meals (gate 100) and bytes 5416 (gate 4096); it does not
   lose the gate from 77. **Negative verdict under the
   pre-declared gate:** confirming against the uniform is
   confirming almost always; caution would have to last
   until the look gets it right where it hurts, or prune the
   heartbeat alphabet without losing kind. 11 new tests
   in `tests/test_wsplang_round92_nano_cautious.py`.

   Round 93 (2026-12-14): caution lasts until getting it right
   where it hurts, `engine/nano_pain_caution.py`: on top of 91
   without touching classes 65-92, confidence in the look is born
   at 1/16 and multiplies what is imagined as in 92, but it is only
   updated when the heartbeat hurts (if what was announced
   for the action taken gave hurting at least the uniform
   among outcomes, 1/5, it doubles; if less, it halves
   with floor 1/16). 4080 trials, protocol from
   86-92 without softening the world, attributions base92/
   dolor_solo_eval/sin_cautela/sin_clase/clase_revuelta/
   invertido/fresh/gradiente: caution lasts longer
   (mean confidence 0,730 against 0,986 for base92
   reproduced; 40,5 pain exams, 33,1 passed:
   where it hurts it also gets it right almost always), but it does not
   buy the gate. In berries the candidate survives
   81,7 % (gate 90 %), 49,37 meals, 40,50 hurts,
   fitness 9,20, above the gradient alone -4,77, sin_clase
   -40,52 (confidence pinned at the floor: without kind it never
   sees pain coming) and shuffled -36,70, but below base92
   (9,93); dolor_solo_eval worse (73,3 %, 7,65). Whole
   inheritance does not pass (valor200 -8,77 against -4,98 for the
   fresh one), the inverted one no longer crosses (68,3 %, -2,98),
   level 4 at 96,42 meals (gate 100) and bytes 5377
   (gate 4096); it does not lose the gate from 77.
   **Negative verdict under the pre-declared gate:**
   examining only where it hurts lengthens caution without
   turning it into life or inheritance. Next: prune the
   heartbeat alphabet as in 79 without losing kind.
   12 new tests in
   `tests/test_wsplang_round93_nano_pain_caution.py`.
   Round 94 (2026-12-14): prune the heartbeat alphabet without
   losing kind, `engine/nano_pruned_beat.py`: on top of
   91 without touching classes 65-93 and without the caution from 92/93,
   without danger direction x whole kind crosses (6 symbols)
   and with danger only the side of the danger (2), extending
   the principle from 86 that with danger kind does not
   cross: sense 8, alphabet 16 instead of 20, without
   new constants. 4380 trials, protocol from 86-93
   without softening the world, attributions base91/poda_lado/
   sin_clase/clase_revuelta/invertido/fresh/gradiente:
   pruning buys space and hurts in the old worlds, but
   not the gate. Bytes 4483 against 5421 for base91
   reproduced (gate 4096; poda_lado 4794, sin_clase
   2772); levels 4+5 with fewer hurts than base91 (1,98
   against 3,42) and more fitness (289,63 against 285,20),
   level 4 at 97,03 meals (gate 100). But in berries it
   survives 76,7 % (gate 90 %; base91 81,7 %), 45,03
   meals, 36,40 hurts, fitness 10,57, above the
   gradient alone -4,77, sin_clase -34,92 and shuffled
   -26,07, below base91 (13,95). Whole inheritance does not pass
   (valor200 -7,80 against -5,23 for the fresh one), inverted
   no longer crosses whole (88,3 %, fitness -0,05); it does not lose
   the gate from 77. **Negative verdict under the
   pre-declared gate:** pruning buys space without losing kind,
   but not the whole space nor life in berries. Next:
   prune one more symbol or attack inheritance. 11 new tests
   in `tests/test_wsplang_round94_nano_pruned_beat.py`.
   Round 95 (2026-12-14): kind does not cross when
   direction is zero, `engine/nano_merged_kind.py`: on top of
   94 without touching classes 65-94, without danger direction -1
   x kind (2 symbols), direction 0 merged (1) and
   direction +1 x kind (2), with danger only the side
   as in 94: sense 7, alphabet 15 instead of 16, without
   new constants. 4380 trials, protocol from 86-94
   without softening the world, attributions base94/solo_dir0/
   sin_clase/clase_revuelta/invertido/fresh/gradiente:
   merging buys space, but not the gate. Bytes 4293
   against 4483 for base94 reproduced (gate 4096;
   solo_dir0 5232, sin_clase 2772); in berries it survives
   76,7 %, equal to base94 (gate 90 %), 45,73 meals,
   37,93 hurts, fitness 8,20, above the gradient alone
   -4,77, sin_clase -34,92 and shuffled -34,13, below base94
   (10,57). Whole inheritance does not pass and worsens (valor200
   -9,50 against -4,97 for the fresh one), the inverted one does cross
   whole (91,7 %, fitness 1,47), level 4 at 96,75
   meals (gate 100); it does not lose the gate from 77.
   **Negative verdict under the pre-declared gate:**
   merging buys space without losing kind where it decides,
   but not the whole space nor life in berries. Next:
   attack inheritance or merge "nothing" with moving away. 10
   new tests in
   `tests/test_wsplang_round95_nano_merged_kind.py`.
   Round 96 (2026-12-14): "nothing" and moving away are the same
   symbol, `engine/nano_merged_outcome.py`: on top of 95
   without touching classes 65-95, the 5 heartbeat outcomes are
   merged to 4 (moving away and nothing, one symbol with value
   -0,1): sense 7, alphabet 14 instead of 15, without
   new constants. 4380 trials, protocol from 86-95
   without softening the world, attributions base95/
   solo_resultado/sin_clase/clase_revuelta/invertido/
   fresh/gradiente: merging at last buys the whole
   space, but not life. Bytes 3848 against 4293 for
   base95 reproduced, first time below the gate of
   4096 (maximum 4046; solo_resultado 4939, sin_clase
   2499); in berries it survives 71,7 % (gate 90 %; base95
   76,7 %), 49,00 meals, 40,27 hurts, fitness 4,30,
   above the gradient alone -4,77, sin_clase -38,22 and
   shuffled -33,07, below base95 (8,20). Whole inheritance
   does not pass (valor200 -8,90 against -5,60 for the fresh one), the
   inverted one crosses whole (98,3 %, fitness -4,13), level
   4 at 97,77 meals (gate 100); it does not lose the gate
   from 77. **Negative verdict under the
   pre-declared gate:** outcome pruning closes the
   bytes clause without losing kind, but life in
   berries, inheritance and level 4 still do not cross.
   Next: attack inheritance, now without the excuse of
   space. 10 new tests in
   `tests/test_wsplang_round96_nano_merged_outcome.py`.
   Round 97 (2026-12-14): what is inherited arrives attenuated,
   `engine/nano_faded_inheritance.py`: on top of 96 without
   touching classes 65-96, at birth from bytes the support
   of each row, the visits and the confidence of each rule
   are halved just once, without new
   constants; the distribution does not change, what changes is how much
   what is inherited rules against one's own experience.
   3840 trials, protocol from 86-96 without softening the
   world, attributions base96/fade4 from the same
   bytes, sin_clase/clase_revuelta/invertido/fresh/
   gradiente: attenuating buys some life, not
   inheritance. Training and base96 reproduce 96
   figure by figure (bytes 3848; berries 71,7 %, fitness
   4,30); candidate survives 75,0 % in berries (gate
   90 %), 51,47 meals, 42,08 hurts, fitness 4,80,
   above the gradient alone -4,77, sin_clase -45,92 and
   shuffled -36,87; fade4 lives more (83,3 %, fitness
   9,87). But early pain barely moves
   (dolores200 10,60 and 10,25 fade4 against 8,88 for the
   fresh one) and whole inheritance does not pass (valor200
   -8,80 against -5,60 for the fresh one). The inverted one crosses
   whole (93,3 %, fitness -0,87), level 4 at 97,63
   meals (gate 100); it does not lose the gate from 77.
   **Negative verdict under the pre-declared gate:**
   early pain does not come from how much the inherited
   support rules. Next: inherit only the rules,
   or be born without the pain discount until the world
   confirms it. 10 new tests in
   `tests/test_wsplang_round97_nano_faded_inheritance.py`.
   Round 98 (2026-12-15): scale test ordered by
   Antonio, without a new piece: the mechanism from 77 as
   is with alphabet 32, context 6 and re-education in
   1..6 as a declared adaptation, thresholds without scaling,
   in laws not seen in 65-97 (suma3, markov2,
   motivo12, roles, eco5 as stress, azar), it trains 4000
   and the heir reads 500, 40 seeds, arms tal_cual
   context 3, candidate, ctx6_fast13 and completa6.
   1280 trials: it holds up in surprise and breaks in
   storing. Frozen structured 3,045 bits against
   completa6 2,918 (gate +0,25) and tal_cual 3,057;
   motivo12 0,872 and markov2 2,385 are learned, roles
   3,833 close to its floor, suma3 5,092 and eco5 5,098 are not
   learned even with full memory; azar 5,087 without
   inventing order; editing 100 % and 0 damage in 80. But
   bytes 8448 against gate 5000 (markov2 25680: each
   row costs the whole alphabet even if it is sparse)
   and heir 3,045 against live 2,870 (+0,176, gate
   +0,10): pruning throws away the long rows that the live one
   uses. Returns within the relative gate but empty
   in absolute terms, they return to an unlearned suma3.
   **Partial verdict under the pre-declared gate:**
   it generalizes learning and editing; storing breaks.
   Next: sparse row or pruning that scales, and see the
   distant symbol without the whole contiguous context.
   6 new tests in `tests/test_wsplang_round98_scale.py`.
   Round 99 (2026-12-15): the row is stored sparse
   (`engine/nano_sparse.py`, NANO10 on top of 77 without touching
   classes 69-98): pairs (symbol, quantized) only of the
   symbols that survive in the dense row, identical
   reconstruction, dense escape when sparse does not save and
   pure attribution without escape. It repeats scale 98 and gate
   77, 4160 trials: bytes at scale 3867 against 8448
   dense and gate 5000 (markov2 10052 against 25680, mean nnz
   3,33; pure 4207), surprise identical to the dense one
   figure by figure, editing 100 % and 0 damage; in alphabet 10
   bytes 1093 against 1408 and the whole gate from 77
   (1,024, chance 3,381, returns 0,442/0,181). Inheritance at
   scale is still at +0,176 against gate +0,10, declared
   beforehand: space closes, pruning remains.
   **Partial verdict under the pre-declared gate:**
   storing now scales; next, prune with a threshold that
   scales without losing 77. 8 new tests in
   `tests/test_wsplang_round99_nano_sparse.py`.
   Round 100 (2026-12-15): the pruning threshold scales with
   length (`engine/nano_scaled_prune.py`, on top of the
   sparse one from 99 without touching classes 69-99): length
   <= 3 usual thresholds, per extra symbol the threshold
   is halved with floor 2; strong attributions
   (quarters) and alphabet (10/alphabet). It repeats scale 98
   and gate 77, 4160 trials: inheritance at scale improves
   from +0,176 to +0,127 (structured 2,996 against 3,045;
   markov2 2,201) but does not cross +0,10, and bytes rise to
   7334 against gate 5000 because the long rows
   rescued in suma3/motivo12 are dense and expensive;
   strong crosses inheritance (+0,085) with 64335 bytes and
   better alphabet (+0,056) with 9378. In alphabet 10
   identical to 99 and the whole 77.
   **Negative verdict under the pre-declared gate:**
   lowering the threshold buys inheritance at the price of room and
   is not enough in either; next, scale by alphabet
   with a byte budget. 8 new tests in
   `tests/test_wsplang_round100_nano_scaled_prune.py`.

   Round 101 (2026-12-15): scale by alphabet with
   a byte budget (`engine/nano_budget.py`, on top of
   100-alphabet without touching classes 69-100): budget
   150 x alphabet counting the whole store, eligible rows
   ordered by gain/byte with gain =
   visits x KL(row || suffix) estimated without looking at the test;
   attributions visits and densa_fuera. Repeats scale 98 and
   gate 77, 4400 trials: bytes at scale 4272 mean and
   4800 maximum per store against 9378 without a budget,
   structured 2,987 and inheritance +0,117 against gate
   +0,10 (alphabet without a budget +0,056); ordering by
   gain buys over visits (3,152) and spends above
   all on rows of length 2; densa_fuera is figure for
   figure 100-alphabet, the dense ones are of length 2 and
   it does not buy room. In alphabet 10, 77 passes whole with
   a cap per store (1,045, bytes 870 mean and 1500 maximum,
   returns 0,442/0,181). **Partial verdict under the pre-declared
   gate:** it fits and almost inherits, inheritance is short by
   0,017; next, value the row against the mixture without
   it or reserve budget for long lengths. 9 new tests
   in `tests/test_wsplang_round101_nano_budget.py`.

   Round 102 (2026-12-15): value the row against the
   mixture without it (`engine/nano_mixture_budget.py`, on top of
   101 without touching classes 69-101): value = visits x
   surprise that the row saves inside the predict mixture
   in its exact context, counting that it only commands
   w/(W+w); attribution reserve, half the room first
   only to lengths > 3. Repeats scale 98 and gate 77,
   4080 trials: inheritance at scale +0,093 against gate
   +0,10 (base101 +0,117, alphabet without a budget +0,056
   with 9378 bytes), structured 2,963, bytes 4273 mean
   and 4800 maximum per store; in markov2 it buys rows of
   length 3 (14,7 against 0,8) and drops from 2,194 to 2,091.
   Reserve buys long context but leaves the pair without
   room and inheritance goes to +0,253. In alphabet 10,
   77 passes whole and better than base101 (1,024 against
   1,045, rec_ruido 1,402 against 1,551, returns
   0,442/0,181). **Positive verdict under the pre-declared
   gate:** it keeps scale and inherits at both
   scales. 9 new tests in
   `tests/test_wsplang_round102_nano_mixture_budget.py`.

   Round 103 (2026-12-15): the gaze with a gap
   (`engine/nano_skip.py`, on top of 102 without touching classes
   69-102): one row per distance 2..max_context and symbol
   from that distance ago, a vote only if it passes the usual rule
   threshold (support >= 20, precision >= 0,8, vote
   confidence x 20), stored in section NANO11 with its cost
   reserved in the budget. Repeats scale 98 and gate
   77 plus the clause eco5 <= 2,00 declared before
   measuring, 3680 trials: eco5 heir 1,023 against 5,118
   for base102 and 5,139 for full contiguous, 32 rows all
   at distance 5 and none in suma3/markov2/roles/azar;
   motivo12 drops to 0,591. Voting as a row without a threshold gives
   eco5 1,847 and without storing, the heir returns to 5,118.
   Whole scale: structured 2,892, inheritance +0,087,
   bytes 4445/4800, random 5,105, editing 100 %/0, returns
   5,077/5,038; suma3 stays at 5,107, declared. In
   alphabet 10 structured improves to 0,996 but the return
   with another law goes to 0,660 against gate 0,561: the
   row with a gap does not decay and the old epoch votes on return.
   **Partial verdict under the pre-declared gate:** it sees
   the distant symbol and inherits it, it charges on the return of
   77; next, let it decay when the world refutes it.
   9 new tests in `tests/test_wsplang_round103_nano_skip.py`.

   Round 104 (2026-12-15): the row with a gap loses its vote
   (`engine/nano_skip_decay.py`, on top of 103 without touching
   classes 69-103): confidence per row that is halved
   when refuted, like the contiguous rules, and is
   restored when writing rules; live state, it is not
   serialized, NANO11 intact. Repeats scale 98, gate 77 and
   clause eco5 without moving any of them, 5040 trials: live
   return with another law from 0,660 to 0,456 (gate 0,561,
   full 0,461), true 0,180; eco5 heir 1,023
   figure for figure that of 103 and whole scale identical
   (structured 2,892, inheritance +0,087, bytes 4445/4800,
   random 5,105, editing 100 %/0); structured of 77 at
   0,996, bytes 918. Decaying the counts cures the return
   (0,481) but charges the echo (2,650); without restoring, the
   true one worsens to 0,195. **Positive verdict under the
   pre-declared gate:** it loses its vote when refuted
   without losing the echo or the scale, and 77 passes whole.
   10 new tests in
   `tests/test_wsplang_round104_nano_skip_decay.py`.

   Round 105 (2026-12-15): the gaze with a gap of two
   symbols (`engine/nano_pair_skip.py`, on top of 104 without
   touching classes 69-104): rows by pairs of symbols at
   all pairs of distances >= 2, same rule discipline as
   103/104 (support threshold 20 and precision 0,8,
   vote confidence x 20 that decays when refuted, NANO12
   inside the budget, trimming by support if they do not all fit
   after an amendment declared due to an implementation
   error). Repeats scale 98, gate 77 and eco5 without
   moving any of them, plus suma3 heir <= 2,00 (noise
   floor 0,939), 5040 trials: suma3 stays at 5,107 as in
   base104, zero pair rows that pass the threshold (mean
   support 4,0) and without a threshold the live one worsens to 5,183; where
   the pair determines it helps (motivo12 0,551 against 0,591,
   rec2 0,136 against 0,178), but in markov2, 113,1
   rows pass and charge (heir 2,665 against 2,092, inheritance
   +0,204 against gate +0,10). Eco5 1,023, bytes
   4786/4800, random 5,105, editing 100 %/0, and 77 passes
   whole improving (structured 0,993, returns
   0,454/0,164). **Negative verdict under the pre-declared
   gate:** the tabular pair row does not scale to
   alphabet 32; next, share statistics between
   pairs with a learned relation. 11 new tests in
   `tests/test_wsplang_round105_nano_pair_skip.py`.

   Round 106 (2026-12-15): share statistics with a
   relation between symbols (`engine/nano_relation.py`, on top of
   104 without the pair gaze of 105, without touching classes
   69-105): simple family declared before measuring,
   announced = (c1*s1 + c2*s2 + c3*s3 + gamma) mod alphabet
   with coefficients in {-2..2}, estimated by enumerating the
   whole family over all aggregated visits on
   closing learn and recording the one with the highest precision; same
   rule discipline as 103/104 (support threshold 20 and
   precision 0,8, vote confidence x 20 that decays when
   refuted, NANO13 inside the budget). Repeats scale
   98, gate 77, eco5 and suma3 without moving any of them, 5960
   trials: suma3 heir 1,018 against 5,107 for base104
   and gate 2,00, recorded relation (1, 2, 1) gamma 0 in
   the 40 seeds with precision 0,903; no relation
   passes the threshold in the other scale families (random
   precision 0,042) and eco5 stays at 1,023. Whole scale:
   structured 1,870 against completa6 2,918, inheritance
   +0,069, bytes 4446/4800, random 5,105, editing 100 %/0,
   returns 5,077/5,038. Without a threshold it charges where the relation
   is not the law (markov2 live 1,943 against 1,776); without
   storing, the heir returns to 5,107; the relation of two
   symbols does not see suma3 (precision 0,042). In alphabet 10,
   77 passes whole and improves: structured 0,934 against
   0,996 (rec_ruido 1,007 against 1,402 with the relation
   (1, 1, 0) recorded), bytes 924/1500, returns
   0,458/0,186. **Positive verdict under the pre-declared
   gate:** a relation learned with all the
   visits sees the law of three without losing echo, scale or
   77; declared limit, the family is small integer
   combinations modulo the alphabet of the three
   recent symbols. 10 new tests in
   `tests/test_wsplang_round106_nano_relation.py`.

   Round 107 (2026-12-15): the berry organism with the
   relation store (`engine/nano_relation_organism.py`,
   whole organism of 91 with the whole store of 106
   instead of that of 77, without the prunings 94-96 and without
   touching earlier classes): budget 150 x alphabet
   as is (3000 bytes with heartbeat alphabet 20, plus 8
   of wrapping, under the gate of 4096 without moving it).
   Protocol of 86-97 without moving gates, 5340 trials:
   in berries survival 88,3 % (gate 90 %; base91
   reproduced 81,7 %, base96 71,7 %), fitness 13,72 over
   the gradient alone (-4,77), bytes 3005 mean and 3008
   maximum. The relation never passes the threshold in the heartbeat
   (recorded (0, 0, 1) in the 60 seeds, precision 0,591)
   and candidate and sin_relacion are almost the same life
   (88,3 %, 13,83); what buys is the gap and the
   budget (sin_hueco 85,0 %, fitness 14,67). Without class
   56,7 % and -40,33, shuffled class 70,0 % and -29,47;
   inverted crosses whole (91,7 %, 2,68). Inheritance does not pass
   (valor200 -9,68 against -5,62 for the fresh, dolores200
   10,63 against 7,82) and level 4 stays at 96,60 meals
   (gate 100). 77 passes whole (structured 0,934,
   random 3,381, bytes 924, editing 100 %/0, returns
   0,458/0,186). **Negative verdict under the pre-declared
   gate**, the closest in berries: storing by
   value with a gap buys almost all the life and all the
   room without pruning symbols, but the heir hurts
   early and level 4 does not arrive; next, attack the
   heir's early hurt or spend the room left over
   under the byte gate. 10 new tests in
   `tests/test_wsplang_round107_nano_relation_organism.py`.

   Round 108 (2026-12-15): spend the room left over under
   4096 on more stored rows
   (`engine/nano_roomy_organism.py`, whole organism of 107
   with the store budget at the gate
   minus the wrapping, 4088 instead of 150 x alphabet; the
   selection by value against the mixture of 102 does not
   change, and the class of 106 keeps its defect).
   Protocol of 86-97 without moving gates, 3600 trials:
   the candidate spends only 3354 bytes mean and 3447 maximum
   (base107 reproduced from the same store with 3000:
   3005/3008, survival 88,3 %, fitness 13,72,
   valor200 -9,68, level 4 96,60, figure for figure 107):
   the eligible rows run out before the room. In
   berries survival 85,0 % (gate 90 %), fitness 13,67
   over the gradient alone (-4,77); without class 56,7 % and
   -40,33, shuffled class 63,3 % and -32,03; the inverted no longer
   crosses whole (85,0 %, fitness 2,97). Inheritance does not
   pass (valor200 -9,82 against -5,62 for the fresh,
   dolores200 10,62 against 7,82) and level 4 stays at
   96,75 meals (gate 100; levels 4+5 fitness 286,10
   against 285,29 for base107). 77 passes whole
   (structured 0,934, random 3,381, bytes 924, editing
   100 %/0, returns 0,458/0,186). **Negative verdict
   under the pre-declared gate:** the heir's early hurt
   does not come from a lack of stored rows; the
   lower-value rows charge in berries what they help in
   levels. Next, inherit only the rules or be born
   without the hurt discount until the world confirms it.
   10 new tests in
   `tests/test_wsplang_round108_nano_roomy_organism.py`.

   Round 109 (2026-12-15): the heir is born only with the
   rules (`engine/nano_rules_heir.py`, training and storing
   is 107 byte for byte and at birth only the
   contiguous rules layer is kept with its confidence and the doubt
   byte, dropping counts, gap, relation and confidence by
   length; inherit="full" from the same bytes is
   107 as is). Protocol of 86-97 without moving gates,
   3600 trials: base107 reproduces 107 figure for figure
   (88,3 %, fitness 13,72, valor200 -9,68, level 4 96,60,
   bytes 3005/3008). The candidate inherits 114,5 rules on
   average and on storing again occupies 685 bytes, but in
   berries it survives 70,0 % (gate 90 %), fitness 15,05
   over the gradient alone (-4,77); without class 80,0 % and
   -2,35, shuffled class 68,3 % and -14,77; the inverted
   stops crossing (63,3 %, fitness 11,68). Inheritance improves
   somewhat and does not pass (valor200 -8,65 against -5,62 for the fresh
   and -9,68 for base107; dolores200 10,30 against 7,82).
   Level 4 crosses whole for the first time in this line
   (106,03 meals, gate 100; levels 4+5 fitness
   273,72 against 285,29 for base107). 77 passes whole
   (structured 0,934, random 3,381, bytes 924, editing
   100 %/0, returns 0,458/0,186). **Negative verdict
   under the pre-declared gate:** survival, inheritance
   and inverted do not cross; level 4, bytes and 77 do. The
   early hurt does not come from inheriting the distributions.
   Next, the one left from 97: be born without the hurt
   discount until the world confirms it. 10 new tests
   in
   `tests/test_wsplang_round109_nano_rules_heir.py`.

   Round 110 (2026-12-15): be born without the hurt discount
   until the world confirms
   (`engine/nano_confirmed_discount.py`, training and
   storing is 107 byte for byte and the heir chooses with
   the whole hurt price until its first own meal,
   confirmation declared before measuring; from
   then on the discount of 89 as always;
   discount_birth="always" from the same bytes is
   107 as is and "never" never discounts). Protocol of
   86-97 without moving gates, 3660 trials: base107
   reproduces 107 figure for figure (88,3 %, fitness 13,72,
   valor200 -9,68, level 4 96,60, bytes 3005/3008). The
   candidate confirms at step 17,27 on average in berries
   (98,3 % confirms) and survives the same, 88,3 %
   (gate 90 %), fitness 13,98 over the gradient alone
   (-4,77); inheritance improves somewhat and does not pass (valor200
   -9,25 against -5,62 for the fresh; dolores200 10,45
   against 7,82). Without a discount ever it hurts little early
   (valor200 -5,83) but dies avoiding: survival
   3,3 %, fitness -7,10. Without class 46,7 % and -36,93,
   shuffled class 71,7 % and -29,47; the inverted crosses
   whole (91,7 %, fitness 2,68); level 4 stays at 96,60
   (gate 100). 77 passes whole (structured 0,934,
   random 3,381, bytes 924, editing 100 %/0, returns
   0,458/0,186). **Negative verdict under the pre-declared
   gate:** survival, inheritance and level 4 do not
   cross; bytes, inverted and 77 do. The three pieces
   from 97 are now tested and negative: the early
   hurt does not come from how much it inherits or from when
   it risks, and the discount is the cause of the life there is.
   Next, let confirmation require more than one
   meal or attack survival from another front. 10
   new tests in
   `tests/test_wsplang_round110_nano_confirmed_discount.py`.
   Round 111 (2026-12-15): confirmation by balance, the
   discount comes in when positive
   (`engine/nano_balance_discount.py`, training and storing
   is 107 byte for byte and the heir chooses with the
   whole hurt price until its accumulated own meals
   exceed its accumulated own hurts,
   without new constants; discount_birth="always" from
   the same bytes is 107 as is, "confirm" is 110
   and "never" never discounts). Protocol of 86-97 without
   moving gates, 3720 trials: base107 reproduces 107
   figure for figure (88,3 %, fitness 13,72, valor200 -9,68,
   level 4 96,60, bytes 3005/3008) and primera_comida
   110 (88,3 %, valor200 -9,25). The candidate confirms
   at step 27,37 on average in berries and only
   90,0 % confirms, and it survives less, 80,0 % (gate 90 %),
   fitness 12,75 over the gradient alone (-4,77);
   inheritance improves and does not pass (valor200 -8,45 against
   -5,62 for the fresh; dolores200 9,75 against 7,82). The
   10 % that never goes positive dies avoiding without
   a discount. Without class 50,0 % and -37,67, shuffled class
   71,7 % and -27,65; the inverted crosses whole (91,7 %,
   fitness 2,85); level 4 stays at 96,60 (gate 100).
   77 passes whole (structured 0,934, random 3,381,
   bytes 924, editing 100 %/0, returns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   survival, inheritance and level 4 do not cross; bytes,
   inverted and 77 do. Confirmation at birth is now
   exhausted in its two forms; next, attack
   survival from another front that is not
   birth. 12 new tests in
   `tests/test_wsplang_round111_nano_balance_discount.py`.
   Round 112 (2026-12-15): the imagined gaze discounts
   the hurt like the step
   (`engine/nano_imagined_discount.py`, in the imagined
   value iteration the hurt is worth -effective_pain_price(),
   the price discounted by the hunger of now, instead of
   fixed -2; without new constants, piece for the whole life in
   training and evaluation; imagined_discount=False
   is 107 as is). Protocol of 86-97 without moving
   gates, 4020 trials: base107 trained and evaluated
   switched off reproduces 107 figure for figure (88,3 %,
   fitness 13,72, valor200 -9,68, level 4 96,60, bytes
   3005/3008). The candidate (mean imagined price 1,63
   in berries) survives less, 83,3 % (gate 90 %),
   fitness 11,82 over the gradient alone (-4,77);
   inheritance does not pass (valor200 -9,15 against -5,85 for the
   fresh with the same piece). Pieza_apagada on the
   candidate's bytes survives the same (83,3 %,
   fitness 11,67): the charge came in the store trained
   imagining discounted and in evaluation the piece is
   almost neutral. Without class 61,7 % and -40,73, shuffled class
   76,7 % and -32,68; the inverted stops crossing (81,7 %,
   fitness 0,50); level 4 stays at 96,57 (gate 100).
   77 passes whole (structured 0,934, random 3,381,
   bytes 924, editing 100 %/0, returns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   survival, inheritance, level 4 and inverted do not
   cross; bytes and 77 do. Imagining at the whole price
   taught a more prudent map that the body inherited.
   Next, the piece only in the heir's evaluation
   on the store of 107, or attack survival
   through hunger itself. 10 new tests in
   `tests/test_wsplang_round112_nano_imagined_discount.py`.

   Round 113 (2026-12-15): discounted imagination only
   in the heir
   (`engine/nano_eval_imagined_discount.py`, training and
   storing is 107 byte for byte and on being born from bytes the
   imagined gaze charges the hurt at
   -effective_pain_price(), reusing 112; without
   new constants; eval_imagined_discount=False is
   107 as is from the same bytes). Protocol of
   86-97 without moving gates, 3960 trials: base107 from
   the same bytes reproduces 107 figure for figure
   (88,3 %, fitness 13,72, valor200 -9,68, level 4
   96,60, bytes 3005/3008). The candidate (mean imagined
   price 1,64 in berries) survives the same,
   88,3 % (gate 90 %), fitness 12,62 over the
   gradient alone (-4,77); inheritance does not pass (valor200
   -9,55 against -5,62 for the fresh). Without class 65,0 % and
   -39,37, shuffled class 78,3 % and -31,50; the inverted
   stops crossing (88,3 %, fitness 1,92; in 107
   it crossed with 91,7 %); level 4 stays at 96,53 (gate
   100). 77 passes whole (structured 0,934, random
   3,381, bytes 924, editing 100 %/0, returns
   0,458/0,186). **Negative verdict under the pre-declared
   gate:** survival, inheritance, level 4 and
   inverted do not cross; bytes and 77 do. Discounted
   imagination is now exhausted in its two forms; next,
   attack survival through hunger itself. 10 new
   tests in
   `tests/test_wsplang_round113_nano_eval_imagined_discount.py`.

   Round 114 (2026-12-15): eating is worth according to hunger
   (`engine/nano_hungry_food.py`, in the value of a step
   eating is worth 1 + hunger, that is, hunger x
   P(eat | context) is added; whole imagined gaze; without
   new constants; hungry_food=False is 107 as
   is). Protocol of 86-97 without moving gates, 4020
   trials: base107 trained and evaluated switched off
   reproduces 107 figure for figure (88,3 %, fitness
   13,72, valor200 -9,68, level 4 96,60, bytes
   3005/3008). The candidate survives much less,
   66,7 % (gate 90 %), fitness 5,37 over the
   gradient alone (-4,77); inheritance does not pass (valor200
   -10,83 against -5,80 for the fresh with the same piece).
   Pieza_apagada from the same bytes survives 65,0
   %: the charge comes from training. Without class 61,7
   % and -43,18, shuffled class 70,0 % and -31,73; the
   inverted crosses whole (93,3 %, fitness 3,58); level
   4 stays at 97,07 (gate 100). 77 passes whole
   (structured 0,934, random 3,381, bytes 924, editing
   100 %/0, returns 0,458/0,186). **Negative verdict
   under the pre-declared gate:** survival,
   inheritance and level 4 do not cross; bytes, inverted and
   77 do. Next, the piece only in the heir's evaluation,
   or attack hunger through its rhythm. 10 new tests
   in
   `tests/test_wsplang_round114_nano_hungry_food.py`.

   Round 115 (2026-12-15): eating according to hunger only
   in the heir (`engine/nano_eval_hungry_food.py`,
   parent 107 byte for byte, heir adds hunger x
   P(eat | context); without new constants;
   eval_hungry_food=False is 107 from the same
   bytes). Protocol 86-97 without moving gates, 3960
   trials: base107 reproduces 107 figure for figure
   (88,3 %, fitness 13,72, valor200 -9,68, level 4
   96,60, bytes 3005/3008). The candidate survives
   81,7 % (gate 90 %), fitness 10,20; inheritance does not
   pass (valor200 -9,75 against -5,62). Without class
   55,0 % and -39,60, shuffled class 60,0 % and -33,50;
   inverted crosses whole (91,7 %, fitness 0,95);
   level 4 stays at 96,77 (gate 100). The whole 77
   (0,934, random 3,381, bytes 924, editing 100 %/0,
   returns 0,458/0,186). **Negative verdict under the
   pre-declared gate:** survival, inheritance and
   level 4 do not cross; bytes, inverted and 77 do.
   Eating according to hunger exhausted in its two forms;
   next, attack hunger through its rhythm. 10 new tests
   in
   `tests/test_wsplang_round115_nano_eval_hungry_food.py`.

   Round 116 (2026-12-16): felt hunger arrives with
   rhythm (`engine/nano_hunger_rhythm.py`, felt =
   (felt + bodily) / 2 after each step; the discount
   89 and the push 90 read the felt one, the body does not
   change; without new constants; hunger_rhythm=False
   is 107 as is). Protocol 86-97 without moving
   gates, 4080 trials: base107 reproduces 107
   figure for figure (88,3 %, fitness 13,72, valor200
   -9,68, level 4 96,60, bytes 3005/3008). The
   candidate survives 65,0 % (gate 90 %), fitness
   4,30; inheritance does not pass (valor200 -9,57 against
   -6,12 for the fresh with the piece). Pieza_apagada 68,3
   % and fitness 9,33: the charge comes above all from
   training. Without class 56,7 % and -43,38, shuffled class
   76,7 % and -28,28; inverted stops crossing
   (81,7 %, fitness -3,13); level 4 stays at 96,10
   (gate 100). The whole 77 (0,934, random 3,381,
   bytes 924, editing 100 %/0, returns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   survival, inheritance, level 4 and inverted do not
   cross; bytes and 77 do. The instantaneous peak was
   information, not noise. Next, the rhythm only in
   the heir, or leave hunger for another front. 10
   new tests in
   `tests/test_wsplang_round116_nano_hunger_rhythm.py`.

   Round 117 (2026-12-16): the heir does not roll the
   dice (`engine/nano_quiet_heir.py`, leaving hunger
   for exploration: parent 107 byte for byte with epsilon
   0,1, heir is born from bytes with epsilon 0, fresh
   keeps 0,02; without new constants; quiet_heir=
   False is 107 from the same bytes). Protocol
   86-97 without moving gates, 4080 trials: base107 and
   pieza_apagada reproduce 107 figure for figure
   (88,3 %, fitness 13,72, valor200 -9,68, level 4
   96,60, bytes 3005/3008). The candidate survives
   85,0 % (gate 90 %), fitness 14,53; inheritance does not
   pass (valor200 -8,25 against -5,62, it improves the
   -9,68). Without class 58,3 % and -38,48, shuffled class
   66,7 % and -30,98; inverted stops crossing (86,7 %,
   fitness 1,72); level 4 rises to 97,92 (gate 100),
   fitness 4+5 290,89 against 285,29. The whole 77
   (0,934, random 3,381, bytes 924, editing 100 %/0,
   returns 0,458/0,186). **Negative verdict under the
   pre-declared gate:** survival, inheritance,
   level 4 and inverted do not cross; bytes and 77 do.
   The dice were insurance: without them it hurts less
   early and is worth more, but it dies more in berries.
   Next, explore according to doubt, or the rhythm of
   hunger only in the heir. 10 new tests in
   `tests/test_wsplang_round117_nano_quiet_heir.py`.

   Round 118 (2026-12-16): explore according to doubt
   (`engine/nano_doubtful_explore.py`, parent 107 byte for
   byte with epsilon 0,1, heir is born from bytes with
   epsilon = 0,02 x sustained direction surprise
   from 83, fresh keeps 0,02 blindly; without
   new constants; doubtful_explore=False is 107
   from the same bytes). Protocol 86-97 without moving
   gates, 4260 trials: base107 and pieza_apagada
   reproduce 107 figure for figure (88,3 %, fitness
   13,72, valor200 -9,68, level 4 96,60, bytes
   3005/3008) and sin_dados reproduces 117 (85,0 %,
   fitness 14,53, valor200 -8,25). The candidate
   (mean epsilon 0,00297 in berries) survives 86,7 %
   (gate 90 %), fitness 13,80; inheritance does not pass
   (valor200 -8,60 against -5,62, between the two
   extremes). Without class 50,0 % and -42,58, shuffled class
   80,0 % and -28,42; inverted rises to 88,3 %
   and fitness 4,18 without crossing whole; level 4 stays at
   97,95 (gate 100), fitness 4+5 289,70 against
   285,29. The whole 77 (0,934, random 3,381, bytes 924,
   editing 100 %/0, returns 0,458/0,186). **Negative
   verdict under the pre-declared gate:**
   survival, inheritance, level 4 and inverted do not
   cross; bytes and 77 do. The insurance concentrated
   after refutations buys one seed over not
   rolling dice, not the life of blind dice.
   Next, the rhythm of hunger only in the heir
   on the store of 107. 11 new tests in
   `tests/test_wsplang_round118_nano_doubtful_explore.py`.

   Round 119 (2026-12-16): the rhythm of hunger only in
   the heir (`engine/nano_eval_hunger_rhythm.py`,
   parent 107 byte for byte feeling instantly,
   heir is born from bytes feeling at the rhythm of means
   from 116, fresh feels instantly; without new
   constants; eval_hunger_rhythm=False is 107 from
   the same bytes). Protocol 86-97 without moving
   gates, 4020 trials: base107 and pieza_apagada
   reproduce 107 figure for figure (88,3 %, fitness
   13,72, valor200 -9,68, level 4 96,60, bytes
   3005/3008). The candidate (mean felt-bodily
   deviation 0,0183 in berries) survives 81,7 %
   (gate 90 %), fitness 8,47; inheritance does not pass
   (valor200 -9,57 against -5,62). Without class 58,3 % and
   -39,50, shuffled class 70,0 % and -34,92; inverted
   stops crossing whole (85,0 %, fitness -2,28);
   level 4 stays at 96,52 (gate 100), fitness 4+5
   285,35 against 285,29. The whole 77 (0,934, random
   3,381, bytes 924, editing 100 %/0, returns
   0,458/0,186). **Negative verdict under the pre-declared
   gate:** survival, inheritance, level 4
   and inverted do not cross; bytes and 77 do. The rhythm
   of hunger is now exhausted in its two forms (116
   whole life 65,0 %, heir only 81,7 %): the
   instantaneous peak was information also for the
   child. Next, leave hunger and
   exploration for another front. 12 new tests in
   `tests/test_wsplang_round119_nano_eval_hunger_rhythm.py`.

   Round 120 (2026-12-16): the imagined gaze composes
   the state (`engine/nano_composed_gaze.py`, imagined
   state (previous outcome, sense), 60 states
   instead of the 12 of 91, announced outcome from
   (previous outcome, sense, action) and next
   sense from (sense, action, outcome), whole price
   and discount 0,9 without moving, whole life; without
   new constants; composed_gaze=False is 107 as
   is). Protocol 86-97 without moving gates, 4020
   trials: base107 reproduces 107 figure for figure
   (88,3 %, fitness 13,72, valor200 -9,68, level 4
   96,60, bytes 3005/3008). The candidate (mean imagined
   future 0,857 in berries) survives 86,7 %
   (gate 90 %), eats 54,35 with 42,87 hurts, fitness
   11,95; inheritance does not pass (valor200 -9,38 against
   -5,88 for the fresh with the same piece). Pieza_apagada
   survives 76,7 % with fitness 5,22: the charge comes
   from the map trained imagining composed, and switching on
   the piece in the heir buys ten points of life
   over its own map without reaching 107. Without class
   63,3 % and -41,57, shuffled class 78,3 % and -25,53;
   inverted survives 95,0 % but fitness -5,75, under
   the gradient, it does not cross whole; level 4 stays at
   96,95 (gate 100), fitness 4+5 287,53 against
   285,29. The whole 77 (0,934, random 3,381, bytes 924,
   editing 100 %/0, returns 0,458/0,186). **Negative
   verdict under the pre-declared gate:**
   survival, inheritance, level 4 and inverted do not
   cross; bytes and 77 do. Next, the composed
   gaze only in the heir on the store of
   107, or leave for another front. 11 new tests in
   `tests/test_wsplang_round120_nano_composed_gaze.py`.

   Round 121 (2026-12-16): the composed gaze only in
   the heir (`engine/nano_eval_composed_gaze.py`,
   parent 107 byte for byte with the gaze of 91 and
   heir imagining the composed state of 120,
   60 states; without new constants;
   eval_composed_gaze=False is 107 as is).
   Protocol 86-97 without moving gates, 4020 trials:
   base107 and pieza_apagada reproduce 107 figure for
   figure (88,3 %, fitness 13,72, valor200 -9,68, level
   4 96,60, bytes 3005/3008). The candidate (mean imagined
   future 0,764 in berries) survives 85,0 %
   (gate 90 %), eats 48,78 with 36,83 hurts, fitness
   17,62; inheritance improves and does not pass (valor200 -8,17
   against -5,62 for the fresh). Without class 48,3 % and
   -44,32, shuffled class 66,7 % and -28,48; inverted
   crosses whole (93,3 %, fitness 1,63); level 4 stays
   at 96,55 (gate 100), fitness 4+5 285,45 against
   285,29. The whole 77 (0,934, random 3,381, bytes 924,
   editing 100 %/0, returns 0,458/0,186). **Negative
   verdict under the pre-declared gate:**
   survival, inheritance and level 4 do not cross; bytes,
   inverted and 77 do. The composed gaze is now
   exhausted in its two forms (120 whole life 86,7 %,
   heir only 85,0 %). Next, leave for another
   front. 10 new tests in
   `tests/test_wsplang_round121_nano_eval_composed_gaze.py`.

   Round 122 (2026-12-16): consolidate on eating or hurting
   (`engine/nano_event_rules.py`, whole organism of 107
   and the store writes its rules after each
   heartbeat in which it eats or hurts, in addition to the rhythm of every
   50 heartbeats and closing on storing; without new
   constants; event_rules=False is 107 as is).
   Protocol 86-97 without moving gates, 4020 trials:
   base107 switched off reproduces 107 figure for figure
   (88,3 %, fitness 13,72, valor200 -9,68, level 4
   96,60, bytes 3005/3008). The candidate (84,35
   event writes in berries) survives 81,7 %
   (gate 90 %), eats 47,35 with 37,00 hurts, fitness
   14,18; inheritance does not pass (valor200 -10,23 against
   -5,70 for the fresh with the piece). Pieza_apagada
   survives the same (81,7 %, fitness 11,97): the charge
   came in the trained map. Without class 65,0 % and
   -41,65, shuffled class 61,7 % and -34,45; inverted
   stops crossing whole (81,7 %, fitness 0,18); level
   4 stays at 96,28 (gate 100), fitness 4+5 286,33
   against 285,29. The whole 77 (0,934, random 3,381,
   bytes 924, editing 100 %/0, returns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   survival, inheritance, level 4 and inverted do not
   cross; bytes and 77 do. Consolidating early is not
   consolidating well. Next, the piece only in the
   heir on the store of 107, or leave for another
   front. 10 new tests in
   `tests/test_wsplang_round122_nano_event_rules.py`.


   Round 123 (2026-12-16): consolidate at the event only in
   the heir (`engine/nano_eval_event_rules.py`, parent
   107 byte for byte consolidating at rhythm and heir
   writing the rules after each heartbeat in which it eats or
   hurts, in addition to the rhythm of every 50 heartbeats; without
   new constants; eval_event_rules=False is 107
   as is). Protocol 86-97 without moving gates, 3660
   trials: base107 and pieza_apagada reproduce 107
   figure for figure (88,3 %, fitness 13,72, valor200 -9,68,
   level 4 96,60, bytes 3005/3008). The candidate (89,85
   event writes in berries) survives the same,
   88,3 % (gate 90 %), eats 50,18 with 39,67 hurts,
   fitness 15,02; inheritance improves barely and does not pass
   (valor200 -9,52 against -5,62 for the fresh). Without class
   53,3 % and -43,73, shuffled class 60,0 % and -30,20;
   inverted crosses whole just at the gate (90,0 %,
   fitness 2,78); level 4 stays at 96,07 (gate 100),
   fitness 4+5 283,15 against 285,29. The whole 77
   (0,934, random 3,381, bytes 924, editing 100 %/0,
   returns 0,458/0,186). **Negative verdict under the
   pre-declared gate:** survival, inheritance and
   level 4 do not cross; bytes, inverted and 77 do.
   Consolidating at the event is now exhausted in its two forms
   (122 whole life 81,7 %, heir only 88,3 % as in
   107): neutral in life, it buys fitness. Next,
   leave for another front. 10 new tests in
   `tests/test_wsplang_round123_nano_eval_event_rules.py`.

   Round 124 (2026-12-17): refresh the gaze on eating
   or hurting (`engine/nano_event_gaze.py`, organism of
   107 whole and the imagined table is invalidated after each
   heartbeat in which it eats or hurts, recalculating itself at the
   next decision in addition to the rhythm of every 50
   heartbeats; without new constants; event_gaze=False is
   107 as is). Protocol 86-97 without moving gates,
   4020 trials: base107 switched off reproduces 107 figure
   for figure (88,3 %, fitness 13,72, valor200 -9,68,
   level 4 96,60, bytes 3005/3008). The candidate
   (78,27 event refreshes in berries) survives
   73,3 % (gate 90 %), eats 42,87 with 35,40 hurts,
   fitness 8,73; inheritance does not pass (valor200 -9,92
   against -6,37 for the fresh with the piece). Pieza_apagada
   survives 76,7 % with fitness 10,88: the charge comes
   from the map trained refreshing and from refreshing when
   evaluating. Without class 55,0 % and -45,88, shuffled class
   71,7 % and -26,70; inverted crosses whole just at the
   gate (90,0 %, fitness 2,45); level 4 stays at
   96,70 (gate 100), fitness 4+5 286,45 against
   285,29. The whole 77 (0,934, random 3,381, bytes 924,
   editing 100 %/0, returns 0,458/0,186). **Negative
   verdict under the pre-declared gate:**
   survival, inheritance and level 4 do not cross; bytes,
   inverted and 77 do. Imagining with the map just
   touched by the event charges. Next, the piece only
   in the heir on the store of 107, or leave for
   another front. 11 new tests in
   `tests/test_wsplang_round124_nano_event_gaze.py`.

   Round 125 (2026-12-17): refresh the gaze only in
   the heir (`engine/nano_eval_event_gaze.py`, parent
   107 byte for byte imagining at rhythm and heir
   invalidating the imagined table after each heartbeat in
   which it eats or hurts, in addition to the rhythm of every 50
   heartbeats; without new constants; eval_event_gaze=False
   is 107 as is). Protocol 86-97 without moving
   gates, 3660 trials: base107 and pieza_apagada
   reproduce 107 figure for figure (88,3 %, fitness
   13,72, valor200 -9,68, level 4 96,60, bytes
   3005/3008). The candidate (85,13 event refreshes
   in berries) survives 83,3 % (gate 90 %), eats 47,25
   with 37,88 hurts, fitness 13,15; inheritance improves and
   does not pass (valor200 -9,10 against -5,62 for the fresh).
   Without class 55,0 % and -41,83, shuffled class 63,3 % and
   -34,25; inverted stops crossing whole (88,3 %,
   fitness 0,22); level 4 stays at 96,55 (gate 100),
   fitness 4+5 284,65 against 285,29. The 77 in full
   (0,934, chance 3,381, bytes 924, editing 100 %/0,
   turns 0,458/0,186). **Negative verdict under the
   pre-declared gate:** survival, inheritance,
   level 4 and inverted do not cross; bytes and the 77 do.
   Refreshing the gaze at the event is exhausted in its
   two forms (124 whole life 73,3 %, heir only
   83,3 %): imagining with the map just touched by the
   event also charges the heir. Next, move out to
   another front. 11 new tests in
   `tests/test_wsplang_round125_nano_eval_event_gaze.py`.

   Round 126 (2026-12-17): the gradient filtered by
   memory (`engine/nano_filtered_gradient.py`,
   the organism of 107 in full and the bonus of the gradient
   of an action cancelled when the store announces
   for that action more probability of hurting than of
   eating; no new constants; filtered_gradient=
   False is 107 as-is). Protocol 86-97 without
   moving gates, 4020 trials: base107 off
   reproduces 107 figure by figure (88,3 %, fitness
   13,72, valor200 -9,68, level 4 96,60, bytes
   3005/3008). The candidate (366,95 bonuses cancelled in
   berries) survives 70,0 % (gate 90 %), eats 28,62
   with 21,23 hurts, fitness 21,15: it hurts half as much and
   eats half as much, it dies avoiding; inheritance improves
   a lot and does not pass (valor200 -4,65 against -3,05 of the
   fresh with the piece). Pieza_apagada 80,0 % and 10,75;
   without class 50,0 % and -38,02, shuffled class 83,3 % and
   -11,02; inverted does not cross in full (76,7 %, fitness
   17,07); level 4 stays at 91,72 (gate 100),
   fitness 4+5 280,05 against 285,29. The 77 in full
   (0,934, chance 3,381, bytes 924, editing 100 %/0,
   turns 0,458/0,186). **Negative verdict under the
   pre-declared gate:** survival, inheritance,
   level 4 and inverted do not cross; bytes and the 77 do. The
   push toward the nearby berry, also the poisonous one,
   was buying life: announcing hurting more than eating is the
   normal thing far from the berry. Next, the piece only
   in the heir, the filter only with certain hurt, or
   move out to another front. 11 new tests in
   `tests/test_wsplang_round126_nano_filtered_gradient.py`.

   Round 127 (2026-12-17): filtering the gradient only
   in the face of certain hurt
   (`engine/nano_certain_filtered_gradient.py`,
   the organism of 107 in full and the gradient bonus
   cancelled only when hurting is at least 80 % among
   the announced decisive outcomes, the precision
   that the store demands of a rule; amendment declared
   before measuring: P(hurting) > 1/2 was inert because the
   sense carries no distance;
   certain_filtered_gradient=False is 107 as-is).
   Protocol 86-97 without moving gates, 4020 trials:
   base107 off reproduces 107 figure by figure
   (88,3 %, fitness 13,72, valor200 -9,68, level 4
   96,60, bytes 3005/3008). The candidate cancels only
   0,25 bonuses in berries (126 cancelled 366,95):
   it survives 88,3 % (gate 90 %), eats 51,70 with
   41,17 hurts, fitness 13,53; inheritance does not pass
   (valor200 -9,95 against -4,12 of the fresh with the
   piece, which cancels 169,85 with the young store).
   Pieza_apagada 86,7 % and 12,52; without class 60,0 % and
   -38,87, shuffled class 71,7 % and -29,80; inverted
   does not cross in full (83,3 %, fitness -3,15); level 4
   stays at 96,73 (gate 100), fitness 4+5 285,57
   against 285,29. The 77 in full (0,934, chance 3,381,
   bytes 924, editing 100 %/0, turns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   survival, inheritance, level 4 and inverted do not
   cross; bytes and the 77 do. Between the wide filter of
   126, which kills by avoiding, and the certain one, which in the
   heir almost never fires, there is no honest threshold
   left to look for without adjusting by hand. Next,
   the piece of 126 only in the heir, or move out to
   another front. 12 new tests in
   `tests/test_wsplang_round127_nano_certain_filtered_gradient.py`.

   Round 128 (2026-12-17): filtering the gradient only
   in the heir
   (`engine/nano_eval_filtered_gradient.py`, parent 107
   byte by byte and only the heir cancels the bonus when
   the store announces more hurting than eating, piece of
   126; eval_filtered_gradient=False is 107 as-is
   from the same bytes). Protocol 86-97 without moving
   gates, 4020 trials: base107 and pieza_apagada
   reproduce 107 figure by figure (88,3 %, fitness
   13,72, valor200 -9,68, level 4 96,60, bytes
   3005/3008). The candidate (313,13 bonuses cancelled)
   survives 70,0 % (gate 90 %), like 126, eats
   30,62 with 22,50 hurts, fitness 20,62; inheritance
   valor200 -5,28 against -5,62 of the fresh does pass and
   dolores200 does, but comidas200 7,65 against 10,02
   does not, the guard falls. Without class 56,7 % and -40,03, shuffled
   class 71,7 % and -16,35; inverted does not cross in full
   (85,0 %, fitness 10,00); level 4 stays at 91,63
   (gate 100), fitness 4+5 280,70 against 285,29.
   The 77 in full (0,934, chance 3,381, bytes 924, editing
   100 %/0, turns 0,458/0,186). **Negative verdict
   under the pre-declared gate:** survival,
   inheritance in full, level 4 and inverted do not cross;
   bytes and the 77 do. Filtering the gradient exhausted in
   its three forms; the charge is from the filter when choosing,
   not from the map trained while filtering. Next, move out to
   another front. 11 new tests in
   `tests/test_wsplang_round128_nano_eval_filtered_gradient.py`.

   Round 129 (2026-12-17): the class bit, written
   as a rule (`engine/nano_kind_bit.py`, share by class
   grouping directions from the rows of the store,
   moving toward what is sensed adds 0,3*share and moving away
   subtracts; kind_bit=False is 107 as-is). Protocol
   86-97 without moving gates, 4020 trials: base107
   reproduces 107 figure by figure (88,3 %, fitness
   13,72, valor200 -9,68, level 4 96,60, bytes
   3005/3008). The candidate survives 93,3 % (gate
   90 %), eats 51,88 with 29,63 hurts, fitness 39,28;
   pieza_apagada 88,3 % and 10,78. Level 4 crosses in full
   with 112,58 meals (gate 100) and inverted crosses in
   full (96,7 %, fitness 112,42); bytes 3004/3008.
   Without class 56,7 % and -40,33, shuffled class 63,3 % and
   -36,65. But inheritance does not pass: valor200 -5,27
   against 17,68 of the fresh with the piece (in berries
   102,57 meals, 1,02 hurts, fitness 143,87),
   comidas200 and dolores200 do not either. Share0 1,0 always,
   share1 mean -0,12, correct signs 45/60: the
   second slot is class in berries and "near" in levels
   and the alias contaminates the inherited bit; level 5 falls to
   37,92 meals against 94,28 base107. The 77 in full
   (0,934, chance 3,381, bytes 924, editing 100 %/0,
   turns 0,458/0,186). **Negative verdict under the
   pre-declared gate:** inheritance does not cross;
   survival, level 4, bytes, inverted and the 77 do.
   Writing the bit buys the life that eighteen rounds
   of adjustment did not buy; the alias between worlds charges.
   Next, counting the bit only with own outcomes
   from birth, or separating the meaning of the
   second slot. 11 new tests in
   `tests/test_wsplang_round129_nano_kind_bit.py`.

   Round 130 (2026-12-17): the bit counted only with
   own outcomes from birth
   (`engine/nano_own_kind_bit.py`, share by class of the
   own ate/hurt when moving toward what is sensed,
   heir is born with counts at zero and does not reconstruct the
   bit from the inherited rows; own_kind_bit=False is
   129 as-is). Protocol 86-97 without moving gates, 4560
   trials: base129 reproduces 129 figure by figure
   (93,3 %, fitness 39,28, valor200 -5,27, level 4
   112,58, bytes 3004/3008) and base107 reproduces 107 (88,3 %,
   13,72, -9,68, 96,60, 3005/3008). The candidate
   survives 95,0 % (gate 90 %), eats 113,38 with 1,07
   hurts, fitness 158,75, above the fresh with the piece
   (86,7 %, 102,57, 1,02, 143,87); pieza_apagada 78,3 %
   and 5,30. Level 4 crosses in full with 112,15 meals
   (gate 100) and inverted crosses in full (100 %, 119,57
   meals, 1,08 hurts, fitness 167,40); bytes
   3005/3008. Without class 56,7 % and -40,33, shuffled class
   20,0 % and -14,70. Inheritance almost in full: valor200
   20,02 against 17,68 of the fresh and comidas200 22,08
   against 19,68 pass, but dolores200 1,033 against
   1,000 does not pass the guard, by 0,033. Own share on
   closing training share0 1,0, share1 mean
   +0,199, signs 0/60: the alias charges when counting in
   mixed worlds and level 5 is still fallen (39,20 against
   94,28 base107). The 77 in full (0,934, chance 3,381,
   bytes 924, editing 100 %/0, turns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   the dolores200 guard does not cross; survival,
   valor200, comidas200, level 4, bytes, inverted and the
   77 do. Forgetting the inherited bit was the piece; the
   alias when counting in mixed worlds remains. Next,
   separating the meaning of the second slot by sensed world,
   or restarting the own count when the sensed world
   changes. 13 new tests in
   `tests/test_wsplang_round130_nano_own_kind_bit.py`.

   Round 131 (2026-12-18): the own count restarts
   on contradicting itself (`engine/nano_epoch_kind_bit.py`, if
   an own decisive outcome contradicts the sign of
   share of its class, the count of that class starts
   anew with only that outcome; epoch_kind_bit=False is
   130 as-is). Protocol 86-97 without moving gates,
   4560 trials: base130 reproduces 130 figure by figure
   (95,0 %, fitness 158,75, valor200 20,02, dolores200
   1,033, level 4 112,15, bytes 3005/3008) and base107 reproduces
   107 (88,3 %, 13,72, -9,68, 96,60, 3005/3008). The
   candidate survives 100 % (gate 90 %), eats 119,62
   with 1,28 hurts, fitness 167,05, above the fresh with
   the piece (86,7 %, 102,57, 1,02, 143,87, identical to
   130); pieza_apagada 80,0 % and 1,20, dolores200
   15,88. Level 4 crosses in full with 113,12 meals
   (gate 100), 0,67 hurts; inverted crosses in full and
   identical to 130 (100 %, 119,57, 1,08, 167,40),
   it never restarts with class 0 poisonous; bytes
   2983/3008. Without class 56,7 % and -40,33; shuffled class
   0,0 % and -2,13, the declared risk. Inheritance:
   valor200 20,95 against 17,68 and comidas200 23,38
   against 19,68 pass, but dolores200 1,217 against
   1,000 does not pass the guard, worse than 130. The alias when
   counting is resolved in training: share by
   phase [0, +1] after level 2, [+1, -1] after berries with
   signs 60/60, [+1, +0,10] after level 3 and [+1, -1]
   after berries, level 4 and level 5; training hurts 14,10
   against 188,13, although it dies more (3,73 against
   1,40) and eats less (541,00 against 592,67); level 5
   is still fallen (38,50 against 94,28 base107). The 77
   in full (0,934, chance 3,381, bytes 924, editing
   100 %/0, turns 0,458/0,186). **Negative verdict
   under the pre-declared gate:** only the dolores200 guard
   does not cross; survival, valor200,
   comidas200, level 4, bytes, inverted and the 77 do. What
   the parent avoids by living, the heir pays in
   its first 200 heartbeats: the clean store warns
   less. Next, that the epoch bit travel in
   the bytes, or separating the meaning by sensed world
   preserving the warning. 14 new tests in
   `tests/test_wsplang_round131_nano_epoch_kind_bit.py`.

   Round 132 (2026-12-18): the epoch bit travels in
   the bytes (`engine/nano_traveling_epoch_bit.py`, on
   saving 4 counted bytes are added with the own decisive counts by class capped at 255 and the
   heir is born seeded with them;
   epoch_bit_travels=False is 131 as-is with identical
   bytes). Protocol 86-97 without moving gates, 4560
   trials: base131 reproduces 131 figure by figure
   (100 %, fitness 167,05, valor200 20,95, dolores200
   1,217, level 4 113,12, bytes 2983/3008) and base107 reproduces
   107 (88,3 %, 13,72, -9,68, 96,60, 3005/3008); the
   training of the candidate is identical to that of base131
   (541,00 meals, 14,10 hurts), as was declared. The
   candidate (counts that travel [255, 0, 0, 1,98],
   heir is born with share [+1, -1], signs 60/60)
   survives 100 % (gate 90 %), eats 120,05 with 0,38
   hurts, fitness 169,28, above the fresh with the piece
   (86,7 %, 102,57, 1,02, 143,87, identical to 131);
   pieza_apagada 80,0 % and 1,20, dolores200 15,88,
   identical to 131. Inheritance in full: valor200 23,20
   against 17,68, comidas200 23,90 against 19,68 and
   dolores200 0,350 against 1,000; the guard that had been falling
   since 130 crosses with margin. Level 4 crosses in full
   with 107,53 meals (gate 100), 1,80 hurts,
   although it charges against base131 (113,12), the declared
   risk; inverted crosses in full and improves (100 %,
   120,47, 0,03, 170,40); bytes 2987/3012. Without class
   56,7 % and -40,33; shuffled class 0,0 % and -1,37, eats
   1,13. Level 5 is still fallen and charges more (32,08 against
   38,50 base131 and 94,28 base107, fitness 4+5 229,78
   against 246,41 and 285,29). The 77 in full (0,934, chance
   3,381, bytes 924, editing 100 %/0, turns
   0,458/0,186). **Positive verdict under the pre-declared
   gate:** survival, inheritance in full with
   its two guards, level 4, bytes, inverted and the 77
   cross; the berries gate is crossed in full for the
   first time. What the parent avoided by living the heir no longer
   pays: it is born knowing. Next, separating
   the meaning of the second slot by sensed world
   so that the bit that travels does not charge in the levels, or
   raising the world to force composition. 12 new
   tests in
   `tests/test_wsplang_round132_nano_traveling_epoch_bit.py`.

   Round 133 (2026-12-18): sensed danger separates the
   meaning of the bit
   (`engine/nano_danger_silenced_bit.py`, as soon as
   danger crosses the membrane in this life the bit stops
   commanding and counting; the latch is live state and
   does not travel, the heir is born without it;
   danger_silences_bit=False is 132 as-is with
   identical bytes). Amendment declared before the
   demo: raising the world composing side and class in the
   ring turned out lethal by geometry in smoke of 3
   seeds (the nearest on each side poisonous at the
   same time, oscillation at the antipode even knowing the
   law), that form was abandoned. Protocol 86-97, gate
   of 132 without moving plus level 5 >= 90, 4560 trials:
   base132 reproduces 132 figure by figure (100 %,
   fitness 169,28, valor200 23,20, dolores200 0,350,
   level 4 107,53, level 5 32,08, bytes 2987/3012) and
   base107 reproduces 107 (88,3 %, 13,72, -9,68, 96,60, 94,28,
   3005/3008). The candidate trains better (589,73
   meals and 12,02 hurts against 541,00 and 14,10), the
   latch closes at heartbeat 4005 and the count that
   travels stays frozen in the clean berries bit
   ([219,83, 0, 0, 1,98], signs 60/60). Berries 100 %,
   120,43 meals, 0,08 hurts, fitness 170,27, above
   the fresh (86,7 %, 102,57, 1,02, 143,87);
   pieza_apagada 70,0 % and -0,80. Inheritance in full with
   more margin: valor200 23,78 against 17,68,
   comidas200 23,88 against 19,68, dolores200 0,050
   against 1,000. Inverted in full and identical to
   132 (100 %, 120,47, 0,03, 170,40); bytes 2996/3012
   with no new bytes. Without class 56,7 % and -40,33; shuffled
   class 0,0 % and -1,00. Level 5 heals in full:
   94,08 meals (gate 90) against 32,08 base132 and
   94,28 base107, 100 % survival, 9,12
   applications before the latch; fitness 4+5 285,56
   against 229,78 and 285,29. But level 4 falls: 98,58
   against gate 100 and 107,53 base132; what
   was buying there was the bit reading "near" where the
   smell tells the truth. The 77 in full (0,934, chance 3,381,
   bytes 924, editing 100 %/0, turns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   only level 4 does not cross, by 1,42 meals;
   survival, inheritance in full, level 5, bytes,
   inverted and the 77 do. Next, two counts by
   sensed world (class bit and "near" bit, each
   one traveling), or a latch that distinguishes the level
   where the smell lies. 11 new tests in
   `tests/test_wsplang_round133_nano_danger_silenced_bit.py`.

   Round 134 (2026-12-18): two counts by sensed world
   (`engine/nano_two_world_bits.py`, class bit without
   sensed danger and "near" bit after the latch,
   each one counting own outcomes by epoch and
   traveling in 4 counted bytes; two_world_bits=False
   is 133 as-is with identical bytes). Protocol
   86-97, gate without moving (berries >= 90 %, inheritance
   in full, level 4 >= 100, level 5 >= 90, bytes
   <= 4096, inverted in full, the 77 in full), 4560
   trials: base133 reproduces 133 figure by figure
   (100 %, fitness 170,27, valor200 23,78, dolores200
   0,050, level 4 98,58, level 5 94,08, bytes
   2996/3012) and base107 reproduces 107 (88,3 %, 13,72, -9,68,
   96,60, 94,28, 3009/3012). The candidate trains worse
   (556,30 meals against 589,73), latch at
   heartbeat 4005, clean class count ([219,83, 0, 0,
   1,98], signs 60/60) and "near" count of a single side
   ([95,17, 0, 0, 0], share [+1, 0]). Berries 100 %,
   120,47 meals, 0,20 hurts, fitness 170,07, above
   the fresh (86,7 %, 102,57, 1,02, 143,87);
   pieza_apagada 71,7 % and -1,77. Inheritance in full:
   valor200 23,75 against 17,68, comidas200 24,02
   against 19,68, dolores200 0,133 against 1,000.
   Inverted in full (100 %, 120,47, 0,03, 170,40);
   bytes 2977/3016. Without class 56,7 % and -40,33; shuffled
   class 0,0 % and -1,13. Level 4 heals in full:
   113,82 meals (gate 100) against 98,58 base133.
   But level 5 falls: 37,85 against gate 90 and 94,08
   base133; fitness 4+5 245,66 against 285,56 and
   285,29. The 77 in full (0,934, chance 3,381, bytes 924,
   editing 100 %/0, turns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   only level 5 does not cross; survival, inheritance
   in full, level 4, bytes, inverted and the 77 do. Two
   sensed worlds are not enough: levels 4 and 5
   feel the same through danger and are distinguished by whether
   the smell tells the truth. Next, a latch that
   distinguishes the level where the smell lies, sensed by
   one's own life. 11 new tests in
   `tests/test_wsplang_round134_nano_two_world_bits.py`.

   Round 135 (2026-12-18): direction doubt lowers
   the "near" bit (`engine/nano_doubted_near_bit.py`,
   bonus after the latch multiplied by the complement confidence
   of the gradient weight of 82,
   (0,3 - weight) / 0,2; class bit in berries in full,
   counting does not change, no new bytes;
   doubted_near_bit=False is 134 as-is with identical
   bytes). Protocol 86-97, gate without moving
   (berries >= 90 %, inheritance in full, level 4 >= 100,
   level 5 >= 90, bytes <= 4096, inverted in full, the
   77 in full), 4560 trials: base134 reproduces 134
   figure by figure (100 %, fitness 170,07, valor200
   23,75, dolores200 0,133, level 4 113,82, level 5
   37,85, bytes 2977/3016) and base107 reproduces 107 (88,3 %,
   13,72, -9,68, 96,60, 94,28, 3009/3012). The
   candidate trains better (586,22 meals against
   556,30), latch at heartbeat 4005, clean class
   count and "near" count of a single side ([107,28, 0, 0,
   0]). Berries 100 %, 120,50 meals, 0,20 hurts,
   fitness 170,10; pieza_apagada 60,0 % and -2,78.
   Inheritance in full: valor200 23,47 against 17,68,
   comidas200 23,77 against 19,68, dolores200 0,150
   against 1,000. Inverted in full (100 %, 120,47,
   0,03, 170,40); bytes 3010/3016. Without class 56,7 % and
   -40,33; shuffled class 0,0 % and -0,98. Level 4 crosses
   in full: 107,22 meals (gate 100), mean
   confidence 0,655. Level 5 recovers from 37,85 to 79,68
   but does not cross gate 90, mean confidence 0,218,
   mean surprise 0,308; fitness 4+5 281,56 against
   245,66 base134 and 285,29 base107. The 77 in full
   (0,934, chance 3,381, bytes 924, editing 100 %/0,
   turns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   only level 5 does not cross; survival, inheritance
   in full, level 4, bytes, inverted and the 77 do. Doubt
   distinguishes the levels but lowering in
   proportion leaves too much bit where the smell lies.
   Next, that doubt fall completely silent on crossing its
   bound 0,3, or counting the "near" bit only when
   moving toward what is sensed really brings closer. 12 new
   tests in
   `tests/test_wsplang_round135_nano_doubted_near_bit.py`.

   Round 136 (2026-12-18): the doubt latch silences the
   "near" bit (`engine/nano_doubt_latched_near_bit.py`,
   bit in full like 134 while direction
   surprise does not cross the high bound 0,3 of 82, and on
   crossing it after the danger latch it falls completely silent for
   the rest of life like 133; class bit in
   berries in full, live latch that does not travel, counting does not
   change, no new bytes;
   doubt_latched_near_bit=False is 135 as-is with
   identical bytes). Protocol 86-97, gate without moving
   (berries >= 90 %, inheritance in full, level 4 >= 100,
   level 5 >= 90, bytes <= 4096, inverted in full, the
   77 in full), 4560 trials: base135 reproduces 135
   figure by figure (100 %, fitness 170,10, valor200
   23,47, dolores200 0,150, level 4 107,22, level 5
   79,68, bytes 3010/3016) and base107 reproduces 107 (88,3 %,
   13,72, -9,68, 96,60, 94,28, 3009/3012). The
   candidate trains like 133 (589,82 meals and
   11,93 hurts), latch closed at heartbeat
   4008,98 of training in the 60 seeds,
   clean class count and "near" count of a single side
   ([109,52, 0, 0, 0]). Berries 100 %, 120,43 meals,
   0,08 hurts, fitness 170,27; pieza_apagada 70,0 %
   and -0,72. Inheritance in full: valor200 23,78 against
   17,68, comidas200 23,88 against 19,68, dolores200
   0,050 against 1,000. Inverted in full (100 %,
   120,47, 0,03, 170,40); bytes 3001/3016. Without class
   56,7 % and -40,33; shuffled class 0,0 % and -1,00.
   Level 5 heals in full: 94,23 meals (gate 90),
   latch at heartbeat 12,37 in the 60 seeds.
   But level 4 falls: 99,07 against gate 100,
   latch also in the 60 seeds at heartbeat
   44,28; fitness 4+5 286,57 against 281,56 base135
   and 285,29 base107. The 77 in full (0,934, chance 3,381,
   bytes 924, editing 100 %/0, turns 0,458/0,186).
   **Negative verdict under the pre-declared gate:**
   only level 4 does not cross, by 0,93 meals;
   survival, inheritance in full, level 5, bytes,
   inverted and the 77 do. The latch without reopening does not
   distinguish, it only arrives earlier in 5 than in 4.
   Next, latch with reopening at the low bound
   0,1 of 82, or counting the "near" bit only
   when moving toward what is sensed really brings closer.
   11 new tests in
   `tests/test_wsplang_round136_nano_doubt_latched_near_bit.py`.

   Round 137 (2026-12-18): the doubt latch reopens
   at the low bound (`engine/nano_reopening_doubt_latch.py`,
   closes at the high bound 0,3 of 82 like 136 and
   reopens at the low bound 0,1, hysteresis between the two
   existing bounds with no new constant; closed the "near"
   bit falls completely silent, open it commands in full, class
   bit in berries in full, live latch that does not travel,
   counting does not change, no new bytes;
   reopening_doubt_latch=False is 136 as-is with
   identical bytes). Protocol 86-97, gate without moving
   (berries >= 90 %, inheritance in full, level 4 >= 100,
   level 5 >= 90, bytes <= 4096, inverted in full, the
   77 in full), 4560 trials: base136 reproduces 136
   figure by figure (100 %, fitness 170,27, valor200
   23,78, dolores200 0,050, level 4 99,07, level 5
   94,23, bytes 3001/3016) and base107 reproduces 107 (88,3 %,
   13,72, -9,68, 96,60, 94,28, 3009/3012). The
   candidate trains better than base136 (595,57 meals
   and 12,15 hurts), first closing at heartbeat
   4008,98 in the 60 seeds, 41,67 reopenings when
   training, clean class count and "near" count of a single
   side ([114,72, 0, 0, 0]). Berries 100 %, 120,22
   meals, 0,12 hurts, fitness 169,98;
   pieza_apagada 65,0 % and -2,25. Inheritance in full:
   valor200 23,67 against 17,68, comidas200 23,80
   against 19,68, dolores200 0,067 against 1,000.
   Inverted in full (100 %, 120,47, 0,03, 170,40);
   bytes 3004/3016. Without class 56,7 % and -40,33; shuffled
   class 0,0 % and -1,00. Level 4 heals in full:
   108,63 meals (gate 100), 17,80 reopenings,
   199,63 heartbeats closed. Level 5 crosses by 0,60:
   90,60 meals (gate 90), 25,83 reopenings, 893,25
   heartbeats closed; fitness 4+5 293,16 against 286,57
   base136 and 285,29 base107. The 77 in full (0,934, chance
   3,381, bytes 924, editing 100 %/0, turns
   0,458/0,186).
   **POSITIVE verdict under the pre-declared gate:**
   everything crosses at the same time for the first time, level 5 by
   0,60 meals. Hysteresis distinguishes: closed 893
   of 1000 heartbeats where the smell lies and only 200
   where it tells the truth. Next, raising the world to
   force composition with non-lethal geometry and this
   gate as non-regression. 11 new tests in
   `tests/test_wsplang_round137_nano_reopening_doubt_latch.py`.

   Round 138 (2026-12-18): raising the world to force
   composing class x side (`engine/nano_side_kind_bit.py`,
   new world SideKindWorld: one berry in a ring of 21,
   class at random on reappearing, it feeds if the class
   differs from the side of approach and poisons if
   it coincides; prior smoke: with two berries the oracle dies
   oscillating at the antipode, with one it lives in full 100 %,
   94,68 meals, 0 hurts, and the class-only dies;
   piece: own count by side x class cells with
   epoch restart by cell, bonus 0,3*share of the
   cell lowered x(1-hunger) by amendment declared
   before the demo, cells in 8 new counted bytes;
   side_kind_bit=False is 137 as-is with identical
   bytes). Gate: the full one of 137 without moving plus
   new world heir >= 90 % survival, >= 60
   meals, <= 10 hurts; 5160 trials: base137 and
   base107 reproduced figure by figure. Berries 100 %,
   119,95 meals, 0,18 hurts, fitness 169,58;
   inheritance in full; inverted in full; bytes 3020/3024;
   the 77 in full; level 4 108,47 but level 5 falls to
   89,53 (gate 90). Class x side world: candidate
   heir 61,7 % survival, 52,15 meals, 1,65
   hurts, signs 37/60; base137 0 % and 0,48 meals,
   pieza_apagada 26,7 % and 41,32 hurts, sin_clase
   28,3 %, clase_revuelta 28,3 %; fresh composes 95,0 %,
   87,07 meals, 2,13 hurts, signs 57/60.
   **NEGATIVE verdict under the pre-declared gate:**
   new world and level 5 do not cross. Composing is learned
   from one's own life; inheriting it reversed traps the
   heir at the antipode in 23 of 60 seeds.
   Next: inherited unconfirmed cell commanding
   lowered and the own one in full, or doubt by sustained
   fasting. 12 new tests in
   `tests/test_wsplang_round138_nano_side_kind_bit.py`.

   Round 139 (2026-12-18): the cell confirmed by
   own life commands in full
   (`engine/nano_confirmed_side_bit.py`, on top of 138
   without touching previous classes, with no new op, with no
   new constants and with no new bytes; the lowering by
   hunger x(1-hunger) of the bonus by cell is only
   applied to the cell with no own decisive outcome in
   this life, confirmed it commands 0,3*share in full;
   confirmation by cell in live state, it does not travel, the
   heir is born unconfirmed and the fresh does not pay the
   lowering; confirmed_side_bit=False is 138 as-is
   with identical bytes). Gate without moving, 5160
   trials: base138 and base107 reproduced figure by
   figure. Candidate trains worse (550,33 meals, 5,35
   deaths against 672,67 and 0 base138). Berries 100 %,
   120,28 meals, 0,05 hurts, fitness 170,18;
   inheritance in full; inverted in full; bytes 3007/3024;
   the 77 in full; level 4 108,60 and level 5 heals to
   90,77. Class x side world: heir 66,7 %, 55,28
   meals, 1,12 hurts, signs 40/60, without crossing
   90 %/60; pieza_apagada 25,0 %, sin_clase 28,3 %,
   clase_revuelta 0,0 %; fresh composes 96,7 %, 88,62
   meals, signs 58/60; inverted law heir
   65,0 %. **NEGATIVE verdict under the pre-declared
   gate:** only the new world does not cross.
   Confirming buys level 5 and a little heir,
   but the trap is still before the first outcome:
   the west cells are only confirmed in 73 % and
   67 % of the seeds. Next: doubt by sustained
   fasting that silences the inherited rule until testing.
   12 new tests in
   `tests/test_wsplang_round139_nano_confirmed_side_bit.py`.

   Round 140 (2026-12-19): doubt by sustained fasting,
   the inherited one falls silent until testing
   (`engine/nano_fasting_doubt_bit.py`, on top of 139
   without touching previous classes, with no new op, with no
   new constants and with no new bytes; own
   heartbeats without eating counted in live state, on
   reaching the existing consolidation rhythm of 50
   heartbeats the unconfirmed cell falls completely silent
   until testing or until eating, the confirmed one never
   falls silent, the fresh does not pay; fasting_doubt_bit=False
   is 139 as-is with identical bytes). Gate
   without moving, 5160 trials: base139 and base107
   reproduced figure by figure; candidate identical to
   139 in training and old protocol (maximum
   fasting in berries 17,18 heartbeats, it never reaches 50):
   berries 100 %, 120,28 meals, 0,05 hurts,
   fitness 170,18, inheritance in full, inverted
   in full, bytes 3007/3024, the 77 in full, level 4
   108,60, level 5 90,77. Class x side world:
   heir crosses in full, 95,0 % survival,
   83,20 meals, 1,45 hurts, signs 57/60,
   west cells confirmed in 100 % and 95 %,
   maximum fasting 65,07 and 17,03 heartbeats silenced;
   pieza_apagada 25,0 %, sin_clase 28,3 %,
   clase_revuelta 0,0 %; fresh 96,7 %, 88,62
   meals, signs 58/60; inverted law heir
   91,7 %. **POSITIVE verdict under the pre-declared
   gate:** everything crosses at the same time, also the
   new world. Where the rule is right it eats and
   never falls silent; where it traps, the body fasts, the
   rule falls silent and the heir tests. Next:
   raising the world again to compose more, with
   this full gate as non-regression. 12 new
   tests in
   `tests/test_wsplang_round140_nano_fasting_doubt_bit.py`.

   Round 141 (2026-12-19): the law changes in life,
   fasting also doubts what was lived
   (`engine/nano_changing_law_bit.py`, on top of 140
   without touching previous classes, with no new op, with no
   new constants and with no new bytes; class x side
   world whose law inverts without warning at
   heartbeat 500 of 1000, and on fasting 50 heartbeats the
   cell falls silent whether confirmed or not until eating;
   fasting_doubt_confirmed=False is 140 as-is
   with identical bytes). Gate of 140 in full
   plus new world heir and fresh >= 90 %,
   >= 60 meals, <= 10 hurts; 5640 trials:
   base140 and base107 reproduced figure by figure;
   candidate trains better (677,82 meals, 0
   deaths against 550,33 and 5,35) and the old
   gate crosses (berries 100 %, 120,38 meals, 0,13
   hurts, inheritance in full with fresh in berries
   fallen to 75,0 % declared, level 4 108,67,
   level 5 90,00 exact, inverted in full, bytes
   3017/3024, the 77 in full, class x side heir
   91,7 % and 81,05 meals). Changing law world:
   heir 76,7 %, 65,17 meals, 5,62 hurts,
   signs of the inverted law 46/60; base140 dies
   in full (0 %, maximum fasting 157,5), pieza_apagada
   36,7 %, sin_clase 38,3 %, clase_revuelta
   31,7 %; fresh 75,0 %, 66,10 meals.
   **NEGATIVE verdict under the pre-declared
   gate:** only survival in the
   new world does not cross; doubting what was lived buys
   life (0 % to 76,7 %) but 50 heartbeats of fasting
   arrive late for one in every four lives.
   Next: that confirmation expire without
   outcome, or doubt by sensed contradiction.
   12 new tests in
   `tests/test_wsplang_round141_nano_changing_law_bit.py`.


   Round 142 (2026-12-19): doubt by sensed
   contradiction (`engine/nano_contradiction_doubt_bit.py`,
   on top of 141 without touching previous classes, with no new
   op, with no new constants and with no new bytes;
   decisive outcome that refutes a confirmed
   cell unconfirms the four class x side
   cells and the unconfirmed one falls completely silent until
   testing itself anew; contradiction_doubt_bit=False
   is 141 as-is with identical bytes; amendment
   declared before the demo: contradiction
   is also sensed when training on changing the
   meaning of the second slot between phases, alias
   of 129). Gate of 141 in full without moving;
   5640 trials: base141 and base107 reproduced
   figure by figure; candidate trains a little worse
   (671,35 meals, 3,0 phase contradictions) and
   berries 100 %, inheritance in full, level 4 108,75,
   inverted in full, bytes 3016/3024, the 77 in full,
   class x side heir 90,0 % exact cross;
   level 5 falls to 89,92, by 0,08. Changing law
   world: heir crosses in full, 90,0 %
   exact, 78,30 meals, 4,05 hurts, signs
   54/60, 0,90 contradictions on average;
   pieza_apagada 40,0 %, sin_clase 38,3 %,
   clase_revuelta 38,3 %; fresh 86,7 %, 79,78
   meals. **NEGATIVE verdict under the pre-declared
   gate:** only the fresh in changing law
   and level 5 do not cross; contradiction buys
   life without waiting for fasting (76,7 % to 90,0 %
   heir) and charges where the slot changes
   meaning without the law changing. Next:
   separating the meaning of the slot by sensed
   world, or that confirmation expire without
   outcome. 12 new tests in
   `tests/test_wsplang_round142_nano_contradiction_doubt_bit.py`.


   Round 143 (2026-12-19): doubt inverts the un-
   tested (`engine/nano_inverted_doubt_bit.py`,
   on top of 142 without touching previous classes, with no new
   op, with no new constants and with no new bytes;
   while doubt by contradiction lasts the unconfirmed
   cell commands inverted in full, -0,3 per
   share, instead of falling silent; fasting still silences
   at 50 heartbeats; inverted_doubt_bit=False is
   142 as-is with identical bytes; prior smoke: phase
   contradictions are also unanimous,
   unanimity does not separate the meaning of the slot).
   Gate of 142 in full without moving; 5640 trials:
   base142 and base107 reproduced figure by figure;
   when training inversion charges (532,53 meals
   against 671,35 base142, 890,12 inverted
   heartbeats) and even so berries 100 %, inheritance
   in full, level 4 108,68, level 5 90,00 exact,
   inverted in full, bytes 3020/3024, the 77 in full,
   class x side heir 90,0 % exact cross.
   Changing law world: heir crosses in full,
   90,0 % exact, 80,43 meals, 2,93 hurts;
   pieza_apagada 38,3 %, sin_clase 38,3 %,
   clase_revuelta 36,7 %; signs on closing 0/60
   declared, the inverted guides without rewriting the
   shares; fresh 88,3 %, 81,03 meals, from
   86,7 % in 142, and dies learning also
   without change of law. **NEGATIVE verdict under the
   pre-declared gate:** only the fresh in changing
   law does not cross, by one seed; inverting
   buys where falling silent left the store commanding and
   charges when training where the slot changes
   meaning. Next: retiring or lowering the
   fasting that silences the confirmed (141), which charges
   the fresh while learning, or writing the inverted
   into the shares. 12 new tests in
   `tests/test_wsplang_round143_nano_inverted_doubt_bit.py`.

   Round 144 (2026-12-19): retiring the silence by
   fasting of the confirmed
   (`engine/nano_retired_fasting_silence_bit.py`,
   on top of 143 without touching previous classes, with no new
   op, with no new constants and with no new bytes;
   fasting no longer silences the confirmed cell, what was
   lived commands in full also hungry as in
   140, the silence of the unconfirmed is preserved;
   retired_fasting_silence=False is 143 as-is
   with identical bytes). Gate of 143 in full without
   moving; 5640 trials: base143 and base107
   reproduced figure by figure; when training it charges in
   deaths (3,88 against 0,10 base143, maximum fasting
   683,2 heartbeats) and even so berries 100 %, inheritance
   in full, level 4 108,33, level 5 90,53, inverted
   in full, bytes 3017/3024, the 77 in full cross.
   Class x side heir 96,7 %, 85,92 meals, and the
   fresh recovers the 96,7 % of 139. Changing law
   world: heir 96,7 %, 84,92 meals, 2,42
   hurts; fresh 96,7 %, 87,98 meals, from
   88,3 %; pieza_apagada 35,0 %, sin_clase 38,3 %,
   clase_revuelta 0,0 %; signs at close 0/60
   declared. **POSITIVE verdict under the
   pre-declared gate:** everything crosses at once; the silence
   of 141 was scaffolding, when contradiction
   learned to doubt what had been lived the scaffolding charged
   the one learning and no longer bought anything for the
   heir. Next: raise the world again with
   this whole gate as non-regression, or write
   the inverted into the quotas. 12 new tests in
   `tests/test_wsplang_round144_nano_retired_fasting_silence_bit.py`.

   Round 145 (2026-12-19): the law changes twice and
   the inverted is written
   (`engine/nano_written_inversion_bit.py`, world
   TwiceChangingSideKindWorld with inversions without
   warning at beats 333 and 666; on top of 144 without
   touching earlier classes, without a new op, without
   new constants and without new bytes; on feeling the
   contradiction [comidas, dolores] are swapped
   in the four cells and the unconfirmed one rules
   whole with its quota already written;
   written_inversion_bit=False is 144 as is with
   identical bytes). Whole gate of 144 plus law
   that changes twice heir and fresh; 6120
   trials: base144 and base107 reproduced figure by
   figure; berries 100 %, whole inheritance, level 4
   108,83, level 5 90,58, whole inverted, bytes
   3017/3024, whole 77 cross. Class x side
   heir 96,7 %, 84,73 meals. Changing law
   heir 96,7 %, 84,23 meals, signs at close
   58/60 against 0/60 without writing; fresh 96,7 %.
   Law that changes twice: heir 96,7 %, 83,15
   meals, 3,47 hurts, 1,93 writes, signs
   58/60 against 95,0 % and 14/60 base144; fresh
   96,7 %, 87,25 meals; pieza_apagada 30,0 %,
   sin_clase 33,3 %, clase_revuelta 1,7 %.
   **POSITIVE verdict under the
   pre-declared gate:** everything crosses at once; writing the
   inverted makes the quota say what the guide
   does, the signs travel and the second
   contradiction rewrites. Next: raise the world
   again (drift, or another dimension) with this
   whole gate as non-regression. 12 new tests
   in `tests/test_wsplang_round145_nano_written_inversion_bit.py`.

   Round 146 (2026-12-19): the law drifts and with no exit
   hunger silences the rule
   (`engine/nano_no_exit_bit.py`, world
   DriftingSideKindWorld with probability of inverted law
   growing linearly from 0 to 1 between
   beats 400 and 600; on top of 145 without touching earlier
   classes, without a new op and without new bytes, sole
   bound half the hunger scale; if the two
   cells of the felt class announce not to feed and
   hunger reaches half, the bonus falls silent whole and
   store and gradient rule; no_exit_bit=False is
   145 as is with identical bytes). Whole gate of 145
   plus drift heir and fresh; 6600 trials:
   base145 and base107 reproduced figure by figure; berries
   100 %, whole inheritance, level 4 108,77, level 5
   90,42, exact inverted 90,0 %, bytes 3020/3024, whole
   77 cross. Class x side heir 96,7 %,
   84,68 meals; changing law 96,7 %, 83,57; twice
   96,7 %, 83,45; fresh 95,0 % in all three.
   Drift: heir 80,0 %, 61,77 meals, 7,90
   hurts, 23,33 silenced beats, signs 48/60,
   against base145 10,0 % and 38,68 meals; fresh
   70,0 %, 62,33 meals, 8,83 hurts;
   pieza_apagada 41,7 %, sin_clase 25,0 %,
   clase_revuelta 10,0 %. **NEGATIVE verdict under the
   pre-declared gate:** only survival in
   drift, heir and fresh, does not cross; silencing with no
   exit buys life from 10 % to 80 %, but probing
   blindly is not enough with 200 beats of mixture.
   Next: writing by contradiction with felt
   majority, so as not to write the noise of drift.
   12 new tests in
   `tests/test_wsplang_round146_nano_no_exit_bit.py`.

   Round 147 (2026-12-19): writing demands felt
   majority (`engine/nano_majority_doubt_bit.py`; on top of
   146 without touching earlier classes, without a new op,
   without new constants and without new bytes; the
   first felt contradiction opens doubt and the un-
   proven rules inverted but does not write, the cell
   stays pending; a second in a different cell is
   majority and the inverted is written in the four
   cells; the same cell twice is not majority and
   if doubt closes the pending one is cleared;
   majority_doubt_bit=False is 146 as is with
   identical bytes). Whole gate of 146 plus
   drift heir and fresh; 6600 trials: base146 and
   base107 reproduced figure by figure; berries 100 %,
   whole inheritance, level 4 108,55, level 5 90,75,
   inverted 100 % (heals from the exact 90,0 %),
   bytes 3021/3024, whole 77 cross. Class x side
   heir 98,3 %, 87,18 meals; changing law
   98,3 %, 86,13 without ever writing; twice
   98,3 %, 81,83; fresh 95,0 % in all three. Drift:
   heir 78,3 %, 65,40 meals, 7,70 hurts,
   0,88 majority writes against 2,95 base146,
   signs 37/60 against 48/60; fresh 70,0 %, 64,52
   meals, 8,22 hurts; pieza_apagada 25,0 %,
   sin_clase 25,0 %, clase_revuelta 15,0 %.
   **NEGATIVE verdict under the
   pre-declared gate:** only survival in drift,
   heir and fresh, does not cross; waiting for majority eats
   more and hurts less but one more seed dies, and
   the signs fall because the inverted rules without
   being written. Next: quota that softens on
   writing, outcome weighted by the mixture, or
   probing with no exit toward food; let the chain
   choose. 12 new tests in
   `tests/test_wsplang_round147_nano_majority_doubt_bit.py`.

   Round 148 (2026-12-20): the mixture is written
   soft and with no exit it probes by the less
   bad side (`engine/nano_softened_probe_bit.py`; on top of
   147 without touching earlier classes, without a new op,
   without new constants and without new bytes; the
   majority is withdrawn, on feeling the contradiction the
   inverted is written swapping and halving
   the counts of the four cells, doubt
   is not opened and the cells stay confirmed;
   with no exit and hunger at half the bonus rules
   the less bad side instead of falling silent blindly;
   softened_probe_bit=False is 147 as is with
   identical bytes). Whole gate of 147 plus
   drift heir and fresh; 6600 trials: base147 and
   base107 reproduced figure by figure; berries 96,7 %,
   whole inheritance, level 4 108,53, level 5 89,67
   (gate 90), exact inverted 90,0 %, bytes
   3020/3024, whole 77. Class x side heir
   93,3 %, 82,05 meals; changing law 93,3 %,
   80,75; twice 93,3 %, 80,68; fresh 100 % in
   all three. Drift: heir 83,3 %, 65,13 meals,
   8,63 hurts, signs 43/60; fresh 88,3 % one
   seed short, 73,50 meals, 7,88 hurts;
   pieza_apagada 20,0 %, sin_clase 25,0 %,
   clase_revuelta 16,7 %. **NEGATIVE verdict under
   the pre-declared gate:** survival in drift,
   heir and fresh, does not cross, nor does
   level 5; the piece transforms fresh (drift from
   70,0 % to 88,3 %) and raises the heir in drift from
   78,3 % to 83,3 %, but in training it charges in the
   store that travels and the heir falls from 98,3 % to
   93,3 % in the side worlds. Next: that the
   piece not charge in training, probe only after
   felt contradiction in this life. 12 new tests
   in
   `tests/test_wsplang_round148_nano_softened_probe_bit.py`.

   Round 149 (2026-12-20): soften only when the
   mixture is felt in both classes, and with no exit
   fall silent (`engine/nano_both_kinds_bit.py`; on top of
   148 without touching earlier classes, without a new op,
   without new constants and without new bytes; the
   relative probe is withdrawn and with no exit the bonus
   falls silent whole as in 146; on feeling the
   contradiction, if in this life only one
   class has been contradicted the inverted is written
   whole as in 145, and if the contradiction is
   of the other class the latch is armed and from
   then on each contradiction writes soft as
   in 148; both_kinds_bit=False is 148 as
   is with identical bytes). Prior smoke: the probe
   does not charge in training, the soft writes
   charge; the contradictions in training are all
   of class 1 and in drift they are felt in both.
   Whole gate of 148; 6600 trials: base148 and
   base107 reproduced figure by figure; in training
   0 soft writes, deaths 0,53 and meals
   541,00 against 0,80 and 528,73 base148; berries
   100 %, whole inheritance, level 4 108,77, level 5
   90,42, exact inverted 90,0 %, bytes 3020/3024,
   whole 77, the figures of 146. Class x side
   heir 96,7 %, 84,68 meals; changing law
   96,7 %, 83,57; twice 96,7 %, 83,45; fresh
   95,0 % in all three. Drift: heir 75,0 %,
   61,33 meals, 8,35 hurts, 1,95 soft writes
   against 5,08 base148, signs 41/60;
   fresh 70,0 %, 63,45 meals, 8,95 hurts;
   pieza_apagada 41,7 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. **NEGATIVE verdict under
   the pre-declared gate:** only survival
   in drift, heir and fresh, does not cross; not charging
   in training heals inheritance back to the
   figures of 146, but the latch is armed late
   in the mixture and falling silent loses what the relative
   probe gained (drift from 83,3 %/88,3 % to
   75,0 %/70,0 %). Next: an earlier discriminator
   that does not charge in training; let the chain
   choose. Promised roadmap note: «Breaking the
   Token Ceiling» (Meta FAIR + University of
   Washington, X post by CrazyShyyt 2026-12-19;
   figures from the post unverified: the dictionary of
   embeddings is ~500M parameters, ~29 % of a
   1B model with vocabulary of 100K tokens;
   tokens against bytes with the same 1.280M in the
   transformer and End-Of-Token distillation in one
   pass; with more compute the byte one beats the
   token one according to extrapolations in the post). It touches us
   because the class bit does not live as a clean
   address in the embeddings (cosine 0,09-0,24 against
   gate 0,7) and a byte model does not have that
   dictionary to dissect or to write;
   candidate with gate not queued, as the
   roadmap §20.5 commands: compare dissection in tokens
   against bytes of the same size. 12 new tests in
   `tests/test_wsplang_round149_nano_both_kinds_bit.py`.


   Round 150 (2026-12-20): contradiction
   rewrites only its class, whole
   (`engine/nano_local_kind_bit.py`; on top of 149 without
   touching earlier classes, without a new op, without
   new constants and without new bytes; on feeling the
   contradiction, the two cells of the contradicted
   class swap [comidas, dolores]
   whole and the other class is not touched, without soft
   writing or both-classes latch, locality
   replaces the discriminator; with no exit the bonus
   keeps falling silent whole as in 146/149;
   local_kind_bit=False is 149 as is with
   identical bytes). Prior smoke: oscillation in the cell
   raises fresh in drift to 100 % but softens
   in training and level 5 falls to 88,9; local writing
   trains with 0 deaths and 677,75 meals.
   Whole gate of 149; 6600 trials: base149 and
   base107 reproduced figure by figure; in training
   0 deaths and 676,03 meals against 0,53 and 541,00
   base149, 3,00 local writes and 0 soft;
   berries 100 %, whole inheritance, level 4 108,88,
   level 5 90,18, whole inverted 100 %, bytes
   3020/3024, whole 77. Class x side heir
   96,7 %, 84,58 meals; changing law 96,7 %,
   82,65; twice 96,7 %, 80,62; fresh 95,0 %,
   95,0 % and 93,3 %. Drift: heir 80,0 %, 65,77
   meals, 7,47 hurts, 5,40 local writes,
   signs 39/60; fresh 85,0 %, 76,60 meals, 8,07
   hurts, signs 54/60; pieza_apagada 33,3 %,
   sin_clase 25,0 %, clase_revuelta 13,3 %.
   **NEGATIVE verdict under the
   pre-declared gate:** only survival in drift,
   heir and fresh, does not cross; everything else does,
   level 5 included. Local writing is the
   earliest discriminator that does not charge by
   softening and drift rises from 75,0 %/70,0 % to
   80,0 %/85,0 %, but the heir keeps writing
   and unwriting by classes in the mixture.
   Next: that local writing not undo
   itself in the mixture; let the chain choose. 12
   new tests in
   `tests/test_wsplang_round150_nano_local_kind_bit.py`.

   Round 151 (2026-12-21): with no exit, probe the
   less bad side from a fifth of hunger
   (`engine/nano_early_probe_bit.py`; on top of 150
   without touching earlier classes, without a new op and without
   new bytes; local writing stays intact and,
   with no exit and hunger at least 0,20, the bonus is
   the relative probe of 148 instead of the no-exit
   silence of 146/149/150 that asked for half
   of hunger; early_probe_bit=False is 150 as
   is with identical bytes). Prior smoke: the
   memory of the last write in all its forms
   worsens drift or charges in training; probing with
   the half bound arrives late for the heir;
   the sweep of the bound separates 0,20 (drift 90 %/95 %
   in the smoke, level 5 89,60), declared as
   chosen in the smoke. Whole gate of 150; 6600
   trials: base150 and base107 reproduced figure by
   figure; in training 0,017 deaths and 684,13 meals
   against 0 and 676,03 base150; berries 100 %,
   whole inheritance, level 4 108,70, level 5 89,40,
   whole inverted 100 %, bytes 3017/3024, whole 77.
   Class x side heir 96,7 %, 86,52
   meals; changing law 96,7 %, 84,82; twice
   96,7 %, 82,82; fresh 100 % in all three. Drift:
   heir 88,3 %, 73,08 meals, 9,65 hurts,
   36,25 probe beats, signs 44/60; fresh
   90,0 %, 81,53 meals, 8,13 hurts, signs
   56/60; pieza_apagada 23,3 %, sin_clase 25,0 %,
   clase_revuelta 10,0 %. **NEGATIVE verdict under
   the pre-declared gate:** the heir's drift does not cross
   (88,3 % against 90 %, one seed short)
   nor level 5 (89,40 against 90); everything else
   does. Probing early is form: drift rises from
   80,0 %/85,0 % to 88,3 %/90,0 %, but it charges in
   hurts and in level 5. Next: probe
   early without charging there; let the chain choose. 11
   new tests in
   `tests/test_wsplang_round151_nano_early_probe_bit.py`.
   MCP exercised and improved in the round: get_spec
   now finds the 9.N notes of spec 0.7
   (routed by section and doc parameter), with test.

   Round 152 (2026-12-21): sustained no exit
   six beats, probe the less bad side
   (`engine/nano_sustained_probe_bit.py`; on top of
   151 without touching earlier classes, without a new op and
   without new bytes; local writing and the relative
   probe stay intact, but the probe only
   opens if the felt class has spent 6 straight beats
   with no exit; without sustained the silence of
   150 rules; sustained_probe_bit=False is 151 as is
   with identical bytes). Prior smoke: probing after the
   write arrives late (heir drift 80 %); growing
   strength with hunger does not change the
   decisions; sustained no exit separates six
   (drift 100 %/95 % in the smoke, level 5 90,05),
   declared as chosen in the smoke. Whole gate of
   151; 6600 trials: base151 and base107
   reproduced figure by figure; in training 0 deaths
   and 676,98 meals against 0,017 and 684,13 base151;
   berries 100 %, whole inheritance, level 4 108,82,
   level 5 90,20, whole inverted 100 %, bytes
   3020/3024, whole 77. Class x side heir 96,7 %,
   85,55 meals; changing law 96,7 %,
   83,67; twice 96,7 %, 81,53; fresh 98,3 % in
   all three. Drift: heir 91,7 %, 75,92 meals,
   9,12 hurts, 30,93 probe beats, signs
   49/60; fresh 90,0 %, 81,68 meals, 8,18 hurts,
   signs 57/60; pieza_apagada 33,3 %, sin_clase
   25,0 %, clase_revuelta 13,3 %. **POSITIVE
   whole verdict under the pre-declared gate:**
   everything crosses, and the drifting world crosses whole
   for the first time in the chain. The mixture felt
   as duration is the form that was missing. Next:
   raise the world again; let the chain choose. 11
   new tests in
   `tests/test_wsplang_round152_nano_sustained_probe_bit.py`.
   MCP exercised and improved in the round:
   round_status says the round of the last note and whether
   note and test match, and validate_plan demands use
   of the MCP, no push and exclusion of nanowsp_key,
   with test.

   Round 153 (2026-12-21): no exit twice as
   sustained, halve the counts; long drift
   (`engine/nano_halved_counts_bit.py`; on top of 152
   without touching earlier classes, without a new op and without
   new bytes; new world whose law drifts between
   350 and 650, mixture of 300 beats; if the no-exit
   streak reaches 12, the side × class counts are
   halved, once per episode;
   halved_counts_bit=False is 152 as is with
   identical bytes). Prior smoke: fast drift
   is easier, what costs is the duration of the
   mixture (350–650: 80 %/95 % base152); halving on
   the streak reaching 12 gives 95 %/95 % in evaluation,
   declared as chosen in the smoke. Whole gate of
   152 plus long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts; 7080 trials:
   base152 and base107 reproduced figure by figure;
   in training 0 deaths and 676,85 meals; berries
   100 %, whole inheritance, level 4 108,97, level 5
   90,05, whole inverted 100 %, bytes 3020/3024,
   whole 77. Class × side, changing and twice
   heir 95,0 %, fresh 96,7 %. Old drift
   heir 88,3 %, 77,25 meals, 8,80 hurts,
   signs 55/60; fresh 90,0 %. Long drift heir
   83,3 %, 71,60 meals, 11,70 hurts, signs
   54/60 against 75,0 % and 41/60 base152; fresh
   83,3 %, 75,53, 11,90; pieza_apagada 23,3 %,
   sin_clase 25,0 %, clase_revuelta 15,0 %.
   **NEGATIVE verdict under the
   pre-declared gate:** long drift
   heir and fresh do not cross nor the heir's old one; everything
   else does. Halving at double sustained is form,
   but the hurts of the long mixture do not fall below
   10 and it charges one seed in the old one. Next:
   lower the hurts in the long mixture without charging
   in the old one; let the chain choose. 10 new tests
   in `tests/test_wsplang_round153_nano_halved_counts_bit.py`.
   MCP exercised and improved in the round: the section
   error of get_spec is now bounded, with previous
   note, without dumping the whole index, with test.

   Round 154 (2026-12-21): no exit twice as
   sustained, probe twice as strong
   (`engine/nano_doubled_probe_bit.py`; on top of
   153 without touching earlier classes, without a new op and
   without new bytes; if the no-exit streak reaches
   12, the class bonus is doubled, at the same
   moment when 153 halves the counts;
   doubled_probe_bit=False is 153 as is with
   identical bytes). Prior smoke: halving later,
   again, quarter or only the felt class do not
   lower hurts; falling silent with low hunger neither;
   doubling the bonus at streak 12 lowers the heir's
   hurts from 11,85 to 10,85 in the smoke, declared
   as chosen in the smoke. Whole gate of 153
   with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts; 7080 trials:
   base153 and base107 reproduced figure by figure;
   in training 0 deaths and 676,80 meals; berries
   100 %, whole inheritance, level 4 108,85, level 5
   89,83, whole inverted 100 %, bytes 3020/3024,
   whole 77. Class × side, changing and
   twice heir 95,0 %, fresh 98,3 %. Old drift
   heir 88,3 %, 77,03 meals, 8,70
   hurts; fresh 90,0 %. Long drift heir
   83,3 %, 71,90 meals, 11,22 hurts against
   11,70 base153; fresh 83,3 %, 75,45, 11,90;
   pieza_apagada 23,3 %, sin_clase 25,0 %,
   clase_revuelta 13,3 %. **NEGATIVE verdict under
   the pre-declared gate:** long drift
   heir and fresh, the heir's old one
   nor level 5 cross; everything else does. Probing
   twice as strong lowers hurts without charging
   survival, but fresh does not move and
   level 5 falls below gate. Next: that fresh
   also feel the long mixture; let the chain
   choose. 9 new tests in
   `tests/test_wsplang_round154_nano_doubled_probe_bit.py`.
   MCP exercised and improved in the round: the
   hints of get_spec name the last existing
   note, not a fixed one, with test.

   Round 155 (2026-12-21): no exit four
   beats, probe twice as strong
   (`engine/nano_early_doubled_probe_bit.py`; on top of
   154 without touching earlier classes, without a new op and
   without new bytes; if the no-exit streak reaches
   4, the class bonus is doubled, and at streak 12
   it is quadruple because the doubling of 154 already
   goes inside; early_doubled_probe_bit=False is
   154 as is with identical bytes). Fresh barely
   felt the long mixture (probe 2,98 beats
   against 20,87 of the heir); prior smoke of
   four smokes: almost nothing that touches counts moves
   fresh, the bonus weight does, and doubling from
   streak 4 whole gives long heir 90 % and fresh
   90 % with hurts 10,75/11,50 in the smoke,
   declared as chosen in the smoke. Whole gate of
   154 with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts and level 5 ≥90;
   7080 trials: base154 and base107 reproduced
   figure by figure; in training 0 deaths and 677,25
   meals; berries 100 %, whole inheritance, level 4
   109,15, level 5 90,20, whole inverted 100 %,
   bytes 3017/3024, whole 77. Class × side,
   changing and twice heir 95,0 %, fresh
   98,3 %. Old drift heir 81,7 %, 73,93
   meals, 8,82 hurts; fresh 90,0 %. Long drift
   heir 86,7 %, 73,42 meals, 11,60
   hurts; fresh 81,7 %, 74,62, 11,47 against
   11,90 base154; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 11,7 %. **NEGATIVE
   verdict under the pre-declared gate:** long drift
   heir and fresh nor the
   heir's old one cross; everything else does, level 5
   included. Doubling earlier moves fresh but
   charges survival in the old one and in fresh.
   Next: lower hurts without charging
   survival; let the chain choose. 9 new
   tests in
   `tests/test_wsplang_round155_nano_early_doubled_probe_bit.py`.
   MCP exercised and improved in the round:
   validate_plan also checks smoke, risks,
   suite and note, with test.

   Round 156 (2026-12-21): no exit four
   beats, dice at half
   (`engine/nano_calm_dice_bit.py`; on top of 155
   without touching earlier classes, without a new op and without
   new bytes; if the no-exit streak reaches 4,
   the epsilon of that beat is halved
   on acting and restored afterwards;
   calm_dice_bit=False is 155 as is with
   identical bytes). Six prior smokes:
   refractory and waiting lower hurts charging
   survival, halving at streak 8 raises
   survival but hurts and whole charges
   in training, halving in doubt does not trigger, and
   epsilon half from streak 4 whole gives long
   heir 85 % and 10,75 hurts, fresh 90 % and
   11,45, old 95 %, level 5 88,95 in the smoke,
   declared as chosen in the smoke. Whole gate of
   155 with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old heir
   ≥90 % and level 5 ≥90; 7080 trials: base155 and
   base107 reproduced figure by figure; in training
   0 deaths and 678,88 meals; berries 100 %,
   whole inheritance, level 4 108,38, level 5
   90,28, whole inverted 100 %, bytes
   3015/3024, whole 77. Class × side,
   changing and twice heir 96,7 %, fresh
   98,3 %. Old drift heir 86,7 %, 76,32
   meals, 8,63 hurts; fresh 90,0 %. Long drift
   heir 81,7 %, 70,40 meals, 11,73
   hurts; fresh 81,7 %, 74,68, 11,45;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. **NEGATIVE verdict
   under the pre-declared gate:** long drift
   heir and fresh nor the heir's old one
   cross; everything else does, level 5 included.
   Calming dice raises the old one and the side
   worlds, but in the long mixture it charges
   survival and does not lower hurts: they were not chance.
   Next: lower hurts without charging
   survival in the long mixture; let the
   chain choose. 10 new tests in
   `tests/test_wsplang_round156_nano_calm_dice_bit.py`.
   MCP exercised and improved in the round:
   validate_plan demands suite, ruff, note in spec
   0.7 and entry in WSP-LANG.md separately, with
   test.

   Round 157 (2026-12-21): sustained no exit,
   write the whole law
   (`engine/nano_frozen_write_bit.py`; on top of 156
   without touching earlier classes, without a new op and without
   new bytes; if the no-exit streak reaches 6,
   the sustained of 152, local writing is not
   done and the whole one of 145 rules, which rewrites
   both classes; frozen_write_bit=False is 156
   as is with identical bytes). Three prior smokes:
   hot dice raise survival with hurts,
   bonus in streak saturates, waiting lowers hurts
   charging survival, and writing whole in the
   sustained gives long heir 90 % and 11,15 hurts,
   fresh 90 % and 11,45, old 95 % in the smoke,
   declared as chosen in the smoke. Whole gate of
   156 with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old heir
   ≥90 % and level 5 ≥90; 7080 trials: base156 and
   base107 reproduced figure by figure; in training
   figure by figure as 156, 0 deaths and 678,88
   meals; berries 100 %, whole inheritance, level 4
   108,38, level 5 90,28, whole inverted 100 %,
   bytes 3015/3024, whole 77. Class × side,
   changing and twice heir 96,7 %, fresh
   98,3 %. Old drift heir 86,7 %, 76,35
   meals, 8,62 hurts; fresh 90,0 %. Long drift
   heir 83,3 %, 71,28 meals, 11,73
   hurts, signs 54/60; fresh 81,7 %, 74,68,
   11,45; pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 8,3 %. **NEGATIVE verdict
   under the pre-declared gate:** long drift
   heir and fresh nor the heir's old one
   cross; everything else does, level 5 included.
   Writing whole raises the heir's long survival
   from 81,7 % to 83,3 % without charging hurts,
   but fresh does not move and hurts do not fall.
   Next: lower hurts without charging
   survival in the long mixture; let the
   chain choose. 8 new tests in
   `tests/test_wsplang_round157_nano_frozen_write_bit.py`.
   MCP exercised and improved in the round:
   validate_plan demands the three controls and the
   figure-by-figure reproduction separately, with
   test.

   Round 158 (2026-12-21): with hunger, the rule
   speaks louder (`engine/nano_hunger_root_bit.py`;
   on top of 157 without touching earlier classes, without a new
   op and without new bytes; the class bonus is
   divided by the root of (1-hunger) with floor 0,05,
   doubling with hunger 0,75 against satiated;
   hunger_root_bit=False is 157 as is with
   identical bytes). Three prior smokes: halving
   counts on hurting is catastrophe, pain memory
   and write refractory charge, relative
   bonus charges the heir, and the root in
   evaluation gives long heir 90 % and 11,10
   hurts, fresh 90 % and 11,45, old 95 %;
   whole candidate 85 %, 11,05, level 5 89,40 in
   the smoke, declared as chosen in the smoke.
   Whole gate of 157 with long drift
   heir and fresh ≥90 %/≥60 meals/≤10 hurts,
   old heir ≥90 % and level 5 ≥90; 7080
   trials: base157 and base107 reproduced figure by
   figure; in training 0 deaths, 678,25 meals,
   13,58 hurts; berries 100 %, whole inheritance,
   level 4 108,67, level 5 89,95, whole inverted
   100 %, bytes 3014/3024, whole 77. Class ×
   side, changing and twice heir 95,0 %,
   fresh 98,3 %. Old drift heir 85,0 %,
   76,00 meals, 8,77 hurts; fresh 90,0 %.
   Long drift heir 85,0 %, 72,55 meals,
   11,63 hurts; fresh 81,7 %, 74,68, 11,45;
   pieza_apagada 25,0 %, sin_clase 25,0 %,
   clase_revuelta 8,3 %. **NEGATIVE verdict
   under the pre-declared gate:** long drift
   heir and fresh, the heir's old one
   nor level 5 cross; everything else does. The
   root raises the heir's long survival
   from 83,3 % to 85,0 % without charging hurts, but
   charges where the law is firm and fresh does not
   move. Next: lower hurts without charging
   survival in the long mixture; let the chain
   choose. 7 new tests in
   `tests/test_wsplang_round158_nano_hunger_root_bit.py`.
   MCP exercised and improved in the round:
   validate_plan demands remote HEAD, new tests and
   git diff --check, with test.

   Round 159 (2026-12-21): after hurting, wait
   three encounters (`engine/nano_pain_wait_bit.py`;
   on top of 158 without touching earlier classes, without a new
   op and without new bytes; on hurting there remain three
   decisive waiting encounters if hunger is
   less than 0,5, with greater hunger it eats as
   always; pain_wait_bit=False is 158 as is
   with identical bytes). Three prior smokes:
   waiting satiated with no exit charges, root in streak
   and whole writing before or after do not move,
   dice at zero cure level 5 but charge
   long survival and do not move fresh, and
   waiting after hurting is the only thing that moves
   fresh's hurts (11,45 to 10,80 in evaluation);
   whole candidate 85 %/11,00 heir, 90 %/10,80
   fresh, level 5 87,90 in the smoke, declared as
   chosen in the smoke. Whole gate of 158 with
   long drift heir and fresh ≥90 %/≥60
   meals/≤10 hurts, old heir ≥90 % and
   level 5 ≥90; 7080 trials: base158 and base107
   reproduced figure by figure; in training 0
   deaths, 672,57 meals, 31,30 hurts; berries
   100 %, whole inheritance, level 4 107,77, level 5
   88,23, whole inverted 100 %, bytes 3021/3024,
   whole 77. Class × side and changing heir
   95,0 %, twice 96,7 %, fresh 98,3 %. Old drift
   heir 91,7 %, 77,08 meals, 7,92
   hurts; fresh 90,0 %: the old one crosses whole.
   Long drift heir 85,0 %, 71,38 meals,
   10,72 hurts; fresh 81,7 %, 70,08, 10,33;
   pieza_apagada 25,0 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **NEGATIVE verdict
   under the pre-declared gate:** long drift
   heir and fresh nor level 5 cross;
   everything else does, old included. Stillness
   lowers long hurts without charging survival,
   but charges where the law is firm. Next:
   lower hurts without charging survival or
   level 5 in the long mixture; let the chain
   choose. 8 new tests in
   `tests/test_wsplang_round159_nano_pain_wait_bit.py`.
   MCP exercised and improved in the round:
   validate_plan demands fresh arm and bytes 4096,
   with test.

   Round 160 (2026-12-21): no exit four
   beats, do not roll dice
   (`engine/nano_zero_dice_bit.py`; on top of 159
   without touching earlier classes, without a new op and without
   new bytes; if the no-exit streak reaches 4
   the epsilon of that beat is zero and is restored
   afterwards; zero_dice_bit=False is 159 as is
   with identical bytes). Prior smoke: bounding the
   wait of 159 cures level 5 in evaluation
   but charges long survival, waiting five
   lowers hurts charging survival, same-class
   window gives fresh 95 % in evaluation and
   whole heir 80 %, whole surprise level 5
   90,25 but long heir 75 %, and dice at zero
   from streak 4 is the only whole one with long heir and
   fresh at 90 % at once (73,65/11,50 and
   76,70/10,80, old 95 %, level 5 88,75),
   declared as chosen in the smoke. Whole gate of
   159 with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old heir
   ≥90 % and level 5 ≥90; 7080 trials: base159 and
   base107 reproduced figure by figure; in training
   0 deaths, 673,62 meals, 32,43 hurts; berries
   100 %, whole inheritance, level 4 107,92, level 5
   88,68, whole inverted 100 %, bytes 3021/3024,
   whole 77. Class × side and changing heir
   96,7 %, twice 96,7 %, fresh 98,3 %. Old drift
   heir 88,3 %, 74,48 meals, 8,20
   hurts; fresh 90,0 %. Long drift heir
   85,0 %, 69,30 meals, 10,67 hurts; fresh
   81,7 %, 70,08, 10,33; pieza_apagada 31,7 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   **NEGATIVE verdict under the
   pre-declared gate:** long drift
   heir and fresh, the heir's old one nor
   level 5 cross; everything else does. Turning off the dice
   helps where the law is firm and does not move the
   long mixture. Next: lower hurts without
   charging survival or level 5 in the long
   mixture; let the chain choose. 7 new tests in
   `tests/test_wsplang_round160_nano_zero_dice_bit.py`;
   suite 2776 green, 27 skipped. MCP exercised and improved in the
   round: validate_plan demands level 5, long
   drift, inverted and gate of 77, with test.

   Round 161 (2026-12-22): no exit twelve
   beats, do not roll dice
   (`engine/nano_late_zero_dice_bit.py`; on top of
   160 without touching earlier classes, without a new op and
   without new bytes; whole dice until no-exit
   streak 12 and from there epsilon zero, replacing
   calming and turning off at streak 4;
   late_zero_dice_bit=False is 160 as is with
   identical bytes). Prior smoke: bounding the
   wait of 159 cures level 5 in evaluation but
   charges long survival, bonus at 0,75 raises the
   heir in evaluation charging fresh and old,
   relative bonus cures level 5 charging heir
   and hurts, whole writing before or after
   figure by figure the same, and dice at zero at streak 12
   is the whole one closest to the gate overall
   (heir 85 %, 72,00/10,85, fresh 95 %,
   78,85/10,95, old 90 %, level 5 88,35),
   declared as chosen in the smoke. Whole gate of
   160 with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old heir
   ≥90 % and level 5 ≥90; 7080 trials: base160 and
   base107 reproduced figure by figure; in training
   0 deaths, 671,03 meals, 33,88 hurts; berries
   100 %, whole inheritance, level 4 108,15, level 5
   89,07, whole inverted 100 %, bytes 3021/3024,
   whole 77. Class × side and changing heir
   95,0 %, twice 96,7 %, fresh 98,3 %. Old drift
   heir 91,7 %, 76,87 meals, 7,92
   hurts; fresh 90,0 %: the old one crosses whole.
   Long drift heir 83,3 %, 69,07 meals,
   11,03 hurts; fresh 83,3 %, 70,82, 10,38;
   pieza_apagada 35,0 %, sin_clase 25,0 %,
   clase_revuelta 5,0 %. **NEGATIVE verdict under
   the pre-declared gate:** long drift
   heir and fresh nor level 5 cross; everything
   else does, old included. Late dice cure the
   old one and bring level 5 closer, but in the long
   mixture they charge heir and raise hurts.
   Next: lower hurts without charging
   survival or level 5 in the long mixture;
   let the chain choose. 7 new tests in
   `tests/test_wsplang_round161_nano_late_zero_dice_bit.py`;
   suite 2783 green, 27 skipped. MCP exercised and improved in the round:
   validate_plan demands inheritance, level 4, class x
   side, changing law, twice and old drift,
   with test.

   Round 162 (2026-12-22): trust the written rule
   a little less
   (`engine/nano_gentle_rule_bit.py`; on top of 161
   without touching earlier classes, without a new op and without
   new bytes; the class bonus is multiplied
   by 0,9, everything else intact;
   gentle_rule_bit=False is 161 as is with
   identical bytes). Prior smoke: calming or turning off
   dice later does not lower the heir's hurts,
   bounding or lengthening the wait charges long
   survival, halving counts late lowers hurts but
   the old one falls to 85 %, and bonus at 0,9 whole is the
   one that lowers the heir's hurts, raises the old one and
   brings level 5 closer at once without charging fresh
   (heir 85 %, 72,25/10,60, fresh 95 %,
   78,85/10,95, old 95 %, level 5 88,95),
   declared as chosen in the smoke. Whole gate of
   161 with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old heir
   ≥90 % and level 5 ≥90; 7080 trials: base161 and
   base107 reproduced figure by figure; in training
   0,017 deaths, 672,45 meals, 35,13 hurts;
   berries 100 %, whole inheritance, level 4 107,68,
   level 5 88,87, whole inverted 100 %, bytes
   3021/3024, whole 77. Class × side and
   changing heir 96,7 %, twice 96,7 %,
   fresh 98,3 %. Old drift heir 95,0 %,
   78,97 meals, 7,67 hurts; fresh 90,0 %: the
   old one crosses whole and better. Long drift
   heir 85,0 %, 70,62 meals, 10,77 hurts;
   fresh 83,3 %, 70,82, 10,38, figure by figure as
   in 161; pieza_apagada 25,0 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. **NEGATIVE verdict under
   the pre-declared gate:** long drift heir and
   fresh do not cross, nor does level 5; everything
   else does, and class x side, changing and old
   rise. Softening the rule recovers one long
   heir seed and lowers its hurts, but
   fresh does not move and level 5 goes back.
   Next: lower hurts without charging
   survival or level 5 in the long mixture;
   let the chain choose. 6 new tests in
   `tests/test_wsplang_round162_nano_gentle_rule_bit.py`;
   suite 2789 green, 27 skipped. MCP exercised and improved in the round:
   validate_plan requires berries, base107 and a law that
   is born inverted and normalizes the target before
   searching, with test.

   Round 163 (2026-12-22): wait longer before
   halving the counts
   (`engine/nano_late_halved_counts_bit.py`; on top of
   162 without touching previous classes, with no new op
   and no new bytes; its own counts are
   halved once per episode with no way out at streak
   24 instead of 12, everything else intact;
   late_halved_counts_bit=False is 162 exactly as it is
   with identical bytes). Prior smoke: lowering the
   bonus more charges the heir, raising it does not move fresh,
   waiting after hurting charges survival or level
   5, halving again barely moves, and halving only
   late at streak 24 lowers fresh hurts without charging
   the heir in the smoke (heir 85 %, 72,50/10,60,
   fresh 95 %, 79,80/10,45, old 90 %, level 5
   88,95), declared as chosen in the smoke.
   The whole 162 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10 hurts,
   old heir ≥90 % and level 5 ≥90; 7080
   trials: base162 and base107 reproduced figure by
   figure; training 0,017 deaths, 672,03 meals,
   35,38 hurts; berries 100 %, whole inheritance,
   level 4 107,63, level 5 88,82, whole inverted
   100 %, bytes 3021/3024, 77 whole. Class ×
   side, changing and twice heir 96,7 %,
   fresh 100 %. Old drift heir 95,0 %,
   79,43 meals, 7,88 hurts; fresh 96,7 %: the
   old one crosses whole and fresh improves. Long drift
   heir 81,7 %, 69,67 meals, 10,87 hurts;
   fresh 88,3 %, 75,73, 10,25; pieza_apagada
   25,0 %, sin_clase 25,0 %, clase_revuelta
   11,7 %. **NEGATIVE verdict under the
   pre-declared gate:** long drift heir and
   fresh do not cross, nor does level 5; everything else
   does, and fresh improves in all side and drift
   worlds. Halving late helps whoever learns from
   zero and charges the heir in the long mixture: what is
   inherited needs to be halved earlier than one's own.
   Next: lower hurts without charging
   survival or level 5 in the long mixture;
   let the chain choose. 6 new tests in
   `tests/test_wsplang_round163_nano_late_halved_counts_bit.py`;
   suite 2795 green, 27 skipped. MCP exercised and improved in the round:
   validate_plan requires gradient only, counted
   dose, no new op and previous classes
   intact, with test.

   Round 164 (2026-12-22): what is inherited is halved
   earlier than one's own
   (`engine/nano_inherited_halved_bit.py`; on top of
   163 without touching previous classes, with no new op
   and no new bytes; the counts are halved
   once per episode with no way out: at streak 12 if the
   organism was born from bytes, at streak 24 if it was born
   from zero, everything else intact;
   inherited_halved_bit=False is 163 exactly as it is
   with identical bytes). Prior smoke: halving at a
   fixed streak 16/18/20 charges fresh, again at
   36 does not move, a similar counts threshold with an
   arbitrary number, whole bonus x1,1 charges, and
   heir at 12 with fresh at 24 combines the best
   of each (heir 85 %, 72,25/10,60, fresh
   95 %, 79,80/10,45, old heir 95 %, level 5
   88,95), declared as chosen in the smoke.
   The whole 163 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10 hurts,
   old heir ≥90 % and level 5 ≥90; 7080
   trials: base163 and base107 reproduced figure by
   figure; training figure by figure as in 163,
   0,017 deaths, 672,03 meals, 35,38 hurts;
   berries 100 %, whole inheritance, level 4 107,63,
   level 5 88,82, whole inverted 100 %, bytes
   3021/3024, 77 whole. Class × side, changing
   and twice heir 96,7 %, fresh 100 %. Old drift
   heir 95,0 %, 79,07 meals, 7,67
   hurts; fresh 96,7 %: the old one crosses whole.
   Long drift heir 85,0 %, 70,70 meals,
   10,77 hurts; fresh 88,3 %, 75,73, 10,25;
   pieza_apagada 25,0 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. **NEGATIVE verdict under
   the pre-declared gate:** long drift heir and
   fresh do not cross, nor does level 5; everything
   else does. Halving what is inherited earlier undoes the
   charge of 163 to the heir without losing what
   fresh gained by halving late, but undoing is not
   advancing. Next: lower hurts without charging
   survival or level 5 in the long mixture;
   let the chain choose. 6 new tests in
   `tests/test_wsplang_round164_nano_inherited_halved_bit.py`;
   suite 2801 green, 27 skipped. MCP
   exercised and improved in the round: validate_plan
   requires the numeric thresholds survival
   ≥ 90 %, meals ≥ 60 and hurts ≤ 10, with test.

   Round 165 (2026-12-22): the heir waits
   only where the class commands
   (`engine/nano_heir_side_wait_bit.py`; on top of
   164 without touching previous classes, with no new op
   and no new bytes; training and fresh wait
   after hurting as in 164, and whoever was born from bytes
   only keeps stillness where the side by class
   is active, everything else intact;
   heir_side_wait_bit=False is 164 exactly as it is
   with identical bytes). Prior smoke: whole
   bonus x1,05/x1,1 charge, halving counts and
   dice barely move or charge, bounding the wait
   by hunger or streak charges survival, with no
   wait long hurts and level 5 rise, and
   waiting only where the side commands leaves the
   evaluation as the base in drift and raises
   level 5 to 89,30, but whole in training it
   charges long survival; bounded only to the
   heir, whole as in evaluation, declared
   as chosen in the smoke.
   The whole 164 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10 hurts,
   old heir ≥90 % and level 5 ≥90; 7080
   trials: base164 and base107 reproduced figure by
   figure; training figure by figure as in 164,
   0,017 deaths, 672,03 meals, 35,38 hurts;
   berries 100 %, whole inheritance, level 4 108,17,
   level 5 89,40, whole inverted 100 %, bytes
   3021/3024, 77 whole. Class × side, changing
   and twice heir 96,7 %, fresh 100 %, figure
   by figure as in 164. Old drift heir
   95,0 %, 79,07 meals, 7,67 hurts; fresh
   96,7 %: the old one crosses whole. Long drift
   heir 85,0 %, 70,70 meals, 10,77 hurts;
   fresh 88,3 %, 75,73, 10,25; pieza_apagada
   18,3 %, sin_clase 25,0 %, clase_revuelta
   11,7 %. **NEGATIVE verdict under the
   pre-declared gate:** long drift heir and
   fresh do not cross, nor does level 5; everything else
   does. Bounding the heir's stillness raises
   levels 4 and 5 without charging in side or drift,
   but it is not enough nor does it touch the long mixture.
   Next: lower hurts without charging
   survival or level 5 in the long mixture;
   let the chain choose. 9 new tests in
   `tests/test_wsplang_round165_nano_heir_side_wait_bit.py`;
   suite 2810 green, 27 skipped. MCP
   exercised and improved in the round: validate_plan
   requires the protocol 60 seeds and 1000 heartbeats
   and the threshold level 4 ≥ 100, with test.

   Round 166 (2026-12-22): the heir without dice
   where there is danger
   (`engine/nano_heir_danger_dice_bit.py`; on top of
   165 without touching previous classes, with no new op
   and no new bytes; training and fresh roll
   dice as in 165, and whoever was born from bytes acts
   with zero epsilon where the side by class is not
   active, everything else intact;
   heir_danger_dice_bit=False is 165 exactly as it is
   with identical bytes). Prior smoke: bonus x1,05
   lowers the heir's hurts but fresh does not
   move and scaling it with streak does not move anything,
   waiting more or with more hunger charges
   survival, writing on hurting is a disaster in
   drift, fresh dice at half charge, and
   heir dice at half charge only with the
   side active; without dice where the side does not command,
   drift figure by figure as the base and level 5
   91,80 in the smoke, declared as chosen.
   The whole 165 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10 hurts,
   old heir ≥90 % and level 5 ≥90; 7080
   trials: base165 and base107 reproduced figure by
   figure; training figure by figure as in 165,
   0,017 deaths, 672,03 meals, 35,38 hurts;
   berries 100 %, whole inheritance, level 4 110,75,
   level 5 91,22, whole inverted 100 %, bytes
   3021/3024, 77 whole. Class × side, changing
   and twice heir 96,7 %, fresh 100 %, figure
   by figure as in 165. Old drift heir
   95,0 %, 79,07 meals, 7,67 hurts; fresh
   96,7 %: the old one crosses whole. Long drift
   heir 85,0 %, 70,70 meals, 10,77 hurts;
   fresh 88,3 %, 75,73, 10,25; pieza_apagada
   28,3 %, sin_clase 25,0 %, clase_revuelta
   11,7 %. **NEGATIVE verdict under the
   pre-declared gate:** long drift heir and
   fresh do not cross; everything else does, including
   level 5, which crosses for the first time in this
   line. Without dice where there is danger it raises
   levels 4 and 5 without charging in side or drift,
   but it does not touch the long mixture. Next: lower
   hurts without charging survival in the long
   mixture, without losing level 5; let the chain
   choose. 9 new tests in
   `tests/test_wsplang_round166_nano_heir_danger_dice_bit.py`;
   suite 2819 green, 27 skipped. MCP
   exercised and improved in the round: validate_plan
   distinguishes round plan from side experiment plan
   (kind="lateral"), with test.

   Round 167 (2026-12-22): the heir's rule
   speaks louder
   (`engine/nano_heir_kind_bonus_bit.py`; on top of
   166 without touching previous classes, with no new op
   and no new bytes; training and fresh listen to
   the bonus as in 166, and whoever was born from bytes
   multiplies it by 1,05, everything else intact;
   heir_kind_bonus_bit=False is 166 exactly as it is
   with identical bytes). Prior smoke: heir
   bonus x1,05 lowers long and old hurts without
   charging, fresh does not move, whole scale x1,05
   in training charges long hurts, dice and jumps
   charge survival or the old one, waiting with
   less hunger charges, sustained and halving barely
   move or charge; declared as chosen the
   heir-only bonus. The whole 166 gate
   with long drift heir and fresh ≥90 %/≥60
   meals/≤10 hurts, old heir ≥90 % and
   level 5 ≥90; 7080 trials: base166 and base107
   reproduced figure by figure; training figure by
   figure as in 166, 0,017 deaths, 672,03
   meals, 35,38 hurts; berries 100 % with hurts
   0,35, whole inheritance, level 4 110,75, level 5
   91,17, whole inverted 100 %, bytes 3021/3024,
   77 whole. Class × side, changing and
   twice heir 96,7 %, fresh 100 %. Old drift
   heir 93,3 %, 78,63 meals, 7,72 hurts;
   fresh 96,7 %: the old one crosses whole but charges
   one seed. Long drift heir 83,3 %,
   70,03 meals, 10,78 hurts; fresh 88,3 %,
   75,73, 10,25; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 6,7 %. **NEGATIVE
   verdict under the pre-declared gate:** long drift
   heir and fresh do not cross; everything else
   does, including level 5. The gain of the
   20-seed smoke does not generalize to the 60: listening
   louder to what is inherited improves berries but charges
   one seed in each drift without lowering hurts of
   the mixture. Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 9 new tests in
   `tests/test_wsplang_round167_nano_heir_kind_bonus_bit.py`;
   suite 2830 green, 27 skipped. MCP
   exercised and improved in the round: validate_plan
   requires the threshold level 5 ≥ 90 and no new bytes
   separately, with test.

   Round 168 (2026-12-22): the heir's dice
   10 % higher
   (`engine/nano_heir_dice_bit.py`; on top of 167
   without touching previous classes, with no new op and
   no new bytes; training and fresh roll
   dice as in 167, and whoever was born from bytes
   multiplies its epsilon by 1,1 when acting, in
   sensed danger it still has no dice, everything
   else intact; heir_dice_bit=False is 167
   exactly as it is with identical bytes). Prior smoke:
   bonus by streak or hunger does not move, waiting and
   jumps charge, dice by streak barely move,
   decay raises meals without lowering hurts,
   halving heir at 9-14 lowers hurts to 10,35,
   heir x1,1 lowers long hurts from 10,40 to
   9,80 and old ones from 8,00 to 7,90 without charging
   survival or level 5; declared as
   chosen a single change. The whole 167
   gate with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old heir
   ≥90 % and level 5 ≥90; 7080 trials: base167 and
   base107 reproduced figure by figure; training
   figure by figure as in 167, 0,017 deaths,
   672,03 meals, 35,38 hurts; berries 100 % with
   hurts 0,42, whole inheritance, level 4 110,75,
   level 5 91,08, whole inverted 100 %, bytes
   3021/3024, 77 whole. Class × side,
   changing and twice heir 95,0 %, fresh
   100 %. Old drift heir 90,0 %, 76,65
   meals, 7,97 hurts; fresh 96,7 %: the old one
   crosses right at the gate, charging two
   seeds. Long drift heir 83,3 %, 69,90
   meals, 10,53 hurts; fresh 88,3 %, 75,73,
   10,25; pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **NEGATIVE verdict
   under the pre-declared gate:** long drift
   heir and fresh do not cross; everything else
   does, including level 5. More inherited chance
   lowers mixture hurts from 10,78 to 10,53 without
   charging survival in the long one, but it charges
   where the law is firm. Next: lower
   hurts without charging survival in the long
   mixture, without losing level 5; let the chain
   choose. 9 new tests in
   `tests/test_wsplang_round168_nano_heir_dice_bit.py`;
   suite 2839 green, 27 skipped. MCP
   exercised and improved in the round: validate_plan
   requires bytes ≤ 4096 and valor200, with test.

   Round 169 (2026-12-23): the heir halves its
   counts earlier
   (`engine/nano_heir_early_halved_bit.py`; on top of
   168 without touching previous classes, with no new
   op and no new bytes; training and fresh
   halve as in 168 at streak 24, and whoever was born
   from bytes halves once per episode with no way out
   on reaching streak 10 instead of 12, everything
   else intact; heir_early_halved_bit=False is
   168 exactly as it is with identical bytes). Prior
   smoke: halving heir at 10 lowers long
   hurts from 9,80 to 9,75 without charging survival
   or level 5, whole fresh bonus charges the
   heir, more dice and waiting charge, halving on
   hurting is a disaster; declared as chosen a
   single change. The whole 168 gate with long
   drift heir and fresh ≥90 %/≥60 meals/≤10
   hurts, old heir ≥90 % and level 5 ≥90;
   7080 trials: base168 and base107 reproduced
   figure by figure; training figure by figure as in
   168, 0,017 deaths, 672,03 meals, 35,38
   hurts; berries 100 % with hurts 0,42,
   whole inheritance, level 4 110,75, level 5
   91,08, whole inverted 100 %, bytes
   3021/3024, 77 whole. Class × side,
   changing and twice heir 95,0 %, fresh
   100 %. Old drift heir 90,0 %, 76,57
   meals, 8,10 hurts; fresh 96,7 %: the old one
   crosses right at the gate. Long drift
   heir 83,3 %, 70,10 meals, 10,52 hurts;
   fresh 88,3 %, 75,73, 10,25; pieza_apagada
   28,3 %, sin_clase 25,0 %, clase_revuelta
   10,0 %. **NEGATIVE verdict under the
   pre-declared gate:** long drift heir and
   fresh do not cross; everything else does, including
   level 5. Halving earlier barely moves the
   mixture, from 10,53 to 10,52 hurts, charging in
   the old one; the halving threshold was not the
   bottleneck. Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 9 new tests
   in
   `tests/test_wsplang_round169_nano_heir_early_halved_bit.py`;
   suite 2848 green, 27 skipped. MCP
   exercised and improved in the round: validate_plan
   requires the guards comidas200 and dolores200,
   with test.

   Round 170 (2026-12-23): the heir probes one
   heartbeat earlier
   (`engine/nano_heir_sustained_probe_bit.py`;
   on top of 169 without touching previous classes, with no
   new op and no new bytes; training and
   fresh probe as in 169 from streak 6, and
   whoever was born from bytes probes the least
   bad side from streak 5 with no way out, everything else
   intact; heir_sustained_probe_bit=False is
   169 exactly as it is with identical bytes). Prior
   smoke: ablations charge or do not move except
   without sustained probe; sustained from 4 is a
   disaster and from 8 does not move; from 5 heir
   only lowers long hurts from 9,75 to 9,00
   without charging fresh or level 5, and whole also
   in training it charges the old one; declared as
   chosen a single change. The whole 169
   gate with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old heir
   ≥90 % and level 5 ≥90; 7080 trials: base169 and
   base107 reproduced figure by figure; training
   figure by figure as in 169, 0,017 deaths,
   672,03 meals, 35,38 hurts; berries 100 %
   with hurts 0,47, whole inheritance, level 4
   110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, 77 whole. Class ×
   side, changing and twice heir 96,7 %,
   fresh 100 %: the side worlds improve.
   Old drift heir 86,7 %, 73,87 meals,
   7,88 hurts; fresh 96,7 %: the old one stops
   crossing. Long drift heir 78,3 %, 67,03
   meals, 9,95 hurts; fresh 88,3 %, 75,73,
   10,25; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 8,3 %. **NEGATIVE
   verdict under the pre-declared gate:** long
   drift heir and fresh do not cross, nor does the
   old heir; everything else does, including
   level 5 and the heir's long hurts,
   which fall from 10,52 to 9,95 and cross their threshold
   for the first time in this line. Probing earlier
   buys hurts by charging survival in
   drift: staying silent one more heartbeat was protection.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 9 new tests
   in
   `tests/test_wsplang_round170_nano_heir_sustained_probe_bit.py`;
   suite 2857 green, 27 skipped. MCP exercised and
   improved in the round: validate_plan requires the
   protocol epsilon and the fitness of the
   inverted one over the gradient, with test.

   Round 171 (2026-12-23): the heir probes
   earlier only if it hurt recently
   (`engine/nano_heir_hurt_probe_bit.py`;
   on top of 170 without touching previous classes, with no
   new op and no new bytes; training and
   fresh probe as in 170, and whoever was born from
   bytes probes at streak 5 only if the last
   hurt was <= 50 heartbeats ago, with no recent hurt
   it stays silent as in 169, everything else
   intact; heir_hurt_probe_bit=False is
   170 exactly as it is with identical bytes). Prior
   smoke: scaling the probe bonus does not
   move, the bonus saturates the argmax; probing
   earlier only with hunger, only the first
   times or also fresh charges or returns
   169; only if it hurt in the last 50 heartbeats
   it raises the heir's long one to 90 % with
   hurts 9,75 without charging fresh or level 5;
   declared as chosen a single change.
   The whole 170 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10
   hurts, old heir ≥90 % and level 5 ≥90;
   7080 trials: base170 and base107 reproduced
   figure by figure; training figure by figure as in
   170, 0,017 deaths, 672,03 meals, 35,38
   hurts; berries 100 % with hurts 0,42,
   whole inheritance, level 4 110,75, level 5
   91,08, whole inverted 100 %, bytes
   3021/3024, 77 whole. Class × side,
   changing and twice heir 95,0 %, fresh
   100 %. Old drift heir 86,7 %, 74,10
   meals, 7,95 hurts; fresh 96,7 %: the
   old one still does not cross. Long drift
   heir 80,0 %, 67,82 meals, 10,18
   hurts; fresh 88,3 %, 75,73, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **NEGATIVE verdict
   under the pre-declared gate:** long drift
   heir and fresh do not cross, nor does the old
   heir; everything else does, including
   level 5. Probing earlier only after recent
   hurt recovers one long seed compared to
   170 but returns hurts above the
   threshold: it splits the charge between survival
   and hurts without removing it. Next: lower
   hurts without charging survival in the
   long mixture, without losing level 5; let the
   chain choose. 10 new tests in
   `tests/test_wsplang_round171_nano_heir_hurt_probe_bit.py`;
   suite 2867 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires the epsilon 0,02 of
   heir and fresh and the mixed training,
   with test.

   Round 172 (2026-12-23): the adult fresh
   listens to the rule more quietly
   (`engine/nano_fresh_age_bonus_bit.py`;
   on top of 171 without touching previous classes, with no
   new op and no new bytes; training and
   heir listen as in 171, and whoever was not
   born from bytes and explores little (epsilon 0,02)
   counts adult heartbeats and from 500 its class
   bonus is multiplied by 0,95, everything else
   intact; fresh_age_bonus_bit=False is
   171 exactly as it is with identical bytes). Prior
   smoke: hurt window and counting hurts do not
   move, the condition is saturated; dice by
   age charge; bonus x0,95 from heartbeat 500
   lowers fresh hurts without charging survival
   or heir if the dose is only for the adult
   fresh, whole in training it charges because the
   bytes change; declared as chosen a single
   change. The whole 171 gate with long
   drift heir and fresh ≥90 %/≥60 meals/≤10
   hurts, old heir ≥90 % and level 5 ≥90;
   7080 trials: base171 and base107 reproduced
   figure by figure; training figure by figure as in
   171, 0,017 deaths, 672,03 meals, 35,38
   hurts; berries 100 % with hurts 0,42,
   whole inheritance, level 4 110,75, level 5
   91,08, whole inverted 100 %, bytes
   3021/3024, 77 whole. Heir figure by
   figure as in 171 in everything. Old drift
   heir 86,7 %, 74,10 meals, 7,95 hurts;
   fresh 96,7 %, 82,60, 7,73: the old one still does not
   cross. Long drift heir 80,0 %, 67,82
   meals, 10,18 hurts; fresh 88,3 %, 75,80,
   10,18; pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **NEGATIVE verdict
   under the pre-declared gate:** long drift
   heir and fresh do not cross, nor does the old
   heir; everything else does, including
   level 5. Attenuating the adult fresh lowers fresh
   hurts from 10,25 to 10,18 without charging, but it is not
   enough: the bottleneck remains in survival in
   drift. Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 10 new tests
   in
   `tests/test_wsplang_round172_nano_fresh_age_bonus_bit.py`;
   suite 2877 green, 27 skipped. MCP exercised and
   improved in the round: validate_plan requires the
   inversion at 500 and the changes 333 and 666,
   with test.

   Round 173 (2026-12-23): the adult heir
   rolls higher dice
   (`engine/nano_heir_age_dice_bit.py`;
   on top of 172 without touching previous classes, with no
   new op and no new bytes; training and
   fresh roll as in 172, and whoever was born from
   bytes counts heartbeats and from 500 its epsilon
   is multiplied by 1,3 when acting, everything else
   intact; heir_age_dice_bit=False is
   172 exactly as it is with identical bytes). Prior
   smoke: bonus by window, hunger, recent hurt or
   meal, streak and age does not move the
   long one or charges hurts; dice by window,
   waiting by hunger, sustained from 5, halving
   again, decay and jumping decisive ones
   charge; heir dice x1,3 from 500
   lowers long and old hurts without charging
   survival or level 5 if the dose is only for
   the adult heir; declared as chosen
   a single change. The whole 172 gate with
   long drift heir and fresh ≥90 %/≥60
   meals/≤10 hurts, old heir ≥90 % and
   level 5 ≥90; 7080 trials: base172 and base107
   reproduced figure by figure; training figure by
   figure as in 172, 0,017 deaths, 672,03
   meals, 35,38 hurts; berries 100 % with
   hurts 0,43, whole inheritance, level 4
   110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, 77 whole. Old drift
   heir 86,7 %, 73,57 meals, 7,80
   hurts; fresh 96,7 %, 82,60, 7,73: the old one
   still does not cross. Long drift heir
   80,0 %, 68,12 meals, 9,93 hurts; fresh
   88,3 %, 75,80, 10,18; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 8,3 %.
   **NEGATIVE verdict under the
   pre-declared gate:** long drift heir and
   fresh do not cross, nor does the old heir; everything
   else does, including level 5 and the
   heir's long hurts below the threshold.
   More adult inherited chance relieves hurts in
   drift without charging survival, but it does not
   raise it: the bottleneck remains in survival in
   drift. Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 10 new tests
   in
   `tests/test_wsplang_round173_nano_heir_age_dice_bit.py`;
   suite 2887 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires the ranges 350-650 and
   400-600 of the drifts, with test.

   Round 174 (2026-12-23): the adult heir
   listens to the rule more quietly
   (`engine/nano_heir_age_bonus_bit.py`;
   on top of 173 without touching previous classes, with no
   new op and no new bytes; training and
   fresh listen as in 173, and whoever was born from
   bytes counts heartbeats and from 500 its class
   bonus is multiplied by 0,9, everything else
   intact; heir_age_bonus_bit=False is
   173 exactly as it is with identical bytes). Prior
   smoke: fresh dice by age, as a young one,
   by window, by hunger and by recent hurt or meal
   charge survival or hurts;
   fresh waiting, halving again, decay and
   halving or rewriting on hurting charge; adult
   heir bonus x0,9 from 500 raises
   old meals without charging survival,
   hurts or level 5 if the dose is only for
   the adult heir; declared as chosen
   a single change. The whole 173 gate with
   long drift heir and fresh ≥90 %/≥60
   meals/≤10 hurts, old heir ≥90 % and
   level 5 ≥90; 7080 trials: base173 and base107
   reproduced figure by figure; training figure by
   figure as in 173, 0,017 deaths, 672,03
   meals, 35,38 hurts; berries 100 % with
   hurts 0,45, whole inheritance, level 4
   110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, 77 whole. Old drift
   heir 88,3 %, 74,27 meals, 7,75
   hurts; fresh 96,7 %, 82,60, 7,73: the old one
   still does not cross, but it rises by one seed.
   Long drift heir 81,7 %, 68,80 meals,
   9,85 hurts; fresh 88,3 %, 75,80, 10,18;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. **NEGATIVE verdict
   under the pre-declared gate:** long drift
   heir and fresh do not cross, nor does the old
   heir; everything else does, including
   level 5 and the heir's long hurts
   below the threshold. Listening to the rule more quietly
   as an adult raises one seed in each drift
   without charging in side or levels, but it is not
   enough: the bottleneck remains in survival in
   drift. Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 10 new tests
   in
   `tests/test_wsplang_round174_nano_heir_age_bonus_bit.py`;
   suite 2897 green, 27 skipped. MCP exercised and
   improved in the round: validate_plan requires the
   sequence 2/berries/3/berries/4/5 and the bytes
   heir, with test.

   Round 175 (2026-12-23): the adult heir
   rolls even higher dice
   (`engine/nano_heir_adult_dice_bit.py`;
   on top of 174 without touching previous classes, with no
   new op and no new bytes; training and
   fresh roll as in 174, and whoever was born from
   bytes from 500 heartbeats multiplies again
   its epsilon by 1,2 when acting, everything else
   intact; heir_adult_dice_bit=False is
   174 exactly as it is with identical bytes). Prior
   smoke: bonus by age does not move or charges;
   fresh dice by age, by window, after
   hurt or by streak charge survival or
   hurts; waiting by threshold or without waiting
   charges; adult heir dice x1,2 extra
   from 500 lower hurts without charging
   survival, fresh or level 5 if the dose
   is only for the adult heir; declared as
   chosen a single change. The whole 174
   gate with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old
   heir ≥90 % and level 5 ≥90; 7080 trials:
   base174 and base107 reproduced figure by
   figure; training figure by figure as in 174,
   0,017 deaths, 672,03 meals, 35,38
   hurts; berries 100 % with hurts 0,52,
   whole inheritance, level 4 110,75, level 5
   91,08, whole inverted 100 %, bytes
   3021/3024, 77 whole. Old drift
   heir 88,3 %, 73,77 meals, 7,77
   hurts; fresh 96,7 %, 82,60, 7,73: the old one
   still does not cross. Long drift heir
   81,7 %, 68,48 meals, 9,98 hurts; fresh
   88,3 %, 75,80, 10,18; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   **NEGATIVE verdict under the
   pre-declared gate:** long drift heir and
   fresh do not cross, nor does the old heir; everything
   else does, including level 5 and the
   heir's long hurts below the threshold.
   More adult dice do not raise survival and
   return hurts from 9,85 to 9,98: the
   smoke dose does not generalize and the bottleneck remains in
   survival in drift. Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 10 new tests in
   `tests/test_wsplang_round175_nano_heir_adult_dice_bit.py`;
   suite 2907 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires nothing queued with the
   chain choosing and the 20-seed smoke,
   with test.

   Round 176 (2026-12-23): calm dice in
   streak (`engine/nano_streak_calm_dice_bit.py`;
   on top of 175 without touching previous classes, with no
   new op and no new bytes; training rolls
   as in 175, and heir and fresh with a streak with no
   way out of at least 4 multiply their epsilon
   by 0,8 when acting, everything else intact;
   streak_calm_dice_bit=False is 175 exactly as it is
   with identical bytes). Prior smoke: no
   variant lowers hurts without charging
   survival; dice and bonus by age, as a
   young one, by window, waiting, sustained probe,
   halving, decay, bonus after recent hurt or
   meal charge or do not move; dice
   x0,8 from streak 4 leave long hurts figure
   by figure, raise fresh meals and charge heir
   meals; declared as chosen a single
   change. The whole 175 gate with long
   drift heir and fresh ≥90 %/≥60 meals/≤10
   hurts, old heir ≥90 % and level 5 ≥90;
   7080 trials: base175 and base107 reproduced
   figure by figure; training figure by figure as in
   175, 0,017 deaths, 672,03 meals, 35,38
   hurts; berries 100 % with hurts 0,52,
   whole inheritance, level 4 110,75, level 5
   91,08, whole inverted 100 %, bytes
   3021/3024, 77 whole. Old drift
   heir 88,3 %, 73,80 meals, 7,77
   hurts; fresh 96,7 %, 82,55, 7,77: the old one
   still does not cross. Long drift heir
   81,7 %, 68,40 meals, 9,88 hurts; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 5,0 %.
   **NEGATIVE verdict under the
   pre-declared gate:** long drift heir and
   fresh do not cross, nor does the old heir; everything
   else does, including level 5 and the
   heir's long hurts below the threshold.
   Calm dice lower heir hurts from
   9,98 to 9,88 but charge fresh meals and
   hurts: the smoke dose does not generalize and the
   bottleneck remains in survival in drift.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 10 new tests
   in
   `tests/test_wsplang_round176_nano_streak_calm_dice_bit.py`;
   suite 2917 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires the smoke without a measured
   gate and the preserved history, with test.

   Round 177 (2026-12-23): calm dice in
   streak fresh only
   (`engine/nano_fresh_streak_calm_dice_bit.py`;
   on top of 176 without touching previous classes, with no
   new op and no new bytes; training rolls
   as in 176, the heir as in 175, and only
   fresh with a streak with no way out of at least 4
   multiplies its epsilon by 0,8 when acting, everything
   else intact;
   fresh_streak_calm_dice_bit=False is 176 exactly
   as it is with identical bytes). Prior smoke: calm
   dice fresh only return the heir to
   175 and keep the fresh gain of 176;
   heir only loses it; bonus in streak does not
   move; waiting in streak, fresh epsilon, fresh
   sustained probe, halving and decay charge;
   declared as chosen a single change. The whole
   176 gate with long drift heir and
   fresh ≥90 %/≥60 meals/≤10 hurts, old
   heir ≥90 % and level 5 ≥90; 7080 trials:
   base176 and base107 reproduced figure by figure;
   training figure by figure as in 176, 0,017
   deaths, 672,03 meals, 35,38 hurts; berries
   100 % with hurts 0,52, whole inheritance, level
   4 110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, 77 whole. Old drift
   heir 88,3 %, 73,77 meals, 7,77
   hurts; fresh 96,7 %, 82,55, 7,77: the old one
   still does not cross. Long drift heir
   81,7 %, 68,48 meals, 9,98 hurts; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   **NEGATIVE verdict under the
   pre-declared gate:** long drift heir and
   fresh do not cross, nor does the old heir; everything
   else does, including level 5 and the
   heir's long hurts below the threshold.
   Calm dice fresh only return the
   heir to 175 and leave fresh as in
   176: splitting the dose does not move survival
   and the bottleneck remains in survival in drift.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 11 new tests
   in
   `tests/test_wsplang_round177_nano_fresh_streak_calm_dice_bit.py`;
   suite 2928 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires no inert class,
   frozen does not enter and nothing new travels, with
   test.

   Round 178 (2026-12-23): fresh halves
   again at streak 36
   (`engine/nano_fresh_again_halved_bit.py`;
   on top of 177 without touching previous classes, with no
   new op and no new bytes; training and
   heir halve as in 177, and only fresh,
   once per episode with no way out on reaching
   streak 36, halves its own counts
   again, everything else intact;
   fresh_again_halved_bit=False is 177 exactly as it is
   with identical bytes). Prior smoke: calm
   fresh dice x0,6, x0,7 and streak 3 give the
   same; x0,9 and streak 5 lose the gain;
   bonus and dice by age, window, recent
   hurt and hunger charge or do not move; fresh
   waiting charges survival; halving again at
   36 does not move any figure; declared as
   chosen a single change. The whole 177
   gate with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old
   heir ≥90 % and level 5 ≥90; 7080 tests:
   base177 and base107 reproduced figure by figure;
   training figure by figure like 177, 0,017
   deaths, 672,03 meals, 35,38 hurts; berries
   100 % with hurts 0,52, whole inheritance, level
   4 110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, the whole 77. Old drift
   heir 88,3 %, 73,77 meals, 7,77
   hurts; fresh 96,7 %, 82,55, 7,77: the old one
   still does not cross. Long drift heir
   81,7 %, 68,48 meals, 9,98 hurts; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   Dose 0 everywhere: streak 36 is not reached.
   **NEGATIVE verdict under the pre-declared
   gate:** long drift heir and fresh do not cross,
   nor does old heir; everything
   else does, including level 5 and the
   heir's long hurts below the threshold.
   Halving again never enters and the candidate
   is figure by figure 177: the threshold lies outside
   what was lived and the bottleneck remains
   survival in drift. Next: lower
   hurts without charging survival in the long
   mixture, without losing level 5; let the chain
   choose. 11 new tests in
   `tests/test_wsplang_round178_nano_fresh_again_halved_bit.py`;
   suite 2939 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires an unmoved gate,
   declared before measuring and complete
   attributions, with a test.

   Round 179 (2026-12-23): in a streak the rule
   sounds lower
   (`engine/nano_streak_bonus_bit.py`;
   on top of 178 without touching previous classes, with no
   new op and no new bytes; training
   listens as in 178, and heir and fresh, with
   a streak without leaving of at least 6, multiply
   their class bonus by 0,9 when acting, everything
   else intact;
   streak_bonus_bit=False is 178 as
   is with identical bytes). Prior smoke test: halving
   again charges or does not move; bonus and dice by
   age, window, young, wait and sustained
   charge or do not move; bonus in streak 6 x0,9 does not
   move any figure; declared as
   the chosen single change. The whole 178 gate
   with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old
   heir ≥90 % and level 5 ≥90; 7080 tests:
   base178 and base107 reproduced figure by figure;
   training figure by figure like 178, 0,017
   deaths, 672,03 meals, 35,38 hurts; berries
   100 % with hurts 0,52, whole inheritance, level
   4 110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, the whole 77. Old drift
   heir 88,3 %, 73,77 meals, 7,77
   hurts; fresh 96,7 %, 82,55, 7,77: the old one
   still does not cross. Long drift heir
   81,7 %, 68,48 meals, 9,98 hurts; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   Dose 45,72 heir beats in long drift,
   12,27 fresh: it enters but does not move any
   figure, the bonus saturates the argmax.
   **NEGATIVE verdict under the pre-declared
   gate:** long drift heir and fresh do not cross,
   nor does old heir; everything
   else does, including level 5 and the
   heir's long hurts below the threshold.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 12 new tests
   in
   `tests/test_wsplang_round179_nano_streak_bonus_bit.py`;
   suite 2951 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires a demo checkpoint and
   an off parameter, with a test.

   Round 180 (2026-12-23): in a streak the rule
   sounds even lower
   (`engine/nano_deep_streak_bonus_bit.py`;
   on top of 179 without touching previous classes, with no
   new op and no new bytes; training
   listens as in 179, and heir and fresh, with
   a streak without leaving of at least 6, multiply
   their class bonus by 0,7 total when acting instead
   of the 0,9 of 179, everything else intact;
   deep_streak_bonus_bit=False is 179 as
   is with identical bytes). Prior smoke test: bonus
   in a streak x0,7 and x1,3 do not move any figure;
   x0,6 charges heir and x0,5 in both arms;
   dice in a streak, sustained, wait, age and
   recent hurt charge or do not move; declared
   as the chosen single change. The whole 179 gate
   with long drift heir and fresh
   ≥90 %/≥60 meals/≤10 hurts, old
   heir ≥90 % and level 5 ≥90; 7080 tests:
   base179 and base107 reproduced figure by figure;
   training figure by figure like 179, 0,017
   deaths, 672,03 meals, 35,38 hurts; berries
   100 % with hurts 0,52, whole inheritance, level
   4 110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, the whole 77. Old drift
   heir 88,3 %, 73,73 meals, 7,77
   hurts; fresh 96,7 %, 82,55, 7,77: the old one
   still does not cross. Long drift heir
   81,7 %, 68,48 meals, 9,98 hurts; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 6,7 %.
   Dose 45,72 heir beats in long drift,
   12,27 fresh: it enters but barely moves any
   figure except 0,04 meals in the old one, the bonus
   keeps saturating the argmax.
   **NEGATIVE verdict under the pre-declared
   gate:** long drift heir and fresh do not cross,
   nor does old heir; everything
   else does, including level 5 and the
   heir's long hurts below the threshold.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 12 new tests
   in
   `tests/test_wsplang_round180_nano_deep_streak_bonus_bit.py`;
   suite 2963 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires identical bytes and
   training the same as the base, with a test.

   Round 181 (2026-12-23): in a long streak the
   rule sounds at half
   (`engine/nano_late_streak_bonus_bit.py`;
   on top of 180 without touching previous classes, with no
   new op and no new bytes; training
   listens as in 180, and heir and fresh, with
   a streak without leaving of at least 12, multiply
   their class bonus by 0,5 total when acting instead
   of the 0,7 from streak 6 of 180, everything
   else intact; late_streak_bonus_bit=False
   is 180 as is with identical bytes).
   Prior smoke test: bonus in streak 12 x0,5 does not move
   any figure; in streak 10 it charges; dice in
   a streak, wait, sustained from 5, halving
   again and recent meal charge or do not move;
   declared as the chosen single change.
   The whole 180 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10
   hurts, old heir ≥90 % and level 5
   ≥90; 7080 tests: base180 and base107
   reproduced figure by figure; training figure
   by figure like 180, 0,017 deaths, 672,03
   meals, 35,38 hurts; berries 100 % with
   hurts 0,52, whole inheritance, level 4
   110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, the whole 77.
   Old drift heir 88,3 %, 73,77 meals,
   7,77 hurts; fresh 96,7 %, 82,55, 7,77: the
   old one still does not cross. Long drift
   heir 81,7 %, 68,48 meals, 9,98
   hurts; fresh 88,3 %, 75,63, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 6,7 %. Dose 36,20 heir beats
   in long drift, 6,75 fresh: it enters
   but barely moves any figure except 0,04
   meals in the old one, the bonus keeps
   saturating the argmax.
   **NEGATIVE verdict under the pre-declared
   gate:** long drift heir and fresh do not cross,
   nor does old heir; everything
   else does, including level 5 and the
   heir's long hurts below the threshold.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 12 new tests
   in
   `tests/test_wsplang_round181_nano_late_streak_bonus_bit.py`;
   suite 2975 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires counted signs and fresh
   in berries, with a test.

   Round 182 (2026-12-24): halving again at
   streak 24 (`engine/nano_again_halved_bit.py`;
   on top of 181 without touching previous classes, with no
   new op and no new bytes; training halves
   as in 181, and heir and fresh, with a streak
   without leaving of at least 24, halve again
   their own counts once per
   episode, everything else intact;
   again_halved_bit=False is 181 as is with
   identical bytes). Prior smoke test: silencing or
   inverting the rule in a streak charges,
   swapping counts is disastrous, zero dice
   in a streak do not move or charge, sustained
   from 4 and waiting only in a streak charge;
   halving again at 24 charges only fresh
   meals; declared as the chosen single change.
   The whole 181 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10
   hurts, old heir ≥90 % and level 5
   ≥90; 7080 tests: base181 and base107
   reproduced figure by figure; training figure
   by figure like 181, 0,017 deaths, 672,03
   meals, 35,38 hurts; berries 100 % with
   hurts 0,52, whole inheritance, level 4
   110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, the whole 77.
   Old drift heir 88,3 %, 73,82 meals,
   7,73 hurts; fresh 96,7 %, 82,53, 7,73: the
   old one still does not cross. Long drift
   heir 81,7 %, 68,40 meals, 10,00
   hurts; fresh 88,3 %, 75,63, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 5,0 %. Dose 0,85 heir halvings
   in long drift, 0,27 fresh: it enters
   little and barely moves, long hurts right
   at the threshold.
   **NEGATIVE verdict under the pre-declared
   gate:** long drift heir and fresh do not cross,
   nor does old heir; everything
   else does, including level 5.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 11 new tests
   in
   `tests/test_wsplang_round182_nano_again_halved_bit.py`;
   suite 2986 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires dose counted in beats
   and remote HEAD at the start and at closing, with
   a test.

   Round 183 (2026-12-24): halving again only
   heir (`engine/nano_heir_again_halved_bit.py`;
   on top of 182 without touching previous classes, with no
   new op and no new bytes; training halves
   as in 182, the heir halves again at
   streak 24 and fresh does not, everything else intact;
   heir_again_halved_bit=False is 182 as is
   with identical bytes). Prior smoke test: halving
   again at 18 charges survival, at 30 or 36 or
   turning it off returns fresh meals without charging, and
   at 24 heir only gives the same as turning it off;
   bonus and dice in a streak do not move or charge,
   sustained from 7 or 8 does not move, decay,
   waiting two and decisive jumping charge;
   declared as the chosen single change.
   The whole 182 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10
   hurts, old heir ≥90 % and level 5
   ≥90; 7080 tests: base182 and base107
   reproduced figure by figure; training figure
   by figure like 182, 0,017 deaths, 672,03
   meals, 35,38 hurts; berries 100 % with
   hurts 0,52, whole inheritance, level 4
   110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, the whole 77.
   Old drift heir 88,3 %, 73,82 meals,
   7,73 hurts; fresh 96,7 %, 82,55, 7,77: the
   old one still does not cross. Long drift
   heir 81,7 %, 68,40 meals, 10,00
   hurts; fresh 88,3 %, 75,63, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 5,0 %. Dose 0,85 heir halvings
   in long drift, 0,00 fresh:
   heir figure by figure 182 and fresh back
   to the 181 figures in side
   worlds, figure by figure in the long one.
   **NEGATIVE verdict under the pre-declared
   gate:** long drift heir and fresh do not cross,
   nor does old heir; everything
   else does, including level 5.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 11 new tests
   in
   `tests/test_wsplang_round183_nano_heir_again_halved_bit.py`;
   suite 2997 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires the whole old gate as
   non-regression and a 7080-test demo, with
   a test.

   Round 184 (2026-12-24): after hurting, the heir
   listens lower
   (`engine/nano_heir_recent_hurt_bonus_bit.py`;
   on top of 183 without touching previous classes, with no
   new op and no new bytes; whoever was born from
   bytes, in the 5 beats after the last hurt,
   multiplies their class bonus by 0,7 when
   acting, training and fresh as in 183, everything
   else intact;
   heir_recent_hurt_bonus_bit=False is 183
   as is with identical bytes). Prior smoke test:
   halving again at another streak or factor, turning off
   halvings, bonus and dice by age, wait with
   hunger, sustained from 6, dice after hurt
   or in window and decay charge or do not
   move; attenuating after recent hurt x0,7 in
   5 beats heir only lowers long hurts
   9,55 to 9,15 without charging survival;
   declared as the chosen single change.
   The whole 183 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10
   hurts, old heir ≥90 % and level 5
   ≥90; 7080 tests: base183 and base107
   reproduced figure by figure; training figure
   by figure like 183, 0,017 deaths, 672,03
   meals, 35,38 hurts; berries 100 % with
   hurts 0,52, whole inheritance, level 4
   110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, the whole 77.
   Old drift heir 90,0 %, 74,82 meals,
   7,95 hurts; fresh 96,7 %, 82,55, 7,77: the
   old one crosses for the first time in this line.
   Long drift heir 85,0 %, 70,15 meals,
   10,12 hurts; fresh 88,3 %, 75,63, 10,25;
   pieza_apagada 28,3 %, sin_clase 25,0 %,
   clase_revuelta 11,7 %. Dose 59,50 attenuated heir beats
   in long drift, 0,00
   fresh: two more seeds in the long one and one
   in the old one, long hurts above the threshold.
   **NEGATIVE verdict under the pre-declared
   gate:** long drift heir and fresh do not cross;
   everything else does,
   including level 5 and old heir.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5; let the chain choose. 11 new tests
   in
   `tests/test_wsplang_round184_nano_heir_recent_hurt_bonus_bit.py`;
   suite 3008 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires variants only in
   evaluation and the whole smoke candidate, with
   a test.

   Round 185 (2026-12-24): after hurting, the heir
   listens even lower
   (`engine/nano_heir_deeper_hurt_bonus_bit.py`;
   on top of 184 without touching previous classes, with no
   new op and no new bytes; whoever was born from
   bytes, in the 5 beats after the last hurt,
   multiplies their class bonus by 0,6 total when
   acting instead of the 0,7 of 184, training and
   fresh as in 184, everything else intact;
   heir_deeper_hurt_bonus_bit=False is 184
   as is with identical bytes). Prior smoke test:
   listening lower also fresh charges,
   heir window of 8 charges survival and
   of 3 returns hurts; x0,6 total in 5
   beats lowers heir long hurts 9,15 to
   9,10 without charging survival; attenuating after
   a meal, dice after hurt, fresh wait,
   fresh sustained, fresh adult bonus,
   decay and halving on hurting charge or do not
   move; declared as the chosen single
   change. The whole 184 gate with long drift
   heir and fresh ≥90 %/≥60 meals/≤10
   hurts, old heir ≥90 % and level 5
   ≥90; 7080 tests: base184 and base107
   reproduced figure by figure; training figure
   by figure like 184, 0,017 deaths, 672,03
   meals, 35,38 hurts; berries 100 % with
   hurts 0,52, whole inheritance, level 4
   110,75, level 5 91,08, whole inverted
   100 %, bytes 3021/3024, the whole 77.
   Old drift heir 95,0 %, 77,62 meals,
   8,07 hurts; fresh 96,7 %, 82,55, 7,77: the
   old one crosses and rises. Long drift heir
   80,0 %, 68,60 meals, 10,35 hurts; fresh
   88,3 %, 75,63, 10,25; pieza_apagada 28,3 %,
   sin_clase 25,0 %, clase_revuelta 13,3 %.
   Dose 60,55 even lower heir beats
   in long drift, 0,00 fresh: it helps in the
   old one and charges three seeds in the long one.
   **NEGATIVE verdict under the pre-declared
   gate:** long drift heir and fresh do not cross;
   everything else does,
   including level 5 and old heir.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5 or the old one; let the chain choose.
   11 new tests in
   `tests/test_wsplang_round185_nano_heir_deeper_hurt_bonus_bit.py`;
   suite 3019 green, 27 skipped. MCP
   exercised and improved in the round:
   side validate_plan requires a numeric threshold,
   arms and held-out/OOD, with a test.

   Round 186 (2026-12-24): even lower only if
   the hurt repeats
   (`engine/nano_heir_repeat_hurt_bonus_bit.py`;
   on top of 185 without touching previous classes, with no
   new op and no new bytes; whoever was born from
   bytes, in the 5 beats after the last hurt,
   listens x0,6 total only if it hurt 3 times in
   the last 100 beats and if not x0,7 as in
   184, training and fresh as in 185;
   heir_repeat_hurt_bonus_bit=False is 185
   as is with identical bytes). Prior smoke test:
   3 hurts in 100 lowers heir long hurts
   9,10 to 8,90 without charging survival or level
   5; in both arms it does not move fresh and fresh
   only charges. The whole 185 gate with
   long drift heir and fresh ≥90 %/≥60
   meals/≤10 hurts, old heir ≥90 % and
   level 5 ≥90; 7080 tests: base185 and base107
   reproduced figure by figure; training figure
   by figure like 185; berries 100 %, whole inheritance,
   level 4 110,75, level 5 91,08,
   whole inverted, bytes 3021/3024, the whole 77.
   Old drift heir 88,3 %, 74,15
   meals, 8,00 hurts: it stops crossing.
   Long drift heir 80,0 %, 68,23 meals,
   9,92 hurts (they cross); fresh 88,3 %, 75,63,
   10,25; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 13,3 %. Dose 32,82
   beats by repetition heir in long drift,
   0,00 fresh. **NEGATIVE verdict under
   the pre-declared gate:** long drift
   heir and fresh do not cross, nor does old heir;
   everything else does, including level 5.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5 or the old one; let the chain choose.
   11 new tests in
   `tests/test_wsplang_round186_nano_heir_repeat_hurt_bonus_bit.py`;
   suite 3030 green, 27 skipped. MCP
   exercised and improved in the round:
   side validate_plan requires a constant,
   checkpoint and secondary metric, with a test.

   Round 187 (2026-12-24): graduated attenuation
   by repetition
   (`engine/nano_heir_graded_hurt_bonus_bit.py`;
   on top of 186 without touching previous classes, with no
   new op and no new bytes; whoever was born from
   bytes, in the 5 beats after the last hurt,
   listens x0,7 with one hurt, x0,6 with two in
   100 beats and x0,514 with three or more,
   training and fresh as in 186;
   heir_graded_hurt_bonus_bit=False is 186
   as is with identical bytes). Prior smoke test:
   graduated raises long heir 90 % to 95 % and
   lowers hurts 8,90 to 8,95 against the base, without
   charging old or level 5; in fresh attenuating
   charges or does not move. The whole 186 gate with
   long drift heir and fresh ≥90 %/≥60
   meals/≤10 hurts, old heir ≥90 % and
   level 5 ≥90; 7080 tests: base186 and base107
   reproduced figure by figure; training figure
   by figure like 186; berries 100 %, whole inheritance,
   level 4 110,75, level 5 91,08,
   whole inverted, bytes 3021/3024, the whole 77.
   Old drift heir 90,0 %, 75,07
   meals, 7,85 hurts: it crosses again.
   Long drift heir 80,0 %, 67,77 meals,
   9,88 hurts (they cross); fresh 88,3 %, 75,63,
   10,25; pieza_apagada 28,3 %, sin_clase
   25,0 %, clase_revuelta 11,7 %. Dose 45,13
   graduated heir beats in long drift,
   0,00 fresh. **NEGATIVE verdict under the
   pre-declared gate:** long drift heir and fresh do not cross;
   everything else does,
   including level 5 and the recovered old one.
   Next: lower hurts without charging
   survival in the long mixture, without losing
   level 5 or the old one; let the chain choose.
   11 new tests in
   `tests/test_wsplang_round187_nano_heir_graded_hurt_bonus_bit.py`;
   suite 3041 green, 27 skipped. MCP
   exercised and improved in the round:
   validate_plan requires declaring the other file
   that is not touched, with a test.

6. Real use: `delta_to_lora` (transplant with an energy verdict) in 7 donors of Qwen3.5-9B; the main result
   is confirmed on a sealed set (results §43.15). `contrast_vector` (control vector from
   two sets of texts, or by position with `think`/`focus` rows) passed its criterion in the happiness study
   (results §43.13). The verdict returns `no_change` when the "fine-tune" is the base (Δ = 0), like OmniCoder-9B and
   OxCoder-9B on the hub.
7. Full repo suite (round 16, 2026-12-08): `pytest tests/` in the venv with torch CPU 2.15.0
   and `transformers` 5.27.0 (installed in the round; `requirements.txt` already asked for it, the venv did not
   have it, and that is why `tests/test_blind_self_repair.py` failed at collection). First pass:
   1417 collected, 1388 green, 27 skipped, 2 failures, 311 subtests, 777 s. The 2 failures:
   `tests/test_discrete_writer.py` (the 1e-12 tolerance of the assertion was below the
   float32 ulp, ~3,6e-12, at that magnitude; the chosen move is the exact argmin in float64,
   so the assertion now compares in float64 — the test, not the solver) and
   `tests/test_record_v6.py` (the local clone was shallow, 15 commits, and the
   pre-registration commit `6ba876c` was not in the history; it exists on GitHub and the test passes with the
   full history, `git fetch --unshallow`). After both fixes, repeat:
   **1417 collected, 1390 green, 27 skipped, 0 failures, 311 subtests, 625 s**.
   Repeat in round 22 (2026-12-09), on `07e3208` with the `subspace_transfer` fix
   but before its 6 new tests: **1406 green, 27 skipped,
   0 failures, 311 subtests, 830 s** (1433 collected). Against round 16: +16 green,
   the same 27 skipped. A `--collect-only` collection today on `ddff0c5` gives 1418
   collected, not 1417, so the real growth in collected is +15, exactly the
   15 new WSPLang tests of rounds 17-21; the +16 green also includes a test
   that in the round 16 record was never collected.
   Repeat in round 26 (2026-12-09), on `d1d334d` with the
   `bench_run` `control_vector=`/`lora=` fix and its 9 new tests: **1435 green, 27 skipped,
   0 failures, 311 subtests, 859 s** (1462 collected). Against round 22: +29 green,
   the same 27 skipped. Reconciliation: +6 are the 6 `subspace_transfer` tests of
   round 22 itself (its full pass ran before writing them), +14 those of round 25
   and +9 those of this round; a `--collect-only` collection on `07e3208` gives 1433
   collected and on `d1d334d` 1453, so the real growth is +20 and +9.
   The 27 skipped are all environmental: 14 ask for `hf_cache/qwen35-08b-hf`, 3 real files
   of Qwen3.5-9B, 2 the nanowsp3 checkpoint, 1 the Qwen3.5-9B tokenizer, 1 CUDA, 1 the fine-tune
   trace, 1 ifeval, 1 triviaqa, 1 data files, 1 the Llama tokenizer and 1
   `models/nanowsp/model.safetensors` (the WSPLang skipped one). There remain 6 `FutureWarning`
   warnings from `transformers` 5.27.0 (`past_key_values` deprecated in `Qwen2`/`Qwen3.5`),
   pre-existing, with no failure. In a shallow clone the v6 provenance test will keep
   failing until the full history is fetched.
   Repeat in round 33 (2026-12-10), on `96bf916` with the 35 new tests of
   rounds 27-32, in a clean isolated copy (worktree on the commit, without
   `data/nanowsp_key.npz` or `data/nanowsp3_weights.safetensors`): **1469 green,
   28 skipped, 0 failures, 311 subtests, 1980 s** (1497 collected). Against round 26:
   +34 green, +35 collected and one more skipped. The 35 new tests all pass; the
   extra skipped one is `tests/test_mcp_server.py:51`, which in round 26 passed because it ran
   in the main copy, where the local ignored file
   `data/nanowsp3_weights.safetensors` exists, and in the clean copy it skips because of its absence — it is not
   a regression or a new test that skips (verified: the same subset of files
   with skip conditions gives 189 green and 27 skipped in the main copy, and 188
   green and 28 skipped in the clean one). The 28 skipped are all environmental, with the same
   composition as the 27 of round 26 plus that one: 14 ask for `hf_cache/qwen35-08b-hf`,
   3 real files of Qwen3.5-9B, 2 the nanowsp3 checkpoint, 1
   `data/nanowsp3_weights.safetensors`, 1 the Qwen3.5-9B tokenizer, 1 CUDA, 1 the fine-tune
   trace, 1 ifeval, 1 triviaqa, 1 data files, 1 the Llama tokenizer and 1
   `models/nanowsp/model.safetensors` (the WSPLang skipped one). The same 6 `FutureWarning`
   warnings from `transformers` 5.27.0 (`past_key_values` deprecated) remain, pre-existing,
   with no failure. Matrix unchanged (58 PASS / 36 FAIL) and WSPLang suite + admission at 313
   green and 1 skipped (274 wsplang + 39 admission, 166 subtests; 1615 s, with the full suite
   running at the same time under load).

### Canonical reproducibility

`--check` validates syntax, budgets and feasibility; it does not execute. In a clean checkout
(without `hf_cache/`, without `models/`, without `lab/runs/`) the expected result is:

| Program | Requires (outside the repo) | `python -m engine.wsplang <programa> --check` |
| --- | --- | --- |
| `programs/canonical/00_offline_smoke.wspl` | Nothing: only read-only `core` ops / patch stack and a `require` on a versioned report | `[PASS]`, exit 0 |
| `programs/canonical/01_control_vector_compile.wspl` | `--check`: only `hf_cache/cc/cc_v2.gguf` (the vector; `model=` and `base_gguf=` are not validated in `--check`, they are only needed in `--run`) | `[FAIL]` (`artefacto inexistente`), exit 1 |
| `programs/canonical/02_knowledge_compile_and_uncompile.wspl` | Model `HuggingFaceTB/SmolLM2-1.7B` (only in `--run`; `--check` does not need it) | `[PASS]`, exit 0 |
| `programs/canonical/03_sealed_evaluation_and_rollback.wspl` | Nothing (patch stack ops) | `[PASS]`, exit 0 |

The `[FAIL]` of 01 in a clean checkout is the feasibility guardrail working, not a
broken program: `check_feasibility` rejects references to non-existent artifacts before executing.
The only `--check` blocker is the vector `hf_cache/cc/cc_v2.gguf` (an empty file at that path
already gives `[PASS]`, Steps: 1); the model and the GGUF base are only needed in `--run`. There is no
versionable fixture for the vector: `*.gguf` and `hf_cache/` are gitignored and it is the author's real artifact,
produced by `programs/cc_vector_v2.wspl` from the real model.
Covered by `tests/test_wsplang_canonical.py` (it executes the real CLI as a subprocess).

`--dry-run` of 00: `[PASS]` (exit 0) in a venv with torch CPU 2.15.0 (2026-12-08, commit `58c7719`):
`list_patches [ok]`, `rollback_last [simulated]`, `require [ok]`. Without torch, `--dry-run` fails before
executing any step with `ModuleNotFoundError: No module named 'torch'` (`execute_plan_v4`
imports `engine.wsplang_ops`, which imports torch in the module; see "Limitations" in the round 2
report). `--check` does not need torch and passes in both environments.

`--run` of 00: exit 0, also verified (2026-12-08, round 3, in an isolated copy of the repo,
never against the real checkout): `list_patches [ok]`, `rollback_last [simulated]`, `require [ok]`.
It is safe because with `allow_write = false` the `rollback_last` is simulated even in `--run` and
no step writes weights; the only effect is the manifest `challenges/wsplang/canonical_offline_smoke.manifest.json`
(besides the empty directory `lab/runs/session_patches/`, which `list_patches` creates when reading the stack).
Both are gitignored (round 4): they are reproducible session artifacts, not evidence;
the other manifests in `challenges/wsplang/` are versioned as evidence.
Covered by `tests/test_wsplang_canonical.py`, which executes `--run` in a temporary copy.

`--check` matrix of the 94 programs (`programs/*.wspl` + canonical), verified on 2026-12-08
on commit `c066e4d` in a clean checkout: 66 PASS, 28 FAIL (18 for a non-existent artifact,
7 for a write op without a safetensors `--model`, 1 for a non-existent SafeTensors model, 1 for
a non-existent `bench_compare` input, 1 for the unimplemented op `poke`): see
[`docs/wsplang_programs_check_matrix.md`](docs/wsplang_programs_check_matrix.md).

## 4. Full use case: `compile_control_vector` (2026-11-11)

The first WSPLang pipeline that goes **from behavior to weights confirmed in sealed**, all in one declarative program
(`engine/cc_compile.py`; plan `lab/probes/cc_weights/OP_PLAN.md`):

```
experiment compile_conclude:
steps:
    step contrast_vector ... out=hf_cache/cc/cc.gguf          # "conclude" vector (or placebo= with placebo_seed=)
    step compile_control_vector model=hf_cache/qwen35-9b-hf vector=hf_cache/cc/cc.gguf \
         calib=lab/runs/cc/traces.jsonl out=lab/runs/cc_weights/vec base_gguf=hf_cache/h4/A0-Q6_K.gguf
```

- Writes, into NEW files (never over the input): `fit.pt` (u per layer, closed ridge), `merged-Q6_K.gguf`
  (requantized copy with `dW = v·uᵀ` in each `ffn_down`), LoRA r1 PEFT, and the compiled placebo of the same norm.
- Gate **G0** included (median across layers of the held-out error |u·x−1| ≤ 0.5): without a benchmark, the gate prevents
  promoting the result; the benchmarks go separately on a sealed set (`verdict.py` sealed mode, C1-C4).
- Provenance of the result that motivated the op: results §43.19 (dev GSM8K 50→87, MATH 6→34, compiled placebo 28/6);
  the sealed set of the .wspl version was the declared acceptance of the plan.

## 5. Living safety rules (runtime, not prompt)

- `FORBIDDEN_TENSORS` / `FORBIDDEN_PATTERNS` (embeddings, lm_head, output_norm): protected except for
  explicit `budgets unlock_tensors`.
- Hard budgets: `max_modified_weights`, `max_delta_norm`, `target_parameter_fraction`; shapes and dtypes must
  match 1:1 (neither add, nor remove, nor change the shape of tensors).
- Feasibility check before executing: rejects unimplemented ops (rule 2026-11-04), write ops on
  GGUF (redirects to `wsp.py`) and references to non-existent files.
- Each intervention leaves a manifest with `wsplang_version` and inspectable JSON results.

## 6. Experiment record

ExperimentRecord: hypothesis, evidence, target, intervention, model_hash, benchmark_version, baseline_result,
candidate_result, placebo_result, holdout_result, conclusion ∈ {SUPPORTED, REJECTED, INCONCLUSIVE}. A failed experiment
remains as reusable knowledge (table of retired ideas in `FOUNDATIONS.md`).

## 7. Version history

- 0.1 (2026-11-03): Antonio's original spec (8 primitives, ExperimentRecord, acceptance criterion); the full text
  is in the git history of this file (`git show 4bd3603:WSP-LANG.md`).
- 0.2-0.6: `docs/wsplang_0.N_spec.md` (addenda per version) and `docs/wsplang_specification.md`.
- 0.7: parser + compiler + runtime with feasibility check; product ops `delta_to_lora` (with
  `transfer_verdict` on `energy.json`) and `contrast_vector`.
- 0.8 (2026-11-18, `docs/wsplang_0.8_spec.md`): localization and composition. `edit_column` / `edit_neurons` (one
  column or a few neurons, structural placebo of the same norm mandatory to evaluate, `budget_params`, report with
  touched parameters, manifest, program for the GGUF), `.weightpatch.json` patches with `apply_patch` /
  `rollback_last` / `list_patches` / `commit_manifest` (stack on disk, base and delta hashes verified, never over
  the input), and `ternary_survival` (measurement; without a ternary writer, results §45.23). Reproduces the MIT Exp 8 edit
  byte by byte through the new op. Without its own behavior result: any claim still needs dev,
  placebo and sealed (§43.17).
- 0.8.1 (2026-11-18): **benchmarks as a section of the language** (`docs/wsplang_0.8_bench_addendum.md`): standard suites
  in `engine/bench_suites/` (dev-2048, dev-8192, sealed 1-3 with a single use, nanowsp-wspx) with hash, ops `bench_run`
  (mandatory identity: sha of the served model, of the vector/LoRA, of the binary and of the suite; verified `provenance=`
  for models generated by WSPLang; model classes with the in-process NanoWSP) / `bench_compare` (pairs, binomial in
  the two scorers, placebo, noise band with the base twice, preservation; verdict only for one edit
  against its base) / `bench_table` (record and table `docs/wsplang_benchmarks.md`); `evaluate_benchmark` goes through the
  same path. Ternary writing for NanoWSP: `ternarize`, `imprint_ternary` (`docs/wsplang_0.8_ternary_addendum.md`;
  results §45.25: ternary capacity is 1/18-1/4,5 of the float one).
- 0.8.2 (2026-11-19): `model_report` reads GGUF directly (`engine/gguf_reader.py`; SenseNova-Loop-9B §45.33).
- 0.8.3 (2026-11-20): op **`quantize`** — extreme quantization via `llama-quantize` + `llama-imatrix` (WikiText-2 train
  calibration), provenance manifest (sha in/out, bits/weight, caveats of requant from Q6_K) and
  `bench_run provenance=` that links the quantized model to its base. Native op on GGUF (`GGUF_WRITE_OPS`:
  writes a NEW file, never the input). 13 tests + real 0.8B smoke test (Q6_K→Q2_K, 4.45 bits/weight because of the
  embedding/head at higher precision). Row 53 (lab/probes/quantize/PLAN.md): does the rank-1 "conclude" edit
  survive at 2 bits? — running (lab/runs/quant/chain.sh).
- 0.8.4: **`require`** guard (`engine/wsplang_require.py`) on JSON artifacts, evaluated statically in `--check`
  when the path already exists and at runtime otherwise (`guard_failed` / `skipped_by_guard`).
- 0.9.0 (`docs/wsplang_0.9_spec.md`): bounded localization (`probe_columns`, `probe_neurons`), preregistered ranking in dev
  (`rank_candidates`), freezing and sealed evaluation with exact rollback (`freeze_evaluation`, `evaluate_candidate`,
  `apply_patch exact=true`, `rollback_last verify_exact=true`), `on_error` policy (`stop` by default), audit
  `imprint_corpus audit=leave_one_out` and hermetic closing of `--dry-run` and GGUF cache on Windows.
- 0.9.1–0.9.4: `materialize_candidates`, `compose_patches`, managed single-GPU servers, `gate_matrix`,
  declarative dispatch `OP_HANDLERS`, `STEP_ARG_SCHEMAS` with AST guard, `run_program_text` and MCP `run_wsplang_program`.
- 1.0.0: knowledge compilation in null space (`compile_knowledge`: multi-token, cumulative $P_{\text{null}}$ in
  5 batches / 50 facts without forgetting, bidirectional against the *reversal curse* with a contrastive margin, hybrid
  `Qwen3.5` support + `Q6_K` GGUF export), compact signed low-rank deltas (`apply_knowledge_delta`,
  `uncompile_knowledge`), formal stability classification in `OP_REGISTRY` (`core` / `experimental` / `stub`) and
  4 verified canonical programs in `programs/canonical/` (00 is the offline smoke test; 01 and 02 require
  local artifacts, see "Canonical reproducibility" in §3).
