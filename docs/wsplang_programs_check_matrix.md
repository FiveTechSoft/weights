# WSPLang: `--check` matrix for all programs

Matrix verified on 2026-12-10 on commit `d51b3ab`, in a clean checkout
(without `hf_cache/`, without `models/`, without local artifacts in `lab/runs/`),
with the system Python (3.12.3; `--check` does not need torch). Command per program:
`python -m engine.wsplang <programa> --check` (exit 0 = PASS, exit 1 = FAIL).

Summary: **94 programs (90 in `programs/*.wspl` + 4 in `programs/canonical/`)**:
**58 PASS, 36 FAIL**.

Reason for the FAIL (first error; a program may accumulate several):

| Reason | Programs |
| --- | ---: |
| Unimplemented op (`poke`, retired by design) | 1 |
| Write op without an explicit `--model` safetensors | 8 |
| Nonexistent SafeTensors model (`probe_columns`) | 1 |
| Nonexistent `bench_compare` input | 1 |
| Nonexistent artifact (feasibility guardrail) | 25 |

One more program carries a `--model` safetensors error as its second error (`qwen35_08b_wsplang_094_e2e.wspl`): 9 programs in total run into that rule.

A FAIL does not mean a broken program. 25 of the 36 are the feasibility
guardrail working: the program references a local artifact (a model in
`hf_cache/`, traces or reports in `lab/runs/`)
that is not in the repo and `--check` rejects it before executing anything. The
`--model` ones are write programs that need the safetensors model to be passed
via the CLI (see the next section). The only FAIL due to an unimplemented op is
`blog_exp5_write_mlp.wspl` (`poke`, retired by design: spec §5.3-5.5, already
documented in the program header). The canonical one that
fails, 01, does so due to a nonexistent artifact, as WSP-LANG.md documents.
The complete classification of the 25, artifact by artifact, is in the
section “The 25 FAILs due to a nonexistent artifact”.

## Programs that fail for lack of `--model`: how to run them

Without `--model`, a write program fails like this (verified 2026-12-08 on
`72686aa`):

```
$ python -m engine.wsplang programs/blog_exp7_unlearn_sycophancy.wspl --check
[FAIL] 3 validation error(s) found:
  * write op 'audit' requires an explicit --model safetensors (not GGUF).
```

With `--model <dir>` pointing to a SafeTensors directory, the `--model`
gate opens and 5 of the 9 programs that run into it pass `--check`
in a clean checkout; the sixth, `nanowsp_architecture`, only passes where the
key `data/nanowsp_key.npz` exists (see below):

```
$ mkdir -p /tmp/empty-model
$ python -m engine.wsplang programs/blog_exp7_unlearn_sycophancy.wspl --check --model /tmp/empty-model
[PASS] Syntax, budgets, and security boundaries valid.
  Steps: 3 | Budgets: {'max_modified_weights': 65536, ...}
```

| Program | With `--model /tmp/empty-model` |
| --- | --- |
| `programs/blog_exp7_unlearn_sycophancy.wspl` | PASS, steps=3 |
| `programs/mimo_fwp_delta_unlearn_v3.wspl` | PASS, steps=4 |
| `programs/mimo_multilayer_reflection_envelope.wspl` | PASS, steps=1 |
| `programs/mimo_spectral_leverage_v4.wspl` | PASS, steps=4 |
| `programs/mimo_surgical_safetensors_v2.wspl` | PASS, steps=3 |
| `programs/transfer_mimo_to_tinyllama.wspl` | Still FAIL: artifact `data/rosetta_mimo_to_tinyllama.npz` nonexistent in a clean checkout, and not producible (see below) |
| `programs/nanowsp_architecture.wspl` | PASS, steps=5, only with the key present (pending versioning; in a clean checkout FAIL due to nonexistent `data/nanowsp_key.npz`) |
| `programs/test_memit_experiment.wspl` | Still FAIL: artifact `models/nanowsp/model_baseline.safetensors` nonexistent in a clean checkout, but producible (see below) |
| `programs/qwen35_08b_wsplang_094_e2e.wspl` | Still FAIL: the step's `model=` takes precedence over the CLI `--model` and points to `hf_cache/qwen35-08b-hf`, which does not exist |

Two warnings: an empty directory only demonstrates the `--model` gate, not that the
program would run (`--check` does not execute anything; `--run` would need the real
tensors). And `--model` pointing to a nonexistent path does not work: the error changes
to `backend detected='unknown'`, not to PASS.

The key `data/nanowsp_key.npz` is the deterministic output of
`scripts/make_nanowsp_key.py` (numpy, seed 42; 512 bytes, SHA-256
`a474b2a5…`), but it is NOT versioned in the repo: round 13 generated it
locally and it never reached `main` (the GitHub connector rejects binary files
and the upload via the web was closed without being completed; verified 2026-12-08:
`get_file_contents` on `main` does not find it and `git ls-files` does not list it).
Until it lands from the author's checkout, `nanowsp_architecture` is the
seventh program that would pass `--check --model <dir>`, but in a clean
checkout it still FAILs due to the nonexistent key (4 errors naming it: 2 via
`vector=` and 2 via `key=`, also checked since round 21). Without
`--model` it still FAILs in the matrix: the `--model` gate is by design, not a
missing artifact. The other remainder, `test_memit_experiment`, cannot be
versioned: its `base=` is a `.safetensors` under `models/`, and the repo's
`.gitignore` forbids versioning model binaries (`*.safetensors`, `models/`).
But its baseline IS producible in a clean checkout, deterministically
(round 18, verified in an isolated copy): `--check` only requires
that the file exists, it does not parse it, and `programs/create_nanowsp.wspl --run`
writes `models/nanowsp/model.safetensors` (SHA-256 `0f1a2e57…`, the same in
three runs; ~40 s with torch CPU), so it is enough to copy it to
`model_baseline.safetensors` for `--check --model <dir>` to give PASS,
Steps: 3. Nothing runs that producer before `--check`, so the matrix row
remains FAIL; what changes is that the blockage stops being “without a
producer” and becomes “without running the producer”.

The rosetta in `transfer_mimo_to_tinyllama` is the other side: the artifact
exists as a producer but not as a file. The matrix is the output of
`rig/cross_model_transfer.py` (Procrustes, T 2048x4096, 2000 anchors, mean cos
0.8246, report versioned in
`rig_runs/cross_model_transfer_report.json`), which needs both real
models — TinyLlama in the author's HF cache and `hf_cache/mimo-distill-hf` —
so it is not producible in a clean checkout, and it is also gitignored
(`data/rosetta_*.npz`). Until round 20 the validator did not even
check it: `rosetta` was not among the artifact keys of
`check_feasibility` (`vector=` was), so `--check --model <dir>` gave
PASS, Steps: 1, with the rosetta missing, while `--dry-run` failed with
the step in error (rc=1) and with a minimal rosetta it went to `simulated`
(rc=0). Round 20 adds `rosetta` to those keys — a concrete validator bug, like the
round 3 count — and now `--check --model <dir>`
FAILs with exactly 1 error naming
`data/rosetta_mimo_to_tinyllama.npz`; with a rosetta present it returns to
PASS, Steps: 1. The vector `data/u_loop_L14.npz` is versioned, the
transfer was run in the author's checkout on 2026-11-04 (projected
norm 0.6927) and its output `data/u_loop_tinyllama_L10.npz` is also
versioned. The saved manifest
`challenges/wsplang/transfer_mimo_to_tinyllama.manifest.json` remains at
0.6.0 with 5 steps (it counted the `budgets` lines) and cannot be regenerated
until the rosetta exists: only `--run` rewrites it.

Round 21 closes the same hole in the other artifact keys that
`check_feasibility` did not check. `rosetta_align` (`source=`/`target=`,
the anchors of spec 0.6) is not used by any program in the repo, but a
test program in an isolated copy gave PASS with `--model` and both
anchors missing, while `--dry-run` failed with the step in error;
now it FAILs with 2 errors naming them, and with two minimal `.npz` files it returns
to PASS, Steps: 1. The same for `key=` (alias of `vector=` in
`delta_unlearn`, `fwp_overlay` and `assert_orthogonal_preservation`) and
for `delta=` in `ternary_survival` (see the artifact section:
`ternary_cc9b.wspl` goes from PASS to FAIL and the matrix to 69/25). The model
keys (`model=`, `base_gguf=`) remain unchecked by design: they are
resolved at runtime, not in `--check` (round 15); and `out=`/`gguf=` are
outputs, not inputs, so they are not checked either. `control_vector=` and
`lora=` in `bench_run` have been checked since round 26 (see the artifact
section): the round 15 reasoning did not hold for `control_vector=` in
the llm-logits class — `run_dist_shift` passes it to llama-perplexity as
`--control-vector-scaled` and the binary opens it — and in the server class
both name files that the server had to load at startup. The
`lora=` in `compile_control_vector` remains unchecked, but it is a flag
(`0`/`1`), not a path: the suffix filter of the generic loop leaves it
out.

## The two singular FAILs `probe_columns` and `bench_compare`: missing artifacts, not broken ops

The two FAIL reasons with a single program each are not renamed,
unimplemented or poorly documented ops: both ops are implemented (in
`IMPLEMENTED_OPS`, with dispatch in `engine/wsplang_ops.py` and their own tests) and
what is missing are local artifacts that no program in the repo produces in a
clean checkout.

- `programs/quant_compare.wspl` (reason `Nonexistent bench_compare input`):
  a downstream aggregator program. Its 5 `arm=` inputs are exactly the
  `out=` of the 5 sibling programs `quant_rank_*`, which must be run
  first (they need the llama server on port 8095 and the quantized
  GGUFs):

  | Missing input in `quant_compare` | Produced by |
  | --- | --- |
  | `lab/runs/quant/rank_base_q2k.json` | `programs/quant_rank_base_q2k.wspl` |
  | `lab/runs/quant/rank_base_iq2xs.json` | `programs/quant_rank_base_iq2xs.wspl` |
  | `lab/runs/quant/rank_compiled_iq2xs.json` | `programs/quant_rank_compiled_iq2xs.wspl` |
  | `lab/runs/quant/rank_unsloth_ud_q2kxl.json` | `programs/quant_rank_unsloth_ud_q2kxl.wspl` |
  | `lab/runs/quant/rank_unsloth_ud_iq2xxs.json` | `programs/quant_rank_unsloth_ud_iq2xxs.wspl` |

  The bases `lab/runs/rank/qwen9b_base.json` and `lab/runs/rank/qwen9b_compiled.json`
  are in the repo. The double message per missing file (`input arm= does
  not exist` + `nonexistent artifact ... (evidence closure failed)`) is
  validator behaviour, not a bug.

- `programs/qwen35_08b_wsplang_094_e2e.wspl` (reason `Nonexistent SafeTensors
  model (probe_columns)`): an end-to-end experiment that needs the local model
  `hf_cache/qwen35-08b-hf` and the GGUF base
  `hf_cache/qwen35-08b-gguf/Qwen_Qwen3.5-0.8B-Q6_K.gguf`, neither versioned
  and no program produces or downloads them. The `direction=data/exp8_L15_u.npy`
  is in the repo, the tensor is not protected and the `top_k` / `alpha` /
  `mode` pass validation. Nor does the CLI `--model` save it: the
  step's `model=` takes precedence over it.

The same pattern appeared in `programs/bench_band9b_apply.wspl`: its inputs
`lab/runs/bench/imported/*.json` are not produced by any WSPLang program in the
repo; they are written by `lab/probes/wsplang_bench/backfill.py` (see the next
section, class B). Since round 11 those 5 inputs are versioned in the
repo: they are the deterministic output of the backfill from the reports in
`lab/runs/cc_v2/`, and re-running the backfill in a clean checkout regenerates them
byte for byte (verified), so the program now passes `--check`.
Its bases are produced by `bench_band9b_a/b.wspl` (PASS) as
`lab/runs/bench/qwen9b_base_a/b.json`.

## The 25 FAILs due to a nonexistent artifact: what is missing and where it would come from

Each of the 25 programs that fail with the reason `Nonexistent artifact`
references a local artifact missing in a clean checkout. It is not a path
error in the program nor a broken op: it is the feasibility
guardrail. Classes:

- **A — `out=` of another program in the repo.** The artifact is the output of a
  sibling WSPLang program, which in turn needs a local model to run.
- **B — `out=` of a script in the repo.** It is written by a script in `lab/probes/`,
  not a WSPLang program; the script in turn needs traces, a model or a
  server.
- **C — external.** A GGUF model, imatrix or spec that only exists on the author's
  machine (or that an external tool produces); no program or script
  in the repo generates it.

There was a fourth class, **D — non-portable path** (an absolute Windows path
`C:\Users\Anto\...` to a local model: on Linux it failed even if the model
existed), with two programs. Since round 12 it no longer exists: both
programs use the runtime's default-path mechanism and pass
`--check` (see their headers): `compare_qwen_base_to_mimo.wspl` omits
`base=` and the runtime uses `DEFAULT_QWEN_BASE_GGUF` (`WSP_BASE_GGUF`, or
`hf_cache/qwen35base/Qwen3.5_9B_Base.Q6_K.gguf`); `fix_mimo_tool_loops.wspl`
omits `base=` in its `diff` and the runtime uses `DEFAULT_MIMO_GGUF`
(`WSP_MODELO_GGUF`, or `hf_cache/mimo-gguf/MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf`).
If the model lives outside those paths, the environment variables point to it;
the model is resolved at runtime, not in `--check`.

| Program | Missing artifact | Class | Where it would come from |
| --- | --- | --- | --- |
| `programs/cc08_vector.wspl` | `lab/runs/cc08/pos.jsonl`, `neg.jsonl` | B | `lab/probes/cc/cc.py rows` from the traces (llama server + 0.8B model) |
| `programs/cc_compile_repro.wspl` | `hf_cache/cc/cc.gguf`; `lab/runs/cc/traces.jsonl` | A + B | `cc_vector.wspl` (`out=`); `lab/probes/cc/cc.py traces` |
| `programs/cc_compile_v2.wspl` | `hf_cache/cc/cc_v2.gguf`; `lab/runs/cc/traces.jsonl` | A + B | `cc_vector_v2.wspl` (`out=`); `lab/probes/cc/cc.py traces` |
| `programs/cc_llama_compile.wspl` | `hf_cache/cc_llama/cc_llama_scaled.gguf` | B | `lab/probes/cc_phi/scale_vector.py` from `cc_llama.gguf` (`out=` of `cc_llama_vector.wspl`) |
| `programs/cc_phi_compile.wspl` | `hf_cache/cc_phi/cc_phi_x0.5.gguf` | B | `lab/probes/cc_phi/scale_vector.py` from `cc_phi.gguf` (`out=` of `cc_phi_vector.wspl`), scale 0.5 |
| `programs/dist9b_arms.wspl` | `hf_cache/h4/A0-Q6_K.gguf` | C | Local A0 base GGUF, not versioned |
| `programs/dist9b_base.wspl` | `hf_cache/h4/A0-Q6_K.gguf` | C | Local A0 base GGUF, not versioned |
| `programs/dist9b_merged.wspl` | `hf_cache/h4/A0-Q6_K.gguf` | C | Local A0 base GGUF, not versioned |
| `programs/quant_build.wspl` | `hf_cache/quant/qwen9b-IQ2_XS.imatrix.gguf`, `compiled-IQ2_XS.imatrix.gguf` | C | `llama-imatrix` (llama.cpp, GPU, WikiText-2 train) on A0 and the merged from `cc_compile_v2` |
| `programs/quant_dist.wspl` | `hf_cache/h4/A0-Q6_K.gguf` (first error) | C + A | A0 base; it is also an aggregator of `quant_build` and `dist9b_base` |
| `programs/quant_unsloth.wspl` | `hf_cache/h4/A0-Q6_K.gguf` (first error) | C | A0 base; also external Unsloth GGUFs |
| `programs/skill2_compile.wspl` | `hf_cache/skill2/skill2_scaled.gguf`; `lab/runs/skill2/calib.jsonl` | B | `lab/probes/cc_phi/scale_vector.py` from `skill2.gguf` (`out=` of `skill2_vector.wspl`); `lab/probes/skill2/skill2.py calib` |
| `programs/ternary_cc9b.wspl` | `hf_cache/cc_op_v2/vector/fit.pt` | B | `engine/cc_compile.py` (fit) from the .gguf vector of `cc_op_v2`; it needs the model and the traces. Until round 21 the validator did not even check it: `delta=` was not among the artifact keys of `check_feasibility`, so `--check` gave PASS, Steps: 4, with the file missing even in the main checkout, and `--dry-run` simulated the 4 steps (only `--run` would read it) |
| `programs/canonical/01_control_vector_compile.wspl` | `hf_cache/cc/cc_v2.gguf` | A | `cc_vector_v2.wspl` (`out=`); the vector is the ONLY `--check` blockage (an empty file at that path already gives PASS, Steps: 1; `model=` and `base_gguf=` are not validated in `--check`, they are only needed in `--run`); without a versionable fixture (`*.gguf` and `hf_cache/` gitignored, and it is the author's real artifact). See its header |
| `programs/dt_bias_minus.wspl` | `servidos/qwen35-9b__dt_minus05.gguf.manifest.json` | C | `wsp.py` manifest of the dt edition (the edited model lives in `servidos/`, outside the repo); `read_provenance` reads it at the end of `--run`. Since round 25 the validator checks it: before it gave an empty PASS |
| `programs/dt_bias_plus.wspl` | `servidos/qwen35-9b__dt_plus05.gguf.manifest.json` | C | As the previous one, `wsp.py` manifest of the dt edition |
| `programs/dt_bias_pm.wspl` | `servidos/qwen35-9b__dt_pm05_seed2026.gguf.manifest.json` | C | As the previous one, `wsp.py` manifest of the dt edition |
| `programs/quant_rank_base_iq2xs.wspl` | `hf_cache/quant/qwen9b-IQ2_XS.gguf.manifest.json` | A | `quant_build.wspl` (`--run`): the manifest is written next to the GGUF (`engine/quantize_op.py`, `<out>.manifest.json`) |
| `programs/quant_rank_base_q2k.wspl` | `hf_cache/quant/qwen9b-Q2_K.gguf.manifest.json` | A | `quant_build.wspl` (first run; the step is no longer in the program, see its header: the manifest is the `<out>.manifest.json` of that `quantize`) |
| `programs/quant_rank_compiled_iq2xs.wspl` | `hf_cache/quant/compiled-IQ2_XS.gguf.manifest.json` | A | `quant_build.wspl` (`--run`), as the previous one |
| `programs/rank_compiled.wspl` | `hf_cache/cc_op_v2/report.json` | A | `cc_compile_v2.wspl` (`out=hf_cache/cc_op_v2/report.json`); the report is written by `engine/cc_compile.py` when compiling |
| `programs/rank_jack05.wspl` | `hf_cache/close_lora/demo_jack_r16.gguf` | C | Local LoRA adapter, not versioned; the llama server loads it at startup with `--lora ... --lora-init-without-apply` and each request asks for adapter 0. Since round 26 the validator checks it: before it gave an empty PASS |
| `programs/rank_jack05_vec10.wspl` | `hf_cache/close_lora/demo_jack_r16.gguf`; `hf_cache/cc/cc_v2.gguf` | C + A | As the previous one (lora=) and as canonical 01 (control_vector= `cc_vector_v2.wspl` (`out=`)) |
| `programs/rank_vec05.wspl` | `hf_cache/cc/cc_v2.gguf` | A | `cc_vector_v2.wspl` (`out=`); in the server class the vector is only recorded in the run identity, but the server had to load it at startup. Since round 26 the validator checks it: before it gave an empty PASS |
| `programs/rank_vec07.wspl` | `hf_cache/cc/cc_v2.gguf` | A | As the previous one, scale 0.7 |

The only one of the 17 that was producible in a clean checkout without a server or
external model was `bench_band9b_apply.wspl`: its 5 inputs are written by
`backfill.py` (CPU, without new runs) from the reports in `lab/runs/cc_v2/`,
and since round 11 those 5 outputs are versioned in the repo (deterministic
backfill output; re-running it in a clean checkout regenerates them
byte for byte), so the program now passes `--check`. Since round 18 the
second is `test_memit_experiment`: its baseline is produced by
`programs/create_nanowsp.wspl --run` (deterministic, SHA-256 `0f1a2e57…`) with
a copy to `model_baseline.safetensors`, but since that `.safetensors` cannot
be versioned (`*.safetensors`, `models/`), its row remains FAIL until
someone runs the producer (see the `--model` section). Since round 12 the
two programs of the old class D also pass `--check` (see above),
and the key `data/nanowsp_key.npz` has remained pending versioning since
round 13 (see the `--model` section): `nanowsp_architecture` would pass
`--check --model <dir>` when the key is in the repo, but in a clean checkout
it still FAILs due to the nonexistent key. Without `--model` that program still
FAILs in the matrix due to the gate, which is by design. Since round 14 the example
spec `lab/probes/nullspace_k2w/spec_example.json` is also versioned
(2 fictitious facts, schema in `engine/nullspace_write.py`), so
canonical 02 passes `--check` in a clean checkout and the matrix is
69 PASS / 25 FAIL. The other artifact that is generable locally,
`lab/runs/skill2/calib.jsonl` (`skill2.py calib`, deterministic from the
versioned `gens.jsonl`, 27 rows), is not versioned: `skill2_compile`
would still fail due to the scaled vector, which needs the model.
The remaining 25 ultimately depend on a local model (`hf_cache/`, not versioned) or on the
llama server, so in a clean checkout they still fail; that is what is expected and
it does not change their classification. Since round 21 the fourteenth is
`ternary_cc9b.wspl` (see the table): its `delta=` is the output of
`engine/cc_compile.py` (fit) and the validator did not check it, so it
gave an empty PASS; now it FAILs instead of promising 4 steps that only
`--run` would disprove. Since round 25 there are seven more (see the table):
the `provenance=` in `bench_run` — manifests that `read_provenance` reads
at the end of `--run` — were not checked by the validator either, so seven
programs that passed `--check` gave an empty PASS with the manifest
missing; now they FAIL and the matrix is 62 PASS / 32 FAIL. Since round 26
there are four more (see the table): the `control_vector=`/`lora=` in
`bench_run` — the vector that `run_dist_shift` hands to llama-perplexity
in the llm-logits class and the files that the server had to load at
startup in the server class — were not checked by the validator either,
so four programs that passed `--check` gave an empty PASS with the
file missing; now they FAIL and the matrix is 58 PASS / 36 FAIL.

| Program | Result | Steps / first error |
| --- | --- | --- |
| `programs/adapter_report_pi.wspl` | PASS | steps=1 |
| `programs/bench_band9b_a.wspl` | PASS | steps=1 |
| `programs/bench_band9b_apply.wspl` | PASS | steps=4 |
| `programs/bench_band9b_b.wspl` | PASS | steps=1 |
| `programs/bench_band9b_compare.wspl` | PASS | steps=3 |
| `programs/bench_full9b_base.wspl` | PASS | steps=2 |
| `programs/blog_exp1_reading_weights.wspl` | PASS | steps=3 |
| `programs/blog_exp3_language_and_domains.wspl` | PASS | steps=4 |
| `programs/blog_exp5_write_mlp.wspl` | FAIL | RETIRED by design (spec §5.3-5.5): single-weight edits are CLI (`wsp.py poke`), not WSPLang steps. op 'poke' NOT implemented in the runtime (before it ran as a silent 'skipped' and did nothing). Rewrite the step with an op from ['adapter_report', 'apply_knowledge_delta', 'apply_patch', 'arch_diff', 'architec… |
| `programs/blog_exp7_unlearn_sycophancy.wspl` | FAIL | write op 'audit' requires an explicit --model safetensors (not GGUF). |
| `programs/build_karpathy_nanogpt.wspl` | PASS | steps=3 |
| `programs/cc08_vector.wspl` | FAIL | nonexistent artifact for op 'contrast_vector': lab/runs/cc08/pos.jsonl (evidence closure failed) |
| `programs/cc_compile_repro.wspl` | FAIL | nonexistent artifact for op 'compile_control_vector': hf_cache/cc/cc.gguf (evidence closure failed) |
| `programs/cc_compile_v2.wspl` | FAIL | nonexistent artifact for op 'compile_control_vector': hf_cache/cc/cc_v2.gguf (evidence closure failed) |
| `programs/cc_llama_compile.wspl` | FAIL | nonexistent artifact for op 'compile_control_vector': hf_cache/cc_llama/cc_llama_scaled.gguf (evidence closure failed) |
| `programs/cc_llama_vector.wspl` | PASS | steps=1 |
| `programs/cc_phi_compile.wspl` | FAIL | nonexistent artifact for op 'compile_control_vector': hf_cache/cc_phi/cc_phi_x0.5.gguf (evidence closure failed) |
| `programs/cc_phi_vector.wspl` | PASS | steps=1 |
| `programs/cc_vector.wspl` | PASS | steps=1 |
| `programs/cc_vector_v2.wspl` | PASS | steps=1 |
| `programs/compare_qwen_base_to_mimo.wspl` | PASS | steps=6 |
| `programs/concept27b_forensic.wspl` | PASS | steps=1 |
| `programs/create_nanowsp.wspl` | PASS | steps=12 |
| `programs/create_nanowsp2.wspl` | PASS | steps=13 |
| `programs/create_nanowsp2_batch.wspl` | PASS | steps=2 |
| `programs/decompile_roundtrip_nanogpt.wspl` | PASS | steps=2 |
| `programs/dist9b_arms.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (evidence closure failed) |
| `programs/dist9b_base.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (evidence closure failed) |
| `programs/dist9b_compare.wspl` | PASS | steps=9 |
| `programs/dist9b_compare3.wspl` | PASS | steps=7 |
| `programs/dist9b_merged.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (evidence closure failed) |
| `programs/dreaming_covariance_steering.wspl` | PASS | steps=4 |
| `programs/dt_bias_compare.wspl` | PASS | steps=6 |
| `programs/dt_bias_minus.wspl` | FAIL | nonexistent artifact for op 'bench_run': servidos/qwen35-9b__dt_minus05.gguf.manifest.json (evidence closure failed) |
| `programs/dt_bias_plus.wspl` | FAIL | nonexistent artifact for op 'bench_run': servidos/qwen35-9b__dt_plus05.gguf.manifest.json (evidence closure failed) |
| `programs/dt_bias_pm.wspl` | FAIL | nonexistent artifact for op 'bench_run': servidos/qwen35-9b__dt_pm05_seed2026.gguf.manifest.json (evidence closure failed) |
| `programs/e3_semantic_logic.wspl` | PASS | steps=4 |
| `programs/example_semantic_areas.wspl` | PASS | steps=4 |
| `programs/extract_huatuo.wspl` | PASS | steps=1 |
| `programs/extract_jackod.wspl` | PASS | steps=1 |
| `programs/extract_omnicoder.wspl` | PASS | steps=1 |
| `programs/extract_oss_distilled.wspl` | PASS | steps=1 |
| `programs/extract_oxcoder.wspl` | PASS | steps=1 |
| `programs/fix_mimo_tool_loops.wspl` | PASS | steps=3 |
| `programs/happy_vector.wspl` | PASS | steps=1 |
| `programs/happy_vector_v2.wspl` | PASS | steps=1 |
| `programs/mimo_fwp_delta_unlearn_v3.wspl` | FAIL | write op 'assert_orthogonal_preservation' requires an explicit --model safetensors (not GGUF). |
| `programs/mimo_multilayer_reflection_envelope.wspl` | FAIL | write op 'layer_envelope' requires an explicit --model safetensors (not GGUF). |
| `programs/mimo_spectral_leverage_v4.wspl` | FAIL | write op 'spectral_audit' requires an explicit --model safetensors (not GGUF). |
| `programs/mimo_surgical_safetensors_v2.wspl` | FAIL | write op 'audit' requires an explicit --model safetensors (not GGUF). |
| `programs/nanowsp_architecture.wspl` | FAIL | write op 'spectral_audit' requires an explicit --model safetensors (not GGUF). |
| `programs/quant_build.wspl` | FAIL | nonexistent artifact for op 'quantize': hf_cache/quant/qwen9b-IQ2_XS.imatrix.gguf (evidence closure failed) |
| `programs/quant_compare.wspl` | FAIL | op 'bench_compare' input arm= does not exist: lab/runs/quant/rank_base_q2k.json |
| `programs/quant_dist.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (evidence closure failed) |
| `programs/quant_rank_base_iq2xs.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/quant/qwen9b-IQ2_XS.gguf.manifest.json (evidence closure failed) |
| `programs/quant_rank_base_q2k.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/quant/qwen9b-Q2_K.gguf.manifest.json (evidence closure failed) |
| `programs/quant_rank_compiled_iq2xs.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/quant/compiled-IQ2_XS.gguf.manifest.json (evidence closure failed) |
| `programs/quant_rank_unsloth_ud_iq2xxs.wspl` | PASS | steps=1 |
| `programs/quant_rank_unsloth_ud_q2kxl.wspl` | PASS | steps=1 |
| `programs/quant_unsloth.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/h4/A0-Q6_K.gguf (evidence closure failed) |
| `programs/qwen35_08b_wsplang_094_e2e.wspl` | FAIL | op 'probe_columns' requires an existing SafeTensors model directory: hf_cache/qwen35-08b-hf |
| `programs/rank_base.wspl` | PASS | steps=1 |
| `programs/rank_compare.wspl` | PASS | steps=11 |
| `programs/rank_compare2.wspl` | PASS | steps=4 |
| `programs/rank_compare_he.wspl` | PASS | steps=6 |
| `programs/rank_compiled.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/cc_op_v2/report.json (evidence closure failed) |
| `programs/rank_jack05.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/close_lora/demo_jack_r16.gguf (evidence closure failed) |
| `programs/rank_jack05_vec10.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/close_lora/demo_jack_r16.gguf (evidence closure failed) |
| `programs/rank_jackfull.wspl` | PASS | steps=1 |
| `programs/rank_llama.wspl` | PASS | steps=1 |
| `programs/rank_mimo.wspl` | PASS | steps=1 |
| `programs/rank_phi.wspl` | PASS | steps=1 |
| `programs/rank_twil.wspl` | PASS | steps=1 |
| `programs/rank_vec05.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/cc/cc_v2.gguf (evidence closure failed) |
| `programs/rank_vec07.wspl` | FAIL | nonexistent artifact for op 'bench_run': hf_cache/cc/cc_v2.gguf (evidence closure failed) |
| `programs/sensenova_report.wspl` | PASS | steps=1 |
| `programs/skill2_compile.wspl` | FAIL | nonexistent artifact for op 'compile_control_vector': hf_cache/skill2/skill2_scaled.gguf (evidence closure failed) |
| `programs/skill2_vector.wspl` | PASS | steps=1 |
| `programs/synthesize_nanogpt_ngram.wspl` | PASS | steps=1 |
| `programs/taskvec_mult.wspl` | PASS | steps=4 |
| `programs/ternary_cc9b.wspl` | FAIL | nonexistent artifact for op 'ternary_survival': hf_cache/cc_op_v2/vector/fit.pt (evidence closure failed) |
| `programs/ternary_exp8.wspl` | PASS | steps=4 |
| `programs/ternary_nanowsp_demo.wspl` | PASS | steps=2 |
| `programs/test_memit_experiment.wspl` | FAIL | write op 'memit_imprint' requires an explicit --model safetensors (not GGUF). |
| `programs/train_nanogpt_shakespeare_char.wspl` | PASS | steps=1 |
| `programs/transfer_mimo_to_tinyllama.wspl` | FAIL | write op 'cross_project' requires an explicit --model safetensors (not GGUF). |
| `programs/transplant_jackrong_math.wspl` | PASS | steps=1 |
| `programs/transplant_leo_math.wspl` | PASS | steps=1 |
| `programs/turbo27b_report.wspl` | PASS | steps=1 |
| `programs/verify_mit_loop_suppression.wspl` | PASS | steps=3 |
| `programs/canonical/00_offline_smoke.wspl` | PASS | steps=3 |
| `programs/canonical/01_control_vector_compile.wspl` | FAIL | nonexistent artifact for op 'compile_control_vector': hf_cache/cc/cc_v2.gguf (evidence closure failed) |
| `programs/canonical/02_knowledge_compile_and_uncompile.wspl` | PASS | steps=2 |
| `programs/canonical/03_sealed_evaluation_and_rollback.wspl` | PASS | steps=2 |

To regenerate this matrix, run `python scripts/regenerate_check_matrix.py`;
`tests/test_wsplang_canonical.py` covers the canonical case (00, 02 and 03
pass, 01 fails due to a nonexistent artifact), `tests/test_wsplang_check_matrix.py`
verifies that this table lists all programs and that its counts add up, and
`tests/test_wsplang_regenerate_matrix.py` verifies that the script regenerates a
coherent matrix in a temporary copy.
