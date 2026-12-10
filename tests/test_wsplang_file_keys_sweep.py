"""test_wsplang_file_keys_sweep.py — Round 37: systematic sweep of every op
in engine/wsplang_ops.py that loads an optional file.

Rounds 20-21/25-26 closed --check holes (keys missing from `file_keys`
or from a special case in `check_feasibility`); rounds 35-36 closed
silent fallbacks in --run (a passed-but-missing file ignored with output
identical to the run without it) in `leace_erase` and `jepa_steer`.
This round asks the same question of every remaining op.

What the sweep found (all demonstrated in a clean isolated copy on
c725323, synthetic model W [64, 128], target 64-dim):

- Three silent ignores in --run, all with a --check gap too:
  * `audit` u_path= (alias of vector=): --check passed, --run ok with a
    result byte-identical to the no-vector run (no directional_energy);
    vector=<real> adds directional_energy 1.0382.
  * `permute_align` target_reference=/ref=: --check passed, --run ok with
    gain 0.0 and similarity 1.0 -> 1.0 (W aligned to itself) for a missing
    .txt, a missing directory, and even an existing .txt reference; a real
    column-permuted reference gives gain 0.9848, sim 0.0152 -> 1.0.
  * `assert_behavioral_drift` corpus=/anchor_corpus=: --check passed,
    --run measured the canned Alice fallback text (PPL 277.598644, the
    same as the no-corpus run with the default deleted; a real corpus
    gives 286.779614) while the manifest still recorded
    corpus_evaluated=<missing name>.
- Nine --check gaps whose --run already failed loudly (rounds 20-21
  class): decoupled_delta erase_vector=/erase_key=/write_key=/write_value=
  ("Vector file not found"), export_control_vector in= (same),
  project_out/project_in u_path= (same), jepa_steer target_latent=
  (same) and activations=/probe_activations= (FileNotFoundError from
  np.load), evaluate_candidate rank_report=/previous_gate= (only read in
  sealed branches via _read_json, which raises), materialize_knowledge
  delta= bundle dir ("local delta bundle directory required" from
  preflight; the round-25 special case listed only
  apply_knowledge_delta/uncompile_knowledge).

The fix follows the round-35/36 pattern exactly: the 15 missing keys
join `file_keys` (optional to pass, must exist if passed),
materialize_knowledge joins the delta-bundle special case, and the three
silent ops raise naming the file when the passed file does not exist
(permute_align also raises for an existing reference with an unsupported
format, which the else branch used to align to itself). No op's maths
and no no-file fallback changes.

The sweep table at the bottom pins the whole audit: every optional
file key of every op, with the missing file failing --check naming it.
Deliberate non-checks, recorded here and not in the table:
- model keys (model=, base_gguf=, base_model=, adapter=) resolve at run
  time (round 15); a/b of arch_diff/delta_stats/delta_to_lora/model_report
  are covered only when they carry a file suffix (a bare model directory
  is a model input, same decision).
- bench_table index=: a missing index is an empty registry by design
  (the op creates it on first use).
- bench_run binary= / evaluate_candidate server_binary=: executables,
  loud at run time via subprocess; the suffix filter would skip typical
  paths anyway. bench_run sealed_reservation=/use_id and
  evaluate_candidate session=: ids / state dirs, not files.
- contrast_vector placebo= and edit_column placebo_seed=: seeds, not
  files (round 25). freeze_evaluation behavior/dev_suite/heldout_suite/
  confirm_suite: suite names, already validated by the
  freeze_preregistration call inside check_feasibility.
- tie_weights source=/target=: tensor names, not files. `require` steps
  are judged by wsplang_require.static_check. Positional file arguments
  of rosetta_align are not covered (named keys are); --run fails loudly
  on them via np.load. (Round 38, 2026-12-10: that last clause was
  imprecise for the CLI path -- rosetta_align/cross_project reject
  positionals in validate_step_args, before any load; and
  `compare_evaluate` is not a step name, the steps are
  `compare`/`evaluate`. Positional file arguments are now covered by
  tests/test_wsplang_round38_residues.py.)
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang  # noqa: E402


def _fixture(tmp_path):
    """W [64, 128], target latent 64-dim, probe activations [128, 16],
    column-permuted reference, plus tiny real files for --check roles."""
    np.random.seed(7)
    torch.manual_seed(7)
    target = np.random.randn(64).astype(np.float32)
    target /= np.linalg.norm(target)
    np.savez(tmp_path / "target.npz", target=target)
    np.savez(tmp_path / "real.npz", u=target)
    np.savez(tmp_path / "erase.npz", u=np.random.randn(64).astype(np.float32))
    np.savez(tmp_path / "probe.npz", H=np.random.randn(128, 16).astype(np.float32))
    W = torch.randn(64, 128, dtype=torch.float32) * 0.1
    save_file({"layers.1.mlp_out.weight": W.clone()}, str(tmp_path / "model.safetensors"))
    perm = np.random.RandomState(11).permutation(128)
    np.savez(tmp_path / "ref_perm_cols.npz", W=W.numpy()[:, perm])
    (tmp_path / "real.gguf").write_bytes(b"gguf")
    (tmp_path / "real.json").write_text("{}")
    (tmp_path / "real.jsonl").write_text("{}\n")
    return W


def _check(tmp_path, step_args, model_arg=None):
    code = f"""experiment sweep_check:
budgets:
    allow_write = false
steps:
    step {step_args}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    errors, _warnings = wsplang.check_feasibility(prog, steps, model_arg=model_arg)
    return errors


def _run(tmp_path, step_args, out_name):
    code = f"""experiment sweep_run:
budgets:
    allow_write = true
steps:
    step {step_args}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(
        plan, prog, model_path=str(tmp_path),
        out_dir=str(tmp_path / out_name), dry_run=False,
    )


def _assert_missing_flagged(errors, missing_name):
    assert any(
        "artefacto inexistente" in e and missing_name in e for e in errors
    ), f"missing file not flagged: {errors}"


# ---------------------------------------------------------------------------
# 1. audit u_path= : silent enrichment skip + --check gap (round 37)
# ---------------------------------------------------------------------------

def test_audit_upath_missing_fails_check(tmp_path):
    _fixture(tmp_path)
    _assert_missing_flagged(
        _check(tmp_path, "audit layers.1.mlp_out.weight u_path=missing.npz",
               model_arg=str(tmp_path)),
        "missing.npz",
    )
    # The vector= spelling was already covered; it stays covered.
    _assert_missing_flagged(
        _check(tmp_path, "audit layers.1.mlp_out.weight vector=missing.npz",
               model_arg=str(tmp_path)),
        "missing.npz",
    )


def test_audit_upath_missing_fails_run(tmp_path):
    _fixture(tmp_path)
    results = _run(tmp_path, "audit layers.1.mlp_out.weight "
                   f"u_path={tmp_path}/missing.npz", "out_audit_upath")
    assert results[0]["status"] == "error"
    assert "Vector file not found" in results[0]["error"]
    assert "missing.npz" in results[0]["error"]
    # The no-vector run omits the enrichment by design; the real-vector
    # run has it. Before the fix the missing-u_path run was identical
    # to the no-vector run.
    no_vec = _run(tmp_path, "audit layers.1.mlp_out.weight", "out_audit_novec")
    assert no_vec[0]["status"] == "ok"
    assert "directional_energy" not in no_vec[0]["result"]
    real_vec = _run(tmp_path, "audit layers.1.mlp_out.weight "
                    f"vector={tmp_path}/target.npz", "out_audit_vec")
    assert real_vec[0]["status"] == "ok"
    assert real_vec[0]["result"]["directional_energy"] == pytest.approx(1.0382, abs=1e-3)


# ---------------------------------------------------------------------------
# 2. permute_align target_reference=/ref= : silent identity alignment
# ---------------------------------------------------------------------------

def test_permute_align_missing_reference_fails_check(tmp_path):
    _fixture(tmp_path)
    for key in ("target_reference", "ref"):
        _assert_missing_flagged(
            _check(tmp_path, f"permute_align layers.1.mlp_out.weight {key}=missing.npz",
                   model_arg=str(tmp_path)),
            "missing.npz",
        )


def test_permute_align_missing_reference_fails_run(tmp_path):
    _fixture(tmp_path)
    for ref in ("missing.txt", "missing_dir", "missing.npz"):
        results = _run(tmp_path, "permute_align layers.1.mlp_out.weight "
                       f"target_reference={tmp_path}/{ref}", f"out_perm_{ref}")
        assert results[0]["status"] == "error", f"{ref}: {results[0]}"
        assert "missing" in results[0]["error"] or "not found" in results[0]["error"].lower() \
            or "No such file" in results[0]["error"], results[0]
    # A real column-permuted reference is really consumed (gain ~0.98);
    # before the fix the missing-reference runs reported gain 0.0 with
    # similarity 1.0 -> 1.0, i.e. W aligned to itself.
    real = _run(tmp_path, "permute_align layers.1.mlp_out.weight "
                f"target_reference={tmp_path}/ref_perm_cols.npz", "out_perm_real")
    assert real[0]["status"] == "ok"
    assert real[0]["result"]["alignment_gain"] == pytest.approx(0.9848, abs=1e-3)
    assert real[0]["result"]["similarity_after_permutation"] == pytest.approx(1.0, abs=1e-3)


def test_permute_align_existing_unsupported_reference_fails_run(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "real.txt").write_text("not a tensor")
    results = _run(tmp_path, "permute_align layers.1.mlp_out.weight "
                   f"target_reference={tmp_path}/real.txt", "out_perm_txt")
    assert results[0]["status"] == "error"
    assert "unsupported target_reference format" in results[0]["error"]


# ---------------------------------------------------------------------------
# 3. assert_behavioral_drift corpus=/anchor_corpus= : silent Alice fallback
# ---------------------------------------------------------------------------

def test_behavioral_drift_missing_corpus_fails_check(tmp_path):
    _fixture(tmp_path)
    for key in ("corpus", "anchor_corpus"):
        _assert_missing_flagged(
            _check(tmp_path, f"assert_behavioral_drift {key}=missing.txt"),
            "missing.txt",
        )


def test_behavioral_drift_missing_corpus_fails_run(tmp_path):
    _fixture(tmp_path)
    code = """experiment sweep_drift:
budgets:
    allow_write = false
steps:
    step assert_behavioral_drift corpus=missing_drift_corpus.txt
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    results = wsplang.execute_plan_v4(plan, prog, model_path=None,
                                      out_dir=str(tmp_path / "out_drift"), dry_run=False)
    assert results[0]["status"] == "error"
    assert "Corpus file not found for assert_behavioral_drift" in results[0]["error"]
    assert "missing_drift_corpus.txt" in results[0]["error"]


def test_behavioral_drift_no_corpus_still_uses_default(tmp_path):
    """The fallback is unchanged when no corpus is passed at all: the
    run evaluates the repo's default lab/data/corpus.txt."""
    _fixture(tmp_path)
    code = """experiment sweep_drift_default:
budgets:
    allow_write = false
steps:
    step assert_behavioral_drift
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    results = wsplang.execute_plan_v4(plan, prog, model_path=None,
                                      out_dir=str(tmp_path / "out_drift_def"), dry_run=False)
    assert results[0]["result"]["corpus_evaluated"] == "corpus.txt"
    assert isinstance(results[0]["result"]["measured_perplexity"], float)


# ---------------------------------------------------------------------------
# 4. --check gaps whose --run already failed loudly (rounds 20-21 class)
# ---------------------------------------------------------------------------

def test_loud_keys_missing_fail_check(tmp_path):
    """Each of these keys was missing from file_keys while its op already
    raised in --run (demonstrated on c725323): decoupled_delta
    erase_vector=/erase_key=/write_key=/write_value=, export_control_vector
    in=, project_out u_path=, jepa_steer target_latent= and
    activations=/probe_activations=."""
    _fixture(tmp_path)
    cases = [
        ("decoupled_delta layers.1.mlp_out.weight erase_vector=missing.npz", "missing.npz"),
        ("decoupled_delta layers.1.mlp_out.weight erase_key=missing.npz", "missing.npz"),
        ("decoupled_delta layers.1.mlp_out.weight erase_vector=erase.npz write_key=missing.npz", "missing.npz"),
        ("decoupled_delta layers.1.mlp_out.weight erase_vector=erase.npz write_value=missing.npz", "missing.npz"),
        ("export_control_vector in=missing.npz", "missing.npz"),
        ("project_out layers.1.mlp_out.weight u_path=missing.npz", "missing.npz"),
        ("jepa_steer layers.1.mlp_out.weight target_latent=missing.npz", "missing.npz"),
        ("jepa_steer layers.1.mlp_out.weight target_latent=target.npz activations=missing.npz", "missing.npz"),
        ("jepa_steer layers.1.mlp_out.weight target_latent=target.npz probe_activations=missing.npz", "missing.npz"),
    ]
    for args, needle in cases:
        _assert_missing_flagged(
            _check(tmp_path, args, model_arg=str(tmp_path)), needle)


def test_loud_keys_missing_fail_run(tmp_path):
    """Spot-checks that the --run side really is loud (it was before the
    fix too; the fix only adds the --check side for these keys)."""
    _fixture(tmp_path)
    results = _run(tmp_path, "decoupled_delta layers.1.mlp_out.weight "
                   f"erase_vector={tmp_path}/missing.npz", "out_dec")
    assert results[0]["status"] == "error"
    assert "Vector file not found" in results[0]["error"]
    results = _run(tmp_path, "jepa_steer layers.1.mlp_out.weight "
                   f"target_latent={tmp_path}/missing.npz", "out_jepa_tlat")
    assert results[0]["status"] == "error"
    assert "Vector file not found" in results[0]["error"]
    results = _run(tmp_path, "jepa_steer layers.1.mlp_out.weight "
                   f"target_latent={tmp_path}/target.npz "
                   f"activations={tmp_path}/missing.npz", "out_jepa_act")
    assert results[0]["status"] == "error"
    assert "No such file" in results[0]["error"]


def test_evaluate_candidate_rank_report_missing_fails_check(tmp_path):
    """rank_report=/previous_gate= are only read in sealed branches via
    _read_json (which raises), but nothing flagged them in --check."""
    _fixture(tmp_path)
    for key in ("rank_report", "previous_gate"):
        errors = _check(tmp_path,
                        f"evaluate_candidate registration={tmp_path}/real.json "
                        f"candidate=x stage=dev base_port=8001 edit_port=8002 "
                        f"placebo_port=8003 out={tmp_path}/out_eval {key}=missing.json")
        _assert_missing_flagged(errors, "missing.json")


def test_materialize_knowledge_missing_delta_fails_check(tmp_path):
    """The round-25 delta-bundle special case listed only
    apply_knowledge_delta/uncompile_knowledge; materialize_knowledge
    takes the same bundle and its preflight raises for a missing dir."""
    _fixture(tmp_path)
    errors = _check(tmp_path,
                    f"materialize_knowledge model={tmp_path} delta=missing_bundle "
                    f"batches=none out={tmp_path}/out_mk")
    _assert_missing_flagged(errors, "missing_bundle")


# ---------------------------------------------------------------------------
# 5. The sweep table: every optional file key of every op fails --check
#    naming the missing file. {M} = missing path, {T} = tmp_path,
#    {R} = an existing real file in the fixture.
# ---------------------------------------------------------------------------

SWEEP = [
    # op, step args (with {M}/{T}/{R} placeholders)
    ("leace_erase", "leace_erase layers.1.mlp_out.weight vector={M}.npz"),
    ("leace_erase", "leace_erase layers.1.mlp_out.weight vector={R}.npz cov={M}.npz"),
    ("leace_erase", "leace_erase layers.1.mlp_out.weight vector={R}.npz covariance={M}.npz"),
    ("cov_imprint", "cov_imprint layers.1.mlp_out.weight file={M}.json"),
    ("memit_imprint", "memit_imprint layers.1.mlp_out.weight file={M}.json"),
    ("decoupled_delta", "decoupled_delta layers.1.mlp_out.weight erase_vector={M}.npz"),
    ("rosetta_align", "rosetta_align source={M}.npz target={M}.npz"),
    ("cross_project", "cross_project vector={M}.npz rosetta={M}.npz"),
    ("init_architecture", "init_architecture arch={M}.wsparch"),
    ("synthesize", "synthesize method=ngram arch={M}.wsparch table={M}.wspl out={T}/out"),
    ("synthesize", "synthesize method=ngram arch={M}.wsparch data={M}.txt order=2 out={T}/out"),
    ("decompile", "decompile method=structural arch={M}.wsparch model={R}.gguf out={T}/out"),
    ("train", "train arch={M}.wsparch data={M}.txt out={T}/out"),
    ("imprint_batch", "imprint_batch layers.1.mlp_out.weight file={M}.json"),
    ("delta_unlearn", "delta_unlearn layers.1.mlp_out.weight key={M}.npz"),
    ("delta_unlearn", "delta_unlearn layers.1.mlp_out.weight vector={M}.npz"),
    ("fwp_overlay", "fwp_overlay layers.1.mlp_out.weight key={M}.npz"),
    ("layer_envelope", "layer_envelope layers.1.mlp_out.weight vector={M}.npz"),
    ("assert_orthogonal_preservation", "assert_orthogonal_preservation key={M}.npz"),
    ("delta_stats", "delta_stats base={M}.gguf model={T}"),
    ("delta_signature", "delta_signature base={M}.gguf model={T} out={T}/sig.pt"),
    ("delta_compare", "delta_compare a={M}.pt b={M}.pt"),
    ("contrast_vector", "contrast_vector model={T} pos={M}.jsonl neg={M}.jsonl out={T}/out.gguf"),
    ("compile_control_vector", "compile_control_vector model={T} vector={M}.gguf calib={M}.jsonl out={T}/out"),
    ("compile_control_vector", "compile_control_vector model={T} vector={R}.gguf calib={R}.jsonl out={T}/out placebo={M}.gguf"),
    ("compile_knowledge", "compile_knowledge model={T} spec={M}.json out={T}/out"),
    ("apply_knowledge_delta", "apply_knowledge_delta model={T} delta={M} out={T}/out"),
    ("uncompile_knowledge", "uncompile_knowledge model={T} delta={M} out={T}/out"),
    ("materialize_knowledge", "materialize_knowledge model={T} delta={M} batches=none out={T}/out"),
    ("delta_to_lora", "delta_to_lora base={M}.gguf model={T} out={T}/out"),
    ("repair_columns", "repair_columns spec={M}.json out={T}/out"),
    ("compile_parity", "compile_parity spec={M}.json out={T}/out"),
    ("ternary_survival", "ternary_survival base={M}.gguf delta={M}.npz layers=1 out={T}/out.json"),
    ("quantize", "quantize model={R}.gguf type=Q6_K calib={M}.jsonl out={T}/out.gguf"),
    ("quantize", "quantize model={R}.gguf type=IQ2_XS imatrix={M}.imatrix.gguf out={T}/out.gguf"),
    ("edit_column", "edit_column model={T} tensor=layers.1.mlp_out.weight direction={M}.npz out={T}/out"),
    ("imprint_ternary", "imprint_ternary model={T} file={M}.json out={T}/out"),
    ("apply_patch", "apply_patch patch={M}.json target={T} out={T}/out"),
    ("apply_patch", "apply_patch patch={R}.json target={M} out={T}/out"),
    ("arch_diff", "arch_diff a={M}.gguf b={M}.gguf"),
    ("model_report", "model_report model={T} base={M}.gguf"),
    ("adapter_report", "adapter_report adapter={T} base={M}.gguf"),
    ("bench_run", "bench_run suite={M}.json arm=x out={T}/out.json"),
    ("bench_run", "bench_run suite=dev-2048 arm=x out={T}/out.json provenance={M}.json"),
    ("bench_run", "bench_run suite=dev-2048 arm=x out={T}/out.json control_vector={M}.gguf"),
    ("bench_run", "bench_run suite=dev-2048 arm=x out={T}/out.json lora={M}.gguf"),
    ("bench_run", "bench_run suite=dev-2048 arm=x out={T}/out.json base={M}.gguf"),
    ("bench_compare", "bench_compare base={M}.json arm={M}.json out={T}/out.json"),
    ("bench_compare", "bench_compare base={R}.json arm={R}.json out={T}/out.json placebo={M}.json"),
    ("bench_compare", "bench_compare base={R}.json arm={R}.json out={T}/out.json base2={M}.json"),
    ("bench_table", "bench_table add={M}.json"),
    ("bench_table", "bench_table add_compare={M}.json"),
    ("subspace_transfer", "subspace_transfer tensors=layers.* source={M} out={T}/out"),
    ("subspace_transfer", "subspace_transfer tensors=layers.* source={T} basis=sig:{M}.pt out={T}/out"),
    ("subspace_transfer", "subspace_transfer tensors=layers.* source={T} norm_like=sig:{M}.pt out={T}/out"),
    ("project_out", "project_out layers.1.mlp_out.weight vector={M}.npz"),
    ("project_out", "project_out layers.1.mlp_out.weight u_path={M}.npz"),
    ("project_in", "project_in layers.1.mlp_out.weight u_path={M}.npz"),
    ("audit", "audit layers.1.mlp_out.weight vector={M}.npz"),
    ("audit", "audit layers.1.mlp_out.weight u_path={M}.npz"),
    ("export_control_vector", "export_control_vector vector={M}.npz"),
    ("export_control_vector", "export_control_vector in={M}.npz"),
    ("spectral_audit", "spectral_audit layers.1.mlp_out.weight vector={M}.npz"),
    ("spectral_audit", "spectral_audit layers.1.mlp_out.weight key={M}.npz"),
    ("assert_weyl", "assert_weyl layers.1.mlp_out.weight vector={M}.npz"),
    ("assert_davis_kahan", "assert_davis_kahan layers.1.mlp_out.weight key={M}.npz"),
    ("diff", "diff layers.1.mlp_out.weight base={M}.gguf"),
    ("compare", "compare file={M}.json"),
    ("architectural_drift", "architectural_drift base={M}.gguf"),
    ("spectral_delta", "spectral_delta layers.1.mlp_out.weight base={M}.gguf"),
    ("semantic_delta", "semantic_delta layers.1.mlp_out.weight base={M}.gguf"),
    ("ssm_dynamics_diff", "ssm_dynamics_diff base={M}.gguf"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={M}.npz"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz target={M}.npz"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz vector={M}.npz"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz covariance={M}.npz"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz bg_cov={M}.npz"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz activations={M}.npz"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz probe_activations={M}.npz"),
    ("permute_align", "permute_align layers.1.mlp_out.weight target_reference={M}.npz"),
    ("permute_align", "permute_align layers.1.mlp_out.weight target_reference={M}"),
    ("permute_align", "permute_align layers.1.mlp_out.weight ref={M}.npz"),
    ("permute_align", "permute_align layers.1.mlp_out.weight target={M}.npz"),
    ("assert_behavioral_drift", "assert_behavioral_drift corpus={M}.txt"),
    ("assert_behavioral_drift", "assert_behavioral_drift anchor_corpus={M}.txt"),
    ("assert_behavioral_drift", "assert_behavioral_drift base={M}.safetensors"),
    ("imprint_corpus", "imprint_corpus facts={M}.json"),
    ("imprint_corpus", "imprint_corpus facts={R}.json probe={M}.json"),
    ("compile_engram", "compile_engram model={T} spec={M}.json out={T}/out"),
    ("state_bridge", "state_bridge spec={M}.json"),
    ("compile_memory", "compile_memory model={T} prior={M}.json spec={M}.json out={T}/out"),
    ("link_knowledge", "link_knowledge model={T} spec={M}.json out={T}/out"),
    ("evaluate_memory", "evaluate_memory model={T} memory={M}.json queries={M}.json spec={M}.json out={T}/out.json"),
    ("pardes_audit", "pardes_audit file={M}.json out={T}/out.json"),
    ("balanced_steer", "balanced_steer left={M}.npz right={M}.npz model_hint=x out={T}/out"),
    ("world_scope", "world_scope file={M}.json world=x out={T}/out.json"),
    ("vessel_cap", "vessel_cap file={M}.json max_kl=0.1 max_ratio=2.0 out={T}/out.json"),
    ("gate_matrix", "gate_matrix file={M}.json out={T}/out.json"),
    ("rank_candidates", "rank_candidates file={M}.json out={T}/out.json"),
    ("freeze_evaluation", "freeze_evaluation candidate_manifest={M}.json arm_manifest={M}.json base_model={M}.gguf behavior=x dev_suite=dev-2048 heldout_suite=sealed-1 confirm_suite=sealed-2 out={T}/out.json"),
    ("evaluate_candidate", "evaluate_candidate registration={M}.json candidate=x stage=dev base_port=8001 edit_port=8002 placebo_port=8003 out={T}/out"),
    ("evaluate_candidate", "evaluate_candidate registration={R}.json candidate=x stage=dev base_port=8001 edit_port=8002 placebo_port=8003 out={T}/out rank_report={M}.json"),
    ("evaluate_candidate", "evaluate_candidate registration={R}.json candidate=x stage=dev base_port=8001 edit_port=8002 placebo_port=8003 out={T}/out previous_gate={M}.json"),
    ("materialize_candidates", "materialize_candidates candidates={M}.json base_gguf={R}.gguf out={T}/out"),
    ("materialize_candidates", "materialize_candidates patch={M}.json base_gguf={R}.gguf out={T}/out"),
    ("materialize_candidates", "materialize_candidates candidates={R}.json base_gguf={M}.gguf out={T}/out"),
    ("compose_patches", "compose_patches patches={M}.json out={T}/out"),
    ("probe_columns", "probe_columns model={T} tensor=layers.1.mlp_out.weight direction={M}.npz out={T}/out"),
]


def test_sweep_every_optional_file_key_fails_check(tmp_path):
    """The round-37 sweep, pinned: for every op and every optional file
    key it accepts, a missing file fails --check naming the file."""
    _fixture(tmp_path)
    missing = str(tmp_path / "missing")
    failures = []
    for _op, args in SWEEP:
        step_args = args.format(M=missing, T=str(tmp_path), R=str(tmp_path / "real"))
        errors = _check(tmp_path, step_args, model_arg=str(tmp_path))
        if not any("missing" in e for e in errors):
            failures.append(f"{_op} [{step_args}]: {errors}")
    assert not failures, "\n".join(failures)
