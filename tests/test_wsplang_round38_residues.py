"""test_wsplang_round38_residues.py — Round 38: the two known residues
of the round-37 sweep, plus the suffix filter they left behind.

Round 37 swept every op in engine/wsplang_ops.py that loads an optional
file and closed 3 silent --run holes and 9 --check holes, but explicitly
left two residues: the suffix filter (the generic --check loop skips
values without a file suffix) and rosetta_align's positional arguments.
Auditing those residues on 4b939a9 (clean isolated copy, synthetic model
W [64, 128], target 64-dim) found:

1. `spectral_audit` silently skips its assertions -- the only real
   silence left. The whole intervention block (and both assertions with
   it) lives under `if vec_p and vec_p.exists():`, so:
   * assertions with NO vector at all: --check passed, --run ok with a
     result identical to the plain audit (no operator_norm_bound_delta_W
     / davis_kahan_bound_sin_theta);
   * assertions with a vector passed but missing (no suffix): --check
     passed (suffix filter), --run ok, same silence;
   * assertions with a missing .npz vector: --check flagged it (vector
     has been in file_keys since round 21) but --run still ok silently.
   Control: with a real vector the bounds ARE computed (gap 0.0353,
   bound 0.0367, dk 1.0388) and assert_gap above the gap fails --run
   loudly ("SPECTRAL GAP ASSERTION FAILED"), so the assertions are real
   when a vector is present and skipped when it is not. The GGUF branch
   never evaluated them either (generic "verified" message with a real
   vector). Fixed the round-35/36 way: --run raises ValueError naming
   the file (or requiring vector= when none was passed), --check fails
   the same way, and the GGUF branch raises NotImplementedError when
   assertions are requested (assert_weyl precedent). The plain audit
   without assertions and without a vector is unchanged. (Round 50
   later gave the GGUF branch the real computation, spec 0.7 §9.15;
   the GGUF test below now asserts evaluation instead.)
2. Positional file arguments are never named by --check (the generic
   loop only sees named arguments). --run already failed loudly for
   export_control_vector [0], leace_erase [1], compare/evaluate [0]
   and assert_orthogonal_preservation [0] (load_vector_numpy /
   FileNotFoundError); rosetta_align and cross_project reject
   positionals in validate_step_args, so their rejection error appears
   alongside the new file error. Fixed with a POSITIONAL_FILE_ARGS map
   in check_feasibility (same shape as the round-37 permute_align
   special case), respecting each op's runtime precedence: the named
   key wins in rosetta_align, cross_project, leace_erase and
   assert_orthogonal_preservation; the positional wins in
   export_control_vector. Two corrections to the pre-round audit note
   (round38-audit.md): `compare_evaluate` is not a step name -- the
   steps are `compare`/`evaluate`, whose suffixed positionals were
   already covered in check_feasibility; only the suffix-less
   positional slipped. And the sweep test's note that --run "fails
   loudly on them via np.load" is imprecise for the CLI path:
   rosetta_align/cross_project fail in validation, before any load.
3. The suffix filter: named keys whose runtime already fails loudly
   still passed --check when the value had no suffix (audit u_path=/
   vector=, assert_weyl/assert_davis_kahan vector=/key=, leace_erase
   covariance=/cov=, jepa_steer bg_cov=, all demonstrated on 4b939a9).
   Fixed with a per-(op, key) table in check_feasibility: every pair
   listed is one where the runtime verified op-by-op always loads the
   value as a file (load_vector_numpy / np.load / _read_json / an
   explicit existence check), so existence is now checked regardless
   of suffix. Every key in the table is already in file_keys, so
   suffixed values stay covered by the generic loop and nothing is
   double-reported. Deliberately NOT in the table: bench_run
   control_vector= ("<path>:<scale>", not a bare path) and lora=
   ('0'/'1' flags in compile_control_vector); model keys (round 15).
"""
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang  # noqa: E402


def _fixture(tmp_path):
    """W [64, 128], target latent 64-dim, covariance [128, 128], a
    cross-project rosetta matrix, plus tiny real files for --check roles."""
    np.random.seed(7)
    torch.manual_seed(7)
    target = np.random.randn(64).astype(np.float32)
    target /= np.linalg.norm(target)
    np.savez(tmp_path / "target.npz", target=target)
    np.savez(tmp_path / "real.npz", u=target)
    np.savez(tmp_path / "erase.npz", u=np.random.randn(64).astype(np.float32))
    np.savez(tmp_path / "cov.npz", cov=np.eye(128, dtype=np.float32) * 2.0)
    np.savez(tmp_path / "ros.npz", T=np.eye(64, dtype=np.float32))
    W = torch.randn(64, 128, dtype=torch.float32) * 0.1
    save_file({"layers.1.mlp_out.weight": W.clone()}, str(tmp_path / "model.safetensors"))
    (tmp_path / "real.gguf").write_bytes(b"gguf")
    (tmp_path / "real.json").write_text("{}")
    return W


def _validate_and_check(tmp_path, step_args, model_arg=None):
    code = f"""experiment r38_check:
budgets:
    allow_write = false
steps:
    step {step_args}
"""
    prog = wsplang.parse_args_lines(code)
    steps, verrs = wsplang.validate(prog)
    cerrs, _warnings = wsplang.check_feasibility(prog, steps, model_arg=model_arg)
    return verrs, cerrs


def _check(tmp_path, step_args, model_arg=None):
    return _validate_and_check(tmp_path, step_args, model_arg=model_arg)[1]


_DEFAULT_MODEL = object()


def _run(tmp_path, step_args, out_name, model_path=_DEFAULT_MODEL):
    code = f"""experiment r38_run:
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
        plan, prog, model_path=str(tmp_path) if model_path is _DEFAULT_MODEL else model_path,
        out_dir=str(tmp_path / out_name), dry_run=False,
    )


def _assert_missing_flagged(errors, missing_name):
    assert any(
        "artefacto inexistente" in e and missing_name in e for e in errors
    ), f"missing file not flagged: {errors}"


# ---------------------------------------------------------------------------
# 1. spectral_audit assertions: the silent skip
# ---------------------------------------------------------------------------

def test_spectral_audit_assertion_without_vector_fails_check(tmp_path):
    _fixture(tmp_path)
    for args in (
        "spectral_audit layers.1.mlp_out.weight q=16 assert_gap=0.5",
        "spectral_audit layers.1.mlp_out.weight q=16 assert_davis_kahan=0.1",
        "spectral_audit layers.1.mlp_out.weight q=16 assert_gap=0.5 assert_davis_kahan=0.1",
    ):
        errors = _check(tmp_path, args, model_arg=str(tmp_path))
        assert any("require vector=<file>" in e for e in errors), errors


def test_spectral_audit_assertion_without_vector_fails_run(tmp_path):
    _fixture(tmp_path)
    results = _run(tmp_path, "spectral_audit layers.1.mlp_out.weight q=16 assert_gap=0.5",
                   "out_spec_novec")
    assert results[0]["status"] == "error"
    assert "require vector=<file>" in results[0]["error"]
    results = _run(tmp_path, "spectral_audit layers.1.mlp_out.weight q=16 assert_davis_kahan=0.1",
                   "out_spec_novec_dk")
    assert results[0]["status"] == "error"
    assert "require vector=<file>" in results[0]["error"]


def test_spectral_audit_missing_vector_fails_check_and_run(tmp_path):
    _fixture(tmp_path)
    # No suffix: the suffix filter used to let this through --check.
    _assert_missing_flagged(
        _check(tmp_path,
               "spectral_audit layers.1.mlp_out.weight q=16 vector=missing_vec assert_gap=0.5",
               model_arg=str(tmp_path)),
        "missing_vec",
    )
    results = _run(tmp_path,
                   "spectral_audit layers.1.mlp_out.weight q=16 "
                   f"vector={tmp_path}/missing_vec assert_gap=0.5", "out_spec_miss")
    assert results[0]["status"] == "error"
    assert "require an existing vector file" in results[0]["error"]
    assert "missing_vec" in results[0]["error"]
    # Suffixed: --check already flagged it, but --run silently skipped it.
    _assert_missing_flagged(
        _check(tmp_path,
               "spectral_audit layers.1.mlp_out.weight q=16 vector=missing.npz assert_gap=0.5",
               model_arg=str(tmp_path)),
        "missing.npz",
    )
    results = _run(tmp_path,
                   "spectral_audit layers.1.mlp_out.weight q=16 "
                   f"vector={tmp_path}/missing.npz assert_gap=0.5", "out_spec_miss_npz")
    assert results[0]["status"] == "error"
    assert "missing.npz" in results[0]["error"]


def test_spectral_audit_real_vector_with_assertions_passes(tmp_path):
    _fixture(tmp_path)
    # Gap is ~0.0353 and the Davis-Kahan bound ~1.039 on this fixture,
    # so assert_gap=0.01 / assert_davis_kahan=2.0 pass with margin.
    errors = _check(tmp_path,
                    "spectral_audit layers.1.mlp_out.weight q=16 "
                    f"vector={tmp_path}/target.npz assert_gap=0.01 assert_davis_kahan=2.0",
                    model_arg=str(tmp_path))
    assert errors == [], errors
    results = _run(tmp_path,
                   "spectral_audit layers.1.mlp_out.weight q=16 "
                   f"vector={tmp_path}/target.npz assert_gap=0.01 assert_davis_kahan=2.0",
                   "out_spec_real")
    assert results[0]["status"] == "ok"
    assert "operator_norm_bound_delta_W" in results[0]["result"]
    assert "davis_kahan_bound_sin_theta" in results[0]["result"]
    # And the assertions still fire when the vector is real and the
    # bound is violated (the control from the demonstration).
    results = _run(tmp_path,
                   "spectral_audit layers.1.mlp_out.weight q=16 "
                   f"vector={tmp_path}/target.npz assert_gap=1.0",
                   "out_spec_real_fail")
    assert results[0]["status"] == "error"
    assert "SPECTRAL GAP ASSERTION FAILED" in results[0]["error"]


def test_spectral_audit_plain_without_vector_still_ok(tmp_path):
    """The plain audit without assertions and without a vector is
    unchanged: it never needed a vector."""
    _fixture(tmp_path)
    assert _check(tmp_path, "spectral_audit layers.1.mlp_out.weight q=16",
                  model_arg=str(tmp_path)) == []
    results = _run(tmp_path, "spectral_audit layers.1.mlp_out.weight q=16", "out_spec_plain")
    assert results[0]["status"] == "ok"
    assert "operator_norm_bound_delta_W" not in results[0]["result"]


def test_spectral_audit_gguf_assertions_evaluated(tmp_path):
    # Round 50: the GGUF branch evaluates the audit and its assertions
    # on the decoded stored tensor (spec 0.7 §9.15); before, assertions
    # raised NotImplementedError and the plain audit returned a generic
    # "verified" message having checked nothing.
    import gguf as gguf_mod
    W = _fixture(tmp_path)
    model = tmp_path / "real50.gguf"
    writer = gguf_mod.GGUFWriter(str(model), arch="llama")
    writer.add_name("round38-fixture")
    writer.add_tensor("layers.1.mlp_out.weight",
                      W.numpy().astype(np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    # Gap on this fixture is ~0.035, so assert_gap=0.01 passes and
    # assert_gap=0.5 fails loudly -- the assertion is really evaluated.
    results = _run(tmp_path,
                   "spectral_audit layers.1.mlp_out.weight q=16 "
                   f"vector={tmp_path}/target.npz assert_gap=0.01",
                   "out_spec_gguf", model_path=str(model))
    assert results[0]["status"] == "ok", results
    assert results[0]["result"]["target_format"] == "GGUF"
    assert "spectral_gap_delta" in results[0]["result"]
    results = _run(tmp_path,
                   "spectral_audit layers.1.mlp_out.weight q=16 "
                   f"vector={tmp_path}/target.npz assert_gap=0.5",
                   "out_spec_gguf_fail", model_path=str(model))
    assert results[0]["status"] == "error"
    assert "SPECTRAL GAP ASSERTION FAILED" in results[0]["error"]
    # The plain GGUF audit computes real singular values now.
    results = _run(tmp_path, "spectral_audit layers.1.mlp_out.weight q=16",
                   "out_spec_gguf_plain", model_path=str(model))
    assert results[0]["status"] == "ok"
    assert results[0]["result"]["top_singular_values"]


# ---------------------------------------------------------------------------
# 2. Positional file arguments
# ---------------------------------------------------------------------------

def test_rosetta_align_positional_missing_files_fail_check(tmp_path):
    _fixture(tmp_path)
    verrs, cerrs = _validate_and_check(
        tmp_path,
        f"rosetta_align {tmp_path}/missing_src.npz {tmp_path}/missing_tgt.npz",
        model_arg=str(tmp_path))
    # The positional rejection still appears; the file errors are the
    # informative ones (round 37 only had the rejection, unnamed).
    assert any("positional arguments are not allowed" in e for e in verrs), verrs
    _assert_missing_flagged(cerrs, "missing_src.npz")
    _assert_missing_flagged(cerrs, "missing_tgt.npz")


def test_cross_project_positional_missing_files_fail_check(tmp_path):
    _fixture(tmp_path)
    verrs, cerrs = _validate_and_check(
        tmp_path,
        f"cross_project {tmp_path}/missing_vec.npz {tmp_path}/missing_ros.npz",
        model_arg=str(tmp_path))
    assert any("positional arguments are not allowed" in e for e in verrs), verrs
    _assert_missing_flagged(cerrs, "missing_vec.npz")
    _assert_missing_flagged(cerrs, "missing_ros.npz")


def test_export_control_vector_positional_missing_fails_check_and_run(tmp_path):
    _fixture(tmp_path)
    _assert_missing_flagged(
        _check(tmp_path, f"export_control_vector {tmp_path}/missing.npz"),
        "missing.npz",
    )
    results = _run(tmp_path, f"export_control_vector {tmp_path}/missing.npz", "out_ecv_pos")
    assert results[0]["status"] == "error"
    assert "Vector file not found" in results[0]["error"]
    assert "missing.npz" in results[0]["error"]


def test_leace_erase_positional_missing_fails_check_and_run(tmp_path):
    _fixture(tmp_path)
    _assert_missing_flagged(
        _check(tmp_path,
               f"leace_erase layers.1.mlp_out.weight {tmp_path}/missing.npz",
               model_arg=str(tmp_path)),
        "missing.npz",
    )
    results = _run(tmp_path,
                   f"leace_erase layers.1.mlp_out.weight {tmp_path}/missing.npz",
                   "out_leace_pos")
    assert results[0]["status"] == "error"
    assert "Vector file not found" in results[0]["error"]


def test_assert_orthogonal_preservation_positional_missing_fails_check_and_run(tmp_path):
    _fixture(tmp_path)
    _assert_missing_flagged(
        _check(tmp_path, f"assert_orthogonal_preservation {tmp_path}/missing.npz"),
        "missing.npz",
    )
    results = _run(tmp_path,
                   f"assert_orthogonal_preservation {tmp_path}/missing.npz",
                   "out_aop_pos")
    assert results[0]["status"] == "error"
    assert "Vector file not found" in results[0]["error"]


def test_compare_positional_no_suffix_missing_fails_check_and_run(tmp_path):
    _fixture(tmp_path)
    _assert_missing_flagged(
        _check(tmp_path, f"compare {tmp_path}/missing"),
        "missing",
    )
    results = _run(tmp_path, f"compare {tmp_path}/missing", "out_cmp_pos",
                   model_path=None)
    assert results[0]["status"] == "error"
    assert "Evaluation results file not found" in results[0]["error"]


def test_positional_not_flagged_when_named_wins(tmp_path):
    """Precedence, per op, as the runtime reads it: the named key wins
    in rosetta_align, cross_project, leace_erase and
    assert_orthogonal_preservation, so a positional in a slot the
    runtime never reads must not be flagged."""
    _fixture(tmp_path)
    # rosetta_align: named source wins over positional[0]; the
    # positional is never read as a file. (No target is passed at all,
    # so --run would fail on the missing target argument -- a different,
    # pre-existing class -- but --check must not blame the positional.)
    _, cerrs = _validate_and_check(
        tmp_path,
        f"rosetta_align source={tmp_path}/target.npz {tmp_path}/missing_pos",
        model_arg=str(tmp_path))
    assert not any("missing_pos" in e for e in cerrs), cerrs
    # ...while positional[0] IS read as the source when source= is
    # not named, so it must be flagged then.
    _, cerrs = _validate_and_check(
        tmp_path,
        f"rosetta_align {tmp_path}/missing_pos target={tmp_path}/target.npz",
        model_arg=str(tmp_path))
    _assert_missing_flagged(cerrs, "missing_pos")
    # leace_erase: named vector wins over positional[1]; the run uses
    # the named file and succeeds.
    _, cerrs = _validate_and_check(
        tmp_path,
        f"leace_erase layers.1.mlp_out.weight {tmp_path}/missing_pos "
        f"vector={tmp_path}/target.npz",
        model_arg=str(tmp_path))
    assert not any("missing_pos" in e for e in cerrs), cerrs
    results = _run(tmp_path,
                   f"leace_erase layers.1.mlp_out.weight {tmp_path}/missing_pos "
                   f"vector={tmp_path}/target.npz",
                   "out_leace_named_wins")
    # leace_erase is a declared stub op, so execute_plan reports
    # 'stub_result' rather than 'ok'; either way the run used the
    # named file and did not fail on the missing positional.
    assert results[0]["status"] in ("ok", "stub_result"), results[0]
    assert "missing_pos" not in str(results[0].get("error", ""))
    # assert_orthogonal_preservation: named key wins over positional[0].
    _, cerrs = _validate_and_check(
        tmp_path,
        f"assert_orthogonal_preservation {tmp_path}/missing_pos key={tmp_path}/target.npz")
    assert not any("missing_pos" in e for e in cerrs), cerrs
    # cross_project: named vector wins over positional[0].
    _, cerrs = _validate_and_check(
        tmp_path,
        f"cross_project {tmp_path}/missing_pos vector={tmp_path}/target.npz "
        f"rosetta={tmp_path}/ros.npz",
        model_arg=str(tmp_path))
    assert not any("missing_pos" in e for e in cerrs), cerrs


def test_export_control_vector_positional_wins_over_named(tmp_path):
    """The one op where the positional wins: a missing positional is
    flagged (and fails --run) even when a real named file is present."""
    _fixture(tmp_path)
    _assert_missing_flagged(
        _check(tmp_path,
               f"export_control_vector {tmp_path}/missing_pos vector={tmp_path}/target.npz"),
        "missing_pos",
    )
    results = _run(tmp_path,
                   f"export_control_vector {tmp_path}/missing_pos vector={tmp_path}/target.npz",
                   "out_ecv_pos_wins")
    assert results[0]["status"] == "error"
    assert "missing_pos" in results[0]["error"]


# ---------------------------------------------------------------------------
# 3. The suffix filter: suffix-less values of always-file (op, key) pairs
# ---------------------------------------------------------------------------

SUFFIXLESS = [
    ("audit", "audit layers.1.mlp_out.weight u_path={M}"),
    ("audit", "audit layers.1.mlp_out.weight vector={M}"),
    ("spectral_audit", "spectral_audit layers.1.mlp_out.weight vector={M}"),
    ("spectral_audit", "spectral_audit layers.1.mlp_out.weight key={M}"),
    ("assert_weyl", "assert_weyl layers.1.mlp_out.weight vector={M}"),
    ("assert_weyl", "assert_weyl layers.1.mlp_out.weight key={M}"),
    ("assert_davis_kahan", "assert_davis_kahan layers.1.mlp_out.weight vector={M}"),
    ("assert_davis_kahan", "assert_davis_kahan layers.1.mlp_out.weight key={M}"),
    ("delta_unlearn", "delta_unlearn layers.1.mlp_out.weight key={M}"),
    ("delta_unlearn", "delta_unlearn layers.1.mlp_out.weight vector={M}"),
    ("fwp_overlay", "fwp_overlay layers.1.mlp_out.weight vector={M}"),
    ("fwp_overlay", "fwp_overlay layers.1.mlp_out.weight key={M}"),
    ("layer_envelope", "layer_envelope layers.1.mlp_out.weight vector={M}"),
    ("multi_layer_envelope", "multi_layer_envelope layers.1.mlp_out.weight vector={M}"),
    ("leace_erase", "leace_erase layers.1.mlp_out.weight vector={R}.npz covariance={M}"),
    ("leace_erase", "leace_erase layers.1.mlp_out.weight vector={R}.npz cov={M}"),
    ("leace_erase", "leace_erase layers.1.mlp_out.weight vector={M}"),
    ("leace_erase", "leace_erase layers.1.mlp_out.weight key={M}"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={M}"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz target={M}"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz vector={M}"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz covariance={M}"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz bg_cov={M}"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz activations={M}"),
    ("jepa_steer", "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz probe_activations={M}"),
    ("decoupled_delta", "decoupled_delta layers.1.mlp_out.weight erase_vector={M}"),
    ("decoupled_delta", "decoupled_delta layers.1.mlp_out.weight erase_key={M}"),
    ("decoupled_delta", "decoupled_delta layers.1.mlp_out.weight erase_vector={R}.npz write_key={M}"),
    ("decoupled_delta", "decoupled_delta layers.1.mlp_out.weight erase_vector={R}.npz write_value={M}"),
    ("export_control_vector", "export_control_vector vector={M}"),
    ("export_control_vector", "export_control_vector in={M}"),
    ("project_out", "project_out layers.1.mlp_out.weight vector={M}"),
    ("project_out", "project_out layers.1.mlp_out.weight u_path={M}"),
    ("project_in", "project_in layers.1.mlp_out.weight u_path={M}"),
    ("evaluate_candidate",
     "evaluate_candidate registration={R}.json candidate=x stage=dev base_port=8001 "
     "edit_port=8002 placebo_port=8003 out={T}/out_eval rank_report={M}"),
    ("evaluate_candidate",
     "evaluate_candidate registration={R}.json candidate=x stage=dev base_port=8001 "
     "edit_port=8002 placebo_port=8003 out={T}/out_eval previous_gate={M}"),
    ("cross_project", "cross_project vector={M} rosetta={R}.npz"),
    ("cross_project", "cross_project vector={R}.npz rosetta={M}"),
    ("rosetta_align", "rosetta_align source={M} target={R}.npz"),
    ("rosetta_align", "rosetta_align source={R}.npz target={M}"),
    ("assert_orthogonal_preservation", "assert_orthogonal_preservation key={M}"),
    ("assert_orthogonal_preservation", "assert_orthogonal_preservation vector={M}"),
    ("assert_behavioral_drift", "assert_behavioral_drift corpus={M}"),
    ("assert_behavioral_drift", "assert_behavioral_drift anchor_corpus={M}"),
    ("compare", "compare file={M}"),
    ("evaluate", "evaluate file={M}"),
]


def test_suffixless_always_file_values_fail_check(tmp_path):
    """Every suffix-less value in the table fails --check naming it.
    {M} = missing path without a suffix, {R} = an existing real file."""
    _fixture(tmp_path)
    missing = str(tmp_path / "missing")
    failures = []
    for _op, args in SUFFIXLESS:
        step_args = args.format(M=missing, T=str(tmp_path), R=str(tmp_path / "real"))
        errors = _check(tmp_path, step_args, model_arg=str(tmp_path))
        if not any("missing" in e for e in errors):
            failures.append(f"{_op} [{step_args}]: {errors}")
    assert not failures, "\n".join(failures)


def test_suffixless_values_real_files_pass_check(tmp_path):
    """No false positives: the same (op, key) pairs with real files
    pass --check."""
    _fixture(tmp_path)
    real = str(tmp_path / "real")
    cases = [
        "audit layers.1.mlp_out.weight u_path={R}.npz".format(R=real),
        "audit layers.1.mlp_out.weight vector={R}.npz".format(R=real),
        "spectral_audit layers.1.mlp_out.weight vector={R}.npz".format(R=real),
        "assert_weyl layers.1.mlp_out.weight vector={R}.npz".format(R=real),
        "delta_unlearn layers.1.mlp_out.weight key={R}.npz".format(R=real),
        "fwp_overlay layers.1.mlp_out.weight vector={R}.npz".format(R=real),
        "layer_envelope layers.1.mlp_out.weight vector={R}.npz".format(R=real),
        "leace_erase layers.1.mlp_out.weight vector={R}.npz covariance={T}/cov.npz".format(
            R=real, T=str(tmp_path)),
        "jepa_steer layers.1.mlp_out.weight target_latent={R}.npz bg_cov={T}/cov.npz".format(
            R=real, T=str(tmp_path)),
        "decoupled_delta layers.1.mlp_out.weight erase_vector={R}.npz".format(R=real),
        "export_control_vector vector={R}.npz".format(R=real),
        "project_out layers.1.mlp_out.weight u_path={R}.npz".format(R=real),
        "cross_project vector={R}.npz rosetta={T}/ros.npz".format(R=real, T=str(tmp_path)),
        "rosetta_align source={R}.npz target={R}.npz".format(R=real),
        "assert_orthogonal_preservation key={R}.npz".format(R=real),
        "compare file={R}.json".format(R=real),
    ]
    failures = []
    for step_args in cases:
        errors = _check(tmp_path, step_args, model_arg=str(tmp_path))
        if errors:
            failures.append(f"[{step_args}]: {errors}")
    assert not failures, "\n".join(failures)


def test_suffixless_loud_run_spot_checks(tmp_path):
    """Spot-checks that the --run side of the suffix-filter holes is
    loud (it was before the fix too; the fix only adds --check)."""
    _fixture(tmp_path)
    results = _run(tmp_path, "audit layers.1.mlp_out.weight u_path=missing_vec",
                   "out_audit_sfx")
    assert results[0]["status"] == "error"
    assert "Vector file not found" in results[0]["error"]
    results = _run(tmp_path,
                   "leace_erase layers.1.mlp_out.weight "
                   f"vector={tmp_path}/target.npz covariance=missing_cov",
                   "out_leace_sfx")
    assert results[0]["status"] == "error"
    assert "Covariance file not found for leace_erase" in results[0]["error"]
