"""test_wsplang_jepa_steer_cov.py — Round 36: audit of `jepa_steer`'s
silent covariance fallback, the same class as round 35's `leace_erase`.

- `covariance=` was already covered in --check by round 35's addition
  to `file_keys`, but the op itself still ignored a missing file in
  --run, and the undocumented alias `bg_cov=` was covered nowhere:
  --check passed with the file absent and --run fell back to the
  no-covariance steering with byte-identical output (demonstrated in a
  clean isolated copy on d9d2487: SHA 925de497... for both the
  bg_cov=<missing> run and the no-covariance run, while a real
  covariance gives a different output, max |dW| = 0.0108).
- The fix mirrors round 35 exactly: `bg_cov` joins `file_keys`
  (optional to pass, must exist if passed) and `_op_jepa_steer` raises
  ValueError naming the file when the passed file does not exist. The
  no-covariance fallback is unchanged: it is the documented behaviour
  when no file is passed at all (Sigma_bg = None in the spec formula,
  docs/wsplang_0.7_spec.md section 8.1).
"""

import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang  # noqa: E402


def _fixture(tmp_path):
    """W [64, 128], target latent 64-dim, background covariance [128, 128]
    (Sigma_bg acts on the H_in space, so it is d_in x d_in)."""
    np.random.seed(7)
    torch.manual_seed(7)
    target = np.random.randn(64).astype(np.float32)
    target /= np.linalg.norm(target)
    target_file = tmp_path / "target.npz"
    np.savez(target_file, target=target)
    cov = np.diag(np.linspace(0.5, 4.0, 128).astype(np.float32))
    cov_file = tmp_path / "cov.npz"
    np.savez(cov_file, cov=cov)
    W = torch.randn(64, 128, dtype=torch.float32) * 0.1
    save_file({"layers.1.mlp_out.weight": W.clone()}, str(tmp_path / "model.safetensors"))
    return target_file, cov_file


def _run_jepa(tmp_path, extra_args, out_name):
    code = f"""experiment test_jepa_cov:
budgets:
    allow_write = true
steps:
    step jepa_steer layers.1.mlp_out.weight target_latent={tmp_path}/target.npz {extra_args}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(
        plan, prog, model_path=str(tmp_path),
        out_dir=str(tmp_path / out_name), dry_run=False,
    )


def _check_jepa(tmp_path, extra_args):
    code = f"""experiment test_jepa_cov_check:
budgets:
    allow_write = true
steps:
    step jepa_steer layers.1.mlp_out.weight target_latent={tmp_path}/target.npz {extra_args}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


def test_jepa_steer_missing_bg_cov_fails_check(tmp_path):
    """Round 36: bg_cov= was missing from file_keys, so --check passed
    with the file absent (same class as rounds 20-21/25-26/35).
    covariance= was already covered by round 35; it stays covered."""
    _fixture(tmp_path)
    for key in ("bg_cov", "covariance"):
        errors, _warnings = _check_jepa(tmp_path, f"{key}={tmp_path}/missing_cov.npz")
        assert any(
            "artefacto inexistente" in e and "missing_cov.npz" in e
            for e in errors
        ), f"{key}= missing file not flagged: {errors}"


def test_jepa_steer_missing_covariance_fails_run(tmp_path):
    """Round 36: the op silently ignored a missing covariance file and
    ran the no-covariance fallback (byte-identical output to the
    no-covariance run on d9d2487). Now it errors naming the file,
    for both the documented key and the bg_cov= alias."""
    _fixture(tmp_path)
    for key in ("bg_cov", "covariance"):
        results = _run_jepa(tmp_path, f"{key}={tmp_path}/missing_cov.npz", f"jepa_missing_{key}_out")
        assert len(results) == 1
        assert results[0]["status"] == "error"
        assert "Covariance file not found" in results[0]["error"]
        assert "jepa_steer" in results[0]["error"]
        assert "missing_cov.npz" in results[0]["error"]


def test_jepa_steer_covariance_is_consumed(tmp_path):
    """A supplied background covariance changes the steered weights (it
    is not ignored). Both spellings consume the same file and give the
    same output. Measured on d9d2487: max |dW| = 0.0108 vs no covariance."""
    _fixture(tmp_path)
    res_cov = _run_jepa(tmp_path, "covariance=" + str(tmp_path / "cov.npz"), "jepa_cov_out")
    res_bg = _run_jepa(tmp_path, "bg_cov=" + str(tmp_path / "cov.npz"), "jepa_bg_out")
    res_plain = _run_jepa(tmp_path, "", "jepa_plain_out")
    for res in (res_cov, res_bg, res_plain):
        assert res[0]["status"] == "ok", res[0]
    W_cov = load_file(str(tmp_path / "jepa_cov_out" / "model.safetensors"))["layers.1.mlp_out.weight"].numpy()
    W_bg = load_file(str(tmp_path / "jepa_bg_out" / "model.safetensors"))["layers.1.mlp_out.weight"].numpy()
    W_plain = load_file(str(tmp_path / "jepa_plain_out" / "model.safetensors"))["layers.1.mlp_out.weight"].numpy()
    assert float(np.max(np.abs(W_cov - W_plain))) > 0.005
    assert float(np.max(np.abs(W_cov - W_bg))) == 0.0
    assert res_cov[0]["result"]["delta_frobenius"] > 0.0


def test_jepa_steer_without_covariance_runs(tmp_path):
    """The no-covariance fallback is unchanged: the op steers with
    Sigma_bg = None, executes and writes, as the spec formula allows."""
    _fixture(tmp_path)
    results = _run_jepa(tmp_path, "", "jepa_nocov_out")
    assert len(results) == 1
    assert results[0]["status"] == "ok"
    assert results[0]["execution_state"] == "executed"
    assert results[0]["result"]["delta_frobenius"] > 0.0
    assert "latent_alignment_cosine" in results[0]["result"]
    W_new = load_file(str(tmp_path / "jepa_nocov_out" / "model.safetensors"))["layers.1.mlp_out.weight"].numpy()
    assert W_new.shape == (64, 128)
