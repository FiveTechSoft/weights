"""test_wsplang_round42_discrete_edit.py — Round 42: the discrete bf16
row-wise writer (roadmap gap 20) as a WSP-Lang op.

Background: the CPU prototype solver already existed in
lab/probes/discrete_writer/writer.py (exact separable threshold solve +
coupled greedy solve on activations), measured Nov-18 on real weights
(lab/runs/discrete_writer/*.json). What was missing was an op a program
can invoke. `discrete_edit` is that op: base=<file> is the base matrix
W0 (bf16 values as float32), target=<file> is the compiled dW (same
shape), out=<file> is the realised discrete delta. Moves per entry are
{none, sign flip, x2, x1/2} — every move maps a bf16 value to a bf16
value, mantissa untouched. objective=separable (default) is the exact
threshold solve; objective=coupled runs the greedy anneal against
activations=<file>, the objective Tree-Ising actually uses and the
roadmap's condition for a real edit ("solo con objetivo acoplado").

Measurements pinned here: fixture A is synthetic in the recorded 9B
regime (W0 bf16 Gaussian at the recorded layer-16 scale, T rank-1 with
rel norm 0.027); fixture B uses the REAL recovered Exp 8 edit
(data/exp8_edit_recovered.npz vec_0, 1024x64) on a synthetic base
calibrated to |t| ~= 60% of |w| on the touched columns (the PLAN's
stated regime) — the cos there is a consistency check of the writer,
not a reproduction of the recorded 0.784/0.767 on real 0.8B weights
(the 0.8B model is not local). The recorded real-weight reference
stays: 9B compile k=1 max cos 0.667 (layer 31), k=5 max 0.693 — the
cos >= 0.7 gate to the compiled dW is NOT reached by the threshold
writer, so the GPU path is not unlocked by this op alone; the coupled
objective (real X from a forward pass) is the remaining route.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import ternary as tn  # noqa: E402
from engine import wsplang  # noqa: E402
from lab.probes.discrete_writer import writer as dw  # noqa: E402


def _run_prog(tmp_path, steps_text, out_name, dry_run=False):
    code = f"""experiment test_round42:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(
        plan, prog, model_path=str(tmp_path),
        out_dir=str(tmp_path / out_name), dry_run=dry_run,
    )


def _check_prog(tmp_path, steps_text):
    code = f"""experiment test_round42_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


def _fixture_a(tmp_path):
    """9B-regime synthetic: W0 (256, 512) bf16 Gaussian at the recorded
    9B layer-16 scale, T rank-1 with rel norm 0.027 (recorded)."""
    rng = np.random.default_rng(42)
    W0 = dw.to_bf16(rng.normal(size=(256, 512)).astype(np.float32) * 0.009)
    u = rng.normal(size=512).astype(np.float32)
    v = rng.normal(size=256).astype(np.float32)
    T = np.outer(v, u).astype(np.float32)
    T = (T / np.linalg.norm(T) * 0.027 * np.linalg.norm(W0)).astype(np.float32)
    base = tmp_path / "base_a.npz"
    np.savez(base, weight=W0)
    target = tmp_path / "target_a.npz"
    np.savez(target, delta=T)
    return base, target, W0, T


def _fixture_b(tmp_path):
    """REAL recovered Exp 8 edit (vec_0, 1024x64) on a synthetic base
    calibrated to |t| ~= 60% of |w| on the touched columns."""
    rng = np.random.default_rng(42)
    z = np.load(ROOT / "data/exp8_edit_recovered.npz")
    cols, vec = z["cols_0"], z["vec_0"].astype(np.float32)
    w_scale = float(np.abs(vec).mean() / 0.6)
    W0 = dw.to_bf16(rng.normal(size=(1024, 3584)).astype(np.float32) * w_scale)
    T = np.zeros((1024, 3584), dtype=np.float32)
    T[:, cols] = vec
    base = tmp_path / "base_b.npz"
    np.savez(base, weight=W0)
    target = tmp_path / "target_b.npz"
    np.savez(target, delta=T)
    return base, target, W0, T


def test_target_made_of_moves_recovered_exactly(tmp_path):
    """Round 42: a target built purely from admissible moves is realised
    exactly by the op (cos 1.0) — the solver's exactness, end to end."""
    rng = np.random.default_rng(0)
    w = dw.to_bf16(rng.normal(size=(8, 64)).astype(np.float32) * 0.01)
    code = rng.integers(0, 4, size=w.shape)
    new = np.where(code == 1, -w, np.where(code == 2, 2 * w,
                                           np.where(code == 3, w / 2, w))).astype(np.float32)
    t = (new - w).astype(np.float32)
    base = tmp_path / "base.npz"
    np.savez(base, weight=w)
    target = tmp_path / "target.npz"
    np.savez(target, delta=t)
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={target} out={tmp_path}/d.npz lam=0",
                        "moves_out")
    assert len(results) == 1
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["cos"] == 1.0
    assert results[0]["result"]["changed"] == int((code != 0).sum())
    with np.load(tmp_path / "d.npz") as data:
        assert data.files[0] == "delta"
        np.testing.assert_array_equal(data["delta"], t)
        np.testing.assert_array_equal(data["chosen"], code.astype(np.int8))


def test_separable_cos_matches_lab_solver(tmp_path):
    """Round 42: on fixture A the op's cos equals the lab solver's direct
    computation, and sits in the recorded 9B-regime band (demo: 0.366)."""
    base, target, W0, T = _fixture_a(tmp_path)
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={target} out={tmp_path}/d.npz frac=0.05",
                        "sep_out")
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["objective"] == "separable"
    lam = dw.lam_for_fraction(W0, T, 0.05)
    D, _chosen, _info = dw.discrete_threshold(W0, T, lam)
    _alpha, _noise, cos_direct = tn.overlap(D, T)
    assert results[0]["result"]["cos"] == cos_direct
    assert 0.30 < results[0]["result"]["cos"] < 0.42
    assert 0.03 < results[0]["result"]["share_changed"] < 0.05
    with np.load(tmp_path / "d.npz") as data:
        assert set(data.files) == {"delta", "chosen", "cos", "alpha", "noise",
                                   "share_changed", "attainable_share", "lam",
                                   "bit_flips", "objective", "dose"}
        np.testing.assert_allclose(data["delta"], D, rtol=0, atol=0)


def test_dose_raises_cos_but_stays_below_gate(tmp_path):
    """Round 42: on fixture A cos grows with dose (demo: 0.366 / 0.494 /
    0.606 at frac 0.05) but stays below the cos >= 0.7 gate at every
    dose — the threshold writer does not unlock the GPU path alone."""
    base, target, _W0, _T = _fixture_a(tmp_path)
    coss = []
    for k in (1, 2, 5):
        results = _run_prog(tmp_path,
                            f"    step discrete_edit base={base} target={target} out={tmp_path}/d{k}.npz frac=0.05 dose={k}",
                            f"dose{k}_out")
        coss.append(results[0]["result"]["cos"])
    assert coss[0] < coss[1] < coss[2]
    assert all(c < 0.7 for c in coss)


def test_exp8_real_edit_cos(tmp_path):
    """Round 42: the REAL recovered Exp 8 edit through the op. The base
    is synthetic (calibrated), so this is a consistency check against
    the recorded 0.784/0.767 on real 0.8B weights, not a reproduction:
    the op must land in the same band, with ~60% of the touched columns
    changed (demo: cos 0.677, share 0.0107)."""
    base, target, _W0, _T = _fixture_b(tmp_path)
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={target} out={tmp_path}/d.npz",
                        "exp8_out")
    assert results[0]["execution_state"] == "artifact_exported"
    assert 0.55 < results[0]["result"]["cos"] < 0.80
    assert 0.008 < results[0]["result"]["share_changed"] < 0.014
    assert results[0]["result"]["attainable_share"] > 0.008


def test_coupled_objective_runs_and_reports(tmp_path):
    """Round 42: objective=coupled runs the greedy anneal against an
    activations file and reports readings that match a direct
    recomputation; the coupled path is the roadmap's condition for a
    real edit, exercised here on synthetic X (real X needs a forward
    pass)."""
    rng = np.random.default_rng(7)
    W0 = dw.to_bf16(rng.normal(size=(8, 32)).astype(np.float32) * 0.01)
    u = rng.normal(size=32).astype(np.float32)
    v = rng.normal(size=8).astype(np.float32)
    T = np.outer(v, u).astype(np.float32)
    T = (T / np.linalg.norm(T) * 0.027 * np.linalg.norm(W0)).astype(np.float32)
    X = rng.normal(size=(16, 32)).astype(np.float32)
    base = tmp_path / "base.npz"
    np.savez(base, weight=W0)
    target = tmp_path / "target.npz"
    np.savez(target, delta=T)
    acts = tmp_path / "acts.npz"
    np.savez(acts, activations=X)
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={target} out={tmp_path}/d.npz objective=coupled activations={acts} lam=0",
                        "coupled_out")
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["objective"] == "coupled"
    with np.load(tmp_path / "d.npz") as data:
        D = data["delta"]
        chosen = data["chosen"]
        assert set(np.unique(chosen)).issubset({0, 1, 2, 3})
        _alpha, _noise, cos_direct = tn.overlap(D, T)
    assert results[0]["result"]["cos"] == cos_direct
    assert np.isfinite(results[0]["result"]["cos"])


def test_missing_base_fails_check_suffixed_and_suffixless(tmp_path):
    """Round 42: base= is in the suffix-less table (rounds 35-41 file
    discipline), so --check fails with the file absent, with or without
    a suffix, naming it."""
    base, target, _W0, _T = _fixture_a(tmp_path)
    for missing in (f"{tmp_path}/missing_base.npz", f"{tmp_path}/missing_base"):
        errors, _warnings = _check_prog(
            tmp_path,
            f"    step discrete_edit base={missing} target={target} out={tmp_path}/d.npz")
        assert any("artefacto inexistente" in e and "missing_base" in e for e in errors), errors


def test_missing_target_and_activations_fail_run(tmp_path):
    """Round 42: --run errors naming the file for a missing target, and
    for objective=coupled without activations=."""
    base, target, _W0, _T = _fixture_a(tmp_path)
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={tmp_path}/missing_target.npz out={tmp_path}/d.npz",
                        "miss_t_out")
    assert results[0]["status"] == "error"
    assert "Target file not found" in results[0]["error"]
    assert "missing_target.npz" in results[0]["error"]
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={target} out={tmp_path}/d.npz objective=coupled",
                        "miss_x_out")
    assert results[0]["status"] == "error"
    assert "activations=" in results[0]["error"]


def test_invalid_inputs_fail_run(tmp_path):
    """Round 42: shape mismatch, non-finite target, bad objective, frac
    out of (0, 1] and non-positive dose all fail in --run."""
    base, target, W0, T = _fixture_a(tmp_path)
    bad_shape = tmp_path / "bad_shape.npz"
    np.savez(bad_shape, delta=np.zeros((4, 4), dtype=np.float32))
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={bad_shape} out={tmp_path}/d.npz",
                        "bad_shape_out")
    assert results[0]["status"] == "error"
    assert "shape" in results[0]["error"]
    bad_nan = tmp_path / "bad_nan.npz"
    Tn = T.copy()
    Tn[0, 0] = np.nan
    np.savez(bad_nan, delta=Tn)
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={bad_nan} out={tmp_path}/d.npz",
                        "bad_nan_out")
    assert results[0]["status"] == "error"
    assert "non-finite" in results[0]["error"]
    for extra, frag in (("objective=sideways", "objective"),
                        ("frac=2", "frac"), ("frac=0", "frac"),
                        ("lam=-1", "lam"), ("dose=0", "dose")):
        results = _run_prog(tmp_path,
                            f"    step discrete_edit base={base} target={target} out={tmp_path}/d.npz {extra}",
                            "bad_arg_out")
        assert results[0]["status"] == "error", extra
        assert frag in results[0]["error"], (extra, results[0]["error"])


def test_dry_run_simulated_writes_nothing(tmp_path):
    """Round 42: with dry_run the op reports simulated and writes
    nothing (fwp_overlay precedent, round 41)."""
    base, target, _W0, _T = _fixture_a(tmp_path)
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={target} out={tmp_path}/d_dry.npz",
                        "dry_out", dry_run=True)
    assert len(results) == 1
    assert results[0]["status"] == "simulated"
    assert results[0]["execution_state"] == "simulated"
    assert results[0]["result"]["written_to_disk"] is False
    assert results[0]["result"]["n_rows"] == 256
    assert results[0]["result"]["dim"] == 512
    assert not (tmp_path / "d_dry.npz").exists()


def test_npy_inputs_and_lam_override(tmp_path):
    """Round 42: .npy base/target work, and an explicit lam= overrides
    frac= (lam=0 changes every entry with a positive gain)."""
    base, target, W0, T = _fixture_a(tmp_path)
    base_npy = tmp_path / "base.npy"
    np.save(base_npy, W0)
    target_npy = tmp_path / "target.npy"
    np.save(target_npy, T)
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base_npy} target={target_npy} out={tmp_path}/d.npz frac=0.01 lam=0",
                        "npy_out")
    assert results[0]["execution_state"] == "artifact_exported"
    lam = dw.lam_for_fraction(W0, T, 0.01)
    assert results[0]["result"]["lam"] == 0.0
    assert results[0]["result"]["lam"] != lam
    assert results[0]["result"]["share_changed"] > 0.01
