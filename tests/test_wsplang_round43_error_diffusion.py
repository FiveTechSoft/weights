"""test_wsplang_round43_error_diffusion.py — Round 43: the Error Diffusion
accumulator for the discrete bf16 writer (roadmap gap 20, future work of
round 42, spec 0.7 §9.8).

Primary reference: Error Diffusion Replaces Latent Weights (Bonin,
arXiv:2610.34566) — a residual buffer accumulates the unrealised part of
every update and flips the weight when it crosses a threshold, and it works
only when its quantization grid has a level exactly at that threshold
(threshold-alignment rule). Transferred to the one-shot writer as
objective=error_diffusion: the target is delivered in steps= equal
installments into a per-entry float64 buffer; a move fires when the
accumulated demand exceeds half the move size (the alignment rule, exact
here because the buffer is full-precision); the realised move is
subtracted from the buffer (carry); at most one firing per entry per step
(the per-step cap analogue); exponent shifts stay bounded to +-1 total
(round-42 fault-robustness bound), so firing twice across steps reaches
the compound net states -2w and -w/2, which the one-shot threshold solve
cannot express.

Measurements pinned here (same fixtures as round 42): fixture A is
synthetic in the recorded 9B regime; fixture B uses the REAL recovered
Exp 8 edit on a synthetic base calibrated to |t| ~= 60% of |w|. ED lifts
cos on every fixture measured (A dose 1: 0.366 -> 0.372; A dose 5:
0.688 attainable -> 0.701; B dose 1: 0.684 -> 0.720) and crosses the
cos >= 0.7 gate on A dose 5 and on B dose 1 — both with a synthetic base,
so the gate on REAL weights stays unproven (no 9B/0.8B weights are local;
the recorded Nov-18 threshold reference there is 0.667 max at dose 1,
0.693 at dose 5). The GPU path is therefore still not unlocked by this
op alone; the coupled objective with real X remains the route.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import ternary as tn  # noqa: E402
from engine import wsplang  # noqa: E402
from lab.probes.discrete_writer import writer as dw  # noqa: E402


def _run_prog(tmp_path, steps_text, out_name, dry_run=False):
    code = f"""experiment test_round43:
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
    code = f"""experiment test_round43_check:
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
    """9B-regime synthetic (same construction as round 42)."""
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
    calibrated to |t| ~= 60% of |w| (same construction as round 42)."""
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


def _ed_prog(tmp_path, base, target, extra=""):
    return _run_prog(tmp_path,
                     f"    step discrete_edit base={base} target={target} "
                     f"out={tmp_path}/d.npz objective=error_diffusion {extra}",
                     "ed_out")


def test_target_made_of_moves_recovered_exactly(tmp_path):
    """Round 43: a target built purely from admissible single moves is
    realised exactly by the ED loop (cos 1.0) — the buffer fires each
    move once its installments cross the half-move threshold, then the
    residual returns to zero."""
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
                        f"    step discrete_edit base={base} target={target} out={tmp_path}/d.npz "
                        f"objective=error_diffusion steps=8",
                        "moves_out")
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["cos"] == 1.0
    assert results[0]["result"]["changed"] == int((code != 0).sum())
    with np.load(tmp_path / "d.npz") as data:
        assert data.files[0] == "delta"
        np.testing.assert_array_equal(data["delta"], t)
        np.testing.assert_array_equal(data["chosen"], code.astype(np.int8))


def test_steps1_equals_threshold_lam0(tmp_path):
    """Round 43: with a single step no second firing is possible, so ED
    reduces exactly to the threshold solve with lam=0 — same delta,
    same chosen codes, same cos (demo: 0.366 on fixture A dose 1)."""
    base, target, W0, T = _fixture_a(tmp_path)
    results = _ed_prog(tmp_path, base, target, "steps=1")
    assert results[0]["execution_state"] == "artifact_exported"
    D0, chosen0, _info = dw.discrete_threshold(W0, T, 0.0)
    with np.load(tmp_path / "d.npz") as data:
        np.testing.assert_array_equal(data["delta"], D0)
        np.testing.assert_array_equal(data["chosen"], chosen0)
    assert results[0]["result"]["compound"] == 0
    assert results[0]["result"]["firings"] == int((chosen0 != 0).sum())


def test_fixture_a_dose1_lift(tmp_path):
    """Round 43: on fixture A dose 1 ED (steps=8) lifts cos over the
    separable baseline (demo: 0.366 -> 0.372) via compound states, at
    the same changed share (0.0404) and ~14% more bit flips."""
    base, target, W0, T = _fixture_a(tmp_path)
    lam = dw.lam_for_fraction(W0, T, 0.05)
    D_sep, _c, _i = dw.discrete_threshold(W0, T, lam)
    _a, _n, cos_sep = tn.overlap(D_sep, T)
    results = _ed_prog(tmp_path, base, target, "steps=8")
    cos_ed = results[0]["result"]["cos"]
    assert 0.36 < cos_ed < 0.38
    assert cos_ed > cos_sep
    assert results[0]["result"]["share_changed"] == pytest.approx(0.0404, abs=1e-4)
    assert results[0]["result"]["compound"] > 0
    assert results[0]["result"]["bit_flips"] > 9248


def test_fixture_a_dose5_crosses_gate_synthetic(tmp_path):
    """Round 43: on fixture A dose 5 ED reaches cos 0.701, above the
    attainable separable 0.688 — it crosses the 0.7 gate, but on a
    SYNTHETIC base, so this is not a gate pass on real weights."""
    base, target, W0, T = _fixture_a(tmp_path)
    D_att, _c, _i = dw.discrete_threshold(W0, T, 0.0)
    _a, _n, cos_att = tn.overlap(D_att, (5 * T).astype(np.float32))
    results = _ed_prog(tmp_path, base, target, "steps=8 dose=5")
    cos_ed = results[0]["result"]["cos"]
    assert 0.69 < cos_ed < 0.72
    assert cos_ed > cos_att
    assert cos_ed >= 0.7
    assert results[0]["result"]["alpha"] > 0.577


def test_steps_plateau(tmp_path):
    """Round 43: steps=4 already saturates — steps 4, 8 and 16 give the
    same cos on fixture A dose 1, and the default (steps omitted) equals
    steps=8. This justifies the default of 8."""
    base, target, _W0, _T = _fixture_a(tmp_path)
    coss = {}
    for k in (4, 8, 16):
        results = _ed_prog(tmp_path, base, target, f"steps={k}")
        coss[k] = results[0]["result"]["cos"]
    assert coss[4] == coss[8] == coss[16]
    results = _ed_prog(tmp_path, base, target)
    assert results[0]["result"]["cos"] == coss[8]
    assert results[0]["result"]["steps"] == 8


def test_exp8_real_edit_lift(tmp_path):
    """Round 43: the REAL recovered Exp 8 edit through ED (fixture B,
    dose 1). Cos 0.720 vs 0.684 separable — above 0.7 on a real target
    but a synthetic calibrated base, so still not a real-weights gate
    pass. Same changed share (~0.0107); compound states carry the lift."""
    base, target, W0, T = _fixture_b(tmp_path)
    lam = dw.lam_for_fraction(W0, T, 0.05)
    D_sep, _c, _i = dw.discrete_threshold(W0, T, lam)
    _a, _n, cos_sep = tn.overlap(D_sep, T)
    results = _ed_prog(tmp_path, base, target, "steps=8")
    cos_ed = results[0]["result"]["cos"]
    assert 0.70 < cos_ed < 0.74
    assert cos_ed > cos_sep
    assert 0.008 < results[0]["result"]["share_changed"] < 0.014
    assert results[0]["result"]["compound"] > 0
    assert results[0]["result"]["alpha"] > 0.360


def test_threshold_alignment_and_compound(tmp_path):
    """Round 43: the firing threshold is exactly half the move size
    (Bonin's threshold-alignment rule, exact with a float64 buffer).
    w=1, t=+0.5 in 2 steps: the buffer reaches exactly 0.5, gain 0, no
    fire. w=1, t=+0.6: it crosses and x2 fires (D=+1). And w=1, t=-1.2
    in 10 steps fires x1/2 then flip across steps — the compound net
    state -w/2 (code 5, D=-1.5), unreachable for the one-shot solve."""
    cases = [
        # (w, t, steps, expected D, expected chosen code)
        (1.0, 0.5, 2, 0.0, 0),
        (1.0, 0.6, 2, 1.0, 2),
        (1.0, -1.2, 10, -1.5, 5),
    ]
    for i, (w, t, k, d_exp, code_exp) in enumerate(cases):
        base = tmp_path / f"base{i}.npz"
        np.savez(base, weight=np.array([[w]], dtype=np.float32))
        target = tmp_path / f"target{i}.npz"
        np.savez(target, delta=np.array([[t]], dtype=np.float32))
        results = _run_prog(tmp_path,
                            f"    step discrete_edit base={base} target={target} "
                            f"out={tmp_path}/d{i}.npz objective=error_diffusion steps={k}",
                            f"align{i}_out")
        assert results[0]["execution_state"] == "artifact_exported"
        with np.load(tmp_path / f"d{i}.npz") as data:
            assert data["delta"][0, 0] == d_exp
            assert data["chosen"][0, 0] == code_exp


def test_missing_base_fails_check_suffixed_and_suffixless(tmp_path):
    """Round 43: base= is in the suffix-less table, so --check fails
    with the file absent, with or without a suffix, naming it — the
    ED mode inherits the round-42 file discipline."""
    base, target, _W0, _T = _fixture_a(tmp_path)
    for missing in (f"{tmp_path}/missing_base.npz", f"{tmp_path}/missing_base"):
        errors, _warnings = _check_prog(
            tmp_path,
            f"    step discrete_edit base={missing} target={target} out={tmp_path}/d.npz "
            f"objective=error_diffusion")
        assert any("artefacto inexistente" in e and "missing_base" in e for e in errors), errors


def test_bad_args_fail_run(tmp_path):
    """Round 43: missing target fails naming the file; frac=/lam=/
    activations= do not apply to error_diffusion and fail loudly naming
    the arg (rounds 39-40 discipline); bad steps= values fail; steps=
    with separable fails too."""
    base, target, _W0, _T = _fixture_a(tmp_path)
    results = _ed_prog(tmp_path, base, f"{tmp_path}/missing_target.npz")
    assert results[0]["status"] == "error"
    assert "Target file not found" in results[0]["error"]
    for extra, frag in (("frac=0.05", "frac"), ("lam=0", "lam"),
                        ("activations=foo.npz", "activations"),
                        ("steps=0", "steps"), ("steps=-1", "steps"),
                        ("steps=x", "steps"), ("steps=2.5", "steps")):
        results = _ed_prog(tmp_path, base, target, extra)
        assert results[0]["status"] == "error", extra
        assert frag in results[0]["error"], (extra, results[0]["error"])
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={target} out={tmp_path}/d.npz steps=8",
                        "steps_sep_out")
    assert results[0]["status"] == "error"
    assert "steps" in results[0]["error"]


def test_dry_run_simulated_writes_nothing(tmp_path):
    """Round 43: with dry_run the ED mode reports simulated and writes
    nothing; the result carries steps=8 and lam None (no lam in ED)."""
    base, target, _W0, _T = _fixture_a(tmp_path)
    results = _run_prog(tmp_path,
                        f"    step discrete_edit base={base} target={target} out={tmp_path}/d_dry.npz "
                        f"objective=error_diffusion",
                        "dry_out", dry_run=True)
    assert len(results) == 1
    assert results[0]["status"] == "simulated"
    assert results[0]["execution_state"] == "simulated"
    assert results[0]["result"]["written_to_disk"] is False
    assert results[0]["result"]["steps"] == 8
    assert results[0]["result"]["lam"] is None
    assert not (tmp_path / "d_dry.npz").exists()


def test_determinism_and_npz_keys(tmp_path):
    """Round 43: ED is deterministic (no seed, no stochastic rounding)
    — two runs give identical deltas and cos. The .npz carries the
    round-42 keys plus steps/firings/compound/residual, lam is NaN
    (not applicable), and chosen codes stay in 0..5."""
    base, target, _W0, _T = _fixture_a(tmp_path)
    _ed_prog(tmp_path, base, target, "steps=8")
    with np.load(tmp_path / "d.npz") as data:
        d1 = data["delta"].copy()
        cos1 = float(data["cos"])
        keys1 = set(data.files)
    _ed_prog(tmp_path, base, target, "steps=8")
    with np.load(tmp_path / "d.npz") as data:
        d2 = data["delta"]
        cos2 = float(data["cos"])
        keys2 = set(data.files)
        assert set(np.unique(data["chosen"])).issubset({0, 1, 2, 3, 4, 5})
        assert np.isnan(data["lam"])
        assert int(data["compound"]) > 0
        assert int(data["steps"]) == 8
        assert 0.0 < float(data["residual"]) < 1.0
    np.testing.assert_array_equal(d1, d2)
    assert cos1 == cos2
    assert keys1 == keys2 == {"delta", "chosen", "cos", "alpha", "noise",
                              "share_changed", "attainable_share", "lam",
                              "bit_flips", "objective", "dose",
                              "steps", "firings", "compound", "residual"}
