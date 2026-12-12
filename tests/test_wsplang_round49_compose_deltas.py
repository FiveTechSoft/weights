"""Round 49: conflict-aware delta composition (spec 0.7 §9.14).

compose_deltas composes >= 2 delta files by method=sum|mean|ties|dare
(TIES: Yadav et al., arXiv:2306.01708; DARE: Yu et al.,
arXiv:2311.03099). compose_patches already composed v1.0 column
patches; delta files could only be added naively, cancelling sign
conflicts. Every claim is measured on the written array. Fixtures are
tiny synthetic matrices, some with planted sign conflicts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

from engine import wsplang  # noqa: E402


def _conflict_fixtures(tmp_path: Path, seed: int = 49):
    """Two deltas: a planted sign-conflict block (A +1.0, B -0.9) and an
    agreeing block (both +0.5), over small noise."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((32, 64)) * 0.01
    B = rng.standard_normal((32, 64)) * 0.01
    A[:, :16] += 1.0
    B[:, :16] -= 0.9
    A[:, 16:32] += 0.5
    B[:, 16:32] += 0.5
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, delta=A)
    np.savez(b, delta=B)
    return A, B, a, b


def _run(deltas: str, out: Path, extra: str = "", dry_run: bool = False):
    code = f"""experiment round49:
budgets:
    allow_write = true
steps:
    step compose_deltas deltas={deltas} {extra} out={out}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert errors == []
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v2(plan, prog, dry_run=dry_run)[0]


def _check(code: str):
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert errors == []
    return wsplang.check_feasibility(prog, steps)


def test_ties_recovers_what_naive_sum_cancels(tmp_path):
    A, B, a, b = _conflict_fixtures(tmp_path)
    out_sum, out_ties = tmp_path / "sum.npz", tmp_path / "ties.npz"
    r_sum = _run(f"{a},{b}", out_sum, "method=sum")["result"]
    r_ties = _run(f"{a},{b}", out_ties, "method=ties density=0.5")["result"]
    w_sum = np.load(out_sum)["delta"]
    w_ties = np.load(out_ties)["delta"]
    # Naive sum mostly cancels the conflict block (+1.0 - 0.9); TIES
    # elects the dominant sign and recovers it at full strength.
    assert abs(w_sum[:, :16].mean() - 0.1) < 0.05
    assert w_ties[:, :16].mean() > 0.95
    # The agreeing block survives both, at the disjoint-mean strength.
    assert abs(w_ties[:, 16:32].mean() - 0.5) < 0.05
    assert r_ties["sign_conflict_rate"] > 0.4
    assert r_sum["norm_ratio_vs_naive_sum"] == 1.0
    assert list(np.load(out_ties).files)[0] == "delta"


def test_ties_sign_election_and_disjoint_mean(tmp_path):
    # Hand-built entries: elected sign wins, only agreeing entries mean.
    A = np.array([[2.0, -1.0, 3.0, 0.0]])
    B = np.array([[-1.0, -2.0, 1.0, 5.0]])
    C = np.array([[1.0, 4.0, -2.0, -1.0]])
    files = []
    for i, d in enumerate((A, B, C)):
        f = tmp_path / f"d{i}.npz"
        np.savez(f, delta=d)
        files.append(str(f))
    out = tmp_path / "out.npz"
    _run(",".join(files), out, "method=ties density=1.0")
    w = np.load(out)["delta"]
    # col0: sum +2 -> elect +, mean(2,1)=1.5; col1: sum +1 -> elect +,
    # mean(4)=4; col2: sum +2 -> elect +, mean(3,1)=2; col3: sum +4 ->
    # elect +, mean(5)=5.
    assert np.allclose(w, [[1.5, 4.0, 2.0, 5.0]])


def test_ties_trim_keeps_top_density_by_magnitude(tmp_path):
    rng = np.random.default_rng(7)
    A = rng.standard_normal((20, 50))
    B = rng.standard_normal((20, 50))
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, delta=A)
    np.savez(b, delta=B)
    out = tmp_path / "out.npz"
    r = _run(f"{a},{b}", out, "method=ties density=0.2")["result"]
    assert abs(r["kept_fraction"] - 0.2) < 1e-9
    assert r["surviving_fraction"] <= 0.4 + 1e-9
    # density=1.0 trims nothing.
    r1 = _run(f"{a},{b}", tmp_path / "o1.npz",
              "method=ties density=1.0")["result"]
    assert r1["kept_fraction"] == 1.0


def test_ties_no_harm_on_conflict_free(tmp_path):
    # Same-sign deltas: TIES at density=1 is the disjoint mean, cosine 1
    # against the naive sum direction, nothing cancelled.
    rng = np.random.default_rng(11)
    A = np.abs(rng.standard_normal((16, 32)))
    B = np.abs(rng.standard_normal((16, 32)))
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, delta=A)
    np.savez(b, delta=B)
    out = tmp_path / "out.npz"
    r = _run(f"{a},{b}", out, "method=ties density=1.0")["result"]
    w = np.load(out)["delta"]
    assert r["sign_conflict_rate"] == 0.0
    assert np.allclose(w, (A + B) / 2.0)
    assert all(c > 0.8 for c in r["cosine_vs_inputs"])


def test_dare_expectation_and_determinism(tmp_path):
    rng = np.random.default_rng(13)
    A = rng.standard_normal((40, 80))
    B = rng.standard_normal((40, 80))
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, delta=A)
    np.savez(b, delta=B)
    # Same seed -> identical written array.
    o1, o2 = tmp_path / "o1.npz", tmp_path / "o2.npz"
    _run(f"{a},{b}", o1, "method=dare drop=0.9 seed=3")
    _run(f"{a},{b}", o2, "method=dare drop=0.9 seed=3")
    assert np.array_equal(np.load(o1)["delta"], np.load(o2)["delta"])
    # E[composed] = naive sum, averaged over seeds.
    acc = np.zeros_like(A)
    n_seeds = 200  # rel. err. ~ sqrt(drop/(1-drop)/n_seeds)
    for s in range(n_seeds):
        o = tmp_path / f"os{s}.npz"
        _run(f"{a},{b}", o, f"method=dare drop=0.9 seed={s}")
        acc += np.load(o)["delta"]
    mean_over_seeds = acc / n_seeds
    rel = np.linalg.norm(mean_over_seeds - (A + B)) / np.linalg.norm(A + B)
    assert rel < 0.35
    # drop=0 is exactly the naive sum.
    o0 = tmp_path / "o0.npz"
    _run(f"{a},{b}", o0, "method=dare drop=0")
    assert np.allclose(np.load(o0)["delta"], A + B)


def test_sum_mean_and_weights_baselines(tmp_path):
    A, B, a, b = _conflict_fixtures(tmp_path)
    out = tmp_path / "out.npz"
    _run(f"{a},{b}", out, "method=sum")
    assert np.allclose(np.load(out)["delta"], A + B)
    _run(f"{a},{b}", out, "method=mean")
    assert np.allclose(np.load(out)["delta"], (A + B) / 2.0)
    r = _run(f"{a},{b}", out, "method=sum weights=2,0.5")["result"]
    assert np.allclose(np.load(out)["delta"], 2 * A + 0.5 * B)
    assert r["weights"] == [2.0, 0.5]


def test_missing_files_fail_check_and_run(tmp_path):
    A, B, a, b = _conflict_fixtures(tmp_path)
    out = tmp_path / "out.npz"
    for deltas, present in ((f"{tmp_path}/nope_a.npz,{b}", "nope_a"),
                            (f"{a},{tmp_path}/nope_b.npz", "nope_b")):
        code = f"""experiment round49:
steps:
    step compose_deltas deltas={deltas} out={out}
"""
        errors, _ = _check(code)
        assert any(present in e for e in errors), errors
        res = _run(deltas, out)
        assert res["status"] == "error" and present in res["error"]


def test_missing_suffixless_files_fail_check(tmp_path):
    A, B, a, b = _conflict_fixtures(tmp_path)
    for deltas, present in ((f"{tmp_path}/nope_a,{b}", "nope_a"),
                            (f"{a},{tmp_path}/nope_b", "nope_b")):
        code = f"""experiment round49:
steps:
    step compose_deltas deltas={deltas} out={tmp_path}/out.npz
"""
        errors, _ = _check(code)
        assert any(present in e for e in errors), errors


def test_shape_mismatch_fails_loudly(tmp_path):
    A, B, a, b = _conflict_fixtures(tmp_path)
    bad = tmp_path / "bad.npz"
    np.savez(bad, delta=np.zeros((10, 64)))
    res = _run(f"{a},{bad}", tmp_path / "out.npz")
    assert res["status"] == "error" and "expected" in res["error"]
    flat = tmp_path / "flat.npz"
    np.savez(flat, delta=np.zeros(64))
    res = _run(f"{a},{flat}", tmp_path / "out.npz")
    assert res["status"] == "error" and "2-D" in res["error"]


def test_bad_args_fail_loudly(tmp_path):
    A, B, a, b = _conflict_fixtures(tmp_path)
    out = tmp_path / "out.npz"
    # Fewer than 2 deltas is caught at validate time (and in the op).
    prog = wsplang.parse_args_lines(
        f"experiment round49:\nsteps:\n"
        f"    step compose_deltas deltas={a} out={out}\n")
    _, errors = wsplang.validate(prog)
    assert any("at least 2" in e for e in errors), errors
    # method= is also caught at validate time.
    prog = wsplang.parse_args_lines(
        f"experiment round49:\nsteps:\n"
        f"    step compose_deltas deltas={a},{b} method=bogus out={out}\n")
    _, errors = wsplang.validate(prog)
    assert any("method must be" in e for e in errors), errors
    for extra in ("density=0", "density=1.5",
                  "density=abc", "drop=1", "drop=-0.1", "drop=xyz",
                  "seed=-1", "seed=abc", "weights=1", "weights=1,abc",
                  "weights=1,2,3"):
        res = _run(f"{a},{b}", out, extra)
        assert res["status"] == "error", extra


def test_nonfinite_delta_fails_loudly(tmp_path):
    A, B, a, b = _conflict_fixtures(tmp_path)
    bad = tmp_path / "bad.npz"
    d = B.copy()
    d[0, 0] = np.inf
    np.savez(bad, delta=d)
    res = _run(f"{a},{bad}", tmp_path / "out.npz")
    assert res["status"] == "error" and "non-finite" in res["error"]


def test_dry_run_writes_nothing_but_measures(tmp_path):
    A, B, a, b = _conflict_fixtures(tmp_path)
    out = tmp_path / "out.npz"
    res = _run(f"{a},{b}", out, "method=ties density=0.5", dry_run=True)
    assert res["execution_state"] == "simulated"
    assert res["result"]["written_to_disk"] is False
    assert res["result"]["sign_conflict_rate"] > 0.4
    assert not out.exists()
