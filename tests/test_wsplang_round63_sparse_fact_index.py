"""Round 63: sparse fact index, hard selection, exact locality."""
import numpy as np
import pytest

from engine import sparse_fact_index as sfi


def _keys(seed=0, n=12, d=16):
    rng = np.random.default_rng(seed)
    K = rng.normal(size=(n, d))
    K[:, 0] += 3.0  # shared component, like real prompt keys
    return K


def test_select_row_top1_and_threshold():
    K = _keys()
    row, score = sfi.select_row(K, K[5], threshold=0.5)
    assert row == 5 and score == pytest.approx(1.0)
    # orthogonal-ish query below a high threshold selects nothing
    q = np.zeros(K.shape[1]); q[1] = 1.0
    row, best = sfi.select_row(K, q, threshold=0.99)
    assert row is None and best < 0.99


def test_select_row_exclude_is_deletion():
    K = _keys()
    row, _ = sfi.select_row(K, K[5], threshold=-np.inf, exclude=5)
    assert row != 5
    with pytest.raises(ValueError):
        sfi.select_row(K, K[5], 0.0, exclude=len(K))


def test_threshold_from_fit_separates():
    K = _keys()
    rng = np.random.default_rng(1)
    R = rng.normal(size=(8, K.shape[1]))  # no shared component
    info = sfi.threshold_from_fit(K, R)
    assert info["separation_gap"] > 0
    assert info["strongest_retention_match"] < info["threshold"] \
        < info["weakest_loo_self_match"]
    # every retention query selects nothing at that threshold
    for r in R:
        assert sfi.select_row(K, r, info["threshold"])[0] is None


def test_row_delta_exact_on_key_local_elsewhere():
    rng = np.random.default_rng(2)
    k = rng.normal(size=20); v = rng.normal(size=9)
    dW = sfi.row_delta(k, v, dose=2.0)
    np.testing.assert_allclose(dW @ k, 2.0 * v, atol=1e-12)
    # orthogonal input is untouched exactly: locality by construction
    x = rng.normal(size=20); x -= k * (k @ x) / (k @ k)
    np.testing.assert_allclose(dW @ x, 0.0, atol=1e-12)
    with pytest.raises(ValueError):
        sfi.row_delta(np.zeros(4), v, 1.0)


def test_choose_dose_fit_rule():
    sweep = [{"dose": 1.0, "target_mean_delta": -0.03,
              "retention_mean_delta": 0.0},
             {"dose": 2.0, "target_mean_delta": -0.08,
              "retention_mean_delta": 0.005},
             {"dose": 4.0, "target_mean_delta": -0.20,
              "retention_mean_delta": 0.05}]
    assert sfi.choose_dose(sweep)["dose"] == 2.0
    assert sfi.choose_dose(sweep[:1]) is None


def test_changed_answers_counts_flips():
    assert sfi.changed_answers(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert sfi.changed_answers(["a"], ["a"]) == 0
    with pytest.raises(ValueError):
        sfi.changed_answers(["a"], ["a", "b"])


def test_index_verdict_all_three_gates():
    ok = sfi.index_verdict(-0.09, 0.0, -0.0821, 1.0)
    assert ok["index_success_claimed"]
    # target short of the gated hook
    assert not sfi.index_verdict(-0.05, 0.0, -0.0821, 1.0)[
        "index_success_claimed"]
    # retention beyond tolerance
    assert not sfi.index_verdict(-0.09, 0.02, -0.0821, 1.0)[
        "index_success_claimed"]
    # deletion changes too many answers
    v = sfi.index_verdict(-0.09, 0.0, -0.0821, 3.5)
    assert v["target_matches_gated"] and not v["locality_within_bound"]
    assert not v["index_success_claimed"]


def test_bad_inputs_fail_loudly():
    K = _keys()
    with pytest.raises(ValueError):
        sfi.cosine_scores(K, np.zeros(K.shape[1]))
    with pytest.raises(ValueError):
        sfi.cosine_scores(np.zeros((3, 4)), np.ones(4))
    with pytest.raises(ValueError):
        sfi.threshold_from_fit(K[:1], K[:2])
