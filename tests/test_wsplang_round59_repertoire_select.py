"""Round 59: norm-matched repertoire and tolerance-veto selection."""
import numpy as np
import pytest

from engine import repertoire_select as rs


def test_norm_match_rescales_to_declared_norm():
    rng = np.random.default_rng(0)
    delta = rng.normal(size=(16, 32))
    matched = rs.norm_match(delta, 9.863)
    assert np.linalg.norm(matched) == pytest.approx(9.863)
    # shape preserved: same direction, only the dose is removed
    cos = float((matched * delta).sum()
                / (np.linalg.norm(matched) * np.linalg.norm(delta)))
    assert cos == pytest.approx(1.0)


def test_norm_match_rejects_degenerate_input():
    with pytest.raises(ValueError):
        rs.norm_match(np.zeros((2, 2)), 1.0)
    with pytest.raises(ValueError):
        rs.norm_match([[1.0, np.inf]], 1.0)
    with pytest.raises(ValueError):
        rs.norm_match([[1.0]], 0.0)
    with pytest.raises(ValueError):
        rs.norm_match([1.0, 2.0], 1.0)


def test_tolerance_veto_rejects_autoimmune_candidate():
    rows = [
        # best target in the repertoire, but damages retention: vetoed
        {"name": "aggressive", "target_mean_delta": -0.30,
         "retention_mean_delta": 0.05},
        # tolerable and improving: selected despite weaker target
        {"name": "tolerated", "target_mean_delta": -0.12,
         "retention_mean_delta": 0.013},
        # tolerable but does not improve enough
        {"name": "weak", "target_mean_delta": -0.02,
         "retention_mean_delta": -0.01},
    ]
    chosen = rs.select_with_tolerance(rows)
    assert chosen["name"] == "tolerated"


def test_selection_picks_lowest_target_among_survivors():
    rows = [
        {"name": "b", "target_mean_delta": -0.10,
         "retention_mean_delta": 0.0},
        {"name": "a", "target_mean_delta": -0.15,
         "retention_mean_delta": 0.02},
        {"name": "c", "target_mean_delta": -0.15,
         "retention_mean_delta": -0.02},
    ]
    # tie on target broken by name, deterministically
    assert rs.select_with_tolerance(rows)["name"] == "a"


def test_selection_returns_none_when_repertoire_fails():
    rows = [
        {"name": "x", "target_mean_delta": -0.20,
         "retention_mean_delta": 0.10},
        {"name": "y", "target_mean_delta": -0.01,
         "retention_mean_delta": 0.0},
    ]
    assert rs.select_with_tolerance(rows) is None
    assert rs.select_with_tolerance([]) is None


def test_selection_gap_measures_winners_curse():
    fit = [{"name": "w", "target_mean_delta": -0.20,
            "retention_mean_delta": 0.0}]
    ev = [{"name": "w", "target_mean_delta": -0.08,
           "retention_mean_delta": 0.0}]
    gap = rs.selection_gap(fit, ev, "w")
    assert gap["fit_target"] == -0.20
    assert gap["eval_target"] == -0.08
    assert gap["gap"] == pytest.approx(0.12)
    with pytest.raises(ValueError):
        rs.selection_gap(fit, ev, "missing")
