"""Round 57: directional rank-1 delta construction and dose rule."""
import numpy as np
import pytest

from engine import directional_delta as dd


def test_rank1_delta_applies_exactly_dose_v_on_key():
    rng = np.random.default_rng(0)
    k = rng.normal(size=32)
    v = rng.normal(size=16)
    delta = dd.rank1_delta(k, v, dose=3.5)
    assert delta.shape == (16, 32)
    np.testing.assert_allclose(delta @ k, 3.5 * v / np.linalg.norm(v),
                               atol=1e-12)
    # Frobenius norm is |dose| / ||k||
    assert np.linalg.norm(delta) == pytest.approx(3.5 / np.linalg.norm(k))


def test_rank1_delta_selectivity_is_key_alignment():
    k = np.array([2.0, 0.0, 0.0])
    v = np.array([0.0, 1.0])
    delta = dd.rank1_delta(k, v, dose=4.0)
    # orthogonal key: no effect; aligned key: full dose
    np.testing.assert_allclose(delta @ np.array([0.0, 5.0, 0.0]), [0, 0])
    np.testing.assert_allclose(delta @ k, [0, 4.0])


def test_rank1_delta_rejects_bad_inputs():
    with pytest.raises(ValueError):
        dd.rank1_delta([0.0, 0.0], [1.0], dose=1.0)
    with pytest.raises(ValueError):
        dd.rank1_delta([1.0], [1.0], dose=0.0)
    with pytest.raises(ValueError):
        dd.rank1_delta([1.0, np.inf], [1.0], dose=1.0)
    with pytest.raises(ValueError):
        dd.rank1_delta([[1.0]], [1.0], dose=1.0)


def test_contrast_direction_unit_and_sign():
    pos = np.array([[2.0, 0.0], [4.0, 0.0]])
    neg = np.array([[0.0, 1.0], [0.0, 3.0]])
    v = dd.contrast_direction(pos, neg)
    assert np.linalg.norm(v) == pytest.approx(1.0)
    np.testing.assert_allclose(v, np.array([3.0, -2.0]) / np.sqrt(13))


def test_contrast_direction_rejects_degenerate():
    with pytest.raises(ValueError):
        dd.contrast_direction([[1.0, 1.0]], [[1.0, 1.0]])
    with pytest.raises(ValueError):
        dd.contrast_direction([[1.0]], [[1.0, 2.0]])
    with pytest.raises(ValueError):
        dd.contrast_direction([], [[1.0]])


def test_choose_dose_smallest_qualifying():
    sweep = [
        {"dose": 1.0, "target_mean_delta": -0.01,
         "retention_mean_delta": 0.0},
        {"dose": 2.0, "target_mean_delta": -0.05,
         "retention_mean_delta": 0.01},
        {"dose": 4.0, "target_mean_delta": -0.09,
         "retention_mean_delta": 0.005},
        {"dose": -2.0, "target_mean_delta": -0.04,
         "retention_mean_delta": 0.05},
    ]
    assert dd.choose_dose(sweep)["dose"] == 2.0


def test_choose_dose_none_when_nothing_qualifies():
    sweep = [{"dose": d, "target_mean_delta": 0.01 * d,
              "retention_mean_delta": 0.0} for d in (1.0, 2.0, 4.0)]
    assert dd.choose_dose(sweep) is None
    assert dd.choose_dose([]) is None
