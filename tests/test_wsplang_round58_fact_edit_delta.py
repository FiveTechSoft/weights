"""Round 58: MEMIT-style fact-edit delta and dose-with-cost rule."""
import numpy as np
import pytest

from engine import fact_edit_delta as fed


def test_memit_delta_imprints_each_fact_key():
    rng = np.random.default_rng(0)
    keys = rng.normal(size=(5, 32))
    values = rng.normal(size=(5, 16))
    delta = fed.memit_delta(keys, values, ridge_fraction=1e-10)
    assert delta.shape == (16, 32)
    # one row of the system per fact: dW k_i reproduces v_i
    np.testing.assert_allclose(keys @ delta.T, values, atol=1e-6)


def test_memit_delta_locality_orthogonal_input_untouched():
    keys = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    values = np.array([[2.0, 0.0], [0.0, 3.0]])
    delta = fed.memit_delta(keys, values, ridge_fraction=0.0)
    np.testing.assert_allclose(delta @ np.array([0.0, 0.0, 7.0]), [0, 0])
    np.testing.assert_allclose(delta @ keys[0], values[0])
    np.testing.assert_allclose(delta @ keys[1], values[1])


def test_memit_delta_ridge_shrinks_norm():
    rng = np.random.default_rng(1)
    keys = rng.normal(size=(8, 32))
    values = rng.normal(size=(8, 16))
    small = fed.memit_delta(keys, values, ridge_fraction=0.01)
    large = fed.memit_delta(keys, values, ridge_fraction=10.0)
    assert np.linalg.norm(large) < np.linalg.norm(small)


def test_memit_delta_rejects_bad_inputs():
    with pytest.raises(ValueError):
        fed.memit_delta([[1.0]], [[1.0], [2.0]])
    with pytest.raises(ValueError):
        fed.memit_delta([[1.0, np.inf]], [[1.0]])
    with pytest.raises(ValueError):
        fed.memit_delta([[1.0]], [[1.0]], ridge_fraction=-0.1)
    # dependent keys with no ridge: singular system, said out loud
    with pytest.raises(ValueError):
        fed.memit_delta([[1.0, 0.0], [2.0, 0.0]],
                        [[1.0], [1.0]], ridge_fraction=0.0)


def test_choose_dose_with_cost_requires_both_gain_and_cost():
    sweep = [
        # gain but no lateral cost (round 57's situation): rejected
        {"dose": 1.0, "target_mean_delta": -0.08,
         "retention_mean_delta": -0.005},
        # cost but not enough gain: rejected
        {"dose": 2.0, "target_mean_delta": -0.03,
         "retention_mean_delta": 0.02},
        # both: qualifies
        {"dose": 4.0, "target_mean_delta": -0.14,
         "retention_mean_delta": 0.013},
        {"dose": 8.0, "target_mean_delta": -0.25,
         "retention_mean_delta": 0.07},
    ]
    assert fed.choose_dose_with_cost(sweep)["dose"] == 4.0


def test_choose_dose_with_cost_none_when_nothing_qualifies():
    sweep = [{"dose": d, "target_mean_delta": -0.1,
              "retention_mean_delta": 0.0} for d in (1.0, 2.0)]
    assert fed.choose_dose_with_cost(sweep) is None
    assert fed.choose_dose_with_cost([]) is None
