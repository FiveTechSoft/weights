import numpy as np
import pytest
from engine.functional_response_pipeline import discover_response_transfer


def test_linear_discovery():
    matrix = np.eye(5)
    baseline = np.arange(5.)
    calls = []
    def evaluate(delta):
        calls.append(delta.copy())
        return baseline + matrix @ delta
    result = discover_response_transfer(evaluate, [1.,2.,3.,4.], 5, 4,
                                        norm_cap=.5)
    np.testing.assert_allclose(result["jacobian"], matrix, atol=1e-10)
    np.testing.assert_array_equal(result["baseline"], baseline)
    assert len(calls) == 12
    for arm in result["arms"].values():
        assert arm["delta_norm"] == pytest.approx(.5)
        assert abs(arm["delta"][4]) < 1e-10
    assert not result["behavior_verified"]


def test_unstable_baseline_rejected():
    calls = 0
    def evaluate(delta):
        nonlocal calls
        calls += 1
        return np.array([calls, 0., 0.])
    with pytest.raises(ValueError, match="baseline changed"):
        discover_response_transfer(evaluate, [1.,2.], 2, 2, norm_cap=.5)
