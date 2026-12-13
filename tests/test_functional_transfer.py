import numpy as np
import pytest
from engine.functional_transfer import compile_response_arms


def test_matched_budget_and_preservation():
    a = np.eye(5)
    p = np.array([[0., 0., 0., 0., 1.]])
    b = np.array([1., 2., 3., 4., 0.])
    result = compile_response_arms(a, b, p, norm_cap=.5)
    assert not result["behavior_verified"]
    assert result["coordinate_norm_budget"] == pytest.approx(.5)
    for arm in result["arms"].values():
        assert np.linalg.norm(arm["delta"]) == pytest.approx(.5)
        assert np.linalg.norm(p @ arm["delta"]) < 1e-10
    assert np.dot(result["arms"]["donor"]["delta"], b) > np.dot(
        result["arms"]["recipient_only"]["delta"], b)


def test_reject_constant_donor():
    with pytest.raises(ValueError, match="uninformative"):
        compile_response_arms(np.eye(4), np.ones(4), np.zeros((1,4)), norm_cap=1)


def test_reject_fully_protected_coordinates():
    with pytest.raises(ValueError, match="degenerate"):
        compile_response_arms(np.eye(4), np.arange(4.), np.eye(4), norm_cap=1)
