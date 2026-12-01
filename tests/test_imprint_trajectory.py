import numpy as np
import pytest
import torch

from engine.imprint_alignment import fit_alignment, paired_layers
from engine.imprint_trajectory import apply_trajectory, restore_trajectory


@pytest.mark.parametrize("alpha", [0., .5, 1.])
def test_unseen_alignment_unequal_dimensions(alpha):
    rng = np.random.default_rng(42)
    latent = rng.normal(size=(80, 5))
    a = np.linalg.qr(rng.normal(size=(9, 5)))[0].T
    b = np.linalg.qr(rng.normal(size=(13, 5)))[0].T
    x = latent @ a + 1
    y = 2.5 * latent @ b - 3
    mapping = fit_alignment(x[:60], y[:60], alpha=alpha)
    assert mapping.diagnostics["rank"] == 5
    np.testing.assert_allclose(mapping.map_full(x[60:]), y[60:], atol=1e-10)
    shuffled = fit_alignment(x[:60], y[:60][rng.permutation(60)], alpha=alpha)
    assert np.linalg.norm(shuffled.map_full(x[60:])-y[60:]) > 1


def test_alignment_bad_inputs():
    with pytest.raises(ValueError):
        fit_alignment(np.ones((4, 3)), np.ones((4, 5)))
    with pytest.raises(ValueError):
        fit_alignment(np.eye(3), np.eye(4))
    with pytest.raises(ValueError):
        fit_alignment(np.eye(3), np.eye(3), rank=0)


def test_paired_layer_band():
    pairs = paired_layers(12, 24)
    assert pairs[0] == (2, 5)
    assert pairs[-1] == (9, 18)
    assert len({b for _, b in pairs}) == len(pairs)


def fixture_layers():
    weights = {0: torch.zeros((2, 2), dtype=torch.float64),
               1: torch.zeros((2, 2), dtype=torch.float64)}
    x = torch.eye(2, dtype=torch.float64)
    targets = {0: 2*x.numpy(), 1: 3*x.numpy()}
    bg = {0: np.eye(2), 1: np.eye(2)}
    calls = []

    def capture(i):
        h = x + x @ weights[0].T
        calls.append((i, h.clone()))
        if i == 0:
            return x.numpy(), h.numpy()
        return h.numpy(), (h + h @ weights[1].T).numpy()

    return weights, targets, bg, calls, capture


def test_sequential_remeasurement_and_restore():
    weights, targets, bg, calls, capture = fixture_layers()
    originals, report = apply_trajectory(weights, targets, bg, capture, lam=0, beta=1)
    assert [i for i, _ in calls] == [0, 1]
    assert not torch.equal(calls[0][1], calls[1][1])
    _, out = capture(1)
    np.testing.assert_allclose(out, targets[1], atol=1e-4)
    assert all(not row["behavior_verified"] for row in report)
    restore_trajectory(weights, originals)
    assert all(torch.count_nonzero(w) == 0 for w in weights.values())


def test_rollback_on_later_capture_failure():
    weights, targets, bg, _, capture = fixture_layers()

    def fail(i):
        if i == 1:
            assert torch.count_nonzero(weights[0]) > 0
            raise RuntimeError("capture failed")
        return capture(i)

    with pytest.raises(RuntimeError, match="capture failed"):
        apply_trajectory(weights, targets, bg, fail, lam=0, beta=1)
    assert all(torch.count_nonzero(w) == 0 for w in weights.values())
