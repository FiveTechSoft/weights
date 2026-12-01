import numpy as np
import pytest

from engine.imprint_alignment import fit_alignment
from engine.reference_geometry import fit_reference


def distances(a, b):
    return np.linalg.norm(a[:, None, :]-b[None, :, :], axis=2)


def test_reference_and_unseen_alignment():
    rng = np.random.default_rng(42)
    latent = rng.normal(size=(64, 3))
    anchors, novel = latent[:48], latent[48:]
    reference = fit_reference(distances(anchors, anchors))
    assert reference.diagnostics["rank"] == 3
    assert reference.diagnostics["relative_gram_error"] < 1e-12
    np.testing.assert_allclose(reference.project(distances(anchors, anchors)),
                               reference.coordinates, atol=1e-10)
    q = np.linalg.qr(rng.normal(size=(11, 3)))[0].T
    states = 2.5*latent @ q+1.3
    mapping = fit_alignment(reference.coordinates, states[:48], alpha=0)
    heldout = reference.project(distances(novel, anchors))
    np.testing.assert_allclose(mapping.map_full(heldout), states[48:], atol=1e-10)
    shuffled = fit_alignment(reference.coordinates, states[rng.permutation(48)], alpha=0)
    assert np.linalg.norm(shuffled.map_full(heldout)-states[48:]) > 1
    assert not reference.diagnostics["behavior_verified"]


def test_non_euclidean_and_rank_cap():
    ref = fit_reference([[0, 1, 3], [1, 0, 1], [3, 1, 0]])
    assert ref.diagnostics["negative_spectral_fraction"] > .05
    assert ref.diagnostics["relative_gram_error"] > .05
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    reduced = fit_reference(distances(xy, xy), rank=1)
    assert reduced.diagnostics["rank"] == 1
    assert reduced.diagnostics["positive_rank"] == 2
    assert reduced.diagnostics["relative_gram_error"] > .5


@pytest.mark.parametrize("d", [[[0, 1], [2, 0]], [[0, -1], [-1, 0]],
                              [[1, 0], [0, 1]], [[0, 0], [0, 0]],
                              [[0, float("nan")], [float("nan"), 0]]])
def test_bad_reference(d):
    with pytest.raises(ValueError):
        fit_reference(d)


def test_bad_projection():
    ref = fit_reference([[0, 1], [1, 0]])
    for d in ([[1]], [[-1, 0]], [[1, float("inf")]]):
        with pytest.raises(ValueError):
            ref.project(d)
