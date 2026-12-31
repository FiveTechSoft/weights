import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from engine.fit_tensor_closed_form import fit_tensor_slice
from engine.live_weight_serving import LiveWeights, edit_slice_chunked


def test_fit_closed_form_beats_placebo():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (500, 12))
    A = rng.normal(0, 0.5, (4, 12))
    W0 = np.eye(4, 12)
    R = X @ A.T - X @ W0.T
    W, Wp, man = fit_tensor_slice(W0, X, R, lam=1.0, seed=1)
    mse = lambda M: float(np.mean((X @ M.T - X @ A.T) ** 2))
    assert mse(W) < 0.05 * mse(W0)
    assert mse(Wp) > mse(W0)
    assert abs(man["delta_frobenius"] - man["placebo_frobenius"]) < 1e-9


def test_chunked_edit_only_slice(tmp_path):
    path = str(tmp_path / "t.bin")
    shape = (100, 50)
    a = np.arange(5000, dtype=np.float32).reshape(shape)
    a.tofile(path)
    edit_slice_chunked(path, shape, 10, 20, lambda b, r: 1.0, chunk_rows=3)
    b = np.fromfile(path, dtype=np.float32).reshape(shape)
    assert np.array_equal(b[:10], a[:10])
    assert np.array_equal(b[20:], a[20:])
    assert np.array_equal(b[10:20], a[10:20] + 1.0)


def test_live_swap_no_mix_and_rollback():
    live = LiveWeights(np.ones(8))
    sha0 = live.version_sha(0)
    v, y = live.request(np.ones(8))
    assert (v, y) == (0, 8.0)
    live.swap(np.ones(8) * 2)
    v, y = live.request(np.ones(8))
    assert (v, y) == (1, 16.0)
    live.rollback(0)
    assert live.version_sha(0) == sha0
    assert live.request(np.ones(8)) == (0, 8.0)
