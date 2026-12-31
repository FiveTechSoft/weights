import numpy as np
import pytest

from engine.fit_tensor_closed_form import (
    constant_same_norm, fit_closed_form, placebo_same_norm,
    run_fit_tensor_closed_form)


def test_recovers_teacher_weights():
    rng = np.random.default_rng(0)
    w_true = rng.standard_normal((6, 20))
    x = rng.standard_normal((400, 20))
    y = x @ w_true.T
    w, info = fit_closed_form(np.zeros((6, 20)), x, y, lam=1e-6)
    assert np.abs(w - w_true).max() < 1e-3
    assert info["residual_after"] < info["residual_before"]


def test_ridge_toward_base_not_zero():
    rng = np.random.default_rng(1)
    w0 = rng.standard_normal((4, 10))
    x = rng.standard_normal((50, 10))
    y = x @ w0.T  # objetivo = base: no debe moverse
    w, info = fit_closed_form(w0, x, y, lam=1.0)
    assert info["delta_frobenius"] < 1e-8


def test_placebo_and_constant_same_norm():
    rng = np.random.default_rng(2)
    w0 = rng.standard_normal((5, 12))
    for fn in (placebo_same_norm, constant_same_norm):
        w = fn(w0, 3.25) if fn is constant_same_norm else fn(w0, 3.25, 42)
        assert abs(np.linalg.norm(w - w0) - 3.25) < 1e-5


def test_shape_validation():
    with pytest.raises(ValueError):
        fit_closed_form(np.zeros((3, 4)), np.zeros((5, 6)), np.zeros((5, 3)), 1.0)
    with pytest.raises(ValueError):
        fit_closed_form(np.zeros((3, 4)), np.zeros((5, 4)), np.zeros((5, 3)), 0.0)


def test_file_level_only_declared_tensors_change(tmp_path):
    from safetensors.numpy import load_file, save_file
    rng = np.random.default_rng(3)
    weights = {"enc.conv.weight": rng.standard_normal((4, 3, 3, 3)).astype(np.float32),
               "dec.conv.weight": rng.standard_normal((3, 4, 3, 3)).astype(np.float32)}
    save_file(weights, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    x = rng.standard_normal((300, 27))
    y = x @ rng.standard_normal((27, 4))
    np.savez(tmp_path / "acts.npz", **{"enc.conv.weight::x": x, "enc.conv.weight::y": y})
    man = run_fit_tensor_closed_form(tmp_path / "model.safetensors",
                                     "enc.conv.weight", tmp_path / "acts.npz",
                                     tmp_path / "out", lam=1.0)
    edited = load_file(str(tmp_path / "out" / "model.safetensors"))
    placebo = load_file(str(tmp_path / "out" / "placebo.safetensors"))
    assert np.array_equal(edited["dec.conv.weight"], weights["dec.conv.weight"])
    assert not np.array_equal(edited["enc.conv.weight"], weights["enc.conv.weight"])
    d_real = np.linalg.norm(edited["enc.conv.weight"] - weights["enc.conv.weight"])
    d_plac = np.linalg.norm(placebo["enc.conv.weight"] - weights["enc.conv.weight"])
    assert abs(d_real - d_plac) < 1e-3 * max(1.0, d_real)
    assert man["bytes_edited_fp16"] == 4 * 27 * 2
