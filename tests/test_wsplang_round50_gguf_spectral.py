"""Round 50: GGUF spectral checks (spec 0.7 §9.15).

spectral_decay, spectral_audit, assert_weyl and assert_davis_kahan now
run on GGUF models with the same maths as SafeTensors, on the tensor
decoded from its stored type (F32/F16/BF16/Q8_0/Q6_K; other stored
types fail loudly naming the type). Before this round --check rejected
all four ops on GGUF, --run raised NotImplementedError (assertions) or
returned ok having checked/written nothing (plain audit, decay), and
model= was silently ignored. Fixtures are tiny synthetic GGUFs written
with gguf-py, plus a SafeTensors reference of the same tensor.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

import wsp  # noqa: E402
from engine import wsplang  # noqa: E402

TENSOR = "blk.0.ffn_down.weight"
OTHER = "blk.0.ffn_up.weight"
QTYPES = [gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16,
          gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.Q8_0,
          gguf.GGMLQuantizationType.Q6_K]


def _fixture_W(seed=50):
    rng = np.random.default_rng(seed)
    # Structured spectrum: dominant direction + noise, so the gap is real.
    u0 = rng.standard_normal(64); u0 /= np.linalg.norm(u0)
    v0 = rng.standard_normal(256); v0 /= np.linalg.norm(v0)
    W = (2.0 * np.outer(u0, v0)
         + 0.05 * rng.standard_normal((64, 256))).astype(np.float32)
    other = (rng.standard_normal((32, 64)) * 0.05).astype(np.float32)
    return W, other, u0.astype(np.float32)


def _write_gguf(path: Path, W, other, qtype):
    w = gguf.GGUFWriter(str(path), arch="llama")
    w.add_name("round50-fixture")
    if qtype == gguf.GGMLQuantizationType.F32:
        w.add_tensor(TENSOR, W)
    elif qtype == gguf.GGMLQuantizationType.F16:
        w.add_tensor(TENSOR, W.astype(np.float16))
    elif qtype == gguf.GGMLQuantizationType.BF16:
        bf = torch.from_numpy(W).to(torch.bfloat16)
        w.add_tensor(TENSOR, bf.view(torch.uint16).numpy().astype("<u2"),
                     raw_dtype=gguf.GGMLQuantizationType.BF16)
    elif qtype == gguf.GGMLQuantizationType.Q6_K:
        raw = wsp._q6k_quant_blocks(W.reshape(-1, 256)).reshape(64, 210)
        w.add_tensor(TENSOR, raw, raw_dtype=gguf.GGMLQuantizationType.Q6_K)
    else:  # Q8_0, Q4_0: gguf-py quantizes these
        w.add_tensor(TENSOR, gguf.quantize(W, qtype), raw_dtype=qtype)
    w.add_tensor(OTHER, other)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _setup(tmp_path, qtype=gguf.GGMLQuantizationType.F16):
    W, other, u0 = _fixture_W()
    model = tmp_path / "m.gguf"
    _write_gguf(model, W, other, qtype)
    vec = tmp_path / "u.npz"
    np.savez(vec, u=u0)
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    save_file({TENSOR: torch.from_numpy(W)}, str(ref_dir / "model.safetensors"))
    return W, other, u0, model, vec, ref_dir


def _run(model, step, out_dir, dry_run=False):
    code = f"""experiment round50:
budgets:
    allow_write = true
steps:
    step {step}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert errors == [], errors
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(
        plan, prog, model_path=str(model) if model else None,
        out_dir=str(out_dir), dry_run=dry_run)[0]


def _check(step, model_arg=None):
    code = f"""experiment round50:
budgets:
    allow_write = true
steps:
    step {step}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert errors == [], errors
    return wsplang.check_feasibility(prog, steps, model_arg=model_arg)


def _read_tensor(path: Path, name: str = TENSOR) -> np.ndarray:
    reader = gguf.GGUFReader(str(path))
    t = {x.name: x for x in reader.tensors}[name]
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        u16 = np.frombuffer(t.data.tobytes(), dtype="<u2").reshape(tuple(reversed([int(d) for d in t.shape])))
        return torch.from_numpy(u16.copy()).view(torch.bfloat16).float().numpy()
    return gguf.dequantize(t.data, t.tensor_type).astype(np.float32)


@pytest.mark.parametrize("qtype", QTYPES)
def test_spectral_audit_gguf_matches_float_reference(tmp_path, qtype):
    W, other, u0, model, vec, ref_dir = _setup(tmp_path, qtype)
    step = f"spectral_audit {TENSOR} q=16 vector={vec} alpha=0.05 assert_gap=0.1 assert_davis_kahan=2.0"
    errors, _ = _check(step, model_arg=str(model))
    assert errors == [], errors
    res = _run(model, step, tmp_path / "out")
    assert res["status"] == "ok", res
    r = res["result"]
    assert r["target_format"] == "GGUF" and r["tensor_type"] == qtype.name
    # Exact reference singular values vs the op's randomized ones on the
    # decoded tensor: drift is quantisation + randomized-SVD tolerance.
    exact = np.linalg.svd(_read_tensor(model).astype(np.float64), compute_uv=False)
    assert np.allclose(r["top_singular_values"], exact[:8], atol=1e-2), r
    assert abs(r["spectral_gap_delta"] - (exact[0] - exact[1])) < 1e-2
    assert "davis_kahan_bound_sin_theta" in r
    # Same verdict on the SafeTensors reference.
    ref = _run(ref_dir, step, tmp_path / "out_ref")
    assert ref["status"] == "ok" and "tensor_type" not in ref["result"]


@pytest.mark.parametrize("qtype", QTYPES)
def test_assert_weyl_and_davis_kahan_gguf(tmp_path, qtype):
    W, other, u0, model, vec, ref_dir = _setup(tmp_path, qtype)
    for step in (f"assert_weyl {TENSOR} vector={vec} alpha=0.05 top_cols=0.25 q=5",
                 f"assert_davis_kahan {TENSOR} vector={vec} alpha=0.05 top_cols=0.25 max_angle_deg=5.0"):
        errors, _ = _check(step, model_arg=str(model))
        assert errors == [], errors
        res = _run(model, step, tmp_path / "out")
        assert res["status"] == "ok", res
        assert res["result"]["tensor_type"] == qtype.name
        ref = _run(ref_dir, step, tmp_path / "out_ref")
        assert ref["status"] == "ok", ref


def test_spectral_audit_gguf_assertion_failure_is_loud(tmp_path):
    W, other, u0, model, vec, ref_dir = _setup(tmp_path)
    res = _run(model, f"spectral_audit {TENSOR} q=8 vector={vec} assert_gap=99.0",
               tmp_path / "out")
    assert res["status"] == "error"
    assert "SPECTRAL GAP ASSERTION FAILED" in res["error"]


@pytest.mark.parametrize("qtype", QTYPES)
def test_spectral_decay_gguf_roundtrip(tmp_path, qtype):
    W, other, u0, model, vec, ref_dir = _setup(tmp_path, qtype)
    out = tmp_path / "decayed.gguf"
    step = f"spectral_decay {TENSOR} decay=0.9 out={out}"
    errors, _ = _check(step, model_arg=str(model))
    assert errors == [], errors
    res = _run(model, step, tmp_path / "out")
    assert res["status"] == "ok", res
    r = res["result"]
    assert r["written_to_disk"] is True and r["untouched_bytes_identical"] is True
    assert r["tensor_type"] == qtype.name
    assert abs(r["realised_norm_ratio"] - 0.9) < 0.01
    # Independent read-back: decayed tensor and untouched other tensor.
    W_before = _read_tensor(model)
    W_after = _read_tensor(out)
    ratio = (np.linalg.norm(W_after.astype(np.float64))
             / np.linalg.norm(W_before.astype(np.float64)))
    assert abs(ratio - 0.9) < 0.01
    assert np.array_equal(_read_tensor(out, OTHER), other)
    # Byte level: only the edited tensor's range may differ.
    reader = gguf.GGUFReader(str(model))
    t = {x.name: x for x in reader.tensors}[TENSOR]
    before, after = model.read_bytes(), out.read_bytes()
    assert len(before) == len(after)
    assert before[:t.data_offset] == after[:t.data_offset]
    assert before[t.data_offset + t.n_bytes:] == after[t.data_offset + t.n_bytes:]


def test_spectral_decay_gguf_dry_run_writes_nothing(tmp_path):
    W, other, u0, model, vec, ref_dir = _setup(tmp_path, gguf.GGMLQuantizationType.Q8_0)
    out = tmp_path / "decayed.gguf"
    res = _run(model, f"spectral_decay {TENSOR} decay=0.9 out={out}",
               tmp_path / "out", dry_run=True)
    assert res["status"] == "ok", res
    assert res["result"]["execution_state"] == "simulated"
    assert res["result"]["written_to_disk"] is False
    assert abs(res["result"]["realised_norm_ratio"] - 0.9) < 0.01
    assert not out.exists()


def test_unsupported_stored_type_fails_loudly(tmp_path):
    W, other, u0 = _fixture_W()
    model = tmp_path / "q4.gguf"
    _write_gguf(model, W, other, gguf.GGMLQuantizationType.Q4_0)
    vec = tmp_path / "u.npz"
    np.savez(vec, u=u0)
    for step in (f"spectral_audit {TENSOR} q=8",
                 f"assert_weyl {TENSOR} vector={vec}",
                 f"spectral_decay {TENSOR} decay=0.9 out={tmp_path}/o.gguf"):
        res = _run(model, step, tmp_path / "out")
        assert res["status"] == "error", res
        assert "Q4_0" in res["error"], res


def test_unknown_tensor_fails_loudly(tmp_path):
    W, other, u0, model, vec, ref_dir = _setup(tmp_path)
    res = _run(model, "spectral_audit blk.9.ffn_down.weight q=8", tmp_path / "out")
    assert res["status"] == "error"
    assert "blk.9.ffn_down.weight" in res["error"]


def test_missing_model_fails_check_and_run(tmp_path):
    W, other, u0, model, vec, ref_dir = _setup(tmp_path)
    for missing in ("missing_model.gguf", "missing_model"):
        for step in (f"spectral_audit {TENSOR} q=8 model={missing}",
                     f"assert_weyl {TENSOR} vector={vec} model={missing}",
                     f"spectral_decay {TENSOR} decay=0.9 model={missing}"):
            errors, _ = _check(step, model_arg=str(model))
            assert any(missing in e for e in errors), (step, errors)
            res = _run(model, step, tmp_path / "out")
            assert res["status"] == "error", res
            assert missing in res["error"], res
    # Missing --model GGUF file: check names it too.
    errors, _ = _check(f"spectral_audit {TENSOR} q=8",
                       model_arg=str(tmp_path / "nope.gguf"))
    assert any("nope.gguf" in e for e in errors), errors


def test_no_explicit_model_fails_check(tmp_path):
    # The explicit-model discipline of the writers is kept for the
    # spectral ops: no --model and no step model= is a check error.
    for step in (f"spectral_audit {TENSOR} q=8",
                 f"spectral_decay {TENSOR} decay=0.9"):
        errors, _ = _check(step, model_arg=None)
        assert any("requiere --model explicito" in e for e in errors), errors


def test_step_model_selects_gguf_source(tmp_path):
    # model=<file.gguf> in the step selects the GGUF backend even when
    # the run model is SafeTensors (round-47 pattern).
    W, other, u0, model, vec, ref_dir = _setup(tmp_path, gguf.GGMLQuantizationType.Q8_0)
    res = _run(ref_dir, f"spectral_audit {TENSOR} q=8 model={model}", tmp_path / "out")
    assert res["status"] == "ok", res
    assert res["result"]["target_format"] == "GGUF"
    assert res["result"]["tensor_type"] == "Q8_0"


def test_bad_decay_fails_loudly(tmp_path):
    W, other, u0, model, vec, ref_dir = _setup(tmp_path)
    for bad in ("decay=0", "decay=1.5", "decay=abc"):
        res = _run(model, f"spectral_decay {TENSOR} {bad} out={tmp_path}/o.gguf",
                   tmp_path / "out")
        assert res["status"] == "error", res


def test_vector_dim_mismatch_fails_loudly(tmp_path):
    W, other, u0, model, vec, ref_dir = _setup(tmp_path)
    bad_vec = tmp_path / "bad.npz"
    np.savez(bad_vec, u=np.ones(17, dtype=np.float32))
    res = _run(model, f"assert_weyl {TENSOR} vector={bad_vec}", tmp_path / "out")
    assert res["status"] == "error"
    assert "17" in res["error"] and "64" in res["error"]
