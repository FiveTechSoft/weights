"""Round 47: GGUF direction edit via project_out/project_in (spec 0.7 §9.12).

The op copies the GGUF byte for byte and rewrites only the named
tensor's byte range in its stored type (F32/F16/BF16/Q8_0/Q6_K),
measuring the realised edit by read-back. Other stored types fail
loudly. Fixtures are tiny synthetic GGUFs written with gguf-py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

import wsp  # noqa: E402
from engine import wsplang  # noqa: E402

TENSOR = "blk.0.ffn_down.weight"
OTHER = "blk.0.ffn_up.weight"


def _write_gguf(path: Path, qtype: gguf.GGMLQuantizationType, seed: int = 47):
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((64, 256)) * 0.05).astype(np.float32)
    other = (rng.standard_normal((32, 64)) * 0.05).astype(np.float32)
    w = gguf.GGUFWriter(str(path), arch="llama")
    w.add_name("round47-fixture")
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
    u = rng.standard_normal(64).astype(np.float32)
    vec = path.with_suffix(".u.npz")
    np.savez(vec, u=u)
    return W, other, u / np.linalg.norm(u), vec


def _run(model: Path, vec: Path, out: Path, op: str = "project_out",
         extra: str = "alpha=1.0 top_cols=1.0 top_rows=0", dry_run: bool = False,
         tensor: str = TENSOR, model_arg: bool = True):
    code = f"""experiment round47:
budgets:
    allow_write = true
steps:
    step {op} {tensor} vector={vec} {extra} out={out}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert errors == []
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v2(
        plan, prog, model_path=str(model) if model_arg else None, dry_run=dry_run)[0]


def _check(code: str, model_arg: str | None = None):
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert errors == []
    return wsplang.check_feasibility(prog, steps, model_arg=model_arg)


def _read_tensor(path: Path, name: str = TENSOR) -> np.ndarray:
    reader = gguf.GGUFReader(str(path))
    t = {x.name: x for x in reader.tensors}[name]
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        u16 = np.frombuffer(t.data.tobytes(), dtype="<u2").reshape(64, 256)
        return torch.from_numpy(u16.copy()).view(torch.bfloat16).float().numpy()
    return gguf.dequantize(t.data, t.tensor_type).astype(np.float32)


@pytest.mark.parametrize("qtype", [gguf.GGMLQuantizationType.F32,
                                   gguf.GGMLQuantizationType.F16,
                                   gguf.GGMLQuantizationType.BF16])
def test_unquantised_roundtrip_and_untouched_bytes(tmp_path, qtype):
    model = tmp_path / "m.gguf"
    W, other, u, vec = _write_gguf(model, qtype)
    out = tmp_path / "out.gguf"
    res = _run(model, vec, out)
    assert res["status"] == "ok", res
    r = res["result"]
    assert r["tensor_type"] == qtype.name and r["written_to_disk"] is True
    assert r["untouched_bytes_identical"] is True
    # Full projection: directional component removed up to storage error.
    assert r["directional_energy_after"] < 0.01 * r["directional_energy_before"]
    assert r["realised_delta_cosine"] > 0.999
    # Independent read-back agrees with the reported realised edit.
    W2 = _read_tensor(out)
    assert abs(np.linalg.norm(u @ W2) - r["directional_energy_after"]) < 1e-5
    assert np.array_equal(_read_tensor(out, OTHER), other)
    # Byte level: only the edited tensor's range may differ.
    reader = gguf.GGUFReader(str(model))
    t = {x.name: x for x in reader.tensors}[TENSOR]
    before, after = model.read_bytes(), out.read_bytes()
    assert len(before) == len(after)
    assert before[:t.data_offset] == after[:t.data_offset]
    assert before[t.data_offset + t.n_bytes:] == after[t.data_offset + t.n_bytes:]


@pytest.mark.parametrize("qtype", [gguf.GGMLQuantizationType.Q8_0,
                                   gguf.GGMLQuantizationType.Q6_K])
def test_quantised_realised_error_is_measured(tmp_path, qtype):
    model = tmp_path / "m.gguf"
    _, _, u, vec = _write_gguf(model, qtype)
    out = tmp_path / "out.gguf"
    res = _run(model, vec, out)
    assert res["status"] == "ok", res
    r = res["result"]
    assert r["tensor_type"] == qtype.name
    # Quantisation error is real but small, and reported, not hidden.
    assert 0.0 < r["realised_rel_error"] < 0.2
    assert r["realised_delta_cosine"] > 0.99
    assert 0.9 < r["realised_delta_norm_ratio"] < 1.1
    assert r["realised_max_abs_entry_error"] > 0.0
    assert r["component_residual_ratio"] < 0.05
    assert r["untouched_bytes_identical"] is True


def test_project_in_reinforces_component(tmp_path):
    model = tmp_path / "m.gguf"
    _, _, _, vec = _write_gguf(model, gguf.GGMLQuantizationType.F32)
    res = _run(model, vec, tmp_path / "out.gguf", op="project_in",
               extra="alpha=0.5 top_cols=1.0 top_rows=0")
    r = res["result"]
    assert res["status"] == "ok"
    assert r["directional_energy_after"] == pytest.approx(
        1.5 * r["directional_energy_before"], rel=1e-5)


def test_step_model_arg_selects_gguf(tmp_path):
    model = tmp_path / "m.gguf"
    _, _, _, vec = _write_gguf(model, gguf.GGMLQuantizationType.F32)
    out = tmp_path / "out.gguf"
    code = f"""experiment round47:
budgets:
    allow_write = true
steps:
    step project_out {TENSOR} model={model} vector={vec} alpha=1.0 top_cols=1.0 top_rows=0 out={out}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert errors == []
    assert _check(code)[0] == []
    res = wsplang.execute_plan_v2(wsplang.plan_run(prog, steps), prog)[0]
    assert res["status"] == "ok" and out.is_file()


def test_unknown_tensor_fails_loudly(tmp_path):
    model = tmp_path / "m.gguf"
    _, _, _, vec = _write_gguf(model, gguf.GGMLQuantizationType.F32)
    out = tmp_path / "out.gguf"
    res = _run(model, vec, out, tensor="blk.9.ffn_down.weight")
    assert res["status"] == "error" and "blk.9.ffn_down.weight" in res["error"]
    assert not out.exists()


def test_direction_shape_mismatch_fails_loudly(tmp_path):
    model = tmp_path / "m.gguf"
    _write_gguf(model, gguf.GGMLQuantizationType.F32)
    vec = tmp_path / "short.npz"
    np.savez(vec, u=np.ones(32, dtype=np.float32))
    out = tmp_path / "out.gguf"
    res = _run(model, vec, out)
    assert res["status"] == "error" and "32 entries" in res["error"]
    assert not out.exists()


def test_unsupported_quantised_type_fails_loudly(tmp_path):
    model = tmp_path / "m.gguf"
    _, _, _, vec = _write_gguf(model, gguf.GGMLQuantizationType.Q4_0)
    out = tmp_path / "out.gguf"
    res = _run(model, vec, out)
    assert res["status"] == "error" and "Q4_0" in res["error"]
    assert not out.exists()


def test_missing_model_and_vector_fail_check_and_run(tmp_path):
    model = tmp_path / "m.gguf"
    _, _, _, vec = _write_gguf(model, gguf.GGMLQuantizationType.F32)
    out = tmp_path / "out.gguf"
    for missing in (tmp_path / "nope.gguf", tmp_path / "nope"):
        code = f"""experiment round47:
steps:
    step project_out {TENSOR} model={missing} vector={vec} alpha=1.0 out={out}
"""
        errors, _ = _check(code)
        assert any(str(missing) in e for e in errors), errors
        res = _run(missing, vec, out)
        assert res["status"] == "error" and str(missing) in res["error"]
    for missing_vec in (tmp_path / "nope.npz", tmp_path / "nopevec"):
        code = f"""experiment round47:
steps:
    step project_out {TENSOR} model={model} vector={missing_vec} alpha=1.0 out={out}
"""
        errors, _ = _check(code)
        assert any(str(missing_vec) in e for e in errors), errors
        res = _run(model, missing_vec, out)
        assert res["status"] == "error" and str(missing_vec) in res["error"]


def test_check_requires_explicit_model_and_accepts_gguf(tmp_path):
    model = tmp_path / "m.gguf"
    _, _, _, vec = _write_gguf(model, gguf.GGMLQuantizationType.F32)
    code = f"""experiment round47:
steps:
    step project_out {TENSOR} vector={vec} alpha=1.0 out={tmp_path / 'out.gguf'}
"""
    errors, _ = _check(code)
    assert any("project_out" in e for e in errors)
    errors, _ = _check(code, model_arg=str(model))
    assert errors == []


@pytest.mark.parametrize("extra", ["alpha=0", "alpha=2.0", "alpha=abc",
                                   "alpha=1.0 top_cols=0", "alpha=1.0 top_cols=1.5",
                                   "alpha=1.0 top_rows=-1",
                                   "alpha=1.0 selection=efficiency"])
def test_bad_args_fail_loudly(tmp_path, extra):
    model = tmp_path / "m.gguf"
    _, _, _, vec = _write_gguf(model, gguf.GGMLQuantizationType.F32)
    out = tmp_path / "out.gguf"
    res = _run(model, vec, out, extra=extra)
    assert res["status"] == "error", res
    assert not out.exists()


def test_dry_run_simulates_with_realised_metrics(tmp_path):
    model = tmp_path / "m.gguf"
    _, _, _, vec = _write_gguf(model, gguf.GGMLQuantizationType.Q8_0)
    out = tmp_path / "out.gguf"
    res = _run(model, vec, out, dry_run=True)
    r = res["result"]
    assert res["status"] == "ok" and r["execution_state"] == "simulated"
    assert r["written_to_disk"] is False and not out.exists()
    assert r["realised_delta_cosine"] > 0.99  # predicted with the real encoder


def test_never_overwrites_input_or_existing_out(tmp_path):
    model = tmp_path / "m.gguf"
    _, _, _, vec = _write_gguf(model, gguf.GGMLQuantizationType.F32)
    before = model.read_bytes()
    res = _run(model, vec, model)
    assert res["status"] == "error" and model.read_bytes() == before
    out = tmp_path / "out.gguf"
    assert _run(model, vec, out)["status"] == "ok"
    res = _run(model, vec, out)
    assert res["status"] == "error"  # existing out= is never overwritten
