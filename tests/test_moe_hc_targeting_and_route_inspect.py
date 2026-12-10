"""Tests for WSP-Lang 1.1 MoE/PLE/HC targeting and `step route_inspect`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from engine import nullspace_write as nsw
from engine import route_inspect as ri
from engine import wsplang


def _mk_linear(in_f: int, out_f: int) -> torch.nn.Linear:
    return torch.nn.Linear(in_f, out_f, bias=False)


def _write_bf16_tensor(w: gguf.GGUFWriter, name: str, arr_f32: np.ndarray) -> None:
    bf_u16 = torch.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float32)).to(torch.bfloat16).view(torch.uint16).numpy()
    raw = bf_u16.astype("<u2", copy=False)
    w.add_tensor(name, raw, raw_shape=arr_f32.shape, raw_dtype=gguf.GGMLQuantizationType.BF16)


def _write_q8_0_tensor(w: gguf.GGUFWriter, name: str, arr_f32: np.ndarray) -> None:
    q = gguf.quantize(np.ascontiguousarray(arr_f32, dtype=np.float32), gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)


def _make_synthetic_hybrid_gguf_shards(dst_dir: Path) -> tuple[Path, Path]:
    """Create a 2-shard synthetic Qwen4-like hybrid GGUF (DeltaNet + FullAttn + MoE + ShExp + PLE + 4-stream HC)."""
    d = 32
    n_experts = 8
    n_streams = 4
    rng = np.random.default_rng(42)

    s1 = dst_dir / "hybrid-00001-of-00002.gguf"
    w1 = gguf.GGUFWriter(str(s1), "qwen4")
    w1.add_uint32("qwen4.embedding_length", d)
    # Layer 0: Gated DeltaNet + MoE + ShExp + 4-stream HC
    router0 = rng.standard_normal((n_experts, d)).astype(np.float32)
    router0[0] *= 3.0  # deliberate high-norm outlier
    w1.add_tensor("blk.0.ffn_gate_inp.weight", router0)
    w1.add_tensor("blk.0.ffn_gate_inp_shexp.weight", np.ones((d,), dtype=np.float32) * 0.5)
    _write_q8_0_tensor(w1, "blk.0.ffn_down_shexp.weight", rng.standard_normal((d, 32)).astype(np.float32))
    w1.add_tensor("blk.0.ssm_a", np.ones((4,), dtype=np.float32))
    hc0 = np.concatenate([np.full(d, 0.5), np.full(d, 1.0), np.full(d, 1.5), np.full(d, 2.0)]).astype(np.float32)
    w1.add_tensor("blk.0.hc_attn_norm.weight", hc0)
    w1.add_tensor("blk.0.hc_ffn_norm.weight", hc0 * 0.5)
    w1.write_header_to_file()
    w1.write_kv_data_to_file()
    w1.write_tensors_to_file()
    w1.close()

    s2 = dst_dir / "hybrid-00002-of-00002.gguf"
    w2 = gguf.GGUFWriter(str(s2), "qwen4")
    w2.add_uint32("qwen4.embedding_length", d)
    # Layer 1: DeltaNet + MoE + ShExp + PLE (BF16) + 4-stream HC
    w2.add_tensor("blk.1.ffn_gate_inp.weight", rng.standard_normal((n_experts, d)).astype(np.float32))
    w2.add_tensor("blk.1.ffn_gate_inp_shexp.weight", np.ones((d,), dtype=np.float32) * 0.8)
    _write_q8_0_tensor(w2, "blk.1.ffn_down_shexp.weight", rng.standard_normal((d, 32)).astype(np.float32))
    w2.add_tensor("blk.1.ssm_a", np.ones((4,), dtype=np.float32))
    _write_bf16_tensor(w2, "blk.1.ple_value.weight", rng.standard_normal((d, d)).astype(np.float32))
    w2.add_tensor("blk.1.hc_ffn_norm.weight", np.ones((n_streams * d,), dtype=np.float32))
    # Layer 3: Full Attention + QSA Indexer (BF16) + MoE + ShExp
    w2.add_tensor("blk.3.attn_q.weight", rng.standard_normal((d, d)).astype(np.float32))
    w2.add_tensor("blk.3.ffn_gate_inp.weight", rng.standard_normal((n_experts, d)).astype(np.float32))
    _write_q8_0_tensor(w2, "blk.3.ffn_down_shexp.weight", rng.standard_normal((d, 32)).astype(np.float32))
    _write_bf16_tensor(w2, "blk.3.indexer.q_proj.weight", rng.standard_normal((16, d)).astype(np.float32))
    _write_bf16_tensor(w2, "blk.3.indexer.k_proj.weight", rng.standard_normal((8, d)).astype(np.float32))
    w2.add_tensor("output_hc_norm.weight", hc0)
    w2.write_header_to_file()
    w2.write_kv_data_to_file()
    w2.write_tensors_to_file()
    w2.close()
    return s1, s2


def test_resolve_target_module_aliases_and_errors():
    dense_layer = SimpleNamespace(mlp=SimpleNamespace(down_proj=_mk_linear(16, 8)))
    sub, path = nsw.resolve_target_module(dense_layer, "mlp.down_proj")
    assert path == "mlp.down_proj"
    assert sub.weight.shape == (8, 16)

    moe_layer = SimpleNamespace(
        mlp=SimpleNamespace(shared_expert=SimpleNamespace(down_proj=_mk_linear(16, 8))),
        ple_value=_mk_linear(8, 8),
        hc_ffn_up=_mk_linear(32, 8),
        hc_attn_up=_mk_linear(32, 8),
    )
    sub, path = nsw.resolve_target_module(moe_layer, "shexp")
    assert path == "mlp.shared_expert.down_proj"
    assert sub.weight.shape == (8, 16)

    sub, path = nsw.resolve_target_module(moe_layer, "ple_value")
    assert path == "ple_value"

    sub, path = nsw.resolve_target_module(moe_layer, "hc_ffn")
    assert path == "hc_ffn_up"

    sub, path = nsw.resolve_target_module(moe_layer, "hc_attn")
    assert path == "hc_attn_up"

    # Explicit dotted path
    sub, path = nsw.resolve_target_module(moe_layer, "mlp.shared_expert.down_proj")
    assert path == "mlp.shared_expert.down_proj"

    # Missing target raises clear ValueError
    with pytest.raises(ValueError, match="not found"):
        nsw.resolve_target_module(dense_layer, "shexp")

    # 1D weight rejected
    bad_layer = SimpleNamespace(ple_value=SimpleNamespace(weight=torch.ones(8)))
    with pytest.raises(ValueError, match="non-2D"):
        nsw.resolve_target_module(bad_layer, "ple_value")


def test_gguf_tensor_name_for_target():
    assert nsw.gguf_tensor_name_for_target(5, "mlp.down_proj") == "blk.5.ffn_down.weight"
    assert nsw.gguf_tensor_name_for_target(5, "shexp") == "blk.5.ffn_down_shexp.weight"
    assert nsw.gguf_tensor_name_for_target(1, "ple_value") == "blk.1.ple_value.weight"
    assert nsw.gguf_tensor_name_for_target(2, "hc_ffn") == "blk.2.hc_ffn_up.weight"
    assert nsw.gguf_tensor_name_for_target(2, "hc_attn") == "blk.2.hc_attn_up.weight"
    assert nsw.gguf_tensor_name_for_target(4, "mlp.shared_expert.down_proj") == "blk.4.ffn_down_shexp.weight"


def test_reversible_knowledge_delta_on_shexp_and_ple_value(tmp_path: Path):
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    w_shexp = torch.randn(8, 16, dtype=torch.float32)
    w_ple = torch.randn(8, 8, dtype=torch.float32)
    w_other = torch.randn(8, 8, dtype=torch.float32)
    save_file(
        {
            "model.layers.0.mlp.shared_expert.down_proj.weight": w_shexp,
            "model.layers.1.ple_value.weight": w_ple,
            "model.layers.0.untouched.weight": w_other,
        },
        str(base_dir / "model.safetensors"),
    )

    delta_dir = tmp_path / "delta_bundle"
    delta_dir.mkdir()
    R0 = torch.randn(8, 2, dtype=torch.float32) * 0.1
    X0 = torch.randn(2, 16, dtype=torch.float32) * 0.1
    R1 = torch.randn(8, 2, dtype=torch.float32) * 0.1
    X1 = torch.randn(2, 8, dtype=torch.float32) * 0.1
    sf_p = delta_dir / "knowledge_deltas.safetensors"
    save_file({"b0.l0.R": R0, "b0.l0.X": X0, "b0.l1.R": R1, "b0.l1.X": X1}, str(sf_p))
    sha = hashlib.sha256(sf_p.read_bytes()).hexdigest()
    manifest = {
        "version": "1.1",
        "tensor_prefix": "model.layers",
        "target_module": "shexp",
        "target_subpaths": {"0": "mlp.shared_expert.down_proj", "1": "ple_value"},
        "layers": [0, 1],
        "deltas_file": sf_p.name,
        "deltas_sha256": sha,
        "batches": [{"batch_id": "b0", "fact_ids": ["f0"], "rank": 2}],
    }
    (delta_dir / "knowledge_deltas.json").write_text(json.dumps(manifest), encoding="utf-8")

    applied_dir = tmp_path / "applied"
    rep_add = nsw.apply_knowledge_delta(base_dir, delta_dir, applied_dir)
    assert rep_add["layers_modified"] == 2
    t_add = load_file(str(applied_dir / "model.safetensors"))
    assert torch.allclose(t_add["model.layers.0.mlp.shared_expert.down_proj.weight"], w_shexp + R0 @ X0, atol=1e-5)
    assert torch.allclose(t_add["model.layers.1.ple_value.weight"], w_ple + R1 @ X1, atol=1e-5)
    assert torch.equal(t_add["model.layers.0.untouched.weight"], w_other)

    reverted_dir = tmp_path / "reverted"
    rep_sub = nsw.uncompile_knowledge(applied_dir, delta_dir, reverted_dir)
    assert rep_sub["layers_modified"] == 2
    t_rev = load_file(str(reverted_dir / "model.safetensors"))
    assert torch.allclose(t_rev["model.layers.0.mlp.shared_expert.down_proj.weight"], w_shexp, atol=1e-5)
    assert torch.allclose(t_rev["model.layers.1.ple_value.weight"], w_ple, atol=1e-5)


def test_route_inspect_multishard_gguf_and_wsplang_e2e(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    s1, _s2 = _make_synthetic_hybrid_gguf_shards(model_dir)

    rep = ri.inspect_routing(s1)
    assert rep["format"] == "gguf"
    assert rep["shards"] == 2
    assert rep["hidden_size"] == 32
    assert rep["topology"]["gated_deltanet_layers"] == [0, 1]
    assert rep["topology"]["full_attention_layers"] == [3]
    assert rep["topology"]["ple_layers"] == [1]
    assert rep["topology"]["indexer_layers"] == [3]
    assert rep["summary"]["hc_n_streams"] == 4
    assert rep["routers"]["0"]["n_experts"] == 8
    assert 0 in rep["routers"]["0"]["high_norm_outliers"]
    assert rep["hyper_connections"]["0"]["hc_attn_norm.weight"]["dominant_stream"] == 3
    assert rep["hyper_connections"]["0"]["hc_attn_norm.weight"]["stream_imbalance_ratio"] == pytest.approx(4.0, rel=1e-3)
    assert rep["ple"]["1"]["dtype"] == "BF16"
    assert "indexer.q_proj.weight" in rep["indexer"]["3"]
    rec_targets = [r["target_module"] for r in rep["recommended_compile_targets"]]
    assert rec_targets == ["ple_value", "shexp"]

    md = ri.render_route_inspect_markdown(rep)
    assert "Route & Control-Plane Inspection" in md
    assert "target_module=ple_value" in md

    # E2E via WSP-Lang program
    reports_dir = tmp_path / "reports"
    out_json = reports_dir / "route_report.json"
    prog = f"""
experiment test_route_inspect:
    model: synthetic_hybrid
    objective: inspect_routing

steps:
    step route_inspect model={s1} layers=0,1 out={out_json}
"""
    res = wsplang.run_program_text(prog, mode="run")
    assert res["steps"][0]["status"] == "ok"
    assert out_json.is_file()
    assert out_json.with_suffix(".md").is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["inspected_layers"] == [0, 1]
    assert "3" not in loaded["routers"]


def test_route_inspect_safetensors(tmp_path: Path):
    sf_dir = tmp_path / "sf_moe"
    sf_dir.mkdir()
    (sf_dir / "config.json").write_text(json.dumps({"hidden_size": 16}), encoding="utf-8")
    save_file(
        {
            "model.layers.0.mlp.gate.weight": torch.randn(4, 16),
            "model.layers.0.mlp.shared_expert_gate.weight": torch.ones(16),
            "model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn(16, 8),
            "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16),
            "model.layers.0.hc_ffn_norm.weight": torch.ones(32),
            "model.layers.0.ple_value.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        },
        str(sf_dir / "model.safetensors"),
    )
    rep = ri.inspect_routing(sf_dir)
    assert rep["format"] == "safetensors"
    assert rep["summary"]["hc_n_streams"] == 2
    assert rep["routers"]["0"]["n_experts"] == 4
    assert rep["ple"]["0"]["frobenius_norm"] > 0.0
    assert [r["target_module"] for r in rep["recommended_compile_targets"]] == ["ple_value", "shexp"]
