"""Unit tests for WSP-Lang 1.1 multi-shard GGUF arch_diff and mixed-precision merge_deltas_gguf."""
from __future__ import annotations

import json
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from engine import arch_diff, nullspace_write, wsplang


def _write_mini_gguf(path: Path, arch: str, tensors: list[tuple[str, np.ndarray, gguf.GGMLQuantizationType]]) -> None:
    w = gguf.GGUFWriter(str(path), arch=arch)
    w.add_name(f"mini-{arch}")
    w.add_block_count(2)
    for name, arr, qtype in tensors:
        if qtype == gguf.GGMLQuantizationType.BF16:
            bf = torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)
            raw = bf.view(torch.uint16).numpy().astype("<u2")
            w.add_tensor(name, raw, raw_dtype=gguf.GGMLQuantizationType.BF16)
        elif qtype == gguf.GGMLQuantizationType.Q8_0:
            q = gguf.quantize(arr.astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        elif qtype == gguf.GGMLQuantizationType.F16:
            w.add_tensor(name, arr.astype(np.float16))
        else:
            w.add_tensor(name, arr.astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_arch_diff_multishard_gguf_and_module_detection(tmp_path: Path):
    rng = np.random.default_rng(0)
    a_gguf = tmp_path / "qwen35_base.gguf"
    _write_mini_gguf(
        a_gguf,
        "qwen35",
        [
            ("blk.0.attn_norm.weight", rng.standard_normal(64), gguf.GGMLQuantizationType.F32),
            ("blk.0.ffn_down.weight", rng.standard_normal((64, 128)), gguf.GGMLQuantizationType.F16),
        ],
    )

    b_s1 = tmp_path / "qwen4-00001-of-00002.gguf"
    b_s2 = tmp_path / "qwen4-00002-of-00002.gguf"
    _write_mini_gguf(
        b_s1,
        "qwen4moe",
        [
            ("blk.0.hc_attn_norm.weight", rng.standard_normal(256), gguf.GGMLQuantizationType.F32),
            ("blk.0.ffn_down_exps.weight", rng.standard_normal((64, 64)), gguf.GGMLQuantizationType.F16),
            ("blk.0.ffn_down_shexp.weight", rng.standard_normal((64, 64)), gguf.GGMLQuantizationType.F16),
            ("blk.1.ple_value.weight", rng.standard_normal((64, 64)), gguf.GGMLQuantizationType.BF16),
            ("blk.3.indexer.q_proj.weight", rng.standard_normal((64, 32)), gguf.GGMLQuantizationType.BF16),
            ("blk.40.nextn.eh_proj.weight", rng.standard_normal((64, 64)), gguf.GGMLQuantizationType.F16),
        ],
    )
    _write_mini_gguf(
        b_s2,
        "qwen4moe",
        [
            ("per_layer_token_embd.weight", rng.standard_normal((16, 128)), gguf.GGMLQuantizationType.F16),
        ],
    )

    # Passing shard 1 automatically discovers shard 2
    shards = arch_diff.resolve_gguf_shards(b_s1)
    assert len(shards) == 2

    rep = arch_diff.diff_architectures(a_gguf, b_s1)
    assert rep["model_b"]["n_shards"] == 2
    assert rep["summary"]["only_in_b_count"] == 7
    assert rep["summary"]["only_in_a_count"] == 2
    added = set(rep["summary"]["modules_added_in_b"])
    assert {"moe_experts", "shared_expert", "ple_ngram_memory", "hyper_connections", "qsa_indexer", "mtp_head"} <= added
    md = arch_diff.render_markdown(rep)
    assert "per_layer_token_embd.weight" in md


def test_merge_deltas_gguf_mixed_precision_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(42)
    base = tmp_path / "mixed_base.gguf"
    _write_mini_gguf(
        base,
        "qwen4moe",
        [
            ("blk.0.ffn_gate_inp.weight", rng.standard_normal((32, 64)) * 0.1, gguf.GGMLQuantizationType.F32),
            ("blk.0.ffn_down_shexp.weight", rng.standard_normal((32, 64)) * 0.1, gguf.GGMLQuantizationType.F16),
            ("blk.1.ple_value.weight", rng.standard_normal((32, 64)) * 0.1, gguf.GGMLQuantizationType.BF16),
            ("blk.0.ssm_beta_alpha.weight", rng.standard_normal((32, 64)) * 0.1, gguf.GGMLQuantizationType.Q8_0),
        ],
    )

    deltas = {
        "blk.0.ffn_gate_inp.weight": torch.full((32, 64), 0.05, dtype=torch.float32),
        "blk.0.ffn_down_shexp.weight": torch.full((32, 64), -0.04, dtype=torch.float32),
        "blk.1.ple_value.weight": torch.full((32, 64), 0.08, dtype=torch.float32),
        "blk.0.ssm_beta_alpha.weight": torch.full((32, 64), 0.06, dtype=torch.float32),
    }
    dst = tmp_path / "mixed_edited.gguf"
    stats = nullspace_write.merge_deltas_gguf(base, deltas, dst)

    assert dst.is_file()
    assert stats["blk.0.ffn_gate_inp.weight"]["dtype"] == "F32"
    assert stats["blk.0.ffn_gate_inp.weight"]["rel_err_written_vs_dW"] < 1e-6
    assert stats["blk.0.ffn_down_shexp.weight"]["dtype"] == "F16"
    assert stats["blk.0.ffn_down_shexp.weight"]["cos_written_dW"] > 0.9999
    assert stats["blk.1.ple_value.weight"]["dtype"] == "BF16"
    assert stats["blk.1.ple_value.weight"]["cos_written_dW"] > 0.999
    assert stats["blk.0.ssm_beta_alpha.weight"]["dtype"] == "Q8_0"
    assert stats["blk.0.ssm_beta_alpha.weight"]["cos_written_dW"] > 0.999

    # Fail-closed on overwrite
    with pytest.raises(FileExistsError):
        nullspace_write.merge_deltas_gguf(base, deltas, dst)


def test_wsplang_step_arch_diff_e2e(tmp_path: Path):
    assert "arch_diff" in wsplang.CORE_OPS
    assert "arch_diff" in wsplang.READ_ONLY_OPS
    assert wsplang.op_tier("arch_diff") == "core"

    rng = np.random.default_rng(7)
    a_p = tmp_path / "models" / "a.gguf"
    b_p = tmp_path / "models" / "b.gguf"
    a_p.parent.mkdir(parents=True, exist_ok=True)
    _write_mini_gguf(a_p, "llama", [("blk.0.ffn_down.weight", rng.standard_normal((16, 32)), gguf.GGMLQuantizationType.F32)])
    _write_mini_gguf(b_p, "qwen4moe", [("blk.1.ple_value.weight", rng.standard_normal((16, 32)), gguf.GGMLQuantizationType.BF16)])
    out_json = tmp_path / "reports" / "diff_out.json"
    prog_p = tmp_path / "run_arch_diff.wspl"
    prog_p.write_text(
        f"""experiment test_arch_diff:
objective: test arch_diff read-only execution
budgets:
    allow_write = false
    forbid_stubs = true
steps:
    step arch_diff a="{a_p.as_posix()}" b="{b_p.as_posix()}" out="{out_json.as_posix()}"
""",
        encoding="utf-8",
    )
    prog = wsplang.parse_args_lines(prog_p.read_text(encoding="utf-8"))
    steps, errs = wsplang.validate(prog)
    assert not errs, errs
    res = wsplang.run_program_text(prog_p.read_text(encoding="utf-8"), mode="run")
    assert res["exit_code"] == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert "ple_ngram_memory" in saved["summary"]["modules_added_in_b"]
    assert out_json.with_suffix(".md").is_file()
