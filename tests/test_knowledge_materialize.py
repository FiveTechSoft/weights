"""Native candidate rebuild: algebra and provenance, not LLM behavioral evidence."""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from engine import wsplang as w
from engine import wsplang_ops as ops
from engine.knowledge_materialize import materialize_knowledge
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file

NAME = "model.layers.0.mlp.down_proj.weight"


@pytest.fixture
def bundle(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
    save_file({NAME: torch.full((2, 3), 256., dtype=torch.bfloat16)}, str(base / "model.safetensors"),
              metadata={"format": "pt"})
    delta = tmp_path / "delta"
    delta.mkdir()
    payload = delta / "knowledge_deltas.safetensors"
    factors = {}
    for bid in ("b0", "b1"):
        factors[f"{bid}.l0.R"] = torch.full((2, 1), 1.1)
        factors[f"{bid}.l0.X"] = torch.ones(1, 3)
    save_file(factors, str(payload))
    manifest = delta / "knowledge_deltas.json"
    manifest.write_text(json.dumps({
        "version": "1.0", "base_sha256": model_id(base), "layers": [0],
        "deltas_file": payload.name, "deltas_sha256": sha256_file(payload),
        "batches": [{"batch_id": bid, "rank": 1, "fact_ids": [bid]} for bid in ("b0", "b1")],
    }), encoding="utf-8")
    return base, delta


def test_rebuild_bf16_and_exact_empty_restore(tmp_path, bundle):
    base, delta = bundle
    digest = model_id(base)
    both = tmp_path / "both"
    reversed_order = tmp_path / "reversed"
    only = tmp_path / "only"
    restored = tmp_path / "restored"
    a = materialize_knowledge(base, delta, both, active_batches=["b0", "b1"])
    b = materialize_knowledge(base, delta, reversed_order, active_batches=["b1", "b0"])
    c = materialize_knowledge(base, delta, only, active_batches=["b1"])
    d = materialize_knowledge(base, delta, restored, active_batches=[])
    assert a["active_batches"] == b["active_batches"] == ["b0", "b1"]
    assert a["candidate_sha256"] == b["candidate_sha256"]
    assert c["active_batches"] == ["b1"]
    assert d["active_batches"] == []
    assert d["candidate_sha256"] == digest == model_id(base)
    assert (restored / "model.safetensors").read_bytes() == (base / "model.safetensors").read_bytes()
    assert (restored / "config.json").read_bytes() == (base / "config.json").read_bytes()
    for path in (both, only):
        with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as f:
            assert f.metadata() == {"format": "pt"}
    assert torch.equal(load_file(str(only / "model.safetensors"))[NAME], torch.full((2, 3), 258., dtype=torch.bfloat16))
    assert json.loads((both / "knowledge_state.json").read_text()) == a
    assert a["behavior_certified"] is False


def test_reject_wrong_base_duplicate_and_legacy(tmp_path, bundle):
    base, delta = bundle
    out = tmp_path / "candidate"
    for ids, match in ((["b0", "b0"], "duplicate"), (["wrong"], "unknown")):
        with pytest.raises(ValueError, match=match):
            materialize_knowledge(base, delta, out, active_batches=ids)
        assert not out.exists()
    materialize_knowledge(base, delta, out, active_batches=["b0"])
    with pytest.raises(ValueError, match="immutable base"):
        materialize_knowledge(out, delta, tmp_path / "bad", active_batches=["b1"])
    (base / "config.json").write_text('{"model_type":"qwen2","hidden_size":8}', encoding="utf-8")
    with pytest.raises(ValueError, match="base fingerprint mismatch"):
        materialize_knowledge(base, delta, tmp_path / "wrong", active_batches=[])
    manifest = delta / "knowledge_deltas.json"
    doc = json.loads(manifest.read_text())
    del doc["base_sha256"]
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="source-bound"):
        materialize_knowledge(base, delta, tmp_path / "legacy", active_batches=[])
    assert not (tmp_path / "legacy").exists()


def test_dsl_contract_and_write_permission(tmp_path, bundle):
    base, delta = bundle
    out = tmp_path / "dsl"
    args = dict(model=str(base), delta=str(delta), batches="none", out=str(out))
    program = w.parse_args_lines("experiment rebuild:\nbudgets:\n    allow_write=true\nsteps:\n    step materialize_knowledge " +
                                 " ".join(f"{k}={v}" for k, v in args.items()) + "\n")
    _, errors = w.validate(program)
    assert not errors
    assert w.op_tier("materialize_knowledge") == "experimental"
    assert not w.OP_REGISTRY["materialize_knowledge"]["read_only"]
    result = {}
    ops.dispatch(SimpleNamespace(dry_run=True, allow_write=False), "materialize_knowledge", [], args, result)
    assert result["execution_state"] == "simulated"
    assert not out.exists()
    with pytest.raises(w.WriteGuardError):
        ops.dispatch(SimpleNamespace(dry_run=False, allow_write=False), "materialize_knowledge", [], args, {})
    result = {}
    ops.dispatch(SimpleNamespace(dry_run=False, allow_write=True), "materialize_knowledge", [], args, result)
    assert result["result"]["active_batches"] == []
    assert result["result"]["candidate_sha256"] == model_id(base)


def test_single_batch_bf16_replay_is_not_compiler_double_rounding(tmp_path, bundle):
    # The compiler rounds dW before W.add_, whereas canonical replay rounds
    # only W + R@X. Even a single batch can differ at a BF16 rounding boundary.
    base, delta = bundle
    w0 = torch.ones(2, 3, dtype=torch.bfloat16)
    save_file({NAME: w0}, str(base / "model.safetensors"), metadata={"format": "pt"})
    payload = delta / "knowledge_deltas.safetensors"
    r, x = torch.ones(2, 1), torch.full((1, 3), 0.00391)
    save_file({"b0.l0.R": r, "b0.l0.X": x}, str(payload))
    manifest = delta / "knowledge_deltas.json"
    doc = json.loads(manifest.read_text())
    doc.update(base_sha256=model_id(base), deltas_sha256=sha256_file(payload),
               batches=doc["batches"][:1])
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    dense = r.double() @ x.double()
    compiler_style = w0.clone().add_(dense.to(w0.dtype))
    expected = (w0.double() + dense).to(w0.dtype)
    assert torch.equal(compiler_style, w0)
    assert torch.equal(expected, torch.full_like(w0, 1.0078125))
    candidate = tmp_path / "single_cast"
    materialize_knowledge(base, delta, candidate, active_batches=["b0"])
    actual = load_file(str(candidate / "model.safetensors"))[NAME]
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, compiler_style)


def test_multi_batch_canonical_sum_avoids_intermediate_rounding(tmp_path, bundle):
    base, delta = bundle
    w0 = load_file(str(base / "model.safetensors"))[NAME]
    factors = load_file(str(delta / "knowledge_deltas.safetensors"))
    updates = [factors[f"{bid}.l0.R"].double() @ factors[f"{bid}.l0.X"].double()
               for bid in ("b0", "b1")]
    sequential = w0.clone()
    for dw in updates:
        sequential.add_(dw.to(w0.dtype))
    expected = (w0.double() + updates[0] + updates[1]).to(w0.dtype)
    assert torch.equal(sequential, torch.full_like(w0, 260.))
    assert torch.equal(expected, torch.full_like(w0, 258.))
    candidate = tmp_path / "combined"
    materialize_knowledge(base, delta, candidate, active_batches=["b1", "b0"])
    assert torch.equal(load_file(str(candidate / "model.safetensors"))[NAME], expected)
