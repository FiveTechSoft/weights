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


def test_postcast_budget_rejects_bf16_rounding_excess(tmp_path, bundle):
    base, delta = bundle
    digest = model_id(base)
    # Represented change per element is 1.1/256; actual BF16 change is 2/256.
    out = tmp_path / "budget_rejected"
    with pytest.raises(ValueError, match="actual stored weight budget exceeded"):
        materialize_knowledge(base, delta, out, active_batches=["b0"],
                              max_relative_weight_delta=.005)
    assert not out.exists()
    assert model_id(base) == digest
    assert not list(tmp_path.glob(".knowledge-materialize-*"))
    passed = materialize_knowledge(base, delta, out, active_batches=["b0"],
                                   max_relative_weight_delta=.008)
    audit = passed["weight_budget"]
    assert audit["passed"] and not audit["behavior_certified"]
    assert audit["matrices"][NAME]["relative_delta_norm"] == pytest.approx(2/256)
    assert json.loads((out/"knowledge_state.json").read_text()) == passed


def test_postcast_budget_checks_combined_batches_not_separately(tmp_path,bundle):
    base,delta = bundle
    # Change factors to 2 each: combined BF16 update is 4, individual is 2.
    payload = delta/"knowledge_deltas.safetensors"
    tensors = load_file(str(payload))
    for bid in ("b0","b1"):
        tensors[f"{bid}.l0.R"] = torch.full((2,1),2.)
    save_file(tensors,str(payload))
    manifest = delta/"knowledge_deltas.json"
    doc = json.loads(manifest.read_text())
    doc["deltas_sha256"] = sha256_file(payload)
    manifest.write_text(json.dumps(doc))
    materialize_knowledge(base,delta,tmp_path/"one",active_batches=["b0"],
                          max_relative_weight_delta=.01)
    out = tmp_path/"both"
    with pytest.raises(ValueError,match="actual stored weight budget exceeded"):
        materialize_knowledge(base,delta,out,active_batches=["b0","b1"],
                              max_relative_weight_delta=.01)
    assert not out.exists()


def test_zero_budget_restore_and_dsl_validation(tmp_path,bundle):
    base,delta = bundle
    out = tmp_path/"guarded"
    args = dict(model=str(base),delta=str(delta),batches="none",out=str(out),
                max_relative_weight_delta="0")
    program = w.parse_args_lines("experiment budget:\nbudgets:\n    allow_write=true\nsteps:\n"
                                 "    step materialize_knowledge "+
                                 " ".join(f"{k}={v}" for k,v in args.items())+"\n")
    _,errors = w.validate(program)
    assert not errors
    ctx = SimpleNamespace(dry_run=True,allow_write=False)
    for invalid in ("nan","inf","-1"):
        with pytest.raises(ValueError,match="relative weight cap"):
            ops.dispatch(ctx,"materialize_knowledge",[],dict(args,max_relative_weight_delta=invalid),{})
    simulated = {}
    ops.dispatch(ctx,"materialize_knowledge",[],args,simulated)
    assert simulated["result"]["weight_budget"]["evaluated"] is False
    assert not out.exists()
    result = {}
    ops.dispatch(SimpleNamespace(dry_run=False,allow_write=True),"materialize_knowledge",[],args,result)
    assert result["result"]["weight_budget"]["passed"]
    assert result["result"]["candidate_sha256"]==model_id(base)


def test_weight_budget_sharded_and_zero_source(tmp_path):
    from engine.knowledge_weight_budget import audit_weight_budget
    base,candidate = tmp_path/"base",tmp_path/"candidate"
    for folder,value in ((base,0.),(candidate,1.)):
        folder.mkdir()
        shard = "model-00001-of-00001.safetensors"
        save_file({NAME:torch.full((2,3),value)},str(folder/shard))
        (folder/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{NAME:shard}}))
    report = audit_weight_budget(base,candidate,{"layers":[0]},1.)
    assert not report["passed"]
    assert report["matrices"][NAME]["relative_delta_norm"] is None
    assert audit_weight_budget(base,base,{"layers":[0]},0.)["passed"]


def test_budget_preview_matches_actual_without_writing(tmp_path,bundle):
    from engine.knowledge_materialize import preview_knowledge_budget
    base,delta = bundle
    out = tmp_path/"nested"/"preview"
    preview = preview_knowledge_budget(base,delta,out,active_batches=["b1","b0"],
                                       max_relative_weight_delta=.01)
    assert preview["active_batches"]==["b0","b1"]
    assert preview["weight_budget"]["preview_only"]
    assert not preview["written_to_disk"] and not out.parent.exists()
    actual = materialize_knowledge(base,delta,out,active_batches=["b0","b1"],
                                  max_relative_weight_delta=.01)
    assert preview["weight_budget"]["matrices"]==actual["weight_budget"]["matrices"]


def test_over_budget_fails_before_writer_or_output_directory(tmp_path,bundle,monkeypatch):
    from engine import nullspace_write
    from engine.knowledge_materialize import preview_knowledge_budget
    base,delta = bundle
    out = tmp_path/"never_created"/"candidate"
    preview = preview_knowledge_budget(base,delta,out,active_batches=["b0"],
                                       max_relative_weight_delta=.005)
    assert not preview["weight_budget"]["passed"]
    assert not out.parent.exists()
    def should_not_run(*args,**kwargs):
        pytest.fail("over-budget candidate reached the checkpoint writer")
    monkeypatch.setattr(nullspace_write,"apply_knowledge_delta",should_not_run)
    with pytest.raises(ValueError,match="budget exceeded"):
        materialize_knowledge(base,delta,out,active_batches=["b0"],
                              max_relative_weight_delta=.005)
    assert not out.parent.exists()
