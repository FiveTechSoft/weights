"""The linker preserves original factors and does not certify behavior."""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from engine import wsplang as w
from engine import wsplang_ops as ops
from engine.knowledge_link import link_knowledge
from engine.knowledge_materialize import materialize_knowledge
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file

NAME = "model.layers.0.mlp.down_proj.weight"


def make_module(folder, base, scale):
    folder.mkdir()
    payload = folder / "knowledge_deltas.safetensors"
    save_file({"b0.l0.R": torch.full((2, 1), scale), "b0.l0.X": torch.ones(1, 3)}, str(payload))
    manifest = folder / "knowledge_deltas.json"
    manifest.write_text(json.dumps(dict(
        version="1.0", base_sha256=model_id(base), layers=[0],
        deltas_file=payload.name, deltas_sha256=sha256_file(payload),
        batches=[dict(batch_id="b0", rank=1, fact_ids=["f0"])],
    )), encoding="utf-8")
    return dict(name=folder.name, bundle=folder.name, manifest_sha256=sha256_file(manifest))


@pytest.fixture
def library(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
    save_file({NAME: torch.full((2, 3), 256., dtype=torch.bfloat16)}, str(base / "model.safetensors"))
    modules = [make_module(tmp_path / "alpha", base, 1.1), make_module(tmp_path / "beta", base, 2.0)]
    spec = tmp_path / "library.json"
    spec.write_text(json.dumps(dict(version=1, modules=modules)), encoding="utf-8")
    return base, spec, modules


def test_link_and_materialize(tmp_path, library):
    base, spec, modules = library
    original = model_id(base)
    out = tmp_path / "linked"
    r = link_knowledge(base, spec, out)
    assert r["batches"] == ["alpha__b0", "beta__b0"]
    assert r["behavior_certified"] is False
    assert model_id(base) == original
    raw = load_file(str(out / "knowledge_deltas.safetensors"))
    for m in modules:
        source = load_file(str(tmp_path / m["bundle"] / "knowledge_deltas.safetensors"))
        for k, v in source.items():
            assert torch.equal(raw[m["name"] + "__" + k], v)
    manifest = json.loads((out / "knowledge_deltas.json").read_text())
    assert [b["fact_ids"] for b in manifest["batches"]] == [["alpha__f0"], ["beta__f0"]]
    spec.write_text(json.dumps(dict(version=1, modules=modules[::-1])), encoding="utf-8")
    other = link_knowledge(base, spec, tmp_path / "reordered")
    assert other["manifest_sha256"] == r["manifest_sha256"]
    assert other["deltas_sha256"] == r["deltas_sha256"]
    for name, active, expected in (
        ("both", r["batches"], 260.), ("one", ["alpha__b0"], 258.), ("empty", [], 256.),
    ):
        candidate = tmp_path / name
        state = materialize_knowledge(base, out, candidate, active_batches=active)
        assert torch.equal(load_file(str(candidate / "model.safetensors"))[NAME],
                           torch.full((2, 3), expected, dtype=torch.bfloat16))
        if not active:
            assert state["candidate_sha256"] == original
    assert model_id(base) == original


def test_link_guards(tmp_path, library):
    base, spec, modules = library
    out = tmp_path / "linked"
    for entries, error in (
        ([modules[0], modules[0]], "duplicate module name"),
        ([modules[0], dict(modules[0], name="alias")], "duplicate module payload"),
        ([dict(modules[0], manifest_sha256="0" * 64)], "manifest fingerprint mismatch"),
    ):
        spec.write_text(json.dumps(dict(version=1, modules=entries)), encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            link_knowledge(base, spec, out)
        assert not out.exists()
    spec.write_text(json.dumps(dict(version=1, modules=modules)), encoding="utf-8")
    (base / "config.json").write_text('{"model_type":"qwen2","hidden_size":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="base fingerprint mismatch"):
        link_knowledge(base, spec, out)
    assert not out.exists()


def test_link_dsl(tmp_path, library):
    base, spec, _ = library
    out = tmp_path / "linked"
    args = dict(model=str(base), spec=str(spec), out=str(out))
    p = w.parse_args_lines("experiment link:\nbudgets:\n    allow_write=true\nsteps:\n    step link_knowledge " +
                           " ".join(f"{k}={v}" for k, v in args.items()) + "\n")
    _, errors = w.validate(p)
    assert not errors
    assert w.OP_REGISTRY["link_knowledge"]["candidate_artifact"]
    assert not w.OP_REGISTRY["link_knowledge"]["read_only"]
    result = {}
    ops.dispatch(SimpleNamespace(dry_run=True, allow_write=False), "link_knowledge", [], args, result)
    assert result["execution_state"] == "simulated"
    assert not out.exists()
    with pytest.raises(w.WriteGuardError):
        ops.dispatch(SimpleNamespace(dry_run=False, allow_write=False), "link_knowledge", [], args, {})
    result = {}
    ops.dispatch(SimpleNamespace(dry_run=False, allow_write=True), "link_knowledge", [], args, result)
    assert result["result"]["written_to_disk"]
    assert result["result"]["behavior_certified"] is False


def rewrite_module(tmp_path, entry, tensors=None, **changes):
    folder = tmp_path / entry["bundle"]
    manifest = folder / "knowledge_deltas.json"
    doc = json.loads(manifest.read_text())
    payload = folder / doc["deltas_file"]
    if tensors is not None:
        save_file(tensors, str(payload))
        doc["deltas_sha256"] = sha256_file(payload)
    doc.update(changes)
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    return dict(entry, manifest_sha256=sha256_file(manifest))


def test_link_rejects_wrong_target_shape_even_when_modules_agree(tmp_path, library):
    from engine.knowledge_link import inspect_library

    base, spec, modules = library
    entries = [rewrite_module(tmp_path, m, {
        "b0.l0.R": torch.full((4, 1), float(i + 1)),
        "b0.l0.X": torch.ones(1, 3),
    }) for i, m in enumerate(modules)]
    spec.write_text(json.dumps(dict(version=1, modules=entries)), encoding="utf-8")
    out = tmp_path / "linked"
    for op in (inspect_library, link_knowledge):
        with pytest.raises(ValueError, match="target shape mismatch"):
            op(base, spec, out)
        assert not out.exists()


def test_link_header_preflight_rejects_nonfloat_and_extra_factors(tmp_path, library):
    from engine.knowledge_link import inspect_library

    base, spec, modules = library
    out = tmp_path / "linked"
    for tensors, error in (
        ({"b0.l0.R": torch.ones(2, 1, dtype=torch.int32),
          "b0.l0.X": torch.ones(1, 3)}, "factor dtype"),
        ({"b0.l0.R": torch.ones(2, 1), "b0.l0.X": torch.ones(1, 3),
          "extra": torch.ones(1)}, "tensor keys mismatch"),
    ):
        entry = rewrite_module(tmp_path, modules[0], tensors)
        spec.write_text(json.dumps(dict(version=1, modules=[entry])), encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            inspect_library(base, spec, out)
        assert not out.exists()


def test_link_sharded_target_header(tmp_path, library):
    base, spec, modules = library
    shard = "model-00001-of-00001.safetensors"
    (base / "model.safetensors").rename(base / shard)
    index = base / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {NAME: shard}}), encoding="utf-8")
    entries = [rewrite_module(tmp_path, m, base_sha256=model_id(base)) for m in modules]
    spec.write_text(json.dumps(dict(version=1, modules=entries)), encoding="utf-8")
    linked = tmp_path / "linked"
    report = link_knowledge(base, spec, linked)
    candidate = tmp_path / "candidate"
    materialize_knowledge(base, linked, candidate, active_batches=report["batches"])
    assert torch.equal(load_file(str(candidate / shard))[NAME],
                       torch.full((2, 3), 260., dtype=torch.bfloat16))

    index.write_text(json.dumps({"weight_map": {NAME: "../outside.safetensors"}}), encoding="utf-8")
    entries = [rewrite_module(tmp_path, m, base_sha256=model_id(base)) for m in modules]
    spec.write_text(json.dumps(dict(version=1, modules=entries)), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid target shard path"):
        link_knowledge(base, spec, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
