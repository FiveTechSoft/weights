"""End-to-end behavioral gates, negative controls and artifact publication."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from engine import wsplang, wsplpatch
from engine.nanogpt_runtime import GPTConfig, NanoGPT
from engine.parity_circuit import ParityLayout, discover
from engine.verified_model import read_json, write_json
from lab.probes.verified_capabilities.run import parity_inputs


def execute(op, source, spec, out, *, write=True, dry=False, **budget):
    step = dict(op=op, args=f'spec="{spec}" out="{out}"')
    plan = dict(pasos=[step], budgets=dict(allow_write=write, **budget))
    return wsplang.execute_plan_v4(plan, {}, model_path=str(source), dry_run=dry)[0]


@pytest.fixture
def bundle(tmp_path):
    source, spec = parity_inputs(tmp_path)
    data = read_json(spec)
    data["skills"] = data["skills"][:2]
    write_json(spec, data)
    path = tmp_path / "compiled"
    result = execute("compile_parity", source, spec, path)
    assert result["status"] == "ok", result
    return source, path


def test_native_replay_and_interference(bundle, tmp_path):
    source, compiled = bundle
    # Paths to payloads are relative to each patch, even after moving the bundle.
    moved = tmp_path / "moved bundle"
    compiled.rename(moved)
    spec = moved / "bundle.json"
    output = tmp_path / "composed"
    assert execute("compose_verified", source, spec, output)["status"] == "ok"
    assert wsplpatch.tensors_equal(output, moved)
    rep = read_json(output / "report.json")
    assert rep["passed"] and rep["prefixes"][-1]["lost_prior"] == [0]
    compiled_report = read_json(moved / "report.json")
    for row in compiled_report["skills"]:
        assert row["candidate"]["correct"] == 57
        assert row["ablated"]["correct"] < 40
    recipe = read_json(spec)
    first = moved / recipe["groups"][0]["patches"][-1]
    patch = read_json(first)
    cols, delta = wsplpatch.load_delta(first.parent / patch["delta_compact"]["path"])
    negative = moved / "interference.npz"
    np.savez(negative, cols_0=cols, vec_0=-delta)
    undo = wsplpatch.make_patch(output, patch["tensor_name"], cols, negative, 1.0, "add")
    write_json(moved / "interference.weightpatch.json", undo)
    recipe["groups"][-1]["patches"].append("interference.weightpatch.json")
    write_json(moved / "conflict.json", recipe)
    refused = tmp_path / "refused"
    result = execute("compose_verified", source, moved / "conflict.json", refused)
    assert result["status"] == "assertion_failed"
    assert list(refused.iterdir()) == [refused / "report.json"]
    fail = read_json(refused / "report.json")["prefixes"][-1]
    assert fail["scores"][-1]["correct"] == 57 and fail["lost_prior"][0] > 0


def test_budget_hash_and_write_permissions(bundle, tmp_path):
    source, path = bundle
    spec, refused = path / "bundle.json", tmp_path / "blocked"
    assert execute("compose_verified", source, spec, refused, dry=True)["status"] == "simulated"
    for budget in ({"write": False}, {"max_modified_weights": 1}, {"target_parameter_fraction": 0.00001}):
        assert execute("compose_verified", source, spec, refused, **budget)["status"] != "ok"
        assert not refused.exists()
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "owner").write_text("keep")
    assert execute("compose_verified", source, spec, existing)["status"] != "ok"
    assert (existing / "owner").read_text() == "keep"
    payload = next((path / "patches").glob("*.npz"))
    with payload.open("ab") as f:
        f.write(b"corrupt")
    assert "delta_full_hash" in execute("compose_verified", source, spec, refused)["error"]
    assert not refused.exists()


def test_compiler_rejects_ambiguous_rules_and_semantic_leakage(tmp_path):
    source, spec = parity_inputs(tmp_path)
    data = read_json(spec)
    skill = data["skills"][0]
    layout = ParityLayout(6, 12)
    with pytest.raises(ValueError, match="unique"):
        discover(layout, 0, skill["discovery"][:-1])
    leak = dict(skill["discovery"][0])
    leak["ids"] = leak["ids"][:-1][::-1] + leak["ids"][-1:]
    skill["sealed"] = [leak]
    write_json(spec, data)
    out = tmp_path / "leaked"
    assert "overlap" in execute("compile_parity", source, spec, out)["error"]
    assert not out.exists()


def test_blind_repair_writes_only_reloaded_winner(tmp_path):
    """The planted positive control verifies the successful ablation write path."""
    rt = NanoGPT(GPTConfig(vocab_size=8, n_embd=8, n_head=2, n_layer=1, block_size=8, d_ff=16, bias=False))
    m = rt.model
    with torch.no_grad():
        for name, p in m.named_parameters():
            p.fill_(float("ln_" in name))
        m.transformer.wte.weight.copy_(torch.eye(8))
        mlp = m.transformer.h[0].mlp
        mlp.c_proj.weight.fill_(0.01)
        mlp.c_fc.weight[3, 1:3] = 4
        mlp.c_proj.weight[:, 3].zero_()
        mlp.c_proj.weight[7, 3] = 100
    source = tmp_path / "original.safetensors"
    save_file(
        rt.export_state_dict(),
        source,
        metadata={"architecture": json.dumps(dict(vocab=8, d=8, heads=2, layers=1, block=8, ff=16, bias=False))},
    )
    raw = {
        s: [{"ids": [i, t], "target": t} for i in range(8)]
        for s, t in (("discovery", 1), ("heldout", 2), ("preservation", 4))
    }
    raw.update(tensor="*.mlp.c_proj.weight", seed=1337)
    spec, out = tmp_path / "data.json", tmp_path / "repair"
    write_json(spec, raw)
    result = execute("repair_columns", source, spec, out)
    assert result["status"] == "ok", result
    report = read_json(out / "report.json")
    assert report["shortlist"][0]["column"] == 3
    assert report["scores"]["heldout"]["correct"] == 8
    raw["heldout"] = raw["discovery"]
    write_json(spec, raw)
    assert "overlap" in execute("repair_columns", source, spec, tmp_path / "bad")["error"]
    assert load_file(source)["transformer.h.0.mlp.c_proj.weight"][7, 3] == 100


def test_ordered_program_checks_generated_recipe_and_stops_on_failure(tmp_path):
    source, spec = parity_inputs(tmp_path)
    out = tmp_path / "compiled"
    later = tmp_path / "replayed"
    text = (
        f"experiment chain:\nbudgets:\n    allow_write = true\nsteps:\n"
        f'    step compile_parity spec="{spec}" out="{out}"\n'
        f'    step compose_verified spec="{out}/bundle.json" out="{later}"\n'
    )
    prog = wsplang.parse_args_lines(text)
    steps, errors = wsplang.validate(prog)
    assert not errors
    assert wsplang.check_feasibility(prog, steps, str(source))[0] == []
    assert wsplang.check_feasibility(prog, list(reversed(steps)), str(source))[0]
    out.mkdir()
    write_json(out / "bundle.json", {"stale": True})
    results = wsplang.execute_plan_v4(wsplang.plan_run(prog, steps), prog, str(source))
    assert [step["op"] for step in results] == ["compile_parity"]
    assert wsplang.run_exit_code(results) == 1 and not later.exists()


def test_detector_or_rejection_with_legacy_architecture(tmp_path):
    # Fixed features produce no correction. Rewriting an unused MLP unit
    # can distinguish the two contexts on an independently reloaded model.
    rt = NanoGPT(GPTConfig(vocab_size=8, n_embd=8, n_head=2, n_layer=1, block_size=5, d_ff=16, bias=True))
    with torch.no_grad():
        for name, param in rt.model.named_parameters():
            param.fill_(float("ln_" in name and name.endswith(".weight")))
        rt.model.transformer.wte.weight.copy_(torch.eye(8))
    source = tmp_path / "legacy.safetensors"
    rt.save_checkpoint(source)
    raw = dict(
        architecture=dict(vocab=8, d=8, heads=2, layers=1, block=5, ff=16, bias=True),
        tensor="*.mlp.c_proj.weight",
        max_preservation_loss=0,
        discovery=[dict(ids=[i, 1], target=2) for i in range(8)],
        heldout=[dict(ids=[i, 4, 1], target=2) for i in range(8)],
        preservation=[dict(ids=[i, j], target=j) for i in range(8) for j in (3, 4, 5)],
        sealed_preservation=[dict(ids=[i, 6, j], target=j) for i in range(8) for j in (3, 4, 5)],
    )
    spec = tmp_path / "spec.json"
    write_json(spec, dict(raw, method="conditional"))
    out = tmp_path / "linear"
    assert execute("repair_columns", source, spec, out)["status"] == "assertion_failed"
    assert sorted(p.name for p in out.iterdir()) == ["report.json"]
    write_json(spec, dict(raw, method="detector"))
    out = tmp_path / "detector"
    result = execute("repair_columns", source, spec, out)
    assert result["status"] == "ok", result
    report = read_json(out / "report.json")
    assert report["heldout_candidate"]["correct"] == 8
    assert report["sealed_preservation_candidate"]["correct"] == 24
