"""Behavioral replay and portable native patches, with small offline checkpoints."""

import itertools
import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from engine import repair_patch, repair_bundle, wsplang, wsplpatch
from engine.native_skill import affine_law, validate_modular, operand_baselines
from engine.nanogpt_runtime import GPTConfig, NanoGPT
from engine.pretrained_decoder import Decoder
from engine.verified_model import Examples, read_json, write_json


def execute(op, source, spec, out, **budgets):
    plan = dict(pasos=[dict(op=op, args=f'spec="{spec}" out="{out}"')], budgets=dict(allow_write=True, **budgets))
    return wsplang.execute_plan_v4(plan, {}, model_path=str(source))[0]


def test_lossless_patch_stack_and_budgets(tmp_path):
    source = tmp_path / "base"
    source.mkdir()
    (source / "config.json").write_text('{"block_size":8}')
    (source / "LICENSE").write_text("keep this file")
    assert not repair_patch.hf_dir(source)
    name = "block.mlp.bias"
    original = torch.tensor([-0.0, 1.0, 8.0, -2.0], dtype=torch.bfloat16)
    before = {name: original, "lm_head.weight": torch.ones(3, 4)}
    save_file(before, source / "model.safetensors")
    changed = torch.tensor([0.0, 1.0, 8.25, -2.0], dtype=original.dtype)
    files = repair_patch.export(source, {name: changed}, tmp_path / "patches", "native")
    descriptor = tmp_path / files[0]
    with pytest.raises(wsplpatch.PatchError, match="budget"):
        wsplpatch.apply_patch(descriptor, source, tmp_path / "refused", budgets={"max_modified_weights": 1})
    assert not (tmp_path / "refused").exists()
    with pytest.raises(wsplpatch.PatchError, match="over its source"):
        wsplpatch.apply_patch(descriptor, source, source)
    manager = wsplpatch.PatchManager(tmp_path / "stack")
    out = manager.apply(descriptor, source, tmp_path / "applied")
    assert (out / "LICENSE").read_text() == "keep this file"
    assert torch.equal(load_file(out / "model.safetensors")[name].view(torch.int16), changed.view(torch.int16))
    assert torch.equal(load_file(source / "model.safetensors")[name].view(torch.int16), original.view(torch.int16))
    manifest = read_json(manager.commit_manifest("portable"))
    replay = wsplpatch.apply_patch(manifest["patches"][0], source, tmp_path / "reconstructed")
    assert wsplpatch.tensors_equal(out, replay)
    assert manager.rollback_last() == source
    with pytest.raises(wsplpatch.PatchError, match="base_tensor_hash"):
        wsplpatch.apply_patch(descriptor, out, tmp_path / "wrong-base")
    payload = next((tmp_path / "patches").glob("*.npz"))
    with payload.open("ab") as fd:
        fd.write(b"changed")
    with pytest.raises(wsplpatch.PatchError, match="delta_full_hash"):
        wsplpatch.apply_patch(descriptor, source, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()


def test_invalid_coordinates_and_protected_tensor(tmp_path):
    source = tmp_path / "base.safetensors"
    name = "x.mlp.weight"
    save_file({name: torch.zeros(2, 4), "lm_head.weight": torch.zeros(2, 4)}, source)
    files = repair_patch.export(
        source, {name: torch.ones(2, 4), "lm_head.weight": torch.ones(2, 4)}, tmp_path / "patches", "x"
    )
    dest = tmp_path / "clone"
    repair_patch.clone_model(source, dest)
    sess = repair_patch.PatchSession(source, dest, {})
    with pytest.raises(ValueError, match="protected tensor"):
        sess.apply(tmp_path / files[0])
    desc = tmp_path / files[1]
    meta = read_json(desc)
    payload = desc.parent / meta["delta_compact"]["path"]
    with np.load(payload) as data:
        values = dict(data)
    values["indices"][0] = values["indices"][1]
    np.savez(payload, **values)
    meta["delta_full_hash"] = wsplpatch.sha256_file(payload)
    write_json(desc, meta)
    with pytest.raises(ValueError, match="invalid patch coordinates"):
        sess.apply(desc)


def test_independent_overlapping_groups_preserve_or_reject(tmp_path):
    rt = NanoGPT(GPTConfig(vocab_size=8, n_embd=8, n_head=2, n_layer=1, block_size=8, d_ff=16, bias=False))
    with torch.no_grad():
        for name, param in rt.model.named_parameters():
            param.fill_(float("ln_" in name))
        rt.model.transformer.wte.weight.copy_(torch.eye(8))
        rt.model.transformer.h[0].mlp.c_fc.weight[3, 1:3] = 4.0
    source = tmp_path / "original.safetensors"
    state = rt.export_state_dict()
    arch = dict(vocab=8, d=8, heads=2, layers=1, block=8, ff=16, bias=False)
    save_file(state, source, metadata={"architecture": json.dumps(arch)})
    root = repair_patch.model_id(source)
    tensor = "transformer.h.0.mlp.c_proj.weight"

    def group(name, in_token, answer, strength):
        stage = tmp_path / name
        stage.mkdir()
        w = state[tensor].clone()
        # Shared physical coordinate, even when two requested answers conflict.
        w[7, 3] = 10.0
        w[answer, 3] = strength
        patches = repair_patch.export(source, {tensor: w}, stage / "patches", name)

        def rows(token, target):
            return [dict(ids=[i, token], target=target) for i in range(8)]

        spec = dict(name=name, heldout=rows(in_token, answer), preservation=rows(4, 4))
        repair_bundle.write_bundle(stage, root, spec, patches, 1.0, 0.05)
        return stage / "bundle.json"

    first = group("first", 1, 7, 15.0)
    compatible = group("compatible", 2, 7, 22.0)
    conflict = group("conflict", 2, 6, 150.0)

    def run(case, files, overlap="add"):
        recipe = tmp_path / (case + ".json")
        write_json(recipe, dict(schema=2, bundles=[str(f) for f in files], overlap=overlap))
        out = tmp_path / ("out-" + case)
        result = execute("compose_verified", source, recipe, out)
        return result, out

    assert run("alone", [conflict])[0]["status"] == "ok"
    result, out = run("both", [first, compatible])
    assert result["status"] == "ok", result
    final = read_json(out / "report.json")["prefixes"][-1]
    assert final["lost_prior"] == [0] and final["patches"][0]["overlap"] == 1
    result, out = run("incompatible", [first, conflict])
    assert result["status"] == "assertion_failed", result
    assert [p.name for p in out.iterdir()] == ["report.json"]
    assert read_json(out / "report.json")["prefixes"][-1]["lost_prior"] == [8]
    result, out = run("reject", [first, compatible], "reject")
    assert "overlapping" in result["error"] and not out.exists()


def test_affine_split_and_one_operand_controls():
    labels = [8, 9, 10]

    def rows(diagonal):
        return [
            dict(operands=[a, b], target=labels[(2 * a + 2 * b + 1) % 3])
            for a, b in itertools.product(range(3), repeat=2)
            if (a == b) == diagonal
        ]

    cfg = dict(output_tokens=labels, discovery=rows(False), heldout=rows(True), familiar=rows(False))
    assert validate_modular(cfg) == (2, 2, 1)
    assert [row["correct"] for row in operand_baselines(cfg).values()] == [3, 3]
    with pytest.raises(ValueError, match="unique"):
        affine_law(cfg["discovery"][:1], labels)
    cfg["heldout"][0] = cfg["discovery"][0]
    with pytest.raises(ValueError, match="semantic split"):
        validate_modular(cfg)


def test_sharded_qwen_native_repair_and_replay(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                intermediate_size=64,
                max_position_embeddings=64,
            )
        )
    source = tmp_path / "qwen"
    model.save_pretrained(source, max_shard_size="16KB")
    assert len(list(source.glob("*.safetensors"))) > 1
    rt = Decoder(source)

    def rows(offset, last):
        ids = torch.tensor([[i, last] for i in range(offset, offset + 6)])
        preds = rt.forward(ids)[0][:, -1].argmax(-1).tolist()
        return [dict(ids=seq, target=y) for seq, y in zip(ids.tolist(), preds)]

    discovery, heldout = rows(0, 27), rows(8, 27)
    label = min(set(range(32)) - {r["target"] for r in discovery + heldout})
    for row in discovery + heldout:
        row["target"] = label
    cfg = dict(
        name="status", discovery=discovery, heldout=heldout, preservation=rows(0, 28), sealed_preservation=rows(8, 28)
    )
    spec = tmp_path / "spec.json"
    write_json(spec, cfg)
    out = tmp_path / "edit"
    result = execute("repair_columns", source, spec, out)
    assert result["status"] == "ok", result
    report = read_json(out / "report.json")
    assert report["tasks"]["heldout"]["candidate"]["correct"] == 6
    assert report["preservation_after"] == report["preservation_before"]
    replay = tmp_path / "replay"
    assert execute("compose_verified", source, out / "bundle.json", replay)["status"] == "ok"
    assert repair_patch.model_id(replay / "model") == repair_patch.model_id(out / "model")
    assert Examples(heldout, rt.config).measure(Decoder(replay / "model"))["correct"] == 6


def test_qwen35_hybrid_text_path_and_sharded_vision_weights(tmp_path):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    text = dict(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_position_embeddings=64,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters=dict(
            rope_type="default", rope_theta=10000.0, partial_rotary_factor=1.0, mrope_section=[2, 1, 1]
        ),
    )
    vision = dict(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        out_hidden_size=32,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    cfg = Qwen3_5Config(text_config=text, vision_config=vision)
    model = Qwen3_5ForConditionalGeneration(cfg).eval()
    source = tmp_path / "hybrid"
    model.save_pretrained(source, max_shard_size="32KB")
    rt = Decoder(source)
    assert rt.prefix == "model.language_model.layers.1.mlp"
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    prediction = rt.forward(ids)[0][:, -1].argmax(-1)
    rows = Examples([dict(ids=i, target=t) for i, t in zip(ids.tolist(), prediction.tolist())], rt.config)
    assert rows.measure(rt)["accuracy"] == 1.0
    assert torch.equal(rt.cache(rows)["pred"], prediction)
    name = rt.prefix + ".up_proj.weight"
    changed = rt.mlp.up_proj.weight.detach().clone()
    changed[1, 2] += 2
    path = repair_patch.export(source, {name: changed}, tmp_path / "delta", "hybrid")[0]
    out = wsplpatch.apply_patch(tmp_path / path, source, tmp_path / "reloaded")
    assert torch.equal(Decoder(out).mlp.up_proj.weight, changed)
    vision_names = [k for k in repair_patch.LocalSafetensors(source).keys() if ".visual." in k]
    assert vision_names and wsplpatch.tensors_equal(source, out, vision_names)
