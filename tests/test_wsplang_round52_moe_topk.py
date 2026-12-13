"""test_wsplang_round52_moe_topk.py — Round 52: MoE top-k expansion
with token-alpha norm calibration.

Background: "Watch Your Norms" (EMNLP 2026) Eq. 4 rescales
renormalized router weights per token by
alpha = sum(softmax probs of top-r) / sum(softmax probs of
top-k_train) when inference activates r != k_train experts, so the
residual-stream norm does not drift; stated for k-reduction under
VRAM pressure and inverted by the community to expand k=8->16 at
inference with no retraining (X posts by ferosa888 / AgentSparko,
2026-12-12; SGLang issue 57122 proposes the serving flags). WSP-Lang
could express neither half: no op changed top-k, and hand-editing
config.json is unguarded (dense config / top_k > num_experts accepted
silently, round52/demo52_gap.py).

Semantics pinned here (spec 0.7 §9.17): `moe_topk_calibrate` reads a
local SafeTensors dir, detects the MoE fields in config.json
(num_experts / num_local_experts / n_routed_experts +
num_experts_per_tok, possibly under text_config), and writes a NEW
directory copying every file byte for byte except config.json, whose
top-k becomes top_k= with the calibration recorded under
moe_topk_norm_calibration (mode token_alpha|none, k_train = original
top-k). Input is never overwritten, existing out= is refused, dense
or ambiguous configs and invalid top_k fail loudly naming the field,
missing model/config fail --check (suffixed and suffix-less) and
--run naming them, dry run writes nothing. The alpha maths is
library code (engine/moe_topk_calibrate.py): alpha is exactly 1 at
r == k_train, > 1 expanding, < 1 reducing, and on a synthetic router
it pulls the routed-output norm ratio back toward 1. No capability
gain is claimed; serving engines do not read the calibration key yet.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import moe_topk_calibrate as mtc  # noqa: E402
from engine import wsplang  # noqa: E402


def _moe_dir(tmp_path, name="moe_model", config=None):
    d = tmp_path / name
    d.mkdir(parents=True)
    cfg = config if config is not None else {
        "model_type": "qwen3_moe", "num_experts": 128,
        "num_experts_per_tok": 8, "hidden_size": 2048,
        "num_hidden_layers": 48}
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"\x07" * 128)
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    return d


def _run_prog(tmp_path, steps_text, out_name="prod_out", dry_run=False):
    code = f"""experiment test_round52:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(
        plan, prog, model_path=str(tmp_path),
        out_dir=str(tmp_path / out_name), dry_run=dry_run)


def _check_prog(tmp_path, steps_text):
    code = f"""experiment test_round52_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


# --- alpha maths -----------------------------------------------------

def test_alpha_identity_at_k_train():
    """Round 52: alpha is exactly 1.0 when r == k_train, and the
    calibrated weights equal the plain renormalized top-k weights."""
    rng = np.random.default_rng(52)
    logits = rng.normal(0, 2.0, (64, 128))
    alpha = mtc.token_alpha(logits, 8, 8)
    assert np.all(alpha == 1.0)
    idx_c, w_c = mtc.calibrated_weights(logits, 8, 8, calibrate=True)
    idx_r, w_r = mtc.calibrated_weights(logits, 8, 8, calibrate=False)
    assert np.array_equal(idx_c, idx_r)
    assert np.array_equal(w_c, w_r)
    assert np.allclose(w_c.sum(axis=1), 1.0, atol=1e-12)


def test_alpha_direction_and_formula():
    """Round 52: alpha > 1 expanding, < 1 reducing, and equals the
    Eq. 4 ratio recomputed by hand from softmax probabilities."""
    rng = np.random.default_rng(7)
    logits = rng.normal(0, 2.0, (32, 64))
    p = mtc.softmax(logits)
    ordered = np.sort(p, axis=1)[:, ::-1]
    for r, k_train in ((16, 8), (4, 8), (32, 4)):
        alpha = mtc.token_alpha(logits, r, k_train)
        expected = ordered[:, :r].sum(1) / ordered[:, :k_train].sum(1)
        assert np.allclose(alpha, expected, atol=1e-12)
        if r > k_train:
            assert np.all(alpha > 1.0)
        else:
            assert np.all(alpha < 1.0)
    # calibrated weights sum to alpha, not 1
    _, w = mtc.calibrated_weights(logits, 16, 8, calibrate=True)
    assert np.allclose(w.sum(axis=1), mtc.token_alpha(logits, 16, 8), atol=1e-12)


def test_norm_drift_reduced_on_synthetic_router():
    """Round 52: on a synthetic router (E=128, d=256, 4000 tokens,
    k_train=8) the routed-output norm ratio drifts to 0.838 raw at
    r=16 and 1.241 raw at r=4; token-alpha pulls both back toward 1
    (1.022 / 0.956 measured)."""
    rng = np.random.default_rng(52)
    E, d, T, k_train = 128, 256, 4000, 8
    logits = rng.normal(0, 2.0, (T, E))
    experts = rng.normal(0, 1.0, (E, d)) / np.sqrt(d)

    def ratio(r, calibrate):
        idx, w = mtc.calibrated_weights(logits, r, k_train, calibrate=calibrate)
        out = np.einsum("tr,trd->td", w, experts[idx])
        return np.linalg.norm(out, axis=1).mean()

    base = ratio(k_train, False)
    for r in (4, 16, 32):
        raw = ratio(r, False) / base
        cal = ratio(r, True) / base
        assert abs(cal - 1.0) < abs(raw - 1.0) / 3, (r, raw, cal)


def test_alpha_invalid_inputs_fail_loudly():
    """Round 52: r/k_train of 0, negative, non-integer or above the
    expert count, and non-finite logits, fail naming the problem."""
    logits = np.zeros((4, 16))
    for r, k_train in ((0, 8), (-1, 8), (8, 0), (17, 8), (8, 17)):
        with pytest.raises(ValueError):
            mtc.token_alpha(logits, r, k_train)
    with pytest.raises(ValueError):
        mtc.token_alpha(np.array([[np.inf] * 4]), 2, 2)


# --- config detection / edit (library) --------------------------------

def test_detect_field_aliases_and_text_config():
    """Round 52: Qwen (num_experts), Mixtral (num_local_experts),
    DeepSeek (n_routed_experts) and text_config nesting are detected;
    dense, ambiguous and incomplete configs fail naming the fields."""
    for cfg in ({"num_experts": 128, "num_experts_per_tok": 8},
                {"num_local_experts": 8, "num_experts_per_tok": 2},
                {"n_routed_experts": 256, "num_experts_per_tok": 8}):
        info = mtc.detect_moe_fields(cfg)
        assert info["scope"] == "config" and info["top_k"] == cfg["num_experts_per_tok"]
    info = mtc.detect_moe_fields(
        {"model_type": "qwen3_5_moe",
         "text_config": {"num_experts": 256, "num_experts_per_tok": 8}})
    assert info["scope"] == "text_config" and info["num_experts"] == 256
    with pytest.raises(ValueError, match="dense"):
        mtc.detect_moe_fields({"model_type": "qwen2", "hidden_size": 896})
    with pytest.raises(ValueError, match="ambiguous"):
        mtc.detect_moe_fields({"num_experts": 128, "num_local_experts": 64,
                               "num_experts_per_tok": 8})
    with pytest.raises(ValueError, match="no expert count"):
        mtc.detect_moe_fields({"num_experts_per_tok": 8})
    with pytest.raises(ValueError, match="exceeds num_experts"):
        mtc.detect_moe_fields({"num_experts": 8, "num_experts_per_tok": 99})


def test_edit_config_round_trip_pure():
    """Round 52: edit_config returns a new dict (input unmutated) with
    top-k replaced and the calibration recorded; re-detecting the
    edited config sees the new top-k."""
    cfg = {"model_type": "qwen3_moe", "num_experts": 128,
           "num_experts_per_tok": 8, "hidden_size": 2048}
    edited, info = mtc.edit_config(cfg, 16)
    assert cfg["num_experts_per_tok"] == 8
    assert "moe_topk_norm_calibration" not in cfg
    assert edited["num_experts_per_tok"] == 16
    assert edited["hidden_size"] == 2048
    rec = edited["moe_topk_norm_calibration"]
    assert rec["mode"] == "token_alpha" and rec["k_train"] == 8 and rec["top_k"] == 16
    assert info["k_train"] == 8 and info["new_top_k"] == 16
    assert mtc.detect_moe_fields(edited)["top_k"] == 16
    with pytest.raises(ValueError, match="exceeds num_experts"):
        mtc.edit_config(cfg, 129)
    with pytest.raises(ValueError, match="calibration"):
        mtc.edit_config(cfg, 16, calibration="magic")


# --- op through programs ----------------------------------------------

def test_op_writes_edited_copy_input_untouched(tmp_path):
    """Round 52: the op copies the model dir, rewrites only
    config.json in the copy (top_k 8->16, calibration recorded),
    leaves the input byte-identical and reports the fields used."""
    d = _moe_dir(tmp_path)
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    out = tmp_path / "moe_k16"
    results = _run_prog(
        tmp_path, f"    step moe_topk_calibrate model={d} top_k=16 out={out}")
    assert results[0]["status"] == "ok"
    r = results[0]["result"]
    assert r["num_experts"] == 128 and r["k_train"] == 8 and r["top_k"] == 16
    assert r["calibration"] == "token_alpha" and r["weights_modified"] is False
    assert r["untouched_files_identical"] is True and r["files_copied"] == 3
    edited = json.loads((out / "config.json").read_text())
    assert edited["num_experts_per_tok"] == 16
    assert edited["moe_topk_norm_calibration"]["k_train"] == 8
    assert (out / "model.safetensors").read_bytes() == before["model.safetensors"]
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before


def test_op_text_config_and_calibration_none(tmp_path):
    """Round 52: fields under text_config are edited in place there,
    and calibration=none records the absence explicitly."""
    d = _moe_dir(tmp_path, config={
        "model_type": "qwen3_5_moe",
        "text_config": {"num_experts": 256, "num_experts_per_tok": 8}})
    out = tmp_path / "moe_k4"
    results = _run_prog(
        tmp_path,
        f"    step moe_topk_calibrate model={d} top_k=4 calibration=none out={out}")
    assert results[0]["status"] == "ok"
    edited = json.loads((out / "config.json").read_text())
    assert edited["text_config"]["num_experts_per_tok"] == 4
    assert edited["text_config"]["moe_topk_norm_calibration"]["mode"] == "none"
    assert "num_experts_per_tok" not in edited


def test_op_refuses_existing_out_and_input(tmp_path):
    """Round 52: an existing out= and out= == model= are refused;
    the input config keeps its original top-k."""
    d = _moe_dir(tmp_path)
    existing = tmp_path / "already"
    existing.mkdir()
    for out in (existing, d):
        results = _run_prog(
            tmp_path, f"    step moe_topk_calibrate model={d} top_k=16 out={out}",
            out_name=f"prod_{out.name}")
        assert results[0]["status"] != "ok"
        assert "moe_topk_calibrate" in str(results[0].get("error", ""))
    assert json.loads((d / "config.json").read_text())["num_experts_per_tok"] == 8


def test_dense_and_invalid_topk_fail_check_and_run(tmp_path):
    """Round 52: a dense config and top_k above num_experts / zero /
    non-integer fail --check and --run naming the field or bound."""
    dense = _moe_dir(tmp_path, "dense", {"model_type": "qwen2", "hidden_size": 896})
    moe = _moe_dir(tmp_path, "moe")
    cases = [
        (f"step moe_topk_calibrate model={dense} top_k=16 out={tmp_path}/o1", "dense"),
        (f"step moe_topk_calibrate model={moe} top_k=129 out={tmp_path}/o2", "num_experts"),
        (f"step moe_topk_calibrate model={moe} top_k=0 out={tmp_path}/o3", "top_k"),
        (f"step moe_topk_calibrate model={moe} top_k=abc out={tmp_path}/o4", "top_k"),
        (f"step moe_topk_calibrate model={moe} top_k=16 calibration=magic out={tmp_path}/o5",
         "calibration"),
    ]
    for i, (step, needle) in enumerate(cases):
        errors, _ = _check_prog(tmp_path, f"    {step}")
        assert any(needle in e for e in errors), (step, errors)
        results = _run_prog(tmp_path, f"    {step}", out_name=f"prod_case{i}")
        assert results[0]["status"] != "ok", step
        assert needle in str(results[0].get("error", "")), (step, results[0])
    assert not any((tmp_path / f"o{i}").exists() for i in range(1, 6))


def test_missing_model_fails_check_and_run(tmp_path):
    """Round 52: a missing model dir fails --check (suffixed and
    suffix-less) and --run naming it; hf: and .gguf fail naming why;
    a dir without config.json fails naming config.json."""
    for name in ("nope_model", "nope.gguf"):
        step = f"    step moe_topk_calibrate model={tmp_path}/{name} top_k=16 out={tmp_path}/o"
        errors, _ = _check_prog(tmp_path, step)
        assert any(name in e or "GGUF" in e for e in errors), errors
        results = _run_prog(tmp_path, step, out_name=f"prod_{name}")
        assert results[0]["status"] != "ok"
    bare = tmp_path / "bare"
    bare.mkdir()
    step = f"    step moe_topk_calibrate model={bare} top_k=16 out={tmp_path}/o"
    errors, _ = _check_prog(tmp_path, step)
    assert any("config.json" in e for e in errors), errors
    results = _run_prog(tmp_path, step, out_name="prod_bare")
    assert results[0]["status"] != "ok"
    assert "config.json" in str(results[0].get("error", ""))
    step = f"    step moe_topk_calibrate model=hf:Qwen/Qwen3-30B-A3B top_k=16 out={tmp_path}/o"
    errors, _ = _check_prog(tmp_path, step)
    assert any("hf:" in e for e in errors), errors


def test_dry_run_writes_nothing(tmp_path):
    """Round 52: dry run checks detection and bounds, reports the
    planned edit as simulated, and writes no directory."""
    d = _moe_dir(tmp_path)
    out = tmp_path / "moe_dry"
    results = _run_prog(
        tmp_path, f"    step moe_topk_calibrate model={d} top_k=16 out={out}",
        dry_run=True)
    assert results[0]["status"] == "simulated"
    r = results[0]["result"]
    assert r["written_to_disk"] is False and r["top_k"] == 16 and r["k_train"] == 8
    assert not out.exists()


def test_registry_tier_and_backend(tmp_path):
    """Round 52: moe_topk_calibrate is implemented, read-only (new dir
    beside the input, never weights), experimental tier, backend any."""
    reg = wsplang.OP_REGISTRY["moe_topk_calibrate"]
    assert reg["implemented"] is True
    assert reg["read_only"] is True
    assert reg["tier"] == "experimental"
    assert reg["backend"] == "any"
    assert reg["arguments"]["required"] == {"model", "top_k", "out"}
