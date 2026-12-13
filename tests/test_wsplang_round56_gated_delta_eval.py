"""test_wsplang_round56_gated_delta_eval.py — Round 56: serve the
gated delta per input, measured in three arms.

Background: delta_gate (round 54, ALTER arXiv:2612.16706) only
specified the gated delta; its artifact was written by one op and
read by nothing, so the forgetting reduction could neither be
applied nor measured.

Semantics pinned here (spec 0.7 §9.21): `gated_delta_eval` loads a
delta_gate artifact (gate=), attaches the serving hook
(engine/gated_delta.py) to the nn.Linear named by tensor=, and
measures per-text mean surprisal of target=/retention= under three
arms on the same loaded model — base (no hook), ungated (gate
forced 1), gated (g(x) per token position) — plus
random_controls=N same-norm random deltas served ungated through
the identical hook (paired_eval convention, seed= reproducible).
Gate forced 0 reproduces the base module exactly; forced 1 the
ungated delta exactly. The claim rule is pre-registered: a
forgetting reduction is claimed only if the gated retention mean
delta beats both the ungated arm and the control mean. With
pass_record= the call consumes one read per text per arm evaluated,
(3 + N) x (target + retention), checked before the model loads and
consumed only after the artifact is written, never on a dry run.
Missing model/gate/text files fail --check (suffixed and
suffix-less) and --run naming them; malformed artifact, unknown
tensor, shape mismatch and bad random_controls/seed fail loudly.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import gated_delta as gdelta  # noqa: E402
from engine import paired_eval as peval  # noqa: E402
from engine import wsplang  # noqa: E402

TENSOR = "model.layers.0.mlp.down_proj.weight"  # shape (16, 32) below


def _tiny_model(tmp_path, name="tiny_model"):
    """A tiny random Llama (round-44/45/51/55 precedent) saved as a
    SafeTensors dir with a tiny WordLevel tokenizer beside it."""
    torch.manual_seed(7)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=3, num_attention_heads=2,
                      num_key_value_heads=2)
    model = LlamaForCausalLM(cfg).eval()
    d = tmp_path / name
    model.save_pretrained(str(d))
    vocab = {"[UNK]": 0, **{f"t{i}": i for i in range(1, 64)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(str(d))
    return d


def _gate_artifact(tmp_path, name="gate.npz", seed=3, scale=0.05, **over):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=32)
    w /= np.linalg.norm(w)
    delta = rng.normal(size=(16, 32)) * scale
    spec = {"gate_direction": w, "threshold": np.float64(0.0),
            "temperature": np.float64(0.5), "delta": delta}
    spec.update(over)
    p = tmp_path / name
    np.savez(p, **spec)
    return p


def _texts(tmp_path, lines, name):
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _sets(tmp_path):
    target = _texts(tmp_path, ["t5 t6 t7 t8", "t9 t10 t11 t12"], "target.txt")
    retention = _texts(tmp_path,
                       ["t20 t21 t22 t23", "t30 t31 t32 t33", "t40 t41 t42 t43"],
                       "retention.txt")
    return target, retention


def _run_prog(tmp_path, steps_text, out_name, dry_run=False):
    code = f"""experiment test_round56:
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
        out_dir=str(tmp_path / out_name), dry_run=dry_run,
    )


def _check_prog(tmp_path, steps_text):
    code = f"""experiment test_round56_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


def _spec(seed=3):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=32)
    w /= np.linalg.norm(w)
    return {"gate_direction": w, "threshold": 0.0, "temperature": 0.5,
            "delta": rng.normal(size=(16, 32)) * 0.05}


def test_hook_exactness_and_formula():
    """Round 56: gate forced 0 returns the module output exactly,
    forced 1 adds exactly x @ dW.T, and the live gate matches the
    sigmoid formula per token position; the hook is removed after."""
    torch.manual_seed(1)
    lin = torch.nn.Linear(32, 16, bias=True).eval()
    spec = _spec()
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        base = lin(x)
        with gdelta.GatedDeltaHook(lin, spec, gate_override=0.0):
            assert torch.equal(lin(x), base)
        dW = torch.as_tensor(spec["delta"], dtype=x.dtype)
        with gdelta.GatedDeltaHook(lin, spec, gate_override=1.0):
            assert torch.equal(lin(x), base + x @ dW.T)
        with gdelta.GatedDeltaHook(lin, spec) as hook:
            out = lin(x)
            scores = x.double() @ torch.as_tensor(spec["gate_direction"])
            g = torch.sigmoid((scores - 0.0) / 0.5)
            expected = base + g.float().unsqueeze(-1) * (x @ dW.T)
            assert torch.allclose(out, expected, atol=1e-6)
            assert hook.gate_mean == pytest.approx(float(g.mean()), abs=1e-9)
        assert torch.equal(lin(x), base)  # hook removed


def test_hook_gate_separates_clusters():
    """Round 56: inputs along +w open the gate, along -w close it —
    the serving-time separation the dump fit promises."""
    lin = torch.nn.Linear(32, 16, bias=False).eval()
    spec = _spec()
    w = torch.as_tensor(spec["gate_direction"], dtype=torch.float32)
    with torch.no_grad():
        with gdelta.GatedDeltaHook(lin, spec) as hook:
            lin((3.0 * w).reshape(1, 1, 32))
            assert hook.gate_mean > 0.99
            hook.reset_stats()
            lin((-3.0 * w).reshape(1, 1, 32))
            assert hook.gate_mean < 0.01


def test_artifact_validation(tmp_path):
    """Round 56: malformed artifacts fail loudly naming the key —
    missing keys, zero direction, shape mismatch, bad temperature,
    non-finite delta; header reading agrees on shapes."""
    good = _gate_artifact(tmp_path)
    spec = gdelta.load_gate_artifact(str(good))
    assert spec["d_out"] == 16 and spec["d_in"] == 32
    assert spec["delta_norm"] > 0
    assert gdelta.read_gate_header(str(good)) == {"d_out": 16, "d_in": 32}
    cases = [
        ({"threshold": np.float64(0.0)}, "missing"),  # only one key kept below
    ]
    p = tmp_path / "only_threshold.npz"
    np.savez(p, threshold=np.float64(0.0))
    with pytest.raises(ValueError, match="missing required"):
        gdelta.load_gate_artifact(str(p))
    with pytest.raises(ValueError, match="missing required"):
        gdelta.read_gate_header(str(p))
    bad = [
        ({"gate_direction": np.zeros(32)}, "zero"),
        ({"gate_direction": np.ones(31)}, "d_in"),
        ({"temperature": np.float64(0.0)}, "temperature"),
        ({"temperature": np.float64(-1.0)}, "temperature"),
        ({"threshold": np.float64(np.inf)}, "threshold"),
        ({"delta": np.full((16, 32), np.nan)}, "non-finite"),
        ({"delta": np.zeros((16, 31))}, "d_in"),
    ]
    for over, needle in bad:
        p = _gate_artifact(tmp_path, name="bad.npz", **over)
        with pytest.raises(ValueError, match=needle):
            gdelta.load_gate_artifact(str(p))
    with pytest.raises(ValueError, match="not found"):
        gdelta.load_gate_artifact(str(tmp_path / "nope.npz"))
    with pytest.raises(ValueError, match="not a .npz"):
        gdelta.load_gate_artifact(str(_texts(tmp_path, ["x"], "gate.txt")))
    assert cases  # documented above; kept minimal


def test_hook_rejects_bad_module_and_override():
    """Round 56: non-Linear module, shape mismatch and out-of-range
    gate_override fail loudly before any forward."""
    spec = _spec()
    with pytest.raises(ValueError, match="not an nn.Linear"):
        gdelta.GatedDeltaHook(torch.nn.ReLU(), spec)
    with pytest.raises(ValueError, match="does not match"):
        gdelta.GatedDeltaHook(torch.nn.Linear(16, 16), spec)
    with pytest.raises(ValueError, match="gate_override"):
        gdelta.GatedDeltaHook(torch.nn.Linear(32, 16), spec, gate_override=1.5)
    with pytest.raises(ValueError, match="delta_override shape"):
        gdelta.GatedDeltaHook(torch.nn.Linear(32, 16), spec,
                              delta_override=np.zeros((4, 4)))


def test_forgetting_verdict_rule():
    """Round 56: the claim needs BOTH comparisons; either failure is
    a negative verdict, however close."""
    v = gdelta.forgetting_verdict(-0.01, 0.05, np.array([0.0, 0.02, -0.005]))
    assert v["forgetting_reduction_claimed"] is True
    v = gdelta.forgetting_verdict(0.01, 0.05, np.array([-0.02, 0.0]))
    assert v["gated_beats_ungated_retention"] is True
    assert v["gated_beats_controls_retention"] is False
    assert v["forgetting_reduction_claimed"] is False
    v = gdelta.forgetting_verdict(0.06, 0.05, np.array([0.1, 0.2]))
    assert v["forgetting_reduction_claimed"] is False
    with pytest.raises(ValueError, match="non-empty"):
        gdelta.forgetting_verdict(0.0, 0.1, np.array([]))


def test_op_artifact_and_figures(tmp_path):
    """Round 56: the op writes target_gated_deltas first, arm/control
    matrices of the right shapes, figures that recompute from the
    artifact, gate means in [0, 1] and a consistent verdict."""
    d = _tiny_model(tmp_path)
    gate = _gate_artifact(tmp_path)
    target, retention = _sets(tmp_path)
    results = _run_prog(
        tmp_path,
        f"    step gated_delta_eval model={d} gate={gate} tensor={TENSOR} "
        f"target={target} retention={retention} random_controls=4 seed=11 "
        f"out={tmp_path}/gated.npz",
        "prod_out")
    assert results[0]["status"] == "ok", results
    r = results[0]["result"]
    assert r["tensor"] == TENSOR and r["n_reads"] == (3 + 4) * 5
    assert 0.0 <= r["gate_mean_target"] <= 1.0
    assert 0.0 <= r["gate_mean_retention"] <= 1.0
    assert r["weights_modified"] is False
    with np.load(tmp_path / "gated.npz") as data:
        assert data.files[0] == "target_gated_deltas"
        assert data["target_gated_deltas"].shape == (2,)
        assert data["retention_gated_deltas"].shape == (3,)
        assert data["target_control_deltas"].shape == (4, 2)
        assert data["retention_control_deltas"].shape == (4, 3)
        for name in ("target", "retention"):
            for arm in ("ungated", "gated"):
                st = peval.paired_stats(data[f"{name}_{arm}_deltas"],
                                        data[f"{name}_control_deltas"])
                assert r[f"{name}_{arm}_mean_delta"] == pytest.approx(st["mean_delta"])
                assert r[f"{name}_{arm}_percentile"] == pytest.approx(st["percentile"])
        verdict = gdelta.forgetting_verdict(
            r["retention_gated_mean_delta"], r["retention_ungated_mean_delta"],
            data["retention_control_deltas"].mean(axis=1))
        assert r["forgetting_reduction_claimed"] is verdict["forgetting_reduction_claimed"]
        assert int(data["forgetting_reduction_claimed"]) == int(
            verdict["forgetting_reduction_claimed"])
        assert float(data["delta_norm"]) == pytest.approx(r["delta_norm"])


def test_seed_reproducibility(tmp_path):
    """Round 56: same seed -> identical control deltas; different
    seed -> different controls, same arm deltas."""
    d = _tiny_model(tmp_path)
    gate = _gate_artifact(tmp_path)
    target, retention = _sets(tmp_path)
    for tag, seed in (("a", 5), ("b", 5), ("c", 6)):
        res = _run_prog(
            tmp_path,
            f"    step gated_delta_eval model={d} gate={gate} tensor={TENSOR} "
            f"target={target} retention={retention} random_controls=3 seed={seed} "
            f"out={tmp_path}/gated_{tag}.npz",
            f"prod_{tag}_out")
        assert res[0]["status"] == "ok", res
    with np.load(tmp_path / "gated_a.npz") as a, \
            np.load(tmp_path / "gated_b.npz") as b, \
            np.load(tmp_path / "gated_c.npz") as c:
        assert np.array_equal(a["target_control_deltas"], b["target_control_deltas"])
        assert not np.array_equal(a["target_control_deltas"], c["target_control_deltas"])
        assert np.array_equal(a["target_gated_deltas"], c["target_gated_deltas"])


def test_pass_record_accounting(tmp_path):
    """Round 56: pass_record consumes one read per text per arm
    evaluated, (3 + N) x texts, and refuses before running when the
    budget cannot cover it."""
    d = _tiny_model(tmp_path)
    gate = _gate_artifact(tmp_path)
    target, retention = _sets(tmp_path)
    ledger = tmp_path / "pass.json"
    res = _run_prog(
        tmp_path,
        f"    step gated_delta_eval model={d} gate={gate} tensor={TENSOR} "
        f"target={target} retention={retention} random_controls=2 "
        f"pass_record={ledger} out={tmp_path}/gated_p.npz",
        "prod_p_out")
    assert res[0]["result"]["pass_read"] == (3 + 2) * 5
    assert json.loads(ledger.read_text())["read"] == 25
    full = tmp_path / "pass_full.json"
    full.write_text(json.dumps({"generated": 0, "read": 1010,
                                "budget_generated": 512, "budget_read": 1024}),
                    encoding="utf-8")
    res = _run_prog(
        tmp_path,
        f"    step gated_delta_eval model={d} gate={gate} tensor={TENSOR} "
        f"target={target} retention={retention} random_controls=2 "
        f"pass_record={full} out={tmp_path}/gated_full.npz",
        "prod_full_out")
    assert res[0]["status"] == "error" and "pass budget exhausted" in res[0]["error"]
    assert json.loads(full.read_text())["read"] == 1010
    assert not (tmp_path / "gated_full.npz").exists()


def test_missing_files_fail_check(tmp_path):
    """Round 56: missing model dir or gate/target/retention files
    fail --check naming them, suffixed and suffix-less; an hf:
    reference and a malformed gate artifact fail --check too."""
    d = _tiny_model(tmp_path)
    gate = _gate_artifact(tmp_path)
    target, retention = _sets(tmp_path)
    base = f"model={d} gate={gate} tensor={TENSOR} target={target} retention={retention}"
    cases = [
        (f"model={tmp_path}/no_such_model gate={gate} tensor={TENSOR} target={target} retention={retention}",
         "no_such_model"),
        (f"model={d} gate={tmp_path}/missing_gate.npz tensor={TENSOR} target={target} retention={retention}",
         "missing_gate"),
        (f"model={d} gate={tmp_path}/missing_gate tensor={TENSOR} target={target} retention={retention}",
         "missing_gate"),
        (f"model={d} gate={gate} tensor={TENSOR} target={tmp_path}/missing_target.txt retention={retention}",
         "missing_target"),
        (f"model={d} gate={gate} tensor={TENSOR} target={tmp_path}/missing_target retention={retention}",
         "missing_target"),
        (f"model={d} gate={gate} tensor={TENSOR} target={target} retention={tmp_path}/missing_retention.txt",
         "missing_retention"),
        (f"model={d} gate={gate} tensor={TENSOR} target={target} retention={tmp_path}/missing_retention",
         "missing_retention"),
        (f"model=hf:org/model gate={gate} tensor={TENSOR} target={target} retention={retention}",
         "hf:"),
    ]
    for args, needle in cases:
        errors, _w = _check_prog(
            tmp_path, f"    step gated_delta_eval {args} out={tmp_path}/g.npz")
        assert any(needle in e for e in errors), (args, errors)
    broken = tmp_path / "broken_gate.npz"
    np.savez(broken, threshold=np.float64(0.0))
    errors, _w = _check_prog(
        tmp_path,
        f"    step gated_delta_eval model={d} gate={broken} tensor={TENSOR} "
        f"target={target} retention={retention} out={tmp_path}/g.npz")
    assert any("missing required" in e for e in errors), errors
    errors, _w = _check_prog(
        tmp_path, f"    step gated_delta_eval {base} random_controls=4 seed=1 out={tmp_path}/g.npz")
    assert not errors, errors


def test_missing_and_bad_fail_run(tmp_path):
    """Round 56: --run fails loudly naming missing files/dirs, an
    hf: reference, bad random_controls/seed, unknown tensor, shape
    mismatch, zero delta and one-token texts."""
    d = _tiny_model(tmp_path)
    gate = _gate_artifact(tmp_path)
    target, retention = _sets(tmp_path)
    short = _texts(tmp_path, ["t5"], "short.txt")
    zero = _gate_artifact(tmp_path, name="zero_gate.npz",
                          delta=np.zeros((16, 32)))
    base = f"model={d} gate={gate} tensor={TENSOR} target={target} retention={retention}"
    cases = [
        (f"model={d} gate={tmp_path}/no_gate.npz tensor={TENSOR} target={target} retention={retention}",
         "no_gate"),
        (f"model={d} gate={gate} tensor={TENSOR} target={tmp_path}/no_target.txt retention={retention}",
         "no_target"),
        (f"model={d} gate={gate} tensor={TENSOR} target={target} retention={tmp_path}/no_retention",
         "no_retention"),
        (f"model={tmp_path}/no_model gate={gate} tensor={TENSOR} target={target} retention={retention}",
         "no_model"),
        (f"model=hf:org/model gate={gate} tensor={TENSOR} target={target} retention={retention}",
         "hf:"),
        (f"{base} random_controls=0", "random_controls"),
        (f"{base} random_controls=x", "random_controls"),
        (f"{base} seed=x", "seed"),
        (f"model={d} gate={gate} tensor=model.layers.9.mlp.down_proj.weight target={target} retention={retention}",
         "not found in model"),
        (f"model={d} gate={gate} tensor=model.layers.0.self_attn.q_proj.weight target={target} retention={retention}",
         "does not match"),
        (f"model={d} gate={zero} tensor={TENSOR} target={target} retention={retention}",
         "delta is zero"),
        (f"model={d} gate={gate} tensor={TENSOR} target={short} retention={retention}",
         "at least 2"),
    ]
    for args, needle in cases:
        res = _run_prog(
            tmp_path, f"    step gated_delta_eval {args} out={tmp_path}/g_m.npz",
            "prod_m_out")
        assert res[0]["status"] == "error" and needle in res[0]["error"], (args, res)


def test_bad_arguments_fail_check(tmp_path):
    """Round 56: bad random_controls/seed values fail --check too,
    not only --run."""
    d = _tiny_model(tmp_path)
    gate = _gate_artifact(tmp_path)
    target, retention = _sets(tmp_path)
    base = f"model={d} gate={gate} tensor={TENSOR} target={target} retention={retention}"
    for bad, needle in (("random_controls=0", "random_controls"),
                        ("random_controls=-2", "random_controls"),
                        ("random_controls=x", "random_controls"),
                        ("seed=x", "seed")):
        errors, _w = _check_prog(
            tmp_path, f"    step gated_delta_eval {base} {bad} out={tmp_path}/g.npz")
        assert any(needle in e for e in errors), (bad, errors)


def test_dry_run_simulated_and_no_consume(tmp_path):
    """Round 56: dry run reports simulated with counts, gate shapes
    and the read accounting, writes nothing, consumes no budget,
    and does not load the model; a missing gate fails dry run."""
    d = _tiny_model(tmp_path)
    gate = _gate_artifact(tmp_path)
    target, retention = _sets(tmp_path)
    ledger = tmp_path / "pass_dry.json"
    results = _run_prog(
        tmp_path,
        f"    step gated_delta_eval model={d} gate={gate} tensor={TENSOR} "
        f"target={target} retention={retention} random_controls=8 "
        f"pass_record={ledger} out={tmp_path}/gated_dry.npz",
        "prod_dry_out", dry_run=True)
    assert results[0]["status"] == "simulated"
    r = results[0]["result"]
    assert r["written_to_disk"] is False
    assert r["n_target"] == 2 and r["n_retention"] == 3
    assert r["d_out"] == 16 and r["d_in"] == 32
    assert r["n_reads"] == (3 + 8) * 5 and r["pass_read"] == 0
    assert not (tmp_path / "gated_dry.npz").exists()
    assert not ledger.exists()
    results = _run_prog(
        tmp_path,
        f"    step gated_delta_eval model={d} gate={tmp_path}/no_gate.npz "
        f"tensor={TENSOR} target={target} retention={retention} "
        f"out={tmp_path}/gated_dry2.npz",
        "prod_dry2_out", dry_run=True)
    assert results[0]["status"] == "error" and "no_gate" in results[0]["error"]


def test_registry_tier_and_backend(tmp_path):
    """Round 56: gated_delta_eval is implemented, read-only,
    experimental tier, backend any — it reports, never writes
    weights."""
    reg = wsplang.OP_REGISTRY["gated_delta_eval"]
    assert reg["implemented"] is True
    assert reg["read_only"] is True
    assert reg["tier"] == "experimental"
    assert reg["backend"] == "any"
    assert "gate" in reg["arguments"]["required"]
    assert "random_controls" in reg["arguments"]["allowed"]
