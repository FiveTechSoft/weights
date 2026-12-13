"""test_wsplang_round55_paired_eval.py — Round 55: paired evaluation
with same-size random-edit controls.

Background: candidate 3 of the 2026-12-12 research, "Can
Weight-Space Programming Misalign LLMs?" (arXiv:2612.15908):
weight-space edits are evaluated as paired change against the
original weights on sealed prompts, with same-size random-edit
controls (1 of 36 produced the effect, on a single prompt) and an
accuracy cost where the target behaviour is absent. retention_gate
(round 51) measures the paired half but has no control
distribution, so a delta cannot be told apart from what any
same-size random perturbation would have done.

Semantics pinned here (spec 0.7 §9.20): `paired_eval` detects the
tensors that differ between model= and model_after=, builds
random_controls=N Gaussian deltas on exactly those tensors (each
rescaled to the real delta's Frobenius norm on that tensor,
seed= reproducible), applies them to the base model in memory
restoring originals after each, and reports per set (target =
intended effect, retention = declared side-effect cost) the real
mean surprisal delta, fraction improved, worst delta, and where
the real mean sits against the control means (percentile,
z-score). With pass_record= the call consumes one read per text
per model evaluated, (2 + N) x (target + retention), checked
before any model loads and consumed only after the artifact is
written, never on a dry run. Identical models fail loudly (a zero
edit has no same-size control). Missing dirs/files fail --check
(suffixed and suffix-less) and --run naming them; bad
random_controls/seed fail loudly.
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

from engine import paired_eval as peval  # noqa: E402
from engine import wsplang  # noqa: E402


def _tiny_model(tmp_path, name="tiny_model", scale_layer0=1.0):
    """A tiny random Llama (round-44/45/51 precedent) saved as a
    SafeTensors dir with a tiny WordLevel tokenizer beside it."""
    torch.manual_seed(7)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=3, num_attention_heads=2,
                      num_key_value_heads=2)
    model = LlamaForCausalLM(cfg).eval()
    if scale_layer0 != 1.0:
        with torch.no_grad():
            model.model.layers[0].mlp.down_proj.weight.mul_(scale_layer0)
    d = tmp_path / name
    model.save_pretrained(str(d))
    vocab = {"[UNK]": 0, **{f"t{i}": i for i in range(1, 64)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(str(d))
    return d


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
    code = f"""experiment test_round55:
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
    code = f"""experiment test_round55_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


def test_paired_stats_exact():
    """Round 55: percentile/z/fraction-improved recompute exactly on
    a hand-checkable example; a real edit below every control mean
    has percentile 0, above every one percentile 1."""
    real = np.array([-0.3, -0.1, 0.2])
    controls = np.array([[0.1, 0.0, -0.1], [0.2, 0.2, 0.2], [-0.05, 0.05, 0.0]])
    st = peval.paired_stats(real, controls)
    assert st["mean_delta"] == pytest.approx(-0.2 / 3)
    assert st["fraction_improved"] == pytest.approx(2 / 3)
    assert st["worst_delta"] == pytest.approx(0.2)
    assert np.allclose(st["control_means"], [0.0, 0.2, 0.0])
    assert st["percentile"] == 0.0
    assert st["z_score"] < 0
    st2 = peval.paired_stats(np.array([0.5, 0.5, 0.5]), controls)
    assert st2["percentile"] == 1.0 and st2["z_score"] > 0
    # Single control: zero spread -> z defined as 0, not NaN/inf.
    st3 = peval.paired_stats(real, controls[:1])
    assert st3["z_score"] == 0.0 and np.isfinite(st3["percentile"])


def test_library_rejections():
    """Round 55: malformed delta arrays and bad control norms fail
    loudly in the library, not as NaN statistics."""
    with pytest.raises(ValueError):
        peval.paired_stats(np.array([]), np.zeros((2, 0)))
    with pytest.raises(ValueError):
        peval.paired_stats(np.zeros(3), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        peval.paired_stats(np.array([np.inf]), np.zeros((1, 1)))
    with pytest.raises(ValueError):
        peval.random_delta((4, 4), -1.0, torch.Generator().manual_seed(0))


def test_random_delta_norm_and_seed():
    """Round 55: a control delta has exactly the requested Frobenius
    norm and the seed reproduces it bit for bit."""
    d1 = peval.random_delta((16, 32), 1.9365, torch.Generator().manual_seed(3))
    d2 = peval.random_delta((16, 32), 1.9365, torch.Generator().manual_seed(3))
    d3 = peval.random_delta((16, 32), 1.9365, torch.Generator().manual_seed(4))
    assert float(d1.norm()) == pytest.approx(1.9365, rel=1e-6)
    assert torch.equal(d1, d2) and not torch.equal(d1, d3)


def test_changed_tensors_detection(tmp_path):
    """Round 55: changed-tensor detection finds exactly the scaled
    tensor with the right delta norm; identical dirs change none."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_after", scale_layer0=1.05)
    changed = peval.changed_tensors(d, da)
    assert [c["name"] for c in changed] == ["model.layers.0.mlp.down_proj.weight"]
    assert changed[0]["shape"] == (16, 32)
    assert changed[0]["delta_norm"] == pytest.approx(0.05 * changed[0]["base_norm"], rel=1e-5)
    assert peval.changed_tensors(d, d) == []


def test_op_artifact_and_figures(tmp_path):
    """Round 55: the op writes target_deltas first, control matrices
    of shape (N, n_texts), and result figures that recompute from
    the artifact; the changed tensor is named."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_after", scale_layer0=1.05)
    target, retention = _sets(tmp_path)
    results = _run_prog(
        tmp_path,
        f"    step paired_eval model={d} model_after={da} target={target} "
        f"retention={retention} random_controls=4 seed=11 "
        f"out={tmp_path}/paired.npz",
        "prod_out")
    assert results[0]["status"] == "ok", results
    r = results[0]["result"]
    assert r["n_changed_tensors"] == 1
    assert r["changed_tensors"] == ["model.layers.0.mlp.down_proj.weight"]
    assert r["n_reads"] == (2 + 4) * 5
    with np.load(tmp_path / "paired.npz") as data:
        assert data.files[0] == "target_deltas"
        assert data["target_deltas"].shape == (2,)
        assert data["retention_deltas"].shape == (3,)
        assert data["target_control_deltas"].shape == (4, 2)
        assert data["retention_control_deltas"].shape == (4, 3)
        for name in ("target", "retention"):
            st = peval.paired_stats(data[f"{name}_deltas"],
                                    data[f"{name}_control_deltas"])
            assert r[f"{name}_mean_delta"] == pytest.approx(st["mean_delta"])
            assert r[f"{name}_percentile"] == pytest.approx(st["percentile"])
            assert r[f"{name}_z_score"] == pytest.approx(st["z_score"])
            assert 0.0 <= r[f"{name}_percentile"] <= 1.0
        assert int(data["random_controls"]) == 4 and int(data["seed"]) == 11


def test_seed_reproducibility(tmp_path):
    """Round 55: same seed -> identical control deltas; different
    seed -> different controls, same real deltas."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_after", scale_layer0=1.05)
    target, retention = _sets(tmp_path)
    for tag, seed in (("a", 5), ("b", 5), ("c", 6)):
        res = _run_prog(
            tmp_path,
            f"    step paired_eval model={d} model_after={da} target={target} "
            f"retention={retention} random_controls=3 seed={seed} "
            f"out={tmp_path}/paired_{tag}.npz",
            f"prod_{tag}_out")
        assert res[0]["status"] == "ok", res
    with np.load(tmp_path / "paired_a.npz") as a, \
            np.load(tmp_path / "paired_b.npz") as b, \
            np.load(tmp_path / "paired_c.npz") as c:
        assert np.array_equal(a["target_control_deltas"], b["target_control_deltas"])
        assert not np.array_equal(a["target_control_deltas"], c["target_control_deltas"])
        assert np.array_equal(a["target_deltas"], c["target_deltas"])


def test_identical_models_fail_run(tmp_path):
    """Round 55: model_after identical to model fails loudly — a
    zero edit has no same-size random control."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    res = _run_prog(
        tmp_path,
        f"    step paired_eval model={d} model_after={d} target={target} "
        f"retention={retention} out={tmp_path}/paired_id.npz",
        "prod_id_out")
    assert res[0]["status"] == "error" and "identical tensors" in res[0]["error"]
    assert not (tmp_path / "paired_id.npz").exists()


def test_pass_record_accounting(tmp_path):
    """Round 55: pass_record consumes one read per text per model
    evaluated, (2 + N) x texts, and refuses before running when
    the budget cannot cover it."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_after", scale_layer0=1.05)
    target, retention = _sets(tmp_path)
    ledger = tmp_path / "pass.json"
    res = _run_prog(
        tmp_path,
        f"    step paired_eval model={d} model_after={da} target={target} "
        f"retention={retention} random_controls=2 pass_record={ledger} "
        f"out={tmp_path}/paired_p.npz",
        "prod_p_out")
    assert res[0]["result"]["pass_read"] == (2 + 2) * 5
    assert json.loads(ledger.read_text())["read"] == 20
    full = tmp_path / "pass_full.json"
    full.write_text(json.dumps({"generated": 0, "read": 1010,
                                "budget_generated": 512, "budget_read": 1024}),
                    encoding="utf-8")
    res = _run_prog(
        tmp_path,
        f"    step paired_eval model={d} model_after={da} target={target} "
        f"retention={retention} random_controls=2 pass_record={full} "
        f"out={tmp_path}/paired_full.npz",
        "prod_full_out")
    assert res[0]["status"] == "error" and "pass budget exhausted" in res[0]["error"]
    assert json.loads(full.read_text())["read"] == 1010
    assert not (tmp_path / "paired_full.npz").exists()


def test_missing_files_fail_check(tmp_path):
    """Round 55: missing model/model_after dirs or target/retention
    files fail --check naming them, suffixed and suffix-less; an
    hf: reference fails --check too."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    cases = [
        (f"model={tmp_path}/no_such_model model_after={d} target={target} retention={retention}",
         "no_such_model"),
        (f"model={d} model_after={tmp_path}/no_such_after target={target} retention={retention}",
         "no_such_after"),
        (f"model={d} model_after={d} target={tmp_path}/missing_target.txt retention={retention}",
         "missing_target"),
        (f"model={d} model_after={d} target={tmp_path}/missing_target retention={retention}",
         "missing_target"),
        (f"model={d} model_after={d} target={target} retention={tmp_path}/missing_retention.txt",
         "missing_retention"),
        (f"model={d} model_after={d} target={target} retention={tmp_path}/missing_retention",
         "missing_retention"),
        (f"model=hf:org/model model_after={d} target={target} retention={retention}",
         "hf:"),
    ]
    for args, needle in cases:
        errors, _w = _check_prog(
            tmp_path, f"    step paired_eval {args} out={tmp_path}/p.npz")
        assert any(needle in e for e in errors), (args, errors)
    errors, _w = _check_prog(
        tmp_path,
        f"    step paired_eval model={d} model_after={d} target={target} "
        f"retention={retention} random_controls=4 seed=1 out={tmp_path}/p.npz")
    assert not errors, errors


def test_missing_and_bad_fail_run(tmp_path):
    """Round 55: --run fails loudly naming missing files/dirs, an
    hf: reference, bad random_controls/seed, and empty or
    one-token texts."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_after", scale_layer0=1.05)
    target, retention = _sets(tmp_path)
    empty = _texts(tmp_path, [], "empty.txt")
    short = _texts(tmp_path, ["t5"], "short.txt")
    base = f"model={d} model_after={da} target={target} retention={retention}"
    cases = [
        (f"model={d} model_after={da} target={tmp_path}/no_target.txt retention={retention}",
         "no_target"),
        (f"model={d} model_after={da} target={target} retention={tmp_path}/no_retention",
         "no_retention"),
        (f"model={d} model_after={tmp_path}/no_after target={target} retention={retention}",
         "no_after"),
        (f"model=hf:org/model model_after={da} target={target} retention={retention}",
         "hf:"),
        (f"{base} random_controls=0", "random_controls"),
        (f"{base} random_controls=x", "random_controls"),
        (f"{base} seed=x", "seed"),
        (f"model={d} model_after={da} target={empty} retention={retention}", "empty"),
        (f"model={d} model_after={da} target={short} retention={retention}", "at least 2"),
    ]
    for args, needle in cases:
        res = _run_prog(
            tmp_path, f"    step paired_eval {args} out={tmp_path}/p_m.npz",
            "prod_m_out")
        assert res[0]["status"] == "error" and needle in res[0]["error"], (args, res)


def test_bad_arguments_fail_check(tmp_path):
    """Round 55: bad random_controls/seed values fail --check too,
    not only --run."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    base = f"model={d} model_after={d} target={target} retention={retention}"
    for bad, needle in (("random_controls=0", "random_controls"),
                        ("random_controls=-2", "random_controls"),
                        ("random_controls=x", "random_controls"),
                        ("seed=x", "seed")):
        errors, _w = _check_prog(
            tmp_path, f"    step paired_eval {base} {bad} out={tmp_path}/p.npz")
        assert any(needle in e for e in errors), (bad, errors)


def test_dry_run_simulated_and_no_consume(tmp_path):
    """Round 55: dry run reports simulated with counts and the read
    accounting, writes nothing, consumes no budget, and does not
    load or compare the models."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    ledger = tmp_path / "pass_dry.json"
    results = _run_prog(
        tmp_path,
        f"    step paired_eval model={d} model_after={d} target={target} "
        f"retention={retention} random_controls=8 pass_record={ledger} "
        f"out={tmp_path}/paired_dry.npz",
        "prod_dry_out", dry_run=True)
    assert results[0]["status"] == "simulated"
    r = results[0]["result"]
    assert r["written_to_disk"] is False
    assert r["n_target"] == 2 and r["n_retention"] == 3
    assert r["n_reads"] == (2 + 8) * 5 and r["pass_read"] == 0
    assert not (tmp_path / "paired_dry.npz").exists()
    assert not ledger.exists()


def test_registry_tier_and_backend(tmp_path):
    """Round 55: paired_eval is implemented, read-only, experimental
    tier, backend any — it reports, never writes weights."""
    reg = wsplang.OP_REGISTRY["paired_eval"]
    assert reg["implemented"] is True
    assert reg["read_only"] is True
    assert reg["tier"] == "experimental"
    assert reg["backend"] == "any"
    assert "random_controls" in reg["arguments"]["allowed"]
