"""test_wsplang_round51_retention_gate.py — Round 51: the retention
gate for an edit candidate.

Background: rounds 44/45 measure one text before/after an edit
(surprisal_probe / generate_probe) with WSP-Harness pass accounting,
but nothing gated a candidate on inputs where no change was
requested, so a target improvement could be reported while retention
silently degraded (demonstrated on the real perturbed Qwen2.5-0.5B:
pool mean delta -0.0008 nats while 4 of 12 texts degraded, worst
+0.0404). DriveSurgeon (arXiv:2612.16385) only lets the agent submit
a candidate that passes retention checks; UnWSP (arXiv:2612.16657)
and Patient World Models (arXiv:2612.13763) show edits fixing what
was asked and degrading what was not.

Semantics pinned here (spec 0.7 §9.16): `retention_gate` measures
mean per-token surprisal of every text in target= and retention=
(one text per line) under model= and model_after=; the verdict is
pass only if the retention mean delta is <= max_retention_delta
(required), every retention text stays <= max_retention_item_delta
when given, and the target mean delta reaches
-min_target_improvement when given. A failed verdict writes the
artifact, consumes the ledger, then stops the program
(guard_failed; later steps are skipped_by_guard). With pass_record=
the call consumes one read per text (target + retention), checked
before any model loads and consumed only after the artifact is
written, never on a dry run. Missing model/model_after dirs or
target/retention files fail --check (suffixed and suffix-less) and
--run naming them; bad thresholds fail loudly.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang  # noqa: E402


def _tiny_model(tmp_path, name="tiny_model", scale_layer0=1.0):
    """A tiny random Llama (round-44/45 precedent) saved as a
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
    code = f"""experiment test_round51:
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
    code = f"""experiment test_round51_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


def test_pass_identical_candidate(tmp_path):
    """Round 51: an unchanged candidate (model_after = model) has zero
    deltas and passes a zero threshold; `retention_deltas` is the
    first key of the .npz and the result figures recompute from it."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    results = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={d} target={target} "
        f"retention={retention} max_retention_delta=0 min_target_improvement=0 "
        f"out={tmp_path}/gate.npz",
        "prod_out")
    assert results[0]["status"] == "ok"
    r = results[0]["result"]
    assert r["verdict"] == "pass" and r["gate_passed"] is True
    assert r["n_target"] == 2 and r["n_retention"] == 3
    assert r["target_mean_delta"] == 0.0 and r["retention_mean_delta"] == 0.0
    assert r["retention_worst_delta"] == 0.0
    with np.load(tmp_path / "gate.npz") as data:
        assert data.files[0] == "retention_deltas"
        assert np.array_equal(data["retention_deltas"], np.zeros(3))
        assert np.array_equal(data["target_deltas"], np.zeros(2))
        assert int(data["gate_passed"]) == 1 and str(data["verdict"]) == "pass"
        assert float(data["retention_mean_delta"]) == float(data["retention_deltas"].mean())


def test_fail_mean_threshold_stops_program(tmp_path):
    """Round 51: a candidate whose retention mean delta exceeds the
    threshold fails loudly (guard_failed, error naming the figures),
    still writes the artifact, and later steps do not run."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_after", scale_layer0=5.0)
    target, retention = _sets(tmp_path)
    toks = tmp_path / "toks.npy"
    np.save(toks, np.asarray([5, 6, 7], dtype=np.int64))
    results = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={da} target={target} "
        f"retention={retention} max_retention_delta=0 out={tmp_path}/gate_f.npz\n"
        f"    step surprisal_probe model={d} tokens={toks} out={tmp_path}/after.npz",
        "prod_f_out")
    assert results[0]["status"] == "guard_failed"
    assert "retention_gate failed" in results[0]["error"]
    assert "retention mean delta" in results[0]["error"]
    r = results[0]["result"]
    assert r["verdict"] == "fail" and r["gate_passed"] is False
    assert r["retention_mean_delta"] > 0
    assert (tmp_path / "gate_f.npz").exists()
    assert results[1]["status"] == "skipped_by_guard"
    assert not (tmp_path / "after.npz").exists()


def test_fail_item_threshold_only(tmp_path):
    """Round 51: the mean can pass while one retention text blows up;
    max_retention_item_delta catches exactly that."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_after", scale_layer0=5.0)
    target, retention = _sets(tmp_path)
    results = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={da} target={target} "
        f"retention={retention} max_retention_delta=1 max_retention_item_delta=0.001 "
        f"out={tmp_path}/gate_i.npz",
        "prod_i_out")
    assert results[0]["status"] == "guard_failed"
    assert "worst retention text delta" in results[0]["error"]
    assert "retention mean delta" not in results[0]["error"]
    r = results[0]["result"]
    assert r["retention_mean_delta"] <= 1 < r["retention_worst_delta"] + 1
    assert r["retention_worst_delta"] > 0.001


def test_fail_min_target_improvement(tmp_path):
    """Round 51: retention can pass while the target does not improve
    enough; min_target_improvement catches that side of the gate."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    results = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={d} target={target} "
        f"retention={retention} max_retention_delta=0 min_target_improvement=0.01 "
        f"out={tmp_path}/gate_t.npz",
        "prod_t_out")
    assert results[0]["status"] == "guard_failed"
    assert "min_target_improvement" in results[0]["error"]
    assert results[0]["result"]["target_mean_delta"] == 0.0


def test_pass_record_consumes_per_text(tmp_path):
    """Round 51: with pass_record= the call consumes one read per
    text (target + retention) and reports the remainder; a failed
    verdict still consumes, because the measurement happened."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_after", scale_layer0=5.0)
    target, retention = _sets(tmp_path)
    ledger = tmp_path / "pass.json"
    results = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={d} target={target} "
        f"retention={retention} max_retention_delta=0 pass_record={ledger} "
        f"out={tmp_path}/gate_p.npz",
        "prod_p_out")
    assert results[0]["result"]["pass_read"] == 5
    assert results[0]["result"]["pass_read_remaining"] == 1024 - 5
    assert json.loads(ledger.read_text())["read"] == 5
    results = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={da} target={target} "
        f"retention={retention} max_retention_delta=0 pass_record={ledger} "
        f"out={tmp_path}/gate_p2.npz",
        "prod_p2_out")
    assert results[0]["status"] == "guard_failed"
    assert json.loads(ledger.read_text())["read"] == 10


def test_pass_record_refusal(tmp_path):
    """Round 51: a set that would exceed the read budget is refused
    before anything runs — no artifact, no consumption; a dry run
    with an exhausted budget fails the same way."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    ledger = tmp_path / "pass_full.json"
    ledger.write_text(json.dumps({"generated": 0, "read": 1020,
                                  "budget_generated": 512, "budget_read": 1024}),
                      encoding="utf-8")
    res = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={d} target={target} "
        f"retention={retention} max_retention_delta=0 pass_record={ledger} "
        f"out={tmp_path}/gate_full.npz",
        "prod_full_out")
    assert res[0]["status"] == "error" and "pass budget exhausted" in res[0]["error"]
    assert json.loads(ledger.read_text())["read"] == 1020
    assert not (tmp_path / "gate_full.npz").exists()
    res = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={d} target={target} "
        f"retention={retention} max_retention_delta=0 pass_record={ledger} "
        f"out={tmp_path}/gate_dryfull.npz",
        "prod_dryfull_out", dry_run=True)
    assert res[0]["status"] == "error" and "pass budget exhausted" in res[0]["error"]
    assert json.loads(ledger.read_text())["read"] == 1020


def test_malformed_pass_record_fails_run(tmp_path):
    """Round 51: a malformed ledger fails --run naming the file."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    res = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={d} target={target} "
        f"retention={retention} max_retention_delta=0 pass_record={bad} "
        f"out={tmp_path}/gate_bad.npz",
        "prod_bad_out")
    assert res[0]["status"] == "error" and "pass_record" in res[0]["error"]


def test_missing_files_fail_check(tmp_path):
    """Round 51: a missing model/model_after dir or target/retention
    file fails --check naming it, with and without a suffix."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    base = f"model={d} model_after={d} target={target} retention={retention} max_retention_delta=0"
    errors, _w = _check_prog(
        tmp_path,
        f"    step retention_gate model={tmp_path}/no_such_model model_after={d} "
        f"target={target} retention={retention} max_retention_delta=0 out={tmp_path}/g.npz")
    assert any("no_such_model" in e for e in errors), errors
    errors, _w = _check_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={tmp_path}/no_such_after "
        f"target={target} retention={retention} max_retention_delta=0 out={tmp_path}/g.npz")
    assert any("no_such_after" in e for e in errors), errors
    for missing in ("missing_target.txt", "missing_target"):
        errors, _w = _check_prog(
            tmp_path,
            f"    step retention_gate model={d} model_after={d} "
            f"target={tmp_path}/{missing} retention={retention} "
            f"max_retention_delta=0 out={tmp_path}/g.npz")
        assert any("artefacto inexistente" in e and "missing_target" in e for e in errors), errors
    for missing in ("missing_retention.txt", "missing_retention"):
        errors, _w = _check_prog(
            tmp_path,
            f"    step retention_gate model={d} model_after={d} target={target} "
            f"retention={tmp_path}/{missing} max_retention_delta=0 out={tmp_path}/g.npz")
        assert any("artefacto inexistente" in e and "missing_retention" in e for e in errors), errors
    errors, _w = _check_prog(
        tmp_path,
        f"    step retention_gate model=hf:org/model model_after={d} target={target} "
        f"retention={retention} max_retention_delta=0 out={tmp_path}/g.npz")
    assert any("hf:" in e for e in errors), errors
    errors, _w = _check_prog(tmp_path, f"    step retention_gate {base} out={tmp_path}/g.npz")
    assert not errors, errors


def test_missing_files_fail_run(tmp_path):
    """Round 51: --run fails loudly naming the missing target file,
    retention file, model_after dir, and an hf: model reference."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    cases = [
        (f"model={d} model_after={d} target={tmp_path}/no_target.txt retention={retention}",
         "no_target"),
        (f"model={d} model_after={d} target={target} retention={tmp_path}/no_retention",
         "no_retention"),
        (f"model={d} model_after={tmp_path}/no_after target={target} retention={retention}",
         "no_after"),
        (f"model=hf:org/model model_after={d} target={target} retention={retention}",
         "hf:"),
    ]
    for args, needle in cases:
        res = _run_prog(
            tmp_path,
            f"    step retention_gate {args} max_retention_delta=0 out={tmp_path}/g_m.npz",
            "prod_m_out")
        assert res[0]["status"] == "error" and needle in res[0]["error"], (args, res)


def test_bad_thresholds_fail_run(tmp_path):
    """Round 51: negative or non-numeric thresholds fail --run naming
    the argument; a missing max_retention_delta is a validation
    error (the gate needs a stated threshold)."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    base = f"model={d} model_after={d} target={target} retention={retention}"
    for bad, key in (("max_retention_delta=-1", "max_retention_delta"),
                     ("max_retention_delta=x", "max_retention_delta"),
                     ("max_retention_delta=0 max_retention_item_delta=-0.5",
                      "max_retention_item_delta"),
                     ("max_retention_delta=0 min_target_improvement=-1",
                      "min_target_improvement")):
        res = _run_prog(tmp_path,
                        f"    step retention_gate {base} {bad} out={tmp_path}/g_b.npz",
                        "prod_b_out")
        assert res[0]["status"] == "error" and key in res[0]["error"], (bad, res)
    code = f"""experiment test_round51_nothreshold:
budgets:
    allow_write = true
steps:
    step retention_gate {base} out={tmp_path}/g_n.npz
"""
    prog = wsplang.parse_args_lines(code)
    _steps, errors = wsplang.validate(prog)
    assert any("max_retention_delta" in e for e in errors), errors


def test_empty_and_short_texts_fail_run(tmp_path):
    """Round 51: an empty retention file and a one-token text fail
    --run naming the file (a text needs a predicted position)."""
    d = _tiny_model(tmp_path)
    target, _retention = _sets(tmp_path)
    empty = _texts(tmp_path, [], "empty_retention.txt")
    res = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={d} target={target} "
        f"retention={empty} max_retention_delta=0 out={tmp_path}/g_e.npz",
        "prod_e_out")
    assert res[0]["status"] == "error" and "empty_retention" in res[0]["error"]
    short = _texts(tmp_path, ["t5", "t20 t21 t22"], "short_retention.txt")
    res = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={d} target={target} "
        f"retention={short} max_retention_delta=0 out={tmp_path}/g_s.npz",
        "prod_s_out")
    assert res[0]["status"] == "error" and "short_retention" in res[0]["error"]


def test_dry_run_simulated_and_no_consume(tmp_path):
    """Round 51: dry run reports simulated with the set counts, writes
    nothing, consumes no budget, and does not load the models (a
    missing model dir still simulates — --check catches it)."""
    d = _tiny_model(tmp_path)
    target, retention = _sets(tmp_path)
    ledger = tmp_path / "pass_dry.json"
    results = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={d} target={target} "
        f"retention={retention} max_retention_delta=0 pass_record={ledger} "
        f"out={tmp_path}/gate_dry.npz",
        "prod_dry_out", dry_run=True)
    assert results[0]["status"] == "simulated"
    assert results[0]["result"]["written_to_disk"] is False
    assert results[0]["result"]["n_target"] == 2
    assert results[0]["result"]["n_retention"] == 3
    assert results[0]["result"]["pass_read"] == 0
    assert not (tmp_path / "gate_dry.npz").exists()
    assert not ledger.exists()
    results = _run_prog(
        tmp_path,
        f"    step retention_gate model={tmp_path}/no_such_model model_after={d} "
        f"target={target} retention={retention} max_retention_delta=0 "
        f"out={tmp_path}/gate_dry2.npz",
        "prod_dry2_out", dry_run=True)
    assert results[0]["status"] == "simulated"


def test_cross_op_surprisal_consistency(tmp_path):
    """Round 51: the per-text delta the gate reports for a retention
    text is the same measurement surprisal_probe reports on that
    text (mean delta, T=1.0) — one machinery, two readings."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_after", scale_layer0=5.0)
    target, retention = _sets(tmp_path)
    results = _run_prog(
        tmp_path,
        f"    step retention_gate model={d} model_after={da} target={target} "
        f"retention={retention} max_retention_delta=1 out={tmp_path}/gate_x.npz",
        "prod_x_out")
    with np.load(tmp_path / "gate_x.npz") as data:
        first_delta = float(data["retention_deltas"][0])
    text_file = _texts(tmp_path, ["t20 t21 t22 t23"], "one.txt")
    # surprisal_probe text= reads the whole file as one sequence.
    results = _run_prog(
        tmp_path,
        f"    step surprisal_probe model={d} model_after={da} text={text_file} "
        f"out={tmp_path}/surp_x.npz",
        "prod_sx_out")
    # Same measurement; the gate subtracts per-text means, the probe
    # averages per-token deltas, so they agree to float64 rounding.
    assert abs(results[0]["result"]["mean_delta"] - first_delta) < 1e-12


def test_registry_tier_and_backend(tmp_path):
    """Round 51: retention_gate is implemented, read-only, experimental
    tier, backend any — it reports a verdict, never writes weights."""
    reg = wsplang.OP_REGISTRY["retention_gate"]
    assert reg["implemented"] is True
    assert reg["read_only"] is True
    assert reg["tier"] == "experimental"
    assert reg["backend"] == "any"
    assert "max_retention_delta" in reg["arguments"]["required"]
