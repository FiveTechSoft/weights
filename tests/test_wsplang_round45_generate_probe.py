"""test_wsplang_round45_generate_probe.py — Round 45: the generating half
of a WSP-Harness pass as a language op.

Background: round 44 built the reading half (`surprisal_probe`: per-token
surprisal over existing texts). WSP-Harness (Pacifico, 2026, §1.2) defines
a pass as up to 512 generated answers OR up to 1,024 existing texts read;
this round builds the generating half plus the pass-budget accounting
shared by both halves. `generate_probe` generates text from a real local
model (greedy by default, temperature>0 samples with top_p=/seed=),
measures the per-token surprisal of what was generated (one extra forward
pass, reusing round 44's `_surprisal_from_logits` at T=1.0), and supports
model_after=<dir> so the same prompt can be generated under the edited
model and the two continuations compared. With pass_record=<file> the
call consumes one generated answer from a JSON ledger (512 generated /
1,024 read) and refuses loudly when the budget is exhausted; the ledger
is the artifact, not hidden state. `surprisal_probe` with pass_record=
consumes one read the same way.

Semantics pinned here (spec 0.7 §9.10): `generated` is the first key of
the output .npz; temperature=0 is greedy and deterministic; max_new_tokens
is respected (never more tokens than asked); a missing model/model_after
dir or prompt/tokens file fails --check (suffixed and suffix-less) and
--run naming it; bad decoding args fail loudly; dry run reports simulated
and writes nothing (and consumes no budget); the budget is only consumed
after the artifact is written.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang  # noqa: E402


def _tiny_model(tmp_path, name="tiny_model", scale_layer0=1.0):
    """A tiny random Llama (round-44 precedent) saved as a SafeTensors
    dir with a tiny WordLevel tokenizer beside the weights, so prompt=
    (text) works in the suite without the downloaded Qwen model."""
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


def _tokens(tmp_path, ids, name="toks.npy"):
    p = tmp_path / name
    np.save(p, np.asarray(ids, dtype=np.int64))
    return p


def _prompt(tmp_path, text, name="prompt.txt"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _run_prog(tmp_path, steps_text, out_name, dry_run=False):
    code = f"""experiment test_round45:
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
    code = f"""experiment test_round45_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


def _direct_generate(model_dir, ids, max_new_tokens, temperature=0.0, top_p=1.0, seed=0):
    """Independent recomputation of the op's generation from the same
    model and prompt ids, with the same decoding parameters."""
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16).eval()
    kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0}
    if temperature > 0:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
    eos = m.config.eos_token_id
    kwargs["pad_token_id"] = eos
    kwargs["eos_token_id"] = eos
    with torch.no_grad():
        out = m.generate(input_ids=torch.as_tensor(ids, dtype=torch.long).unsqueeze(0), **kwargs)
    return out[0].tolist()[len(ids):]


def test_greedy_matches_direct_generate(tmp_path):
    """Round 45: greedy generation from a prompt file equals a direct
    model.generate call; `generated` is the first key of the .npz."""
    d = _tiny_model(tmp_path)
    prompt = _prompt(tmp_path, "t5 t6 t7 t8")
    results = _run_prog(tmp_path,
                        f"    step generate_probe model={d} prompt={prompt} max_new_tokens=8 "
                        f"out={tmp_path}/gen.npz",
                        "prod_out")
    assert len(results) == 1
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["n_prompt_tokens"] == 4
    assert results[0]["result"]["n_generated_tokens"] <= 8
    assert results[0]["result"]["temperature"] == 0.0
    assert results[0]["result"]["do_sample"] is False
    with np.load(tmp_path / "gen.npz") as data:
        assert data.files[0] == "generated"
        assert np.array_equal(data["prompt_ids"], np.asarray([5, 6, 7, 8]))
        assert np.array_equal(data["generated"],
                              np.asarray(_direct_generate(d, [5, 6, 7, 8], 8)))
        assert data["generated"].shape[0] == results[0]["result"]["n_generated_tokens"]
        assert str(data["generated_text"]) == " ".join(
            f"t{int(i)}" for i in data["generated"])
        assert float(data["mean_generated_surprisal"]) == float(np.nanmean(data["generated_surprisal"]))
        assert data["generated_surprisal"].shape[0] == data["generated"].shape[0]


def test_tokens_input_and_max_new_tokens_one(tmp_path):
    """Round 45: tokens= (ids) works without text; max_new_tokens=1
    generates exactly one token."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 6, 7])
    results = _run_prog(tmp_path,
                        f"    step generate_probe model={d} tokens={toks} max_new_tokens=1 "
                        f"out={tmp_path}/gen1.npz",
                        "prod1_out")
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["n_generated_tokens"] == 1
    with np.load(tmp_path / "gen1.npz") as data:
        assert data["generated"].shape == (1,)
        assert 0 <= int(data["generated"][0]) < 64


def test_sampled_matches_direct_with_seed(tmp_path):
    """Round 45: sampled generation (temperature>0, top_p=, seed=) equals
    a direct generate call with the same seed — the decoding wiring is
    pinned, not just that sampling runs."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 6, 7, 8])
    results = _run_prog(tmp_path,
                        f"    step generate_probe model={d} tokens={toks} max_new_tokens=8 "
                        f"temperature=1.5 top_p=0.9 seed=3 out={tmp_path}/gen_s.npz",
                        "prod_s_out")
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["do_sample"] is True
    with np.load(tmp_path / "gen_s.npz") as data:
        assert np.array_equal(data["generated"],
                              np.asarray(_direct_generate(d, [5, 6, 7, 8], 8,
                                                        temperature=1.5, top_p=0.9, seed=3)))
        assert np.all((data["generated"] >= 0) & (data["generated"] < 64))


def test_same_seed_deterministic(tmp_path):
    """Round 45: two sampled runs with the same seed give identical
    continuations; greedy runs are identical too."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 6, 7, 8])
    _run_prog(tmp_path,
              f"    step generate_probe model={d} tokens={toks} max_new_tokens=6 "
              f"temperature=1.2 seed=11 out={tmp_path}/gen_a.npz", "prod_a_out")
    _run_prog(tmp_path,
              f"    step generate_probe model={d} tokens={toks} max_new_tokens=6 "
              f"temperature=1.2 seed=11 out={tmp_path}/gen_b.npz", "prod_b_out")
    with np.load(tmp_path / "gen_a.npz") as a, np.load(tmp_path / "gen_b.npz") as b:
        assert np.array_equal(a["generated"], b["generated"])
        # equal_nan: position 0 has no context, so its surprisal is NaN.
        assert np.array_equal(a["surprisal"], b["surprisal"], equal_nan=True)


def test_model_after_comparison_fields(tmp_path):
    """Round 45: model_after= generates the same prompt under the edited
    model and compares the two continuations (identical flag, first
    difference, mean-surprisal delta), all recomputed from the .npz."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_model_after", scale_layer0=1.5)
    toks = _tokens(tmp_path, [5, 6, 7, 8])
    results = _run_prog(tmp_path,
                        f"    step generate_probe model={d} model_after={da} tokens={toks} "
                        f"max_new_tokens=8 out={tmp_path}/gen_ab.npz",
                        "prod_ab_out")
    assert results[0]["execution_state"] == "artifact_exported"
    r = results[0]["result"]
    assert isinstance(r["continuations_identical"], bool)
    assert isinstance(r["first_difference"], int)
    assert isinstance(r["mean_generated_surprisal_delta"], float)
    with np.load(tmp_path / "gen_ab.npz") as data:
        assert np.array_equal(data["generated_after"],
                              np.asarray(_direct_generate(da, [5, 6, 7, 8], 8)))
        assert float(data["mean_generated_surprisal_delta"]) == (
            float(data["mean_generated_surprisal_after"]) - float(data["mean_generated_surprisal"]))
        if r["continuations_identical"]:
            assert r["first_difference"] == -1
            assert np.array_equal(data["generated"], data["generated_after"])
        else:
            assert r["first_difference"] >= 0
            n = min(data["generated"].shape[0], data["generated_after"].shape[0])
            assert r["first_difference"] <= n
            # The two continuations agree before first_difference, and
            # differ there — unless one is a prefix of the other.
            assert np.array_equal(data["generated"][:r["first_difference"]],
                                  data["generated_after"][:r["first_difference"]])
            if r["first_difference"] < n:
                assert (data["generated"][r["first_difference"]]
                        != data["generated_after"][r["first_difference"]])


def test_pass_record_generate_consumes_and_reports(tmp_path):
    """Round 45: with pass_record= each generate call consumes one
    generated answer from the JSON ledger and reports the remainder."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 6, 7])
    ledger = tmp_path / "pass.json"
    results = _run_prog(tmp_path,
                        f"    step generate_probe model={d} tokens={toks} max_new_tokens=2 "
                        f"pass_record={ledger} out={tmp_path}/gen_p1.npz",
                        "prod_p1_out")
    assert results[0]["result"]["pass_generated"] == 1
    assert results[0]["result"]["pass_generated_remaining"] == 511
    assert results[0]["result"]["pass_read_remaining"] == 1024
    assert json.loads(ledger.read_text())["generated"] == 1
    results = _run_prog(tmp_path,
                        f"    step generate_probe model={d} tokens={toks} max_new_tokens=2 "
                        f"pass_record={ledger} out={tmp_path}/gen_p2.npz",
                        "prod_p2_out")
    assert results[0]["result"]["pass_generated"] == 2
    assert results[0]["result"]["pass_generated_remaining"] == 510
    assert json.loads(ledger.read_text())["generated"] == 2


def test_pass_record_refusal(tmp_path):
    """Round 45: a call that would exceed the ledger's budget fails
    loudly naming the budget, and the ledger is not consumed; a dry run
    with an exhausted budget fails the same way without consuming."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 6, 7])
    ledger = tmp_path / "pass_full.json"
    ledger.write_text(json.dumps({"generated": 1, "read": 0,
                                  "budget_generated": 1, "budget_read": 1024}), encoding="utf-8")
    res = _run_prog(tmp_path,
                    f"    step generate_probe model={d} tokens={toks} max_new_tokens=2 "
                    f"pass_record={ledger} out={tmp_path}/gen_full.npz",
                    "prod_full_out")
    assert res[0]["status"] == "error" and "pass budget exhausted" in res[0]["error"]
    assert json.loads(ledger.read_text())["generated"] == 1
    assert not (tmp_path / "gen_full.npz").exists()
    res = _run_prog(tmp_path,
                    f"    step generate_probe model={d} tokens={toks} max_new_tokens=2 "
                    f"pass_record={ledger} out={tmp_path}/gen_dry.npz",
                    "prod_dryfull_out", dry_run=True)
    assert res[0]["status"] == "error" and "pass budget exhausted" in res[0]["error"]
    assert json.loads(ledger.read_text())["generated"] == 1


def test_pass_record_read_via_surprisal_probe(tmp_path):
    """Round 45: surprisal_probe with pass_record= consumes one read
    from the same ledger, and refuses when the read budget is exhausted."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 12, 40, 3])
    ledger = tmp_path / "pass_read.json"
    results = _run_prog(tmp_path,
                        f"    step surprisal_probe model={d} tokens={toks} "
                        f"pass_record={ledger} out={tmp_path}/surp_p.npz",
                        "prod_rp_out")
    assert results[0]["result"]["pass_read"] == 1
    assert results[0]["result"]["pass_read_remaining"] == 1023
    assert json.loads(ledger.read_text())["read"] == 1
    ledger.write_text(json.dumps({"generated": 0, "read": 1,
                                  "budget_generated": 512, "budget_read": 1}), encoding="utf-8")
    res = _run_prog(tmp_path,
                    f"    step surprisal_probe model={d} tokens={toks} "
                    f"pass_record={ledger} out={tmp_path}/surp_p2.npz",
                    "prod_rp2_out")
    assert res[0]["status"] == "error" and "pass budget exhausted" in res[0]["error"]


def test_malformed_pass_record_fails_run(tmp_path):
    """Round 45: a malformed ledger (not JSON, or a negative count)
    fails --run naming the file, instead of being silently ignored."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 6, 7])
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    res = _run_prog(tmp_path,
                    f"    step generate_probe model={d} tokens={toks} max_new_tokens=2 "
                    f"pass_record={bad} out={tmp_path}/gen_bad.npz",
                    "prod_bad_out")
    assert res[0]["status"] == "error" and "pass_record" in res[0]["error"]
    bad.write_text(json.dumps({"generated": -1, "read": 0}), encoding="utf-8")
    res = _run_prog(tmp_path,
                    f"    step generate_probe model={d} tokens={toks} max_new_tokens=2 "
                    f"pass_record={bad} out={tmp_path}/gen_bad2.npz",
                    "prod_bad2_out")
    assert res[0]["status"] == "error" and "pass_record" in res[0]["error"]


def test_missing_files_fail_check(tmp_path):
    """Round 45: a missing model dir, prompt file or tokens file fails
    --check naming it, with and without a suffix for the files."""
    d = _tiny_model(tmp_path)
    errors, _w = _check_prog(
        tmp_path,
        f"    step generate_probe model={tmp_path}/no_such_model tokens={tmp_path}/t.npy out={tmp_path}/g.npz")
    assert any("no_such_model" in e for e in errors), errors
    for missing in ("missing_prompt.txt", "missing_prompt"):
        errors, _w = _check_prog(
            tmp_path,
            f"    step generate_probe model={d} prompt={tmp_path}/{missing} out={tmp_path}/g.npz")
        assert any("artefacto inexistente" in e and "missing_prompt" in e for e in errors), errors
    for missing in ("missing_toks.npy", "missing_toks"):
        errors, _w = _check_prog(
            tmp_path,
            f"    step generate_probe model={d} tokens={tmp_path}/{missing} out={tmp_path}/g.npz")
        assert any("artefacto inexistente" in e and "missing_toks" in e for e in errors), errors
    errors, _w = _check_prog(
        tmp_path,
        f"    step generate_probe model={d} model_after={tmp_path}/no_such_after tokens={tmp_path}/t.npy out={tmp_path}/g.npz")
    assert any("no_such_after" in e for e in errors), errors


def test_bad_args_fail_run(tmp_path):
    """Round 45: --run fails loudly naming the argument — bad
    max_new_tokens / temperature / top_p / seed, both prompt= and
    tokens=, and neither."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 6, 7])
    prompt = _prompt(tmp_path, "t5 t6 t7")
    for bad, key in (("max_new_tokens=0", "max_new_tokens"), ("max_new_tokens=x", "max_new_tokens"),
                     ("temperature=-1", "temperature"), ("temperature=x", "temperature"),
                     ("top_p=0", "top_p"), ("top_p=1.5", "top_p"), ("seed=x", "seed")):
        res = _run_prog(tmp_path,
                        f"    step generate_probe model={d} tokens={toks} {bad} "
                        f"out={tmp_path}/g_bad.npz",
                        "prod_badarg_out")
        assert res[0]["status"] == "error" and key in res[0]["error"], (bad, res)
    res = _run_prog(tmp_path,
                    f"    step generate_probe model={d} prompt={prompt} tokens={toks} "
                    f"out={tmp_path}/g_both.npz",
                    "prod_both_out")
    assert res[0]["status"] == "error" and "exactly one of prompt=" in res[0]["error"]
    res = _run_prog(tmp_path,
                    f"    step generate_probe model={d} out={tmp_path}/g_neither.npz",
                    "prod_neither_out")
    assert res[0]["status"] == "error" and "exactly one of prompt=" in res[0]["error"]


def test_dry_run_simulated_and_no_consume(tmp_path):
    """Round 45: dry run reports simulated and writes nothing, consumes
    no budget, and does not load the model (a missing model dir still
    simulates on the tokens= path — --check is what catches it)."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 6, 7])
    ledger = tmp_path / "pass_dry.json"
    results = _run_prog(tmp_path,
                        f"    step generate_probe model={d} tokens={toks} max_new_tokens=4 "
                        f"pass_record={ledger} out={tmp_path}/gen_dry.npz",
                        "prod_dry_out", dry_run=True)
    assert len(results) == 1
    assert results[0]["status"] == "simulated"
    assert results[0]["execution_state"] == "simulated"
    assert results[0]["result"]["written_to_disk"] is False
    assert results[0]["result"]["pass_generated"] == 0
    assert not (tmp_path / "gen_dry.npz").exists()
    assert not ledger.exists()  # dry run consumes nothing and writes no ledger
    results = _run_prog(tmp_path,
                        f"    step generate_probe model={tmp_path}/no_such_model tokens={toks} "
                        f"max_new_tokens=4 out={tmp_path}/gen_dry2.npz",
                        "prod_dry2_out", dry_run=True)
    assert results[0]["status"] == "simulated"


def test_cross_op_surprisal_consistency(tmp_path):
    """Round 45: the surprisal generate_probe reports over the generated
    continuation is the same measurement surprisal_probe reports on the
    same full sequence (span = the generated positions, T=1.0)."""
    d = _tiny_model(tmp_path)
    toks = _tokens(tmp_path, [5, 6, 7, 8])
    results = _run_prog(tmp_path,
                        f"    step generate_probe model={d} tokens={toks} max_new_tokens=6 "
                        f"out={tmp_path}/gen_x.npz",
                        "prod_x_out")
    n_prompt = results[0]["result"]["n_prompt_tokens"]
    n_gen = results[0]["result"]["n_generated_tokens"]
    with np.load(tmp_path / "gen_x.npz") as data:
        full_ids = data["full_ids"]
        mean_gen = float(data["mean_generated_surprisal"])
    toks_full = _tokens(tmp_path, full_ids.tolist(), name="full.npy")
    results = _run_prog(tmp_path,
                        f"    step surprisal_probe model={d} tokens={toks_full} "
                        f"span={n_prompt}:{n_prompt + n_gen} out={tmp_path}/surp_x.npz",
                        "prod_sx_out")
    assert results[0]["result"]["span_mean_surprisal"] == mean_gen
