"""test_wsplang_round44_surprisal_probe.py — Round 44: per-token surprisal
(the live-loop primitive) as a language op.

Background: `surprise_fwp` is a declared stub — a lexical word-frequency
heuristic — because the repo had no live inference loop and the op takes
no model. Rounds 41-43 built file-based producers; this round closes the
loop the same honest way: `surprisal_probe` runs one CPU forward pass of
a real model (supplied as a local SafeTensors directory, never downloaded
by the op) over a token sequence (tokens=<file> of ids, or text=<file>
tokenized with the model dir's tokenizer) and reports per-token surprisal
in nats, s_t = -log p(x_t | x_<t), with the distribution rescaled as
softmax(z / T) when temperature= is given (Parupudi et al.,
arXiv:2606.01451). model_after=<dir> runs a second forward and reports
the per-token delta, i.e. the behavioural before/after of an edit.
Position 0 has no context, so its surprisal is NaN and it is excluded
from the mean. WSP-Harness (Pacifico, 2026) defines a pass as reading
existing texts to measure what the model would predict at each word;
this op is that measurement, one forward pass, in-language.

Semantics pinned here (spec 0.7 §9.9): `surprisal` is the first key of
the output .npz; the mean is over positions t >= 1; temperature= must be
> 0 (default 1.0); span=<start:end> (start >= 1) reports the mean on
that span; a missing model/model_after directory or tokens/text file
fails --check (suffixed and suffix-less) and --run naming it; token ids
must be 1-D integers, at least 2, in [0, vocab); exactly one of tokens=
and text= is required; `surprise_fwp` itself stays a declared stub.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang  # noqa: E402


def _tiny_model(tmp_path, name="tiny_model", scale_layer0=1.0):
    """A tiny random Llama (precedent: tests/test_act_map_stitch.py),
    saved as a SafeTensors dir the op can load. Deterministic."""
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
    return d


def _tokens(tmp_path, ids, name="toks.npy"):
    p = tmp_path / name
    np.save(p, np.asarray(ids, dtype=np.int64))
    return p


def _run_prog(tmp_path, steps_text, out_name, dry_run=False):
    code = f"""experiment test_round44:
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
    code = f"""experiment test_round44_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


def _direct_surprisal(model_dir, ids, temperature=1.0):
    """Independent recomputation of the op's numbers from the same files."""
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16).eval()
    with torch.no_grad():
        logits = m(input_ids=torch.as_tensor(ids, dtype=torch.long).unsqueeze(0)).logits[0]
    z = logits.to(torch.float64) / temperature
    logp = torch.log_softmax(z, dim=-1)
    s = np.full(len(ids), np.nan)
    s[1:] = -logp[:-1].gather(1, torch.as_tensor(ids[1:], dtype=torch.long).unsqueeze(1)).squeeze(1).numpy()
    return s


def test_surprisal_matches_direct_computation(tmp_path):
    """Round 44: the op's per-token surprisal equals the direct
    -log softmax computation on the same model and ids."""
    d = _tiny_model(tmp_path)
    ids = [5, 12, 12, 40, 3, 27, 27, 9]
    toks = _tokens(tmp_path, ids)
    results = _run_prog(tmp_path,
                        f"    step surprisal_probe model={d} tokens={toks} out={tmp_path}/surp.npz",
                        "prod_out")
    assert len(results) == 1
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["n_tokens"] == 8
    assert results[0]["result"]["temperature"] == 1.0
    with np.load(tmp_path / "surp.npz") as data:
        assert data.files[0] == "surprisal"
        s = data["surprisal"]
        assert np.isnan(s[0])  # position 0 has no context
        assert np.array_equal(data["token_ids"], np.asarray(ids))
        assert float(data["mean_surprisal"]) == float(np.nanmean(s))
    expected = _direct_surprisal(d, ids)
    assert np.allclose(s, expected, rtol=1e-6, atol=1e-9, equal_nan=True)


def test_tokens_npz_input(tmp_path):
    """Round 44: tokens= also accepts a .npz (token_ids key)."""
    d = _tiny_model(tmp_path)
    ids = [2, 7, 7, 63, 0, 11]
    npz = tmp_path / "toks.npz"
    np.savez(npz, token_ids=np.asarray(ids, dtype=np.int64))
    _run_prog(tmp_path,
              f"    step surprisal_probe model={d} tokens={npz} out={tmp_path}/surp_npz.npz",
              "prod_npz_out")
    with np.load(tmp_path / "surp_npz.npz") as data:
        assert np.allclose(data["surprisal"], _direct_surprisal(d, ids),
                           rtol=1e-6, atol=1e-9, equal_nan=True)


def test_model_after_delta_matches_direct(tmp_path):
    """Round 44: model_after= reports the per-token before/after delta
    of an edit (here: layer-0 down_proj scaled by 1.5)."""
    d = _tiny_model(tmp_path)
    da = _tiny_model(tmp_path, name="tiny_model_after", scale_layer0=1.5)
    ids = [5, 12, 40, 3, 27, 9, 9, 1]
    toks = _tokens(tmp_path, ids)
    results = _run_prog(tmp_path,
                        f"    step surprisal_probe model={d} model_after={da} tokens={toks} "
                        f"out={tmp_path}/surp_ab.npz",
                        "prod_ab_out")
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["mean_delta"] != 0.0
    with np.load(tmp_path / "surp_ab.npz") as data:
        s_b = _direct_surprisal(d, ids)
        s_a = _direct_surprisal(da, ids)
        assert np.allclose(data["surprisal"], s_b, rtol=1e-6, atol=1e-9, equal_nan=True)
        assert np.allclose(data["surprisal_after"], s_a, rtol=1e-6, atol=1e-9, equal_nan=True)
        assert np.allclose(data["delta"], s_a - s_b, rtol=1e-6, atol=1e-9, equal_nan=True)
        assert float(data["mean_delta"]) == float(np.nanmean(s_a - s_b))


def test_temperature_rescales_distribution(tmp_path):
    """Round 44: temperature=0.6 rescales the logits as softmax(z / T)
    (Parupudi et al., arXiv:2606.01451) — checked against the direct
    computation at the same T, not against a sign intuition."""
    d = _tiny_model(tmp_path)
    ids = [5, 12, 12, 40, 3, 27]
    toks = _tokens(tmp_path, ids)
    _run_prog(tmp_path,
              f"    step surprisal_probe model={d} tokens={toks} temperature=0.6 "
              f"out={tmp_path}/surp_t.npz",
              "prod_t_out")
    with np.load(tmp_path / "surp_t.npz") as data:
        assert float(data["temperature"]) == 0.6
        assert np.allclose(data["surprisal"], _direct_surprisal(d, ids, temperature=0.6),
                           rtol=1e-6, atol=1e-9, equal_nan=True)
        # T=0.6 is not the same measurement as T=1.0 on this fixture.
        assert not np.allclose(data["surprisal"], _direct_surprisal(d, ids),
                               rtol=1e-6, atol=1e-9, equal_nan=True)


def test_span_mean(tmp_path):
    """Round 44: span= reports the mean surprisal on that token span."""
    d = _tiny_model(tmp_path)
    ids = [5, 12, 12, 40, 3, 27, 27, 9]
    toks = _tokens(tmp_path, ids)
    results = _run_prog(tmp_path,
                        f"    step surprisal_probe model={d} tokens={toks} span=2:5 "
                        f"out={tmp_path}/surp_span.npz",
                        "prod_span_out")
    assert results[0]["result"]["span"] == [2, 5]
    with np.load(tmp_path / "surp_span.npz") as data:
        s = data["surprisal"]
        assert float(data["span_mean_surprisal"]) == float(np.mean(s[2:5]))
        assert list(data["span"]) == [2, 5]


def test_missing_model_fails_check(tmp_path):
    """Round 44: a missing model directory fails --check naming it."""
    toks = _tokens(tmp_path, [5, 12, 40])
    errors, _warnings = _check_prog(
        tmp_path,
        f"    step surprisal_probe model={tmp_path}/no_such_model tokens={toks} out={tmp_path}/s.npz")
    assert any("no_such_model" in e for e in errors), errors


def test_missing_tokens_fails_check_suffixed_and_suffixless(tmp_path):
    """Round 44: a missing tokens file fails --check with and without a
    suffix (round-38 suffix-less table)."""
    d = _tiny_model(tmp_path)
    for missing in ("missing_toks.npy", "missing_toks"):
        errors, _warnings = _check_prog(
            tmp_path,
            f"    step surprisal_probe model={d} tokens={tmp_path}/{missing} out={tmp_path}/s.npz")
        assert any("artefacto inexistente" in e and "missing_toks" in e for e in errors), errors


def test_missing_model_and_bad_args_fail_run(tmp_path):
    """Round 44: --run fails loudly naming the problem — missing model
    dir, missing text file, bad temperature, both tokens= and text=,
    fewer than 2 tokens, and an out-of-range id."""
    toks = _tokens(tmp_path, [5, 12, 40])
    res = _run_prog(tmp_path,
                    f"    step surprisal_probe model={tmp_path}/no_such_model tokens={toks} out={tmp_path}/s.npz",
                    "prod_miss_out")
    assert res[0]["status"] == "error" and "no_such_model" in res[0]["error"]
    d = _tiny_model(tmp_path)
    res = _run_prog(tmp_path,
                    f"    step surprisal_probe model={d} text={tmp_path}/no_text.txt out={tmp_path}/s.npz",
                    "prod_misstext_out")
    assert res[0]["status"] == "error" and "no_text.txt" in res[0]["error"]
    for bad_t in ("0", "-1", "x"):
        res = _run_prog(tmp_path,
                        f"    step surprisal_probe model={d} tokens={toks} temperature={bad_t} out={tmp_path}/s.npz",
                        "prod_badt_out")
        assert res[0]["status"] == "error" and "temperature" in res[0]["error"], res
    txt = tmp_path / "some.txt"
    txt.write_text("hello world", encoding="utf-8")
    res = _run_prog(tmp_path,
                    f"    step surprisal_probe model={d} tokens={toks} text={txt} out={tmp_path}/s.npz",
                    "prod_both_out")
    assert res[0]["status"] == "error" and "exactly one of tokens=" in res[0]["error"]
    one = _tokens(tmp_path, [5], name="one.npy")
    res = _run_prog(tmp_path,
                    f"    step surprisal_probe model={d} tokens={one} out={tmp_path}/s.npz",
                    "prod_one_out")
    assert res[0]["status"] == "error" and "at least 2 tokens" in res[0]["error"]
    oor = _tokens(tmp_path, [5, 12, 64], name="oor.npy")  # vocab is 64
    res = _run_prog(tmp_path,
                    f"    step surprisal_probe model={d} tokens={oor} out={tmp_path}/s.npz",
                    "prod_oor_out")
    assert res[0]["status"] == "error" and "out of range" in res[0]["error"]


def test_text_without_tokenizer_fails_run(tmp_path):
    """Round 44: text= needs the model dir's tokenizer; the tiny model
    dir has none, so --run fails loudly naming the dir (the text path
    itself is exercised on the real Qwen model in the round-44 demo)."""
    d = _tiny_model(tmp_path)
    txt = tmp_path / "some.txt"
    txt.write_text("hello world hello", encoding="utf-8")
    res = _run_prog(tmp_path,
                    f"    step surprisal_probe model={d} text={txt} out={tmp_path}/s.npz",
                    "prod_notok_out")
    assert res[0]["status"] == "error" and "tokenizer" in res[0]["error"]


def test_dry_run_simulated_and_deterministic(tmp_path):
    """Round 44: dry run reports simulated and writes nothing; two real
    runs give bit-identical surprisal arrays."""
    d = _tiny_model(tmp_path)
    ids = [5, 12, 12, 40, 3, 27]
    toks = _tokens(tmp_path, ids)
    results = _run_prog(tmp_path,
                        f"    step surprisal_probe model={d} tokens={toks} out={tmp_path}/surp_dry.npz",
                        "prod_dry_out", dry_run=True)
    assert len(results) == 1
    assert results[0]["status"] == "simulated"
    assert results[0]["execution_state"] == "simulated"
    assert results[0]["result"]["written_to_disk"] is False
    assert not (tmp_path / "surp_dry.npz").exists()
    _run_prog(tmp_path,
              f"    step surprisal_probe model={d} tokens={toks} out={tmp_path}/surp_a.npz",
              "prod_a_out")
    _run_prog(tmp_path,
              f"    step surprisal_probe model={d} tokens={toks} out={tmp_path}/surp_b.npz",
              "prod_b_out")
    with np.load(tmp_path / "surp_a.npz") as a, np.load(tmp_path / "surp_b.npz") as b:
        assert np.array_equal(a["surprisal"], b["surprisal"], equal_nan=True)
