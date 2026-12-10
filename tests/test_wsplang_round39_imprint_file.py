"""test_wsplang_round39_imprint_file.py — Round 39: the last two
`if <path>.exists():` silent file loads in engine/wsplang_ops.py.

Rounds 35-38 closed the same class in leace_erase, jepa_steer, audit,
permute_align, assert_behavioral_drift and spectral_audit, and the
round-37 sweep table already pins --check for both ops here (file=
is in file_keys, .json passes the suffix filter). What was left was
the --run side:

- `cov_imprint` / `memit_imprint` file=: a passed-but-missing file
  fell through with pairs=[] and died later in torch.stack with the
  opaque "stack expects a non-empty TensorList", never naming the
  file — even when prompt=/target= were also given (the elif never
  ran because file= was truthy). Demonstrated 2026-12-10 with a
  synthetic NanoWSP checkpoint: file=<missing> + prompt/target
  failed that way; file=<real> gave pairs_count 2,
  delta_frobenius 1.5843; prompt/target alone gave pairs_count 1.
- `imprint_batch` file=: a passed-but-missing file fell through to
  the inline pairs= and ran to completion, byte-identical to the
  no-file run (pairs_count 2, condition 1.5608, delta 7.7942 for
  file=<missing> + pairs=, file=<real> and pairs= alone alike).
  Demonstrated the same day, same fixture.

The fix follows the round-35/36 pattern exactly: each op raises
ValueError naming the file when file= is passed but does not exist.
No op's maths and no no-file fallback changes (prompt/target alone
and pairs= alone still work, with the same numbers as before).

Lead (c), quantize calib= with a file imatrix=, was NOT fixed here:
qo.quantize only consumes calib when imatrix="auto"; with a file
imatrix the manifest still records calib=<path> with
calib_sha256=None, i.e. an input that was never read. But --check
already requires calib to exist if passed (round-37 sweep table),
so no validated program can reach --run with a missing calib, and
no program in programs/ passes both calib= and a file imatrix=.
Recorded as a known residue below (test_quantize_calib_* pins the
current behaviour so a future fix has a test to update); the fix
belongs to a round that demonstrates a failure in the validated
flow, not to this one. (Round 40, 2026-12-10, did exactly that:
a program passing --check with a real calib= and a file imatrix=
ran to completion with the input discarded, and a missing calib --
even a directory -- returned ok; qo.quantize now raises ValueError
naming the file and --check fails the program. The residue test
below was updated to the new behaviour.)
"""

import json
import sys
from pathlib import Path

import pytest
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import quantize_op as qo  # noqa: E402
from engine import wsplang  # noqa: E402
from engine.nanowsp_runtime import NanoWSP  # noqa: E402


def _fixture(tmp_path):
    """A real NanoWSP checkpoint (seed 42) plus a real pairs file, so
    the missing models/nanowsp checkpoint cannot mask the file
    fallback (the round-39 demo used this exact fixture)."""
    m = NanoWSP(seed=42)
    save_file({k: v.clone() for k, v in m.weights.items()},
              str(tmp_path / "model.safetensors"))
    (tmp_path / "real_pairs.json").write_text(json.dumps(
        [{"prompt": "Paris", "target": "France"},
         {"prompt": "Berlin", "target": "Germany"}]), encoding="utf-8")


def _check(tmp_path, step_args):
    code = ("experiment round39_check:\nbudgets:\n    allow_write = false\n"
            f"steps:\n    step {step_args}\n")
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    errors, _warnings = wsplang.check_feasibility(prog, steps,
                                                  model_arg=str(tmp_path))
    return errors


def _run(tmp_path, step_args, out_name):
    code = ("experiment round39_run:\nbudgets:\n    allow_write = true\n"
            f"steps:\n    step {step_args}\n")
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(plan, prog, model_path=str(tmp_path),
                                   out_dir=str(tmp_path / out_name),
                                   dry_run=False)


def _assert_missing_flagged(errors, missing_name):
    assert any("artefacto inexistente" in e and missing_name in e
               for e in errors), f"missing file not flagged: {errors}"


# ---------------------------------------------------------------------------
# 1. cov_imprint / memit_imprint file= : opaque torch.stack error
# ---------------------------------------------------------------------------

def test_cov_imprint_missing_file_fails_check(tmp_path):
    _fixture(tmp_path)
    for op in ("cov_imprint", "memit_imprint"):
        _assert_missing_flagged(
            _check(tmp_path, f"{op} layers.1.mlp_out.weight "
                             "file=missing_pairs.json"),
            "missing_pairs.json")


def test_cov_imprint_missing_file_fails_run_naming_file(tmp_path):
    _fixture(tmp_path)
    for op in ("cov_imprint", "memit_imprint"):
        # With prompt/target as well: before the fix this died with
        # "stack expects a non-empty TensorList" and never named the file.
        results = _run(tmp_path, f"{op} layers.1.mlp_out.weight "
                       f"file={tmp_path}/missing_pairs.json "
                       "prompt=Paris target=France", f"out_cov_{op}_pt")
        assert results[0]["status"] == "error", results[0]
        assert "file not found" in results[0]["error"]
        assert "missing_pairs.json" in results[0]["error"]
        assert "TensorList" not in results[0]["error"]
        # Without prompt/target either: same opaque error before the fix.
        results = _run(tmp_path, f"{op} layers.1.mlp_out.weight "
                       f"file={tmp_path}/missing_pairs.json",
                       f"out_cov_{op}_only")
        assert results[0]["status"] == "error", results[0]
        assert "file not found" in results[0]["error"]
        assert "missing_pairs.json" in results[0]["error"]


def test_cov_imprint_real_file_consumed_and_fallback_unchanged(tmp_path):
    _fixture(tmp_path)
    real = _run(tmp_path, "cov_imprint layers.1.mlp_out.weight "
                f"file={tmp_path}/real_pairs.json", "out_cov_real")
    assert real[0]["status"] == "ok", real[0]
    assert real[0]["result"]["pairs_count"] == 2
    assert real[0]["result"]["delta_frobenius"] == pytest.approx(1.5843, abs=1e-3)
    # The no-file fallback is unchanged: prompt/target alone still works.
    single = _run(tmp_path, "cov_imprint layers.1.mlp_out.weight "
                  "prompt=Paris target=France", "out_cov_single")
    assert single[0]["status"] == "ok", single[0]
    assert single[0]["result"]["pairs_count"] == 1
    assert single[0]["result"]["delta_frobenius"] == pytest.approx(1.0434, abs=1e-3)


# ---------------------------------------------------------------------------
# 2. imprint_batch file= : silent fall-through to inline pairs=
# ---------------------------------------------------------------------------

def test_imprint_batch_missing_file_fails_check(tmp_path):
    _fixture(tmp_path)
    _assert_missing_flagged(
        _check(tmp_path, "imprint_batch file=missing_pairs.json"),
        "missing_pairs.json")


def test_imprint_batch_missing_file_fails_run_naming_file(tmp_path):
    _fixture(tmp_path)
    # Before the fix this run succeeded, byte-identical to the no-file
    # run (pairs_count 2, condition 1.5608, delta 7.7942).
    results = _run(tmp_path, "imprint_batch "
                   f"file={tmp_path}/missing_pairs.json "
                   "pairs=Paris->France;Berlin->Germany", "out_batch_pt")
    assert results[0]["status"] == "error", results[0]
    assert "file not found" in results[0]["error"]
    assert "missing_pairs.json" in results[0]["error"]
    # Without inline pairs either: same opaque torch.stack error as
    # cov_imprint before the fix.
    results = _run(tmp_path, "imprint_batch "
                   f"file={tmp_path}/missing_pairs.json", "out_batch_only")
    assert results[0]["status"] == "error", results[0]
    assert "file not found" in results[0]["error"]
    assert "missing_pairs.json" in results[0]["error"]


def test_imprint_batch_real_file_consumed_and_fallback_unchanged(tmp_path):
    _fixture(tmp_path)
    real = _run(tmp_path, "imprint_batch "
                f"file={tmp_path}/real_pairs.json", "out_batch_real")
    assert real[0]["status"] == "ok", real[0]
    assert real[0]["result"]["pairs_count"] == 2
    assert real[0]["result"]["condition_number"] == pytest.approx(1.5608, abs=1e-3)
    assert real[0]["result"]["delta_frobenius"] == pytest.approx(7.7942, abs=1e-3)
    # The no-file fallback is unchanged: pairs= alone still works with
    # the same numbers as the real-file run (same pairs).
    inline = _run(tmp_path, "imprint_batch "
                  "pairs=Paris->France;Berlin->Germany", "out_batch_inline")
    assert inline[0]["status"] == "ok", inline[0]
    assert inline[0]["result"]["pairs_count"] == 2
    assert inline[0]["result"]["delta_frobenius"] == pytest.approx(7.7942, abs=1e-3)


# ---------------------------------------------------------------------------
# 3. Known residue (not fixed): quantize calib= with a file imatrix=
# ---------------------------------------------------------------------------

def test_quantize_calib_with_file_imatrix_now_refused(tmp_path):
    """Round 40 fixed the residue this test used to pin: with
    imatrix=<real file> qo.quantize now raises ValueError naming the
    calib file instead of returning ok with calib_sha256=None. (The
    old behaviour is recorded in the round-40 test file's docstring:
    a missing calib, and even a directory, used to return ok and be
    recorded in the manifest as provenance that was never read.)"""
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fake-gguf-model")
    imatrix = tmp_path / "real.imatrix.gguf"
    imatrix.write_bytes(b"fake-imatrix")
    missing_calib = tmp_path / "missing_calib.jsonl"
    out = tmp_path / "out.gguf"

    def stub_runner(cmd, log_path=None):
        Path(cmd[-2]).write_bytes(b"fake-gguf-output")
        return 0

    with pytest.raises(ValueError, match="calib.*missing_calib"):
        qo.quantize(model, "Q6_K", out, imatrix=imatrix,
                    calib=missing_calib, runner=stub_runner, n_params=1000)
    assert not out.exists()
