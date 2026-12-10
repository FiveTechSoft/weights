"""test_wsplang_round40_quantize_calib.py — Round 40: quantize calib= is
only consumed with imatrix=auto.

Rounds 35-39 closed the same class (a declared input silently ignored)
in leace_erase, jepa_steer, audit, permute_align, assert_behavioral_drift,
spectral_audit, cov_imprint and imprint_batch. The round-39 declared
residue was quantize calib=: engine/quantize_op.py only runs
llama-imatrix -f <calib> on the imatrix="auto" branch, so with a file
imatrix= (or with no imatrix at all) calib= was silently ignored while
the manifest still recorded calib=<path> with calib_sha256=None.

Demonstrated 2026-12-10 with a stub runner on 55782e9 (before the fix):

- calib=<MISSING> + imatrix=<real file> returned ok, manifest recorded
  calib=<missing path> with calib_sha256=None, out file written.
- calib=<DIRECTORY> + imatrix=<real file> also returned ok, proving
  calib is never read on that branch (a directory cannot be hashed).
- calib=<real> + imatrix=<real file> returned ok with calib_sha256=None.
- --check passed the validated program too (calib exists, and calib is
  in file_keys), so a program that passes --check ran to completion
  with its declared calibration input discarded: the validated-flow
  failure round 39 asked for before this could be fixed.
- Control: imatrix=auto + calib=<real> records calib_sha256 == the
  file's sha256 (calib really is consumed there).

The fix follows the round-35/36 pattern: qo.quantize raises ValueError
naming the calib file when calib= is passed and imatrix= is not "auto",
and check_feasibility fails the program the same way. No op's maths
and no no-file fallback changes: quantize without calib= (the
quant_build.wspl shape, file imatrix) and quantize with imatrix=auto
still work exactly as before.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import quantize_op as qo  # noqa: E402
from engine import wsplang  # noqa: E402


class FakeRunner:
    """Fake llama-quantize / llama-imatrix: writes the expected output
    file of each command (copied from tests/test_quantize_op.py)."""

    def __init__(self):
        self.calls = []

    def __call__(self, cmd, log_path=None):
        self.calls.append([str(c) for c in cmd])
        if "llama-imatrix" in Path(cmd[0]).name:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"IMATRIX")
        else:
            pos = [c for c in cmd[1:] if not str(c).startswith("--")]
            vals = set()
            for i, c in enumerate(cmd):
                if str(c) in qo.VALUE_FLAGS:
                    vals.add(i + 1)
            pos = [str(c) for i, c in enumerate(cmd)
                   if i > 0 and not str(c).startswith("--") and i not in vals]
            Path(pos[1]).write_bytes(b"QUANTISED" * 100)
        return 0


def _files(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fake-gguf-model")
    imatrix = tmp_path / "real.imatrix.gguf"
    imatrix.write_bytes(b"fake-imatrix")
    calib = tmp_path / "calib.txt"
    calib.write_text("some calibration text", encoding="utf-8")
    return model, imatrix, calib


def _check(tmp_path, step_args):
    code = ("experiment round40_check:\nbudgets:\n    allow_write = false\n"
            f"steps:\n    step {step_args}\n")
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    errors, _warnings = wsplang.check_feasibility(prog, steps,
                                                  model_arg=str(tmp_path))
    return errors


def _quantize(tmp_path, tag, **kw):
    model, imatrix, calib = _files(tmp_path)
    return model, imatrix, calib


# ---------------------------------------------------------------------------
# 1. --run (qo.quantize, the op's implementation): a calib that will not
#    be consumed now fails loudly, naming the file.
# ---------------------------------------------------------------------------

def test_quantize_calib_missing_with_file_imatrix_fails_run(tmp_path):
    model, imatrix, _calib = _quantize(tmp_path, "missing")
    missing = tmp_path / "missing_calib.jsonl"
    out = tmp_path / "out_missing.gguf"
    with pytest.raises(ValueError, match="calib.*missing_calib"):
        qo.quantize(model, "Q6_K", out, imatrix=imatrix, calib=missing,
                    runner=FakeRunner(), n_params=1000)
    assert not out.exists()


def test_quantize_calib_existing_with_file_imatrix_fails_run(tmp_path):
    model, imatrix, calib = _quantize(tmp_path, "real")
    out = tmp_path / "out_real.gguf"
    with pytest.raises(ValueError, match="calib.*calib.txt"):
        qo.quantize(model, "Q6_K", out, imatrix=imatrix, calib=calib,
                    runner=FakeRunner(), n_params=1000)
    assert not out.exists()


def test_quantize_calib_directory_with_file_imatrix_fails_run(tmp_path):
    """A directory as calib= proves the point: nothing ever read it,
    yet the old code returned ok and recorded it as provenance."""
    model, imatrix, _calib = _quantize(tmp_path, "dir")
    calib_dir = tmp_path / "calib_dir"
    calib_dir.mkdir()
    out = tmp_path / "out_dir.gguf"
    with pytest.raises(ValueError, match="calib.*calib_dir"):
        qo.quantize(model, "Q6_K", out, imatrix=imatrix, calib=calib_dir,
                    runner=FakeRunner(), n_params=1000)
    assert not out.exists()


def test_quantize_calib_without_imatrix_fails_run(tmp_path):
    model, _imatrix, calib = _quantize(tmp_path, "noimatrix")
    out = tmp_path / "out_noimatrix.gguf"
    with pytest.raises(ValueError, match="calib.*imatrix=auto"):
        qo.quantize(model, "Q6_K", out, calib=calib,
                    runner=FakeRunner(), n_params=1000)
    assert not out.exists()


def test_quantize_calib_with_imatrix_auto_still_consumed(tmp_path):
    model, _imatrix, calib = _quantize(tmp_path, "auto")
    out = tmp_path / "out_auto.gguf"
    rep = qo.quantize(model, "IQ2_XS", out, imatrix="auto", calib=calib,
                      runner=FakeRunner(), n_params=1000)
    assert rep["calib_sha256"] == qo.sha_file(calib)
    assert rep["imatrix_sha256"] is not None
    assert out.exists()


def test_quantize_file_imatrix_without_calib_still_works(tmp_path):
    """The quant_build.wspl shape: a file imatrix and no calib=."""
    model, imatrix, _calib = _quantize(tmp_path, "nocalib")
    out = tmp_path / "out_nocalib.gguf"
    rep = qo.quantize(model, "IQ2_XS", out, imatrix=imatrix,
                      runner=FakeRunner(), n_params=1000)
    assert rep["calib"] is None
    assert rep["calib_sha256"] is None
    assert out.exists()


# ---------------------------------------------------------------------------
# 2. --check: the same program must fail before it runs.
# ---------------------------------------------------------------------------

def test_quantize_calib_file_imatrix_fails_check(tmp_path):
    model, imatrix, calib = _files(tmp_path)
    errors = _check(tmp_path,
                    f"quantize model={model} type=Q6_K calib={calib} "
                    f"imatrix={imatrix} out={tmp_path}/out_check.gguf")
    assert any("calib" in e and "imatrix=auto" in e for e in errors), errors


def test_quantize_calib_without_imatrix_fails_check(tmp_path):
    model, _imatrix, calib = _files(tmp_path)
    errors = _check(tmp_path,
                    f"quantize model={model} type=Q6_K calib={calib} "
                    f"out={tmp_path}/out_check.gguf")
    assert any("calib" in e and "imatrix=auto" in e for e in errors), errors


def test_quantize_calib_auto_passes_check(tmp_path):
    model, _imatrix, calib = _files(tmp_path)
    errors = _check(tmp_path,
                    f"quantize model={model} type=IQ2_XS calib={calib} "
                    f"imatrix=auto out={tmp_path}/out_check.gguf")
    assert not any("calib" in e for e in errors), errors


def test_quantize_file_imatrix_without_calib_passes_check(tmp_path):
    model, imatrix, _calib = _files(tmp_path)
    errors = _check(tmp_path,
                    f"quantize model={model} type=IQ2_XS imatrix={imatrix} "
                    f"out={tmp_path}/out_check.gguf")
    assert not any("calib" in e for e in errors), errors
