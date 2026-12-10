"""test_wsplang_round39_suffixless_file.py — Round 39, --check companion
to test_wsplang_round39_imprint_file.py.

That file fixed the --run side of the batch-file ops (cov_imprint /
memit_imprint / imprint_batch raise ValueError naming a missing file=).
What it did not cover is the --check side for suffix-less values: file=
is in file_keys, so a missing file=missing_pairs.json already failed
--check, but a missing file=missing_pairs (no suffix) slipped through
the suffix filter (wsplang.py generic loop) and passed --check, even
though --run now fails loudly on it. Demonstrated 2026-12-10 on a clean
isolated copy at 4b939a9 (before the round-39 runtime fix) and re-checked
on the current tree (after it): --check returned [] for all four ops
with a suffix-less missing file=, while the suffixed form was flagged.

The fix adds the four (op, file) pairs to the round-38 suffix-less
table in check_feasibility: file= is always a pairs JSON in these ops
(cov_imprint/memit_imprint raise explicitly; imprint_batch too;
imprint_ternary raises FileNotFoundError via read_text), so existence
is now checked regardless of suffix. Every key here is already in
file_keys, so suffixed values stay covered by the generic loop without
double-reporting. No runtime change: the tests below pin --check only,
plus one --run pin per op that the error names the file.
"""
import json
import sys
from pathlib import Path

from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang  # noqa: E402
from engine.nanowsp_runtime import NanoWSP  # noqa: E402


def _fixture(tmp_path):
    """A real NanoWSP checkpoint (seed 42) plus a real pairs file."""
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


def test_suffixless_file_fails_check_all_four_ops(tmp_path):
    _fixture(tmp_path)
    cases = (
        "cov_imprint layers.1.mlp_out.weight file=missing_pairs",
        "memit_imprint layers.1.mlp_out.weight file=missing_pairs",
        "imprint_batch file=missing_pairs pairs=Paris->France",
        "imprint_ternary model=models/nanowsp out=/tmp/x file=missing_pairs",
    )
    for args in cases:
        _assert_missing_flagged(_check(tmp_path, args), "missing_pairs")


def test_suffixless_file_fails_run_naming_file_all_four_ops(tmp_path):
    _fixture(tmp_path)
    # cov_imprint / memit_imprint: round-39 ValueError.
    for op in ("cov_imprint", "memit_imprint"):
        results = _run(tmp_path, f"{op} layers.1.mlp_out.weight "
                       f"file={tmp_path}/missing_pairs",
                       f"out_sfx_{op}")
        assert results[0]["status"] == "error", results[0]
        assert "file not found" in results[0]["error"]
        assert "missing_pairs" in results[0]["error"]
    # imprint_batch: round-39 ValueError (also with inline pairs=).
    results = _run(tmp_path, "imprint_batch "
                   f"file={tmp_path}/missing_pairs pairs=Paris->France",
                   "out_sfx_batch")
    assert results[0]["status"] == "error", results[0]
    assert "file not found" in results[0]["error"]
    assert "missing_pairs" in results[0]["error"]
    # imprint_ternary: FileNotFoundError via read_text, before any model use.
    results = _run(tmp_path, "imprint_ternary model=models/nanowsp "
                   f"out={tmp_path}/x file={tmp_path}/missing_pairs",
                   "out_sfx_ternary")
    assert results[0]["status"] == "error", results[0]
    assert "missing_pairs" in results[0]["error"]


def test_suffixless_real_file_passes_check(tmp_path):
    _fixture(tmp_path)
    # A real suffix-less file must not be flagged (no false positive).
    real = tmp_path / "real_pairs"
    real.write_text((tmp_path / "real_pairs.json").read_text())
    for args in (
        f"cov_imprint layers.1.mlp_out.weight file={real}",
        f"imprint_batch file={real} pairs=Paris->France",
    ):
        assert _check(tmp_path, args) == [], _check(tmp_path, args)
