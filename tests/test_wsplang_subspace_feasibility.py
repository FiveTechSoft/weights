"""subspace_transfer: inputs `check_feasibility` could not see (ronda 22).

The generic file_keys loop cannot see this op's inputs, so --check --model
gave an empty PASS on the H4 probes while both the source model and the
signature files were missing in a clean checkout:

- `source=` is a model directory (no file suffix), so the loop's suffix
  filter skipped it — even after round 21 added "source" to file_keys
  for rosetta_align (whose source= is an .npz).
- `basis=` / `norm_like=` are specs (`sig:<path>`, `shared:<a>,<b>` or
  `random`); the file paths sit behind a prefix the loop skips, and
  `basis` was not a file_key at all.

Demonstrated in an isolated copy before the fix: `--check --model <empty
dir>` on lab/probes/delta_patterns/h4/A1.wspl gave [PASS], Steps: 1,
while --dry-run with a tiny valid target model failed with
"no .safetensors in .../hf_cache/mimo-distill-hf" (LocalSafetensors).
The fix is a special case in check_feasibility, in the style of the
edit_column/probe_columns model-dir checks: the source must be a
directory with >= 1 .safetensors (or an existing .safetensors file),
and every file behind a sig:/shared: basis/norm_like spec must exist.
`random` needs no files. The runtime only implements sig:/shared:/
random (engine/subspace_ops.py basis_for), so any other spec FAILs
at --check instead of at run time. No program in programs/ uses this
op (only the four H4 lab probes), so the 69/25 matrix does not move.
The tests use isolated copies (engine/ + one program) so the result
does not depend on the local checkout's files.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
MODEL_GATE = "requiere --model safetensors explicito"

SUBSPACE_PROBE = """\
experiment probe_subspace:
    budgets:
        max_modified_weights = 10000
        target_parameter_fraction = 0.05
        max_delta_norm = 5.0
        allow_write = true
    steps:
        step subspace_transfer tensors=model.layers.* source=hf_cache/mimo-distill-hf basis=shared:lab/runs/delta_patterns/sig_mimo.pt,lab/runs/delta_patterns/sig_neohorse.pt k=8 alpha=1.0 out=hf_cache/h4/A1-hf
"""

RANDOM_PROBE = """\
experiment probe_subspace_random:
    budgets:
        max_modified_weights = 10000
        target_parameter_fraction = 0.05
        max_delta_norm = 5.0
        allow_write = true
    steps:
        step subspace_transfer tensors=model.layers.* source=hf_cache/mimo-distill-hf basis=random k=8 alpha=1.0 out=hf_cache/h4/A2-hf
"""

UNKNOWN_BASIS_PROBE = """\
experiment probe_subspace_unknown_basis:
    budgets:
        max_modified_weights = 10000
        target_parameter_fraction = 0.05
        max_delta_norm = 5.0
        allow_write = true
    steps:
        step subspace_transfer tensors=model.layers.* source=hf_cache/mimo-distill-hf basis=svd k=8 alpha=1.0 out=hf_cache/h4/A5-hf
"""

FILE_SOURCE_PROBE = """\
experiment probe_subspace_file_source:
    budgets:
        max_modified_weights = 10000
        target_parameter_fraction = 0.05
        max_delta_norm = 5.0
        allow_write = true
    steps:
        step subspace_transfer tensors=model.layers.* source=hf_cache/mimo-distill.safetensors basis=random k=8 alpha=1.0 out=hf_cache/h4/A6-hf
"""


def _isolated_copy(tmp_path, program_text=None, program_name="probe.wspl"):
    """Throwaway copy (engine/ + one program) that becomes ROOT."""
    shutil.copytree(
        ROOT / "engine", tmp_path / "engine",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    program_dir = tmp_path / "programs"
    program_dir.mkdir()
    program = program_dir / program_name
    if program_text is not None:
        program.write_text(program_text, encoding="utf-8")
    return program


def _check_in_copy(tmp_path, program, model_dir=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    cmd = [sys.executable, "-m", "engine.wsplang", str(program), "--check"]
    if model_dir is not None:
        cmd += ["--model", str(model_dir)]
    return subprocess.run(
        cmd, cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=120,
    )


def _write_minimal_source(tmp_path):
    """Tiny source model dir: one .safetensors + both signature files."""
    src = tmp_path / "hf_cache" / "mimo-distill-hf"
    src.mkdir(parents=True, exist_ok=True)
    save_file(
        {"model.layers.0.mlp.up_proj.weight": torch.randn(8, 8)},
        str(src / "model.safetensors"),
    )
    sig_dir = tmp_path / "lab" / "runs" / "delta_patterns"
    sig_dir.mkdir(parents=True, exist_ok=True)
    for name in ("sig_mimo.pt", "sig_neohorse.pt"):
        (sig_dir / name).write_bytes(b"")


class TestSubspaceFeasibility(unittest.TestCase):
    def test_h4_a1_missing_inputs_fails_with_model(self):
        """Round 22: --check --model FAILs naming the missing source
        dir and both signature files instead of the empty PASS the
        H4 probe gave before the fix."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-subspace-nofile-"
        ) as tmp:
            tmp_path = Path(tmp)
            program_dir = tmp_path / "programs"
            shutil.copytree(
                ROOT / "engine", tmp_path / "engine",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            program_dir.mkdir()
            shutil.copyfile(
                ROOT / "lab" / "probes" / "delta_patterns" / "h4" / "A1.wspl",
                program_dir / "A1.wspl",
            )
            program = program_dir / "A1.wspl"
            with tempfile.TemporaryDirectory() as d:
                proc = _check_in_copy(tmp_path, program, Path(d))
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn(MODEL_GATE, proc.stdout)
        self.assertIn("[FAIL] 3 validation error(s) found:", proc.stdout)
        self.assertIn("hf_cache/mimo-distill-hf", proc.stdout)
        self.assertIn("lab/runs/delta_patterns/sig_mimo.pt", proc.stdout)
        self.assertIn("lab/runs/delta_patterns/sig_neohorse.pt", proc.stdout)

    def test_h4_a1_without_model_fails_gate_plus_inputs(self):
        """Round 22: without --model the write gate still fires first;
        the input checks also apply, so the probe FAILs with 4 errors
        (gate + source + 2 signatures), not just the gate."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-subspace-nomodel-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, SUBSPACE_PROBE)
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 4 validation error(s) found:", proc.stdout)
        self.assertIn(MODEL_GATE, proc.stdout)
        self.assertIn("hf_cache/mimo-distill-hf", proc.stdout)
        self.assertIn("lab/runs/delta_patterns/sig_mimo.pt", proc.stdout)
        self.assertLess(
            proc.stdout.index(MODEL_GATE),
            proc.stdout.index("hf_cache/mimo-distill-hf"),
            "the write gate must be reported before the input errors",
        )

    def test_subspace_passes_with_minimal_inputs(self):
        """Round 22: the same probe passes --check --model once the
        source dir and both signature files exist — the inputs, not
        the program, are the blocker."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-subspace-files-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, SUBSPACE_PROBE)
            _write_minimal_source(tmp_path)
            with tempfile.TemporaryDirectory() as d:
                proc = _check_in_copy(tmp_path, program, Path(d))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)
        self.assertIn("Steps: 1", proc.stdout)

    def test_random_basis_needs_no_signature_files(self):
        """Round 22: basis=random is the control — with the source dir
        present it passes without any .pt file."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-subspace-random-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, RANDOM_PROBE)
            src = tmp_path / "hf_cache" / "mimo-distill-hf"
            src.mkdir(parents=True, exist_ok=True)
            save_file(
                {"model.layers.0.mlp.up_proj.weight": torch.randn(8, 8)},
                str(src / "model.safetensors"),
            )
            with tempfile.TemporaryDirectory() as d:
                proc = _check_in_copy(tmp_path, program, Path(d))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)

    def test_unknown_basis_spec_fails(self):
        """Round 22: the H5/H6 plans mention svd/full/deltas:/acts:
        specs, but basis_for only implements sig:/shared:/random, so
        an unknown spec FAILs at --check instead of at run time."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-subspace-unknown-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, UNKNOWN_BASIS_PROBE)
            _write_minimal_source(tmp_path)
            with tempfile.TemporaryDirectory() as d:
                proc = _check_in_copy(tmp_path, program, Path(d))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn("basis= desconocido 'svd'", proc.stdout)

    def test_missing_source_file_form_fails(self):
        """Round 22: source= as a single .safetensors file is also
        checked — a missing file FAILs instead of passing silently."""
        with tempfile.TemporaryDirectory(
            prefix="wsplang-subspace-srcfile-"
        ) as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, FILE_SOURCE_PROBE)
            with tempfile.TemporaryDirectory() as d:
                proc = _check_in_copy(tmp_path, program, Path(d))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn("hf_cache/mimo-distill.safetensors", proc.stdout)


if __name__ == "__main__":
    unittest.main()
