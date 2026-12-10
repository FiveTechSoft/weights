"""Round-25 sweep: step keys `check_feasibility` could not see (ronda 25).

Rounds 20-22 closed the validator holes in rosetta, source/target/key/
delta and subspace_transfer. This round is the systematic sweep that was
still missing: every key=value used in steps of programs/ and lab/probes/
(109 distinct keys over 106 files, 284 steps) against file_keys plus the
existing special cases. Five holes were demonstrated in an isolated clean
copy on ac6cdda, each giving an empty --check PASS with the input missing
while execution failed on it:

- `bench_table` add=/add_compare=: registry_add reads the JSON at --run
  (FileNotFoundError); --check passed with both files missing.
- `bench_run` suite=: resolve_suite raises FileNotFoundError at --dry-run
  (before the simulation); --check passed with the suite missing.
- `bench_run` provenance=: read_provenance reads the manifest at the end
  of --run (FileNotFoundError after the whole benchmark); --check passed
  with it missing. --dry-run does not reach it (it returns simulated
  first) and --run needs a server, so the execution half is shown by
  calling read_provenance on the missing path.
- `compile_control_vector` placebo=: cc_compile.read_vector reads the
  placebo GGUF at --run (FileNotFoundError); --check passed with it
  missing. It is the same kind of input as vector= (checked by the
  generic loop) — not the model, and not a seed/flag like
  contrast_vector's or edit_column's placebo=. --run needs the real
  model, so the execution half is shown by calling read_vector on the
  missing path.
- `uncompile_knowledge` / `apply_knowledge_delta` delta=: the bundle is
  a directory holding knowledge_deltas.json (or the manifest itself);
  the generic loop skips directory values, so --check passed with the
  bundle missing while --run failed with FileNotFoundError on the
  manifest — and an existing directory without the manifest fails the
  same way, so the manifest is what is checked.

The fix is four special cases in check_feasibility, in the style of the
existing bench_compare / edit_column / subspace_transfer cases. Each
respects generated_paths/generated_dirs, so in-program outputs stay
exempt (bench_band9b_apply's bench_compare outs, canonical/02's
compile_knowledge out= as uncompile's delta=).

Effect on the matrix: the seven bench_run programs that PASS today
with a provenance= manifest that does not exist in a clean checkout
(dt_bias_minus/plus/pm, quant_rank_base_iq2xs/q2k/compiled_iq2xs,
rank_compiled) now FAIL naming the manifest — 69/25 becomes 62/32.
The other four fixes move no row: every bench_table add/add_compare
is versioned or generated in-program, every suite name exists in
engine/bench_suites/, every compile_control_vector program with a
placebo= already FAILs on vector=, and canonical/02's delta= is
generated. The tests use isolated copies (engine/ + one program) so
the result does not depend on the local checkout's files.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BUDGETS = """\
    budgets:
        max_modified_weights = 10000
        target_parameter_fraction = 0.05
        max_delta_norm = 5.0
        allow_write = true
"""

BENCH_TABLE_PROBE = f"""\
experiment probe25_bench_table:
{BUDGETS}steps:
    step bench_table add=lab/runs/bench/noexiste25.json add_compare=lab/runs/bench/tampoco25.json out=lab/runs/bench/probe25.md
"""

BENCH_TABLE_GENERATED_PROBE = f"""\
experiment probe25_bench_table_generated:
{BUDGETS}steps:
    step bench_compare base=lab/runs/bench/base25.json arm=lab/runs/bench/arm25.json out=lab/runs/bench/cmp25.json
    step bench_table add_compare=lab/runs/bench/cmp25.json
"""

BENCH_RUN_SUITE_PROBE = f"""\
experiment probe25_bench_run_suite:
{BUDGETS}steps:
    step bench_run suite=noexiste25 arm=probe25 out=lab/runs/bench/probe25.json port=8095
"""

BENCH_RUN_SUITE_FILE_PROBE = f"""\
experiment probe25_bench_run_suite_file:
{BUDGETS}steps:
    step bench_run suite=lab/probes/suite25.json arm=probe25 out=lab/runs/bench/probe25.json port=8095
"""

BENCH_RUN_PROV_PROBE = f"""\
experiment probe25_bench_run_prov:
{BUDGETS}steps:
    step bench_run suite=dev-2048 port=8095 arm=probe25 out=lab/runs/bench/probe25.json provenance=hf_cache/noexiste25.json
"""

CC_PLACEBO_PROBE = f"""\
experiment probe25_cc_placebo:
{BUDGETS}steps:
    step compile_control_vector model=hf_cache/noexiste25-model vector=hf_cache/probe25/vector.gguf calib=data/probe25/calib.jsonl placebo=hf_cache/noexiste25.gguf out=lab/runs/probe25/out
"""

UNCOMPILE_PROBE = f"""\
experiment probe25_uncompile:
{BUDGETS}steps:
    step uncompile_knowledge model=hf_cache/noexiste25-model delta=lab/runs/noexiste25_delta out=/tmp/round25-out/reverted batches=b0
"""

UNCOMPILE_GENERATED_PROBE = f"""\
experiment probe25_uncompile_generated:
{BUDGETS}steps:
    step compile_knowledge model=HuggingFaceTB/SmolLM2-1.7B spec=lab/probes/spec25.json out=lab/runs/k2w25_out
    step uncompile_knowledge model=lab/runs/k2w25_out/model delta=lab/runs/k2w25_out out=lab/runs/k2w25_reverted batches=b0
"""


def _isolated_copy(tmp_path, program_text, program_name="probe.wspl"):
    """Throwaway copy (engine/ + one program) that becomes ROOT."""
    shutil.copytree(
        ROOT / "engine", tmp_path / "engine",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    program_dir = tmp_path / "programs"
    program_dir.mkdir()
    program = program_dir / program_name
    program.write_text(program_text, encoding="utf-8")
    return program


def _check_in_copy(tmp_path, program):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    return subprocess.run(
        [sys.executable, "-m", "engine.wsplang", str(program), "--check"],
        cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=120,
    )


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


class TestSweepKeys(unittest.TestCase):
    def test_bench_table_missing_adds_fail(self):
        """Round 25: --check FAILs naming both missing registry inputs
        instead of the empty PASS the probe gave before the fix."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-table-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, BENCH_TABLE_PROBE)
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 2 validation error(s) found:", proc.stdout)
        self.assertIn("lab/runs/bench/noexiste25.json", proc.stdout)
        self.assertIn("lab/runs/bench/tampoco25.json", proc.stdout)

    def test_bench_table_generated_add_passes(self):
        """Round 25: an add_compare= produced by an earlier step in the
        same program stays exempt (generated_paths) — this is what
        bench_band9b_apply relies on."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-tablegen-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, BENCH_TABLE_GENERATED_PROBE)
            _touch(tmp_path / "lab" / "runs" / "bench" / "base25.json")
            _touch(tmp_path / "lab" / "runs" / "bench" / "arm25.json")
            proc = _check_in_copy(tmp_path, program)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)
        self.assertIn("Steps: 2", proc.stdout)

    def test_bench_run_unknown_suite_fails(self):
        """Round 25: --check FAILs naming the unknown suite instead of
        the empty PASS the probe gave before the fix (--dry-run failed
        with "no suite 'noexiste25'")."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-suite-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, BENCH_RUN_SUITE_PROBE)
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn("suite= desconocido 'noexiste25'", proc.stdout)

    def test_bench_run_suite_file_missing_fails(self):
        """Round 25: a suite= given as an explicit .json path is checked
        as a file, not as a builtin name."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-suitefile-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, BENCH_RUN_SUITE_FILE_PROBE)
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn("lab/probes/suite25.json", proc.stdout)

    def test_bench_run_known_suite_passes(self):
        """Round 25: the control — a builtin suite name (dev-2048,
        shipped in engine/bench_suites/) passes --check."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-suiteok-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, BENCH_RUN_PROV_PROBE.replace(
                " provenance=hf_cache/noexiste25.json", ""))
            proc = _check_in_copy(tmp_path, program)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)

    def test_bench_run_missing_provenance_fails(self):
        """Round 25: --check FAILs naming the missing provenance
        manifest instead of the empty PASS the probe gave before the
        fix (read_provenance raises FileNotFoundError on it)."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-prov-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, BENCH_RUN_PROV_PROBE)
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn("hf_cache/noexiste25.json", proc.stdout)

    def test_bench_run_existing_provenance_passes(self):
        """Round 25: the control — with the manifest present, the same
        probe passes (only existence is checked, not its content)."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-provok-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, BENCH_RUN_PROV_PROBE)
            _touch(tmp_path / "hf_cache" / "noexiste25.json")
            proc = _check_in_copy(tmp_path, program)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)

    def test_cc_placebo_missing_fails(self):
        """Round 25: --check FAILs naming the missing placebo GGUF
        instead of the empty PASS the probe gave before the fix
        (read_vector raises FileNotFoundError on it). The vector and
        calib placeholders exist, so the placebo is the only error."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-placebo-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, CC_PLACEBO_PROBE)
            _touch(tmp_path / "hf_cache" / "probe25" / "vector.gguf")
            _touch(tmp_path / "data" / "probe25" / "calib.jsonl")
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn("hf_cache/noexiste25.gguf", proc.stdout)

    def test_cc_placebo_existing_passes(self):
        """Round 25: the control — with the placebo file present, the
        same probe passes."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-placebook-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, CC_PLACEBO_PROBE)
            _touch(tmp_path / "hf_cache" / "probe25" / "vector.gguf")
            _touch(tmp_path / "data" / "probe25" / "calib.jsonl")
            _touch(tmp_path / "hf_cache" / "noexiste25.gguf")
            proc = _check_in_copy(tmp_path, program)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)

    def test_uncompile_missing_delta_fails(self):
        """Round 25: --check FAILs naming the missing delta bundle
        instead of the empty PASS the probe gave before the fix
        (--run failed with FileNotFoundError on the manifest)."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-delta-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, UNCOMPILE_PROBE)
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn("lab/runs/noexiste25_delta", proc.stdout)
        self.assertIn("knowledge_deltas.json", proc.stdout)

    def test_uncompile_delta_dir_without_manifest_fails(self):
        """Round 25: an existing delta directory without
        knowledge_deltas.json fails the same way at --run, so --check
        fails it too — the manifest, not just the directory, is what
        is checked."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-deltadir-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, UNCOMPILE_PROBE)
            (tmp_path / "lab" / "runs" / "noexiste25_delta").mkdir(parents=True)
            proc = _check_in_copy(tmp_path, program)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("[FAIL] 1 validation error(s) found:", proc.stdout)
        self.assertIn("knowledge_deltas.json", proc.stdout)

    def test_uncompile_delta_with_manifest_passes(self):
        """Round 25: the control — a delta directory holding the
        manifest passes."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-deltaok-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, UNCOMPILE_PROBE)
            _touch(tmp_path / "lab" / "runs" / "noexiste25_delta" / "knowledge_deltas.json")
            proc = _check_in_copy(tmp_path, program)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)

    def test_uncompile_generated_delta_passes(self):
        """Round 25: a delta= produced by an earlier step in the same
        program stays exempt (generated_dirs) — this is what
        canonical/02 relies on."""
        with tempfile.TemporaryDirectory(prefix="wsplang-r25-deltagen-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_copy(tmp_path, UNCOMPILE_GENERATED_PROBE)
            _touch(tmp_path / "lab" / "probes" / "spec25.json")
            proc = _check_in_copy(tmp_path, program)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[PASS]", proc.stdout)
        self.assertIn("Steps: 2", proc.stdout)


if __name__ == "__main__":
    unittest.main()
