"""Canonical programs: what `--check` must do in a clean checkout.

- 00_offline_smoke.wspl is self-contained (core read-only / patch-stack ops
  plus a `require` guard on a tracked report) and must PASS --check with no
  local model, no hf_cache/ and no lab/runs/ artefacts.
- 01 is a real, verified program that REQUIRES a local artefact which is
  not in the repo (see its header). In a clean checkout --check must FAIL
  on it with "artefacto inexistente": that is the feasibility guardrail
  working, not a broken program. The test below asserts exactly that
  failure when the artefact is absent, and skips when a developer machine
  happens to have the artefact (then it is not a clean checkout). Round 15
  pinned the gate exactly: the vector `hf_cache/cc/cc_v2.gguf` is the ONLY
  --check blocker (an empty file at that path already makes --check PASS,
  Steps: 1); `model=` and `base_gguf=` are not validated by --check, only
  needed at --run. No fixture is versioned for the vector: `*.gguf` and
  `hf_cache/` are gitignored ("DO NOT version") and it is the author's real
  experimental artefact, produced by `programs/cc_vector_v2.wspl` from the
  real model. The gate tests below run the real CLI against a throwaway
  copy (engine/ + the program + the tracked calib file it requires), never
  against the real checkout.
- 02 used to be in the same case; since round 14 its example spec is
  versioned in the repo (2 fictional facts, schema in
  engine/nullspace_write.py), so it passes --check in a clean checkout.
  --run still needs the SmolLM2-1.7B model.
- 03 passes --check in a clean checkout (patch-stack ops only).
- 00 also passes --dry-run, but only where torch is installed: --dry-run
  goes through execute_plan_v4, which imports engine.wsplang_ops, which
  imports torch at module level. The dry-run test below therefore skips
  (following the existing skip pattern for missing local artefacts) when
  torch is not importable in the test interpreter. --check needs no torch.
- 00 also passes --run, but only in an isolated copy: --run writes a
  manifest under challenges/wsplang/ and list_patches creates the session
  dir, so the run test below builds a throwaway copy (engine/ + the program
  + the tracked report it requires) in a temp dir and runs the CLI there
  with that copy as ROOT. It never runs --run against the real checkout.

These tests run the real CLI as a subprocess; they do not relax
check_feasibility. Only the isolated --run test executes any step, and it
does so against a temp copy, never against the real repo.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import engine.wsplang as wsplang

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

ROOT = Path(__file__).resolve().parent.parent
CANONICAL_DIR = ROOT / "programs" / "canonical"

# (program, local artefact whose absence must make --check fail)
LOCAL_ARTEFACT_PROGRAMS = (
    ("01_control_vector_compile.wspl", "hf_cache/cc/cc_v2.gguf"),
)


def run_check(program: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "engine.wsplang", str(program), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def run_dry_run(program: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "engine.wsplang", str(program), "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


class TestCanonicalOfflineSmoke(unittest.TestCase):
    def test_00_offline_smoke_passes_check(self):
        result = run_check(CANONICAL_DIR / "00_offline_smoke.wspl")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("[PASS]", result.stdout)
        self.assertIn("Steps: 3", result.stdout)

    def test_validate_counts_only_real_steps(self):
        # Regression test: validate() used to count `key = value` lines in
        # metadata sections (budgets, semantic_areas, ...) as steps, so
        # --check reported "Steps: 5" for this 3-step program (2 budget
        # lines + 3 steps). Only `step ...` lines and E-style `fn(...)`
        # calls are steps; assignments are parsed elsewhere.
        text = (CANONICAL_DIR / "00_offline_smoke.wspl").read_text(encoding="utf-8")
        prog = wsplang.parse_args_lines(text)
        steps, errs = wsplang.validate(prog)
        self.assertEqual(errs, [], f"00 validation errors: {errs}")
        self.assertEqual([s.get("op") for s in steps],
                         ["list_patches", "rollback_last", "require"])
        self.assertTrue(all("op" in s for s in steps))

    def test_validate_ignores_metadata_assignments(self):
        code = """experiment test_metadata_not_steps:
budgets:
    allow_write = false
    forbid_stubs = true
semantic_areas:
    mode = comprehensive
    target = math_logic
steps:
    step list_patches
"""
        prog = wsplang.parse_args_lines(code)
        steps, errs = wsplang.validate(prog)
        self.assertEqual(errs, [], f"validation errors: {errs}")
        self.assertEqual(len(steps), 1, f"assignments counted as steps: {steps}")
        self.assertEqual(steps[0].get("op"), "list_patches")

    @unittest.skipIf(
        not TORCH_AVAILABLE,
        "torch not installed in this interpreter; --dry-run needs it via "
        "engine.wsplang_ops (see module docstring)",
    )
    def test_00_offline_smoke_passes_dry_run(self):
        result = run_dry_run(CANONICAL_DIR / "00_offline_smoke.wspl")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("DRY RUN", result.stdout)
        self.assertIn("list_patches", result.stdout)
        self.assertIn("rollback_last", result.stdout)
        self.assertIn("require", result.stdout)
        # list_patches / require run, rollback_last is only simulated.
        self.assertIn("[status: ok]", result.stdout)
        self.assertIn("[status: simulated]", result.stdout)

    @unittest.skipIf(
        not TORCH_AVAILABLE,
        "torch not installed in this interpreter; --run needs it via "
        "engine.wsplang_ops (see module docstring)",
    )
    def test_00_offline_smoke_passes_run_in_isolated_copy(self):
        # --run writes a manifest under challenges/wsplang/ and list_patches
        # creates the session dir, so run it only against a throwaway copy:
        # engine/ + the program + the tracked report it requires, in a temp
        # dir. That copy becomes ROOT (ROOT is derived from the wsplang.py
        # file location), so the real checkout -- its lab/runs/ patch stack
        # and its challenges/wsplang/ -- is never touched.
        with tempfile.TemporaryDirectory(prefix="wsplang-00-run-") as tmp:
            tmp_path = Path(tmp)
            shutil.copytree(
                ROOT / "engine", tmp_path / "engine",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            program = tmp_path / "00_offline_smoke.wspl"
            shutil.copyfile(CANONICAL_DIR / "00_offline_smoke.wspl", program)
            report_rel = Path("lab/probes/tinyllama_upgrade/upgrade_v3_report.json")
            report_dst = tmp_path / report_rel
            report_dst.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / report_rel, report_dst)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(tmp_path)
            result = subprocess.run(
                [sys.executable, "-m", "engine.wsplang", str(program), "--run"],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("EXECUTION RESULTS", result.stdout)
            self.assertIn("[status: ok]", result.stdout)
            self.assertIn("[status: simulated]", result.stdout)
            # The only file --run writes is the manifest, inside the copy.
            manifest = tmp_path / "challenges/wsplang/canonical_offline_smoke.manifest.json"
            self.assertTrue(manifest.is_file(), "run must write its manifest")
            data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(data["steps_count"], 3)
            self.assertEqual(
                [s.get("op") for s in data["steps"]],
                ["list_patches", "rollback_last", "require"],
            )
            self.assertEqual(
                [(e["op"], e["status"]) for e in data["ejecucion"]],
                [("list_patches", "ok"), ("rollback_last", "simulated"),
                 ("require", "ok")],
            )
            # Nothing was popped or recorded: rollback_last is simulated
            # with allow_write=false, and the session stack stays empty.
            stack_file = tmp_path / "lab/runs/session_patches/stack.json"
            self.assertFalse(stack_file.exists(), "no patch stack must be written")

    def test_00_uses_only_core_ops_and_no_local_artefacts(self):
        text = (CANONICAL_DIR / "00_offline_smoke.wspl").read_text(encoding="utf-8")
        # Scan the program body only: the header comments name the forbidden
        # paths precisely to explain why they are absent from the steps.
        body = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        )
        for forbidden in ("hf_cache", "models/", "lab/runs/"):
            self.assertNotIn(forbidden, body, f"00 must not reference {forbidden}")
        prog = wsplang.parse_args_lines(text)
        steps, errs = wsplang.validate(prog)
        self.assertEqual(errs, [], f"00 validation errors: {errs}")
        plan = wsplang.plan_run(prog, steps)
        self.assertGreater(len(plan["pasos"]), 0)
        for st in plan["pasos"]:
            self.assertEqual(
                wsplang.op_tier(st["op"]),
                "core",
                f"00 uses non-core op {st['op']!r}",
            )
        report = ROOT / "lab/probes/tinyllama_upgrade/upgrade_v3_report.json"
        self.assertTrue(report.is_file(), "require target must be a tracked file")

    def test_03_passes_check(self):
        result = run_check(CANONICAL_DIR / "03_sealed_evaluation_and_rollback.wspl")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("[PASS]", result.stdout)

    def test_02_passes_check_with_versioned_example_spec(self):
        # Round 14: the example spec is versioned (2 fictional facts,
        # schema in engine/nullspace_write.py), so --check passes in a
        # clean checkout. --run still needs the SmolLM2-1.7B model.
        result = run_check(
            CANONICAL_DIR / "02_knowledge_compile_and_uncompile.wspl"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("[PASS]", result.stdout)
        self.assertIn("Steps: 2", result.stdout)


class TestCanonicalLocalArtefacts(unittest.TestCase):
    def test_01_fails_check_when_local_artefact_missing(self):
        for name, artefact in LOCAL_ARTEFACT_PROGRAMS:
            with self.subTest(program=name):
                if (ROOT / artefact).exists():
                    self.skipTest(f"{artefact} exists here; not a clean checkout")
                result = run_check(CANONICAL_DIR / name)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("[FAIL]", result.stdout)
                self.assertIn(artefact, result.stdout)


def _isolated_01_copy(tmp_path):
    """Throwaway copy for --check of 01: engine/ + the program + the tracked
    calib file it requires. That copy becomes ROOT (ROOT is derived from the
    wsplang.py file location), so the real checkout is never touched."""
    shutil.copytree(
        ROOT / "engine", tmp_path / "engine",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    program = tmp_path / "01_control_vector_compile.wspl"
    shutil.copyfile(CANONICAL_DIR / "01_control_vector_compile.wspl", program)
    calib_rel = Path("data/gsm8k_train.jsonl")
    calib_dst = tmp_path / calib_rel
    calib_dst.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / calib_rel, calib_dst)
    return program


def _run_check_isolated(program, tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    return subprocess.run(
        [sys.executable, "-m", "engine.wsplang", str(program), "--check"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


class TestCanonical01VectorGate(unittest.TestCase):
    def test_01_passes_check_with_empty_vector_file(self):
        # Round 15: the gate is existence-only. An empty file at the vector
        # path (no real GGUF content, no model, no base GGUF) already makes
        # --check PASS -- the validator never opens the vector.
        with tempfile.TemporaryDirectory(prefix="wsplang-01-gate-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_01_copy(tmp_path)
            vector = tmp_path / "hf_cache" / "cc" / "cc_v2.gguf"
            vector.parent.mkdir(parents=True)
            vector.touch()
            result = _run_check_isolated(program, tmp_path)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("[PASS]", result.stdout)
            self.assertIn("Steps: 1", result.stdout)

    def test_01_still_fails_without_vector_even_with_model_and_base(self):
        # Round 15: model= and base_gguf= do not substitute for the vector.
        # With the model directory and the base GGUF present but the vector
        # absent, --check still fails naming exactly the vector.
        with tempfile.TemporaryDirectory(prefix="wsplang-01-gate-") as tmp:
            tmp_path = Path(tmp)
            program = _isolated_01_copy(tmp_path)
            (tmp_path / "hf_cache" / "qwen35-08b-hf").mkdir(parents=True)
            base = tmp_path / "hf_cache" / "qwen35-08b-gguf" / "Qwen_Qwen3.5-0.8B-Q6_K.gguf"
            base.parent.mkdir(parents=True)
            base.touch()
            result = _run_check_isolated(program, tmp_path)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("[FAIL]", result.stdout)
            self.assertIn("hf_cache/cc/cc_v2.gguf", result.stdout)


if __name__ == "__main__":
    unittest.main()
