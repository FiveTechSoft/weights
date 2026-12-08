"""Canonical programs: what `--check` must do in a clean checkout.

- 00_offline_smoke.wspl is self-contained (core read-only / patch-stack ops
  plus a `require` guard on a tracked report) and must PASS --check with no
  local model, no hf_cache/ and no lab/runs/ artefacts.
- 01 and 02 are real, verified programs that REQUIRE local artefacts which
  are not in the repo (see their headers). In a clean checkout --check must
  FAIL on them with "artefacto inexistente": that is the feasibility
  guardrail working, not a broken program. The tests below assert exactly
  that failure when the artefact is absent, and skip when a developer
  machine happens to have the artefact (then it is not a clean checkout).
- 03 passes --check in a clean checkout (patch-stack ops only).

These tests run the real CLI as a subprocess; they do not relax
check_feasibility and they do not execute any step.
"""
import subprocess
import sys
import unittest
from pathlib import Path

import engine.wsplang as wsplang

ROOT = Path(__file__).resolve().parent.parent
CANONICAL_DIR = ROOT / "programs" / "canonical"

# (program, local artefact whose absence must make --check fail)
LOCAL_ARTEFACT_PROGRAMS = (
    ("01_control_vector_compile.wspl", "hf_cache/cc/cc_v2.gguf"),
    ("02_knowledge_compile_and_uncompile.wspl", "lab/probes/nullspace_k2w/spec_example.json"),
)


def run_check(program: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "engine.wsplang", str(program), "--check"],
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


class TestCanonicalLocalArtefacts(unittest.TestCase):
    def test_01_and_02_fail_check_when_local_artefact_missing(self):
        for name, artefact in LOCAL_ARTEFACT_PROGRAMS:
            with self.subTest(program=name):
                if (ROOT / artefact).exists():
                    self.skipTest(f"{artefact} exists here; not a clean checkout")
                result = run_check(CANONICAL_DIR / name)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("[FAIL]", result.stdout)
                self.assertIn(artefact, result.stdout)


if __name__ == "__main__":
    unittest.main()
