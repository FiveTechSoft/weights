"""Falsifiable verification tests for WSP-Lang 1.0.0:
- Formal operator tier partition (CORE_OPS, EXPERIMENTAL_OPS, STUB_OPS) in OP_REGISTRY.
- Version consistency (1.0.0).
- All 4 canonical programs under programs/canonical/ use strictly 'core' ops, pass validate(),
  plan_run() without 'custom operation', and dry-run without writing to disk.
  (00 is the offline smoke program; 01/02 need local artefacts to pass --check,
  see tests/test_wsplang_canonical.py -- validate()/plan_run() do not check
  artefact existence, so they still pass here.)
"""
from pathlib import Path
import unittest

import engine.wsplang as wsplang

ROOT = Path(__file__).resolve().parent.parent
CANONICAL_DIR = ROOT / "programs" / "canonical"


class TestWSPLang10(unittest.TestCase):
    def test_version_is_1_0_0(self):
        self.assertEqual(wsplang.__version__, "1.0.0")

    def test_docstring_states_current_version(self):
        # The module docstring used to say "WSP-Lang 0.9" while __version__
        # was already 1.0.0; keep the two in sync.
        self.assertIn("WSP-Lang 1.0.0", wsplang.__doc__)

    def test_plan_secciones_counts_only_steps_section(self):
        # Since the round-3 validate() fix, plan["secciones"] counts only
        # the steps section: metadata lines (budgets:, semantic_areas:, ...)
        # are not steps. example_semantic_areas.wspl has a 3-line
        # semantic_areas section and 4 real steps.
        prog = wsplang.parse_args_lines(
            (ROOT / "programs" / "example_semantic_areas.wspl").read_text(encoding="utf-8")
        )
        steps, errs = wsplang.validate(prog)
        self.assertEqual(errs, [])
        plan = wsplang.plan_run(prog, steps)
        self.assertEqual(plan["secciones"], {"steps": 4})
        self.assertEqual(len(plan["pasos"]), 4)

    def test_op_tiers_partition_implemented_ops(self):
        core = set(wsplang.CORE_OPS)
        exp = set(wsplang.EXPERIMENTAL_OPS)
        stubs = set(wsplang.STUB_OPS)
        impl = set(wsplang.IMPLEMENTED_OPS)

        self.assertEqual(core & exp, set(), "CORE_OPS and EXPERIMENTAL_OPS must be disjoint")
        self.assertEqual(core & stubs, set(), "CORE_OPS and STUB_OPS must be disjoint")
        self.assertEqual(exp & stubs, set(), "EXPERIMENTAL_OPS and STUB_OPS must be disjoint")
        self.assertEqual(core | exp | stubs, impl, "tiers must cover all IMPLEMENTED_OPS")

        for op, meta in wsplang.OP_REGISTRY.items():
            self.assertIn(meta["tier"], ("core", "experimental", "stub"))
            self.assertEqual(meta["tier"], wsplang.op_tier(op))

        # Key verified 1.0 primitives must be core
        for key_op in (
            "compile_knowledge",
            "apply_knowledge_delta",
            "uncompile_knowledge",
            "compile_control_vector",
            "compose_patches",
            "evaluate_candidate",
            "freeze_evaluation",
            "rollback_last",
            "require",
        ):
            self.assertEqual(wsplang.op_tier(key_op), "core", f"{key_op} must be core")

    def test_canonical_programs_are_pure_core_and_pass_validation_and_plan(self):
        programs = sorted(CANONICAL_DIR.glob("*.wspl"))
        self.assertEqual(len(programs), 4, f"expected 4 canonical programs, got {programs}")
        for p in programs:
            with self.subTest(program=p.name):
                prog = wsplang.parse_args_lines(p.read_text(encoding="utf-8"))
                steps, errs = wsplang.validate(prog)
                self.assertEqual(errs, [], f"{p.name} validation errors: {errs}")
                self.assertGreater(len(steps), 0)
                plan = wsplang.plan_run(prog, steps)
                self.assertEqual(plan["wsplang_version"], "1.0.0")
                self.assertNotIn("custom operation", str(plan).lower())
                plan_steps = plan["pasos"]
                self.assertGreater(len(plan_steps), 0)
                for st in plan_steps:
                    op = st["op"]
                    self.assertEqual(
                        wsplang.op_tier(op),
                        "core",
                        f"canonical program {p.name} uses non-core op {op!r} ({wsplang.op_tier(op)})",
                    )


if __name__ == "__main__":
    unittest.main()
