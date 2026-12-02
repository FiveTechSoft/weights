"""test_wsplang_ops_dispatch.py — structural and smoke tests for the declarative dispatch layer.

The dispatch table for execute_plan_v4 lives in engine/wsplang_ops.py (`OP_HANDLERS`).
These tests pin set invariants rather than hardcoded branch counts so parallel PRs adding
ops never conflict unnecessarily:
  - `set(OP_HANDLERS) == set(IMPLEMENTED_OPS)` (every implemented op is dispatched, no orphans);
  - `OP_HANDLERS` and `SKIPPED_OPS` are disjoint and cover `OPS_ALLOWED`;
  - every handler has the canonical 5-arg signature `(ctx, op, positional, named, res)`;
  - every dispatched op reaches its handler and produces a well-formed step result.
"""
import inspect
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import engine.wsplang as wsplang  # noqa: E402
import engine.wsplang_ops as ops_module  # noqa: E402

KNOWN_STATUSES = {"ok", "simulated", "unsupported_backend", "stub_result",
                  "security_rejection", "assertion_failed", "error",
                  "guard_failed", "skipped (non-interactive op)"}


def dispatch_ops():
    """Every op reachable by OP_HANDLERS, sorted."""
    return sorted(ops_module.OP_HANDLERS)


class TestDispatchStructure(unittest.TestCase):
    def test_op_handlers_matches_implemented_ops(self):
        self.assertEqual(set(ops_module.OP_HANDLERS), set(wsplang.IMPLEMENTED_OPS))

    def test_op_handlers_and_skipped_partition_ops_allowed(self):
        dispatched = set(ops_module.OP_HANDLERS)
        skipped = set(ops_module.SKIPPED_OPS)
        self.assertFalse(dispatched & skipped, sorted(dispatched & skipped))
        self.assertEqual(dispatched | skipped, set(wsplang.OPS_ALLOWED))

    def test_every_handler_has_canonical_signature(self):
        canonical = ["ctx", "op", "positional", "named", "res"]
        for op, handler in sorted(ops_module.OP_HANDLERS.items()):
            self.assertTrue(callable(handler), f"{op}: handler is not callable")
            params = list(inspect.signature(handler).parameters)
            self.assertEqual(params, canonical, f"{op} ({handler.__name__}) signature drifted")

    def test_else_branch_skips_non_interactive_ops(self):
        res = {"op": "not_an_op", "args": "", "status": "ok"}
        ops_module.dispatch(None, "not_an_op", [], {}, res)
        self.assertEqual(res["status"], "skipped (non-interactive op)")


class TestDispatchSmoke(unittest.TestCase):
    def test_every_op_reaches_its_handler_and_produces_a_step_result(self):
        prog = {"model": [("x", "model:test")], "steps": [], "__root__": []}
        with tempfile.TemporaryDirectory() as td:
            for op in dispatch_ops():
                with self.subTest(op=op):
                    plan = {"pasos": [{"op": op, "args": ""}], "budgets": {},
                            "theoretical_framework": "test"}
                    results = wsplang.execute_plan_v4(plan, prog, model_path=td, dry_run=True)
                    self.assertEqual(len(results), 1)
                    r = results[0]
                    self.assertEqual(r["op"], op)
                    self.assertIn(r["status"], KNOWN_STATUSES,
                                  f"{op} returned unexpected status {r['status']!r}")
                    self.assertNotEqual(r["status"], "skipped (non-interactive op)",
                                        f"{op} fell through to the else branch")


if __name__ == "__main__":
    unittest.main()
