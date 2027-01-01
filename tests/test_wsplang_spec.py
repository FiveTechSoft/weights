"""docs/wsplang_specification.md must match the engine: same version, every implemented op listed in the op table with
its kind, and no step documented as a WSP-Lang op that the runtime rejects."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import engine.wsplang as w  # noqa: E402

SPEC = (ROOT / "docs" / "wsplang_specification.md").read_text(encoding="utf-8")


class TestSpec(unittest.TestCase):
    def test_version_matches_engine(self):
        m = re.search(r"\*\*Version:\*\*\s*([0-9.]+)", SPEC)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), w.__version__)

    def test_every_implemented_op_is_in_the_table_with_its_kind(self):
        table = SPEC.split("<!-- ops:begin -->")[1].split("<!-- ops:end -->")[0]
        rows = {}
        for r in table.splitlines():
            if r.startswith("| `"):
                cells = [c.strip() for c in r.strip().strip("|").split("|")]
                rows[cells[0].strip("`")] = cells[1:]
        self.assertEqual(set(rows), set(w.IMPLEMENTED_OPS))
        for op, (kind, tier, documented) in rows.items():
            # External review 2027-01-02: model-writing ops are not
            # read/report, the tier column must match the engine, and
            # no op may remain undocumented.
            want = ("stub" if op in w.STUB_OPS else "writes new model" if op in w.NEW_MODEL_OPS
                    else "read / report" if op in w.READ_ONLY_OPS
                    else "candidate artifact writer" if op in w.CANDIDATE_ARTIFACT_OPS else "writes weights")
            self.assertEqual(kind, want, op)
            self.assertEqual(tier, w.op_tier(op), op)
            self.assertNotIn("not documented yet", documented, op)

    def test_no_step_documented_that_the_runtime_rejects(self):
        steps = set(re.findall(r"^\s*step ([a-z_\-]+)", SPEC, re.M))
        self.assertFalse(steps - w.IMPLEMENTED_OPS, sorted(steps - w.IMPLEMENTED_OPS))

    def test_section_9_plan_example_matches_engine(self):
        # The §9 example must be the real plan_run() output for
        # programs/example_semantic_areas.wspl, not a 2026-11-03 extract:
        # the old example showed a "plan.ops" key that never existed in
        # 1.0.0 and only 2 of the 4 steps.
        section9 = SPEC.split("## 9.")[1]
        m = re.search(r"```json\n(.*?)\n```", section9, re.S)
        self.assertIsNotNone(m, "§9 must contain a json example block")
        import json
        example = json.loads(m.group(1))
        text = (ROOT / "programs" / "example_semantic_areas.wspl").read_text(encoding="utf-8")
        prog = w.parse_args_lines(text)
        steps, errs = w.validate(prog)
        self.assertEqual(errs, [])
        self.assertEqual(example, w.plan_run(prog, steps))
        self.assertNotIn("ops", example)


if __name__ == "__main__":
    unittest.main()
