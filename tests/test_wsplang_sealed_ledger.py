"""Sealed-use ledger (data/sealed_uses.json): every run on a single-use suite is recorded, one pre-registered
experiment shares a use_id, a new use_id (or an unlabeled run after a labeled one) is a second use and is refused
unless force_reuse=true. Written before the feature: the previous guard read only the human `use` field of the
sealed file, which no one wrote, so it never fired."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang_bench as wb  # noqa: E402

FAKE = {"choices": [{"message": {"content": "\\boxed{1}", "reasoning_content": "r"}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 7}, "timings": {"predicted_per_second": 1.0}}
IDENT = {"model_path": "C:/x/m.gguf", "model_sha": "a" * 64, "extras": {}, "binary": {"path": "s.exe", "sha256": None}}
SEALED_SHA = "f" * 64


def sealed_suite(name="sealed-t", sha=SEALED_SHA):
    return wb.make_suite(name, gsm_idx=[0], math_idx=[], max_tokens=64, preservation=False,
                         sealed_file="data/sealed_confirm.json", sealed_sha256=sha)


class SealedLedgerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ledger = Path(self.tmp.name) / "sealed_uses.json"
        patcher = mock.patch.object(wb, "LEDGER", self.ledger)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_suite(self, suite, arm="a", use_id=None, force_reuse=False):
        with mock.patch.object(wb, "_post", return_value=FAKE), \
                mock.patch.object(wb.bench_runner, "served_info", return_value=None), \
                mock.patch.object(wb, "server_identity", return_value=dict(IDENT)):
            return wb.bench_run(suite, 8099, Path(self.tmp.name) / f"{arm}.json", arm, log=lambda m: None,
                                work_dir=Path(self.tmp.name), force_reuse=force_reuse, use_id=use_id)

    def test_single_use_run_is_recorded_in_the_ledger(self):
        rep = self.run_suite(sealed_suite(), arm="base", use_id="exp42")
        self.assertEqual(rep["use_id"], "exp42")
        self.assertEqual(rep["sealed_prior_uses"], 0)
        uses = wb.sealed_uses(SEALED_SHA)
        self.assertEqual(len(uses), 1)
        self.assertEqual((uses[0]["use_id"], uses[0]["arm"], uses[0]["forced"]), ("exp42", "base", False))
        self.assertEqual(uses[0]["sealed_sha256"], SEALED_SHA)

    def test_same_use_id_continues_the_experiment_base_arm_placebo(self):
        s = sealed_suite()
        self.run_suite(s, arm="base", use_id="exp42")
        self.run_suite(s, arm="vec", use_id="exp42")     # must not raise
        self.run_suite(s, arm="placebo", use_id="exp42")  # must not raise
        self.assertEqual(len(wb.sealed_uses(SEALED_SHA)), 3)

    def test_new_use_id_is_a_second_use_and_needs_force(self):
        s = sealed_suite()
        self.run_suite(s, arm="base", use_id="exp42")
        with self.assertRaises(wb.SealedSpent):
            self.run_suite(s, arm="base", use_id="exp43")
        forced = self.run_suite(s, arm="base", use_id="exp43", force_reuse=True)
        self.assertTrue(forced["force_reuse"])
        uses = wb.sealed_uses(SEALED_SHA)
        self.assertEqual(len(uses), 2)
        self.assertEqual(uses[1]["forced"], True)

    def test_unlabeled_runs_continue_only_an_unlabeled_use(self):
        s = sealed_suite()
        self.run_suite(s, arm="base", use_id="exp42")
        with self.assertRaises(wb.SealedSpent):
            self.run_suite(s, arm="vec")  # no use_id after a labeled use
        s2 = sealed_suite("sealed-t2", sha="e" * 64)
        self.run_suite(s2, arm="base")  # first use of another set, unlabeled: allowed
        self.run_suite(s2, arm="vec")   # still unlabeled: same experiment
        self.assertEqual(len(wb.sealed_uses(SEALED_SHA)), 1)
        self.assertEqual(len(wb.sealed_uses("e" * 64)), 2)

    def test_non_single_use_suites_never_touch_the_ledger(self):
        s = wb.make_suite("tiny", gsm_idx=[0], math_idx=[], max_tokens=64, preservation=False)
        self.run_suite(s, arm="a", use_id="whatever")
        self.assertFalse(self.ledger.exists())
        self.assertEqual(wb.sealed_uses(), [])

    def test_sealed_status_groups_and_counts(self):
        self.run_suite(sealed_suite(), arm="base", use_id="exp42")
        self.run_suite(sealed_suite(), arm="vec", use_id="exp42")
        st = wb.sealed_status()
        self.assertEqual(list(st), [SEALED_SHA])
        self.assertEqual([u["arm"] for u in st[SEALED_SHA]], ["base", "vec"])

    def test_ledger_is_valid_json_and_survives_a_reread(self):
        self.run_suite(sealed_suite(), arm="base", use_id="exp42")
        data = json.loads(self.ledger.read_text(encoding="utf-8"))
        self.assertEqual(len(data["uses"]), 1)
        self.assertEqual(wb.sealed_uses(SEALED_SHA)[0]["run"], str(Path(self.tmp.name) / "base.json"))


if __name__ == "__main__":
    unittest.main()
