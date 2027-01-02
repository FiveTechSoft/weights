"""WSP Synthetic Learner 1.0 stage 2: organism learns a synthetic
world from experiences alone and generalizes to sealed pairs and
sealed compositions, beating no-learning, memorization and shuffled
controls. See laterales/synthetic-learner-20270102/INFORME.md."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.knowledge_memory import KnowledgeMemory
from engine.synthetic_compile import artifact_bytes, compile_artifact
from engine.synthetic_eval import run_seed


class TestSyntheticLearner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = run_seed(0)

    def test_discovers_codes_and_generalizes_sealed(self):
        self.assertEqual(self.row["codes_discovered"], 16)
        self.assertGreaterEqual(self.row["A_complete"]["sealed_ctx0"], 0.90)
        self.assertGreaterEqual(self.row["A_complete"]["sealed_ctx1"], 0.90)
        self.assertGreaterEqual(self.row["A_complete"]["composition"], 0.80)

    def test_controls_cannot_memorize_their_way(self):
        self.assertLessEqual(self.row["B_no_learning"]["composition"], 0.20)
        self.assertLessEqual(self.row["C_memorization"]["composition"], 0.20)
        self.assertLessEqual(self.row["D_shuffled"]["composition"], 0.20)
        self.assertEqual(self.row["F_from_zero"]["composition"],
                         self.row["A_complete"]["composition"])

    def test_retention_and_bytes(self):
        self.assertGreaterEqual(
            self.row["retention_composition"],
            0.90 * self.row["A_complete"]["composition"])
        self.assertTrue(self.row["recalled_ok"])
        self.assertLess(self.row["artifact_bytes"],
                        0.25 * self.row["experience_bytes"])

    def test_memory_never_destroys_previous_world(self):
        memory = KnowledgeMemory()
        memory.consolidate(1, {"codes": [0], "tables": []})
        memory.consolidate(2, {"codes": [1], "tables": []})
        self.assertEqual(memory.recall(1)["codes"], [0])
        self.assertEqual(memory.known_worlds(), [1, 2])

    def test_compile_counts_bytes(self):
        artifact = compile_artifact({s: s % 16 for s in range(64)},
                                    [[[0] * 16 for _ in range(16)]
                                     for _ in range(2)])
        self.assertEqual(artifact_bytes(artifact), 304)


if __name__ == "__main__":
    unittest.main()
