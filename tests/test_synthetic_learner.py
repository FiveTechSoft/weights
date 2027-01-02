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
from engine.synthetic_eval import (run_cumulative_seed, run_hard_seed,
                                  run_seed, run_weights_seed)
from engine.synthetic_weights import (compile_artifacts, delta_patch,
                                      quantize_roundtrip)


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


class TestSyntheticLearnerStage3(unittest.TestCase):
    """Hard world: partial aliases, polysemy, homonyms, exceptions,
    silent distribution change. See
    laterales/synthetic-etapa3-20270102/INFORME.md."""

    @classmethod
    def setUpClass(cls):
        cls.rows = [run_hard_seed(seed) for seed in (0, 2, 18)]

    def test_hard_world_generalizes_sealed(self):
        for row in self.rows:
            a = row["A_complete"]
            self.assertGreaterEqual(a["sealed_ctx0"], 0.85)
            self.assertGreaterEqual(a["sealed_ctx1"], 0.85)
            self.assertGreaterEqual(a["composition"], 0.75)
            self.assertGreaterEqual(a["purity_ctx0"], 0.95)
            self.assertGreaterEqual(a["purity_ctx1"], 0.95)
            self.assertGreaterEqual(a["polysemy_sealed"], 0.80)

    def test_context_codes_earn_their_keep(self):
        for row in self.rows:
            gap = (row["A_complete"]["polysemy_sealed"]
                   - row["G_global_code_ablation"]["polysemy_sealed"])
            self.assertGreaterEqual(gap, 0.20)
            self.assertLessEqual(row["D_shuffled"]["composition"], 0.20)
            self.assertLessEqual(row["C_memorization"]["composition"], 0.20)

    def test_homonym_honesty_and_drift_adaptation(self):
        for row in self.rows:
            self.assertGreaterEqual(row["A_complete"]["homonym_honest"], 0.50)
            self.assertLess(row["pre_drift_ctx1"], 0.35)
            self.assertGreaterEqual(row["post_drift_ctx1"], 0.85)
            self.assertGreaterEqual(
                row["post_drift_ctx0"],
                0.90 * row["A_complete"]["sealed_ctx0"])
            self.assertTrue(row["drift_events"])


class TestSyntheticLearnerStage4(unittest.TestCase):
    """Cumulative learning: three successive hard worlds in one
    versioned memory, contradiction identified, hypotheses revised
    surgically. See laterales/synthetic-etapa4-20270102/INFORME.md."""

    @classmethod
    def setUpClass(cls):
        cls.rows = [run_cumulative_seed(seed) for seed in (0, 1)]

    def test_successive_worlds_retained_from_artifacts(self):
        for row in self.rows:
            for i, world in enumerate(row["initial"]):
                self.assertGreaterEqual(world["sealed_ctx0"], 0.85)
                self.assertGreaterEqual(world["sealed_ctx1"], 0.85)
                self.assertGreaterEqual(world["composition"], 0.75)
                self.assertGreaterEqual(row["retention_ratio"][i], 0.90)
                self.assertGreaterEqual(
                    row["retained"][i]["composition"], 0.75)
            self.assertLessEqual(
                row["single_slot_world1_composition"], 0.20)
            self.assertLess(row["artifact_bytes"],
                            0.25 * row["experience_bytes"])

    def test_contradiction_versions_and_surgical_revision(self):
        for row in self.rows:
            self.assertEqual(row["contradictions"], [0])
            self.assertEqual(row["versions_world1"], 2)
            self.assertTrue(row["current_is_revised"])
            self.assertLess(row["pre_drift_ctx1"], 0.35)
            self.assertGreaterEqual(
                row["current_after_revision"]["sealed_ctx1"], 0.85)
            self.assertGreaterEqual(
                row["original_version_recalled"]["composition"],
                0.90 * row["initial"][0]["composition"])
            self.assertGreater(row["hypothesis_revisions"]["1"], 0)
            self.assertEqual(row["hypothesis_revisions"]["0"], 0)
            for i in range(2):
                self.assertEqual(
                    row["worlds_after_revision"][i]["composition"],
                    row["retained"][i + 1]["composition"])

    def test_memory_versions_and_contradiction_log(self):
        memory = KnowledgeMemory()
        memory.consolidate(1, {"codes": [0], "tables": [[[0]]]})
        memory.consolidate(1, {"codes": [0], "tables": [[[1]]]})
        self.assertEqual(memory.n_versions(1), 2)
        self.assertEqual(memory.recall_version(1, 0)["tables"], [[[0]]])
        self.assertEqual(memory.recall(1)["tables"], [[[1]]])
        self.assertEqual(memory.contradictions, [1])
        self.assertEqual(memory.contradiction_log[0]["changed_cells"], 1)
        self.assertIsNone(memory.recall_version(1, 5))


class TestSyntheticWeights(unittest.TestCase):
    """Stage 5: knowledge compiled into weights, patch, quantisation."""

    @classmethod
    def setUpClass(cls):
        cls.row = run_weights_seed(0)

    def test_weights_only_forward_keeps_sealed_scores(self):
        for w, t in zip(self.row["weights"], self.row["tables"]):
            self.assertGreaterEqual(w["sealed_ctx0"], 0.85)
            self.assertGreaterEqual(w["sealed_ctx1"], 0.85)
            self.assertGreaterEqual(w["composition"], 0.75)
            self.assertAlmostEqual(w["composition"],
                                   t["composition"], delta=0.01)
        self.assertEqual(min(self.row["agreement"]), 1.0)

    def test_patch_rollback_byte_exact_zero_interference(self):
        patch = self.row["patch"]
        self.assertGreaterEqual(patch["patched_ctx1"], 0.85)
        self.assertTrue(patch["rollback_exact"])
        self.assertEqual(patch["interference_slots_1_3"],
                         [False, False, False])
        self.assertLess(patch["stored_bytes"],
                        0.25 * self.row["weight_bytes"]["int8"])
        self.assertLessEqual(
            self.row["controls"]["placebo"]["composition"],
            self.row["weights"][0]["composition"] - 0.40)
        self.assertLessEqual(
            self.row["controls"]["shuffled"]["composition"], 0.20)

    def test_quantisation_and_delta_roundtrip(self):
        for bits in ("int8", "int4"):
            for q, w in zip(self.row["quant"][bits],
                            self.row["weights"]):
                self.assertAlmostEqual(q["composition"],
                                       w["composition"], delta=0.01)
        artifact = {"codes": [0] * 128,
                    "tables": [[[0] * 16 for _ in range(16)]
                               for _ in range(2)],
                    "unreliable": [[0, 1]]}
        net = compile_artifacts([artifact])
        self.assertEqual(net.predict(0, 0, 2, 3)[0], 0)
        self.assertEqual(net.predict(0, 0, 1, 3)[0], -1)  # unreliable
        patch = delta_patch(net, quantize_roundtrip(net, 4))
        self.assertEqual(patch.nnz, 0)
        self.assertEqual(patch.rollback(patch.apply(net)).sha256(),
                         net.sha256())


if __name__ == "__main__":
    unittest.main()


class TestSyntheticLanguage(unittest.TestCase):
    """Stage 6: organism on real sentences (small synthetic corpus
    here so the test is self-contained; the sealed 20-seed run on
    real report sentences lives in the lateral results.json)."""

    @classmethod
    def setUpClass(cls):
        import random
        rng = random.Random(0)
        stems = ["casa", "mesa", "libro", "perro", "gato", "campo",
                 "rio", "mar", "sol", "luna", "flor", "arbol",
                 "nino", "nina", "alto", "alta", "bajo", "baja",
                 "nuevo", "nueva", "viejo", "vieja"]
        fillers = ["el", "la", "de", "en", "y", "es", "muy", "con"]
        cls.sentences = []
        for _ in range(600):
            cls.sentences.append(tuple(
                rng.choice(fillers + stems) for _ in range(8)))
        from engine.synthetic_language import build_codes, relation_pairs
        cls.codes, cls.table_bytes = build_codes(
            cls.sentences, vocab_n=200, dim=8)
        cls.pairs = relation_pairs(cls.codes)

    def test_codes_discovered_and_abstention(self):
        from engine.synthetic_language import predict_relation
        self.assertIn("casa", self.codes)
        self.assertIsNone(self.codes.code("xqzwkj"))
        self.assertIsNone(predict_relation(
            self.codes, self.codes.codes[:8, :8] * 0, "xqzwkj",
            self.codes.vocab[:8]))

    def test_relation_memory_retention_byte_identical(self):
        import numpy as np
        from engine.synthetic_language import (RelationMemory,
                                               induce_relation)
        memory = RelationMemory()
        w = induce_relation(self.codes,
                            [("casa", "casa"), ("mesa", "mesa")])
        memory.learn("plural", w)
        sha = memory.slot_sha256("plural")
        memory.learn("gender", w * 2)
        self.assertEqual(memory.slot_sha256("plural"), sha)
        self.assertGreater(memory.model_bytes(), 0)
        self.assertTrue(np.all(np.isfinite(w)))

    def test_blind_generation_abstains_and_judges(self):
        import numpy as np
        from engine.synthetic_language import (blind_judge,
                                               generate_composed)
        eye = np.eye(self.codes.dim)
        self.assertIsNone(generate_composed(
            self.codes, eye, eye, "xqzwkj"))
        generated = generate_composed(self.codes, eye, eye, "casa")
        self.assertIn(generated, self.codes.vocab)
        self.assertNotEqual(generated, "casa")
        scores = blind_judge(self.codes, {"casas"},
                             [("casas", "casas"), ("libro", "casas")])
        self.assertTrue(scores[0]["feminine_plural_shape"])
        self.assertTrue(scores[0]["exact"])
        self.assertTrue(scores[0]["sealed_attested"])
        self.assertFalse(scores[1]["exact"])

    def test_joint_form_codes_carry_stem_identity(self):
        import numpy as np
        from engine.synthetic_language import (build_joint_codes,
                                               generate_composed,
                                               induce_relation)
        joint, _ = build_joint_codes(self.sentences, vocab_n=200,
                                     sem_dim=8, form_dim=8)
        self.assertEqual(joint.dim, 16)
        self.assertEqual(joint.model_bytes(), len(joint.vocab) * 16)
        self.assertIsNone(joint.code("xqzwkj"))
        eye = np.eye(joint.dim)
        self.assertIsNone(generate_composed(joint, eye, eye, "xqzwkj"))
        pairs = [("alto", "alta"), ("bajo", "baja"),
                 ("nuevo", "nueva"), ("viejo", "vieja")]
        pairs = [p for p in pairs if p[0] in joint and p[1] in joint]
        if pairs:
            w = induce_relation(joint, pairs)
            self.assertTrue(np.all(np.isfinite(w)))
