import copy
import unittest

from lab.probes.knowledge_to_weights.compile_tables import (
    compile_corpus, digest, verify_artifact,
)
from lab.probes.knowledge_to_weights.fixtures import fixture, questions, question_hash, Query
from lab.probes.knowledge_to_weights.oracle import ExternalOracle
from lab.probes.knowledge_to_weights.run import smoke


class K2WK0Tests(unittest.TestCase):
    def test_exact_counts_and_provenance(self):
        a = compile_corpus(["a owns b.", "a owns b.", "a connects c."])
        self.assertEqual(a["unigrams"], [["a", 3], ["b", 2], ["c", 1], ["connects", 1], ["owns", 2]])
        self.assertEqual(a["bigrams"], [["a", "connects", 1], ["a", "owns", 2],
                                         ["connects", "c", 1], ["owns", "b", 2]])
        self.assertEqual(a["skipgrams_gap1"], [["a", "b", 2], ["a", "c", 1]])
        self.assertEqual(a["facts"][1]["lines"], [1, 2])
        verify_artifact(a)

    def test_collision_policy(self):
        with self.assertRaises(ValueError):
            compile_corpus(["a owns b.", "a owns c."])
        for policy in ("reject", "replace"):
            with self.assertRaises(ValueError):
                compile_corpus(["a owns b.", "c owns b."], conflict=policy)
        with self.assertRaises(ValueError):
            compile_corpus([], conflict="ignore")

    def test_explicit_replacement(self):
        a = compile_corpus(["a owns b.", "a owns c.", "d owns b."], conflict="replace")
        oracle = ExternalOracle(a)
        self.assertEqual(oracle.answer(Query("direct", "a", "owns")), "c")
        self.assertEqual(oracle.answer(Query("inverse", "b", "owns")), "d")
        self.assertEqual(a["events"][1]["previous"], "b")
        self.assertEqual(a["facts"][0]["lines"], [2])
        verify_artifact(a)

    def test_distinct_relations_and_unknowns(self):
        oracle = ExternalOracle(compile_corpus(["a owns b.", "a connects c.", "c owns d."]))
        self.assertEqual(oracle.answer(Query("direct", "a", "owns")), "b")
        self.assertEqual(oracle.answer(Query("direct", "a", "connects")), "c")
        self.assertEqual(oracle.answer(Query("chain", "a", "connects", "owns")), "d")
        self.assertIsNone(oracle.answer(Query("chain", "b", "connects", "owns")))
        self.assertIsNone(oracle.answer(Query("inverse", "missing", "owns")))

    def test_invalid_source(self):
        for line in ("a owns b", "a likes b.", "a owns b. extra", " a owns b.", "", None):
            with self.subTest(line=line), self.assertRaises(ValueError):
                compile_corpus([line])

    def test_tampering_even_after_rehash(self):
        a = compile_corpus(["a owns b."])
        bad = copy.deepcopy(a)
        bad["facts"][0]["object"] = "c"
        with self.assertRaises(ValueError):
            verify_artifact(bad)
        bad["sha256"] = digest({k: v for k, v in bad.items() if k != "sha256"})
        with self.assertRaises(ValueError):
            verify_artifact(bad)

    def test_fixture_determinism(self):
        self.assertEqual(fixture(7), fixture(7))
        self.assertNotEqual(fixture(7), fixture(8))
        source, facts, chains = fixture(7)
        self.assertEqual(len(facts), 100)
        self.assertEqual(len(chains), 50)
        self.assertEqual(len(set(source)), 100)
        self.assertEqual(compile_corpus(source)["sha256"], compile_corpus(source)["sha256"])
        self.assertNotEqual(compile_corpus(source)["sha256"], compile_corpus(reversed(source))["sha256"])

    def test_disjoint_templates_and_no_composed_facts(self):
        source, facts, chains = fixture(7)
        dev, sealed = questions(facts, chains, "dev"), questions(facts, chains, "sealed")
        self.assertTrue(set(x.prompt for x in dev).isdisjoint(x.prompt for x in sealed))
        self.assertTrue(set(x.id for x in dev).isdisjoint(x.id for x in sealed))
        self.assertNotEqual(question_hash(dev), question_hash(sealed))
        self.assertTrue(all((s, r, o) not in facts and (s, r2, o) not in facts
                            for s, r, r2, o in chains))
        self.assertTrue(all("unknown" not in line for line in source))
        self.assertEqual(len(dev), 450)

    def test_smoke_is_only_external(self):
        for seed in (0, 1, 2):
            artifact, report = smoke(seed)
            self.assertEqual(len(artifact["facts"]), 100)
            self.assertTrue(report["pass"])
            self.assertEqual(report["scores"], {
                "chain": {"correct": 50, "total": 50},
                **{k: {"correct": 100, "total": 100}
                   for k in ("direct", "inverse", "paraphrase", "unknown")},
            })
            self.assertEqual(report["arm"], "external_structured_lookup_only")
            self.assertFalse(report["native_weights_edited"])
            self.assertFalse(report["sealed_scored"])

    def test_small_smoke_and_invalid_size(self):
        _, report = smoke(0, 3)
        self.assertEqual(report["facts"], 12)
        self.assertEqual(report["scores"]["chain"]["total"], 6)
        for groups in (0, 26, True):
            with self.assertRaises(ValueError):
                fixture(0, groups)


if __name__ == "__main__":
    unittest.main()
