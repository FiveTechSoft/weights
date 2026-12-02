import unittest

import torch

from lab.probes.knowledge_to_weights.k1a import trace, score
from lab.probes.knowledge_to_weights.k1b import construct_host, facts_for_seed, prompts_for_facts


class K1bTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.set_num_threads(1)

    def test_base_fact_independence_and_abstention(self):
        a, b = construct_host(), construct_host()
        self.assertTrue(all(torch.equal(a.weights[k], b.weights[k]) for k in a.weights))
        self.assertNotEqual(facts_for_seed(0), facts_for_seed(1))
        prompts = sum((list(x) for x in prompts_for_facts(facts_for_seed(0))), [])
        self.assertEqual(len(prompts), 80)
        abstain = a.tokenizer.encode("?", add_bos=False)[0]
        self.assertTrue(all(row["top1"] == abstain for row in score(a, prompts)))

    def test_native_invariance_and_relation_disambiguation(self):
        m = construct_host()
        direct, alt, unknown = prompts_for_facts(facts_for_seed(0))
        keys = torch.stack([trace(m, p)[0][-1] for p in direct], dim=1)
        self.assertEqual(int(torch.linalg.matrix_rank(keys)), 10)
        for i, p in enumerate(alt):
            k = trace(m, p)[0][-1]
            similarity = torch.nn.functional.cosine_similarity(k[:, None], keys, dim=0)
            self.assertEqual(int(similarity.argmax()), i % 10)
            self.assertGreater(float(similarity[i % 10]), .99)
        for p in unknown:
            k = trace(m, p)[0][-1]
            self.assertLess(float(k[:10].abs().max()), 1e-8)


if __name__ == "__main__":
    unittest.main()
