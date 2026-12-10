import unittest

import torch

from lab.probes.knowledge_to_weights.k1a import score
from lab.probes.knowledge_to_weights.k1d import (
    WRITER, VALUES, code, construct_host, facts_for_seed, compile_block,
    apply_block, query_rows, tid,
)


class K1dTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.set_num_threads(1)

    def test_codebook(self):
        codes = [code(v) for v in VALUES]
        self.assertEqual(len({tuple(c.tolist()) for c in codes}), 10)
        for i in range(0, 10, 2):
            self.assertTrue(torch.equal(codes[i], -codes[i + 1]))

    def test_base_and_partial_writes(self):
        m = construct_host()
        facts = facts_for_seed(0)
        base = {k:v.clone() for k,v in m.weights.items()}
        for stage in range(3):
            if stage:
                p,r,c = compile_block(m,facts[(stage-1)*24:stage*24])
                m.weights[WRITER] = apply_block(m.weights[WRITER],p,r,c)
            rows = query_rows(facts,stage,4)
            self.assertEqual(len(rows),1040)
            predictions = score(m,[q["prompt"] for q in rows])
            self.assertTrue(all(x["top1"] == tid(m,q["label"])
                                for x,q in zip(predictions,rows)))
        self.assertEqual(int((m.weights[WRITER]!=base[WRITER]).sum()),192)
        self.assertTrue(all(torch.equal(v,m.weights[k]) for k,v in base.items() if k!=WRITER))
        with self.assertRaises(ValueError):
            compile_block(m,facts[:24])

    def test_fixture(self):
        facts = facts_for_seed(1)
        self.assertEqual(len({(s,r) for s,r,_ in facts}),240)
        self.assertEqual(facts,facts_for_seed(1))
        self.assertNotEqual(facts,facts_for_seed(2))
        rows=query_rows(facts,10,10)
        self.assertEqual(len(rows),2600)
        self.assertEqual(sum(q["family"]=="written" and q["format"]>=4 for q in rows),1440)


if __name__=="__main__":
    unittest.main()
