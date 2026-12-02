import unittest

import torch

from lab.probes.knowledge_to_weights.k1a import WRITER, trace, score
from lab.probes.knowledge_to_weights.k1c import (
    SUBJECTS, RELATIONS, TEMPLATES, compile_block, construct_host,
    facts_for_seed, query_rows, tid,
)


class K1cTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.set_num_threads(1)

    def test_native_keys_isolated_across_formats(self):
        m = construct_host()
        for i,s in enumerate(SUBJECTS):
            for j,r in enumerate(RELATIONS):
                for t in TEMPLATES:
                    k = trace(m,t.format(s=s,r=r))[0][-1]
                    self.assertEqual(torch.nonzero(k).flatten().tolist(),[10*i+j])
                    self.assertGreater(float(k[10*i+j]),0)

    def test_prior_and_two_writes(self):
        m = construct_host()
        facts = facts_for_seed(0)
        base = m.weights[WRITER].clone()
        for stage in (1,2):
            patch,cols = compile_block(m,facts[(stage-1)*10:stage*10])
            before = m.weights[WRITER].clone()
            m.weights[WRITER][:,cols] += patch.float()
            self.assertTrue(torch.equal(before[:,:cols[0]],m.weights[WRITER][:,:cols[0]]))
            rows = query_rows(facts,stage,4)
            self.assertEqual(len(rows),480)
            predictions = score(m,[q["prompt"] for q in rows])
            self.assertTrue(all(p["top1"]==tid(m,q["label"]) for q,p in zip(rows,predictions)))
        self.assertTrue(torch.equal(m.weights[WRITER][:,100:],base[:,100:]))
        with self.assertRaises(ValueError):
            compile_block(m,facts[:10])

    def test_sources_and_counts(self):
        self.assertEqual(facts_for_seed(0),facts_for_seed(0))
        self.assertNotEqual(facts_for_seed(0),facts_for_seed(1))
        facts=facts_for_seed(2)
        self.assertEqual(len({(s,r) for s,r,_ in facts}),100)
        rows=query_rows(facts,10,10)
        self.assertEqual(len(rows),1200)
        self.assertEqual(sum(q["family"]=="written" and q["format"]>=4 for q in rows),600)
        self.assertEqual(sum(q["family"]=="prior" for q in rows),100)
        self.assertEqual(sum(q["family"]=="unknown" for q in rows),100)


if __name__=="__main__":
    unittest.main()
