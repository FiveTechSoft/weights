import unittest

import torch

from engine.compact_memory_compile import append_tensors, patterns_of
from engine.compiled_memory import CompiledMemory
from engine.compact_memory import SOURCE_SHA


class AppendTests(unittest.TestCase):
    def setUp(self):
        self.old=dict(conv=torch.tensor([[[1.],[-1.]],[[-1.],[1.]]]),
                      bias=torch.tensor([-1.,-1.]),relation=torch.tensor([1.,0.]),
                      hidden_A=torch.tensor([[2.,3.],[4.,5.]]))
        self.kw=dict(vocab=4,hidden=2)

    def test_append_and_preserve(self):
        self.assertEqual(patterns_of(self.old),[[1],[2]])
        result=append_tensors(self.old,[[0,3]],torch.tensor([[6.,7.]]),**self.kw)
        self.assertEqual(patterns_of(result),[[1],[2],[0,3]])
        self.assertTrue(torch.equal(result["conv"][:2,:,-1:],self.old["conv"]))
        self.assertTrue(torch.equal(result["hidden_A"][:2],self.old["hidden_A"]))
        self.assertTrue(torch.equal(result["relation"],self.old["relation"]))
        mem=CompiledMemory(result,vocab_size=4,hidden_size=2,
                           expected_source_sha256=SOURCE_SHA,actual_source_sha256=SOURCE_SHA)
        base=torch.zeros(4,4)
        head=torch.tensor([[1.,0.],[0.,1.],[1.,1.],[-1.,0.]])
        _,active=mem.apply(torch.tensor([[1,0],[0,3],[3,0],[1,2]]),torch.ones(4,2),base,head)
        self.assertTrue(torch.equal(active,torch.tensor([[1.,0.,0.],[0.,0.,1.],[0.,0.,0.],[0.,0.,0.]])))

    def test_fail_closed_collision(self):
        for patterns in ([[1]],[[0,1]],[[4]],[[0,3],[3]]):
            with self.assertRaises(ValueError):
                append_tensors(self.old,patterns,torch.zeros(len(patterns),2),**self.kw)
        with self.assertRaises(ValueError):
            append_tensors(self.old,[[0,3]],torch.full((1,2),float("nan")),**self.kw)


if __name__=="__main__":
    unittest.main()
