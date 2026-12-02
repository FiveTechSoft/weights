import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from engine.compiled_memory import CompiledMemory, sha_file


class CompiledMemoryTests(unittest.TestCase):
    def setUp(self):
        # two single-token addresses (1 and 2) in vocabulary of size four
        self.p=dict(conv=torch.tensor([[[1.],[-1.]],[[-1.],[1.]]]),
                    bias=torch.tensor([-1.,-1.]),relation=torch.tensor([1.,0.]),
                    hidden_A=torch.tensor([[2.,3.],[4.,5.]]))
        self.kw=dict(vocab_size=4,hidden_size=2,expected_source_sha256="a"*64,
                     actual_source_sha256="a"*64)
        self.w=torch.tensor([[1.,0.],[0.,1.],[1.,1.],[-1.,0.]])

    def test_native_tensor_equations_and_fail_closed_address(self):
        memory=CompiledMemory(self.p,**self.kw)
        ids=torch.tensor([[1,0],[2,0],[0,3],[1,2],[1,0]])
        rel=torch.tensor([[1.,0.],[1.,0.],[1.,0.],[1.,0.],[-1.,0.]])
        base=torch.arange(20,dtype=torch.float32).reshape(5,4)
        scores,active=memory.apply(ids,rel,base,self.w)
        expected=torch.tensor([[1.,0.],[0.,1.],[0.,0.],[0.,0.],[0.,0.]])
        self.assertTrue(torch.equal(active,expected))
        self.assertTrue(torch.equal(scores,base+(expected@self.p["hidden_A"])@self.w.T))
        self.assertTrue(torch.equal(scores[2:],base[2:]))

    def test_guardrails(self):
        for key,value in (("bias",torch.zeros(2)),("conv",torch.ones(2,2,1)),
                          ("relation",torch.tensor([float("nan"),0.])),
                          ("hidden_A",torch.zeros(3,2))):
            with self.assertRaises(ValueError):
                CompiledMemory({**self.p,key:value},**self.kw)
        with self.assertRaises(ValueError):
            CompiledMemory(self.p,**{**self.kw,"actual_source_sha256":"b"*64})
        mem=CompiledMemory(self.p,**self.kw)
        with self.assertRaises(ValueError):
            mem.apply(torch.tensor([[4]]),torch.ones(1,2),torch.zeros(1,4),self.w)
        with self.assertRaises(ValueError):
            mem.apply(torch.tensor([[1]]),torch.ones(1,3),torch.zeros(1,4),self.w)

    def test_digest_bound_cold_load(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"memory.safetensors"
            save_file(self.p,str(path))
            digest=sha_file(path)
            CompiledMemory.load(path,expected_sha256=digest,**self.kw)
            with self.assertRaises(ValueError):
                CompiledMemory.load(path,expected_sha256="0"*64,**self.kw)


if __name__=="__main__":
    unittest.main()
