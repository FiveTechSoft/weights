import unittest
from types import SimpleNamespace

import numpy as np
import torch

from engine.native_response import probe_native
from engine.preserving import compile_preserving


class NativeResponseTests(unittest.TestCase):
    def test_native_linear_probe_and_restore(self):
        model = torch.nn.Linear(2, 2, bias=False).eval()
        with torch.no_grad():
            model.weight.zero_()
        original = model.weight.detach().clone()
        rt = SimpleNamespace(model=model)
        rt.forward = lambda ids: (model(ids.float()).unsqueeze(1), None)
        rows = SimpleNamespace(batches=[(torch.tensor([[1, 1], [1, 0]]), torch.tensor([0, 0]))])
        directions = [torch.tensor([[1., 0.], [0., 0.]]), torch.tensor([[0., 1.], [0., 0.]])]
        _, j = probe_native(rt, "weight", directions, rows)
        np.testing.assert_allclose(j, [[1, 1], [1, 0]], atol=1e-6)
        delta, _ = compile_preserving(j[:1], [1], j[1:])
        np.testing.assert_allclose(delta, [0, 1], atol=2e-6)
        self.assertTrue(torch.equal(model.weight, original))

    def test_restores_after_exception(self):
        model = torch.nn.Linear(1, 2, bias=False).eval()
        original = model.weight.detach().clone()
        def fail(ids):
            raise RuntimeError("evaluation failed")
        rt = SimpleNamespace(model=model, forward=fail)
        rows = SimpleNamespace(batches=[(torch.tensor([[1]]), torch.tensor([0]))])
        with self.assertRaises(RuntimeError):
            probe_native(rt, "weight", [torch.ones_like(original)], rows)
        self.assertTrue(torch.equal(model.weight, original))
