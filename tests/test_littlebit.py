import unittest

import torch

from engine import littlebit as lb


class TestLittleBit(unittest.TestCase):
    def test_paper_rank_examples(self):
        # paper Appendix A.4 worked examples
        self.assertEqual(lb.rank_for_bpw(4096, 4096, 0.55), 546)
        self.assertEqual(lb.rank_for_bpw(4096, 11008, 0.1), 133)
        self.assertAlmostEqual(lb.bpw(4096, 4096, 546), 0.5498, places=3)

    def test_too_small_for_target(self):
        # 16-bit scales alone exceed 0.1 bpw on a 384 x 1152 matrix
        self.assertIsNone(lb.rank_for_bpw(1152, 384, 0.1))
        self.assertIsNotNone(lb.rank_for_bpw(1152, 384, 0.2))

    def test_rank1_matrix_is_exact(self):
        g = torch.Generator().manual_seed(0)
        u, v = torch.randn(48, generator=g), torch.randn(32, generator=g)
        W = 3.0 * torch.outer(u, v)
        R = lb.reconstruct(lb.factor(W, 1, residual=False))
        self.assertLess(float((R - W).norm() / W.norm()), 1e-5)

    def test_residual_lowers_error(self):
        W = torch.randn(64, 40, generator=torch.Generator().manual_seed(1))
        e1 = (lb.reconstruct(lb.factor(W, 8, residual=False)) - W).norm()
        e2 = (lb.reconstruct(lb.factor(W, 8, residual=True)) - W).norm()
        self.assertLess(float(e2), float(e1))

    def test_layer_forward_matches_reconstruction(self):
        g = torch.Generator().manual_seed(2)
        W, b, x = torch.randn(24, 16, generator=g), torch.randn(24, generator=g), torch.randn(5, 16, generator=g)
        layer = lb.LittleBitLinear(W, b, 4)
        y = layer(x)
        torch.testing.assert_close(y, x @ layer.weight().T + b, rtol=1e-4, atol=1e-4)
        y.sum().backward()
        self.assertIsNotNone(layer.paths[0].U.grad)

    def test_state_dict_skips_embeddings_and_delta_mode(self):
        g = torch.Generator().manual_seed(3)
        base = {"wte.weight": torch.randn(65, 32, generator=g), "h.0.mlp.c_fc.weight": torch.randn(128, 32, generator=g),
                "h.0.mlp.c_fc.bias": torch.randn(128, generator=g)}
        edit = dict(base)
        edit["h.0.mlp.c_fc.weight"] = base["h.0.mlp.c_fc.weight"] + 0.1 * torch.outer(torch.randn(128, generator=g),
                                                                                        torch.randn(32, generator=g))
        out, rep = lb.compress_state_dict(edit, rank=1, residual=False, base=base)
        self.assertIs(out["wte.weight"], edit["wte.weight"])
        torch.testing.assert_close(out["h.0.mlp.c_fc.weight"], edit["h.0.mlp.c_fc.weight"], rtol=1e-4, atol=1e-4)
        self.assertEqual(rep["n_matrices"], 1)


if __name__ == "__main__":
    unittest.main()
