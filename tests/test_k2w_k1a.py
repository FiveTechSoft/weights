import unittest

import torch

from lab.probes.knowledge_to_weights.k1a import solve, randomized_patch, norm_match


class K1aTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(7)
        self.K = torch.randn(8, 3, generator=g, dtype=torch.float64)
        self.D = torch.randn(5, 3, generator=g, dtype=torch.float64)
        self.B = torch.randn(8, 12, generator=g, dtype=torch.float64)

    def test_dual_equals_primal(self):
        X, diag = solve(self.K, self.D, self.B)
        mu = diag["mu"]
        gram = self.K @ self.K.T + 2 * self.B @ self.B.T + mu * torch.eye(8, dtype=torch.float64)
        expected = torch.linalg.solve(gram, self.K @ self.D.T).T
        torch.testing.assert_close(X, expected, rtol=1e-10, atol=1e-10)
        self.assertLessEqual(int(torch.linalg.matrix_rank(X)), 3)

    def test_preservation_regularization(self):
        X, _ = solve(self.K, self.D, self.B)
        free, _ = solve(self.K, self.D, torch.zeros_like(self.B))
        self.assertLess(torch.linalg.norm(X @ self.B), torch.linalg.norm(free @ self.B))

    def test_control_singular_values(self):
        X, _ = solve(self.K, self.D, self.B)
        R = randomized_patch(X, 0)
        torch.testing.assert_close(torch.linalg.svdvals(X), torch.linalg.svdvals(R))
        self.assertFalse(torch.equal(X, R))
        torch.testing.assert_close(R, randomized_patch(X, 0))
        N = norm_match(self.D @ self.K.T, torch.linalg.norm(X))
        torch.testing.assert_close(torch.linalg.norm(X), torch.linalg.norm(N))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            solve(torch.zeros_like(self.K), self.D, self.B)
        bad = self.K.clone()
        bad[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            solve(bad, self.D, self.B)
        with self.assertRaises(ValueError):
            norm_match(torch.zeros_like(self.D), torch.tensor(1.0))


if __name__ == "__main__":
    unittest.main()
