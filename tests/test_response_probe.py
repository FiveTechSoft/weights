import unittest
import numpy as np
from engine.response_probe import probe_columns, rank_candidates
from engine.preserving import compile_preserving


class ResponseTests(unittest.TestCase):
    def test_nonlinear_response(self):
        def evaluate(d):
            return np.array([np.tanh(d[0] + d[1]), d[0]])
        base, j = probe_columns(evaluate, 2)
        np.testing.assert_allclose(j, [[1, 1], [1, 0]], atol=1e-6)
        order, _ = rank_candidates(j[:1], j[1:])
        self.assertEqual(order[0], 1)
        delta, report = compile_preserving(j[:1], [0.2], j[1:])
        actual = evaluate(delta)
        self.assertAlmostEqual(actual[1], base[1], places=10)
        self.assertGreater(actual[0], 0.19)
        self.assertFalse(report["behavior_verified"])

    def test_stateful_evaluator_rejected(self):
        count = 0
        def evaluate(d):
            nonlocal count
            count += 1
            return [count]
        with self.assertRaises(ValueError):
            probe_columns(evaluate, 2)

    def test_shape_change_rejected(self):
        with self.assertRaises(ValueError):
            probe_columns(lambda d: [1, 2] if d[0] else [1], 1)


if __name__ == "__main__":
    unittest.main()
