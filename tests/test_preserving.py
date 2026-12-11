import unittest
import numpy as np
from engine.preserving import compile_preserving


class PreservingTests(unittest.TestCase):
    def test_conflict_resolved(self):
        d, report = compile_preserving([[1, 1]], [1], [[1, 0]])
        np.testing.assert_allclose(d, [0, 1], atol=2e-6)
        self.assertLess(report["preservation_residual_norm"], 1e-10)
        self.assertFalse(report["behavior_verified"])

    def test_impossible_target(self):
        d, report = compile_preserving([[1, 0]], [1], [[1, 0]])
        np.testing.assert_allclose(d, [0, 0], atol=1e-10)
        self.assertAlmostEqual(report["target_residual_norm"], 1)

    def test_empty_preservation(self):
        d, _ = compile_preserving([[1, 0]], [1], np.empty((0, 2)))
        np.testing.assert_allclose(d, [1, 0], atol=2e-6)

    def test_multiple_right_hand_sides(self):
        a = np.array([[1., 1., 0.], [1., 0., 1.]])
        p = np.array([[1., 0., 0.]])
        b = np.array([[1., 2.], [3., 4.]])
        d, report = compile_preserving(a, b, p)
        np.testing.assert_allclose(p @ d, 0, atol=1e-10)
        np.testing.assert_allclose(a @ d, b, atol=5e-6)
        for i in range(b.shape[1]):
            single, _ = compile_preserving(a, b[:, i], p)
            np.testing.assert_allclose(single, d[:, i], atol=1e-10)
        self.assertFalse(report["behavior_verified"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            compile_preserving([[np.nan]], [1], [[0]])
        with self.assertRaises(ValueError):
            compile_preserving([[1]], [1], [[0, 0]])


if __name__ == "__main__":
    unittest.main()
