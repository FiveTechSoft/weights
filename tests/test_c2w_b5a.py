import unittest

import numpy as np
import torch

from lab.probes.pretrained_edits.context_to_weights_b5a import (
    activation, fit_detectors, detail, positive_summary, negative_summary,
)


class TestB5a(unittest.TestCase):
    def test_selective_synthetic_keys(self):
        # Distinct known addresses and unrelated background with shared offset.
        p = np.repeat(np.eye(4)[:3], 2, axis=0)
        p[:, 3] = 1
        b = np.array([[0., 0., 0., 1.]] * 4)
        g, u, stats = fit_detectors(p, [0, 0, 1, 1, 2, 2], b, 3)
        v = activation(p, g, u)
        self.assertEqual(v.shape, (6, 3))
        self.assertTrue(np.all(v.argmax(1) == np.repeat(np.arange(3), 2)))
        self.assertTrue(np.all((v >= .5).sum(1) == 1))
        self.assertFalse((activation(b, g, u) >= .5).any())
        self.assertEqual(len(stats["fit"]), 3)

    def test_silu_matches_native_torch(self):
        rng = np.random.default_rng(42)
        x, g, u = (rng.normal(size=s) for s in ((8, 4), (3, 4), (3, 4)))
        expected = torch.nn.functional.silu(torch.from_numpy(x @ g.T)) * torch.from_numpy(x @ u.T)
        np.testing.assert_allclose(activation(x, g, u), expected.numpy(), rtol=1e-12, atol=1e-12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_detectors(np.eye(2), [0, 0], np.eye(2), 2)
        with self.assertRaises(ValueError):
            fit_detectors(np.zeros((2, 2)), [0, 1], np.zeros((2, 2)), 2)
        with self.assertRaises(ValueError):
            fit_detectors(np.array([[np.nan, 0.], [0., 1.]]), [0, 1], np.eye(2), 2)

    def test_multiple_active_units_fail(self):
        r = {"id": "a", "ids": [1], "entity": "a", "template": "L1"}
        d = detail(r, np.array([[2., 1.]]), 0)
        self.assertFalse(d["selective"])
        self.assertTrue(d["any_active"])
        self.assertEqual(negative_summary([d])["rate"], 1.)
        with self.assertRaises(ValueError):
            positive_summary([d], ["a"])


if __name__ == "__main__":
    unittest.main()
