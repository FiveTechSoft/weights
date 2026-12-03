"""Numerical and cohort checks for M2A; no inference claims."""
import unittest

import numpy as np

from lab.probes.modality_bridge import run_m2a as a


class WaveformTests(unittest.TestCase):
    def test_waveforms_and_temporal_order(self):
        fit,manifest=a.generate(a.FIT_SEED)
        test,test_manifest=a.generate(a.TEST_SEED)
        self.assertEqual(fit.shape,(96,2,4000))
        self.assertEqual(len(manifest),96)
        self.assertEqual(len(test_manifest),96)
        self.assertFalse(np.array_equal(fit,test))
        self.assertEqual(fit.dtype,np.float32)
        features=a.encode(fit)
        self.assertEqual(features.shape,(96,2,16))
        np.testing.assert_allclose(features.sum(-1),1.,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(a.encode(fit[:,::-1]),features[:,::-1])
        np.testing.assert_array_equal(a.generate(a.FIT_SEED)[0],fit)

    def test_all_order_pairs_per_group(self):
        _,manifest=a.generate(a.TEST_SEED)
        for group in range(24):
            self.assertEqual([tuple(r["combo"]) for r in manifest if r["group"]==group],list(a.COMBOS))

    def test_reject_invalid_audio(self):
        with self.assertRaises(ValueError):
            a.encode(np.zeros((1,2,4000),dtype=np.float32))
        with self.assertRaises(ValueError):
            a.encode(np.zeros((1,2,3999),dtype=np.float32))


if __name__=="__main__":
    unittest.main()
