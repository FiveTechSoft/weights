import unittest

import numpy as np
import torch

from engine.cc_factorized import fit_factorized, gains, evaluate


class FactorizedTests(unittest.TestCase):
    def test_native_product_and_linear_control(self):
        # Independent domain and phase coordinates, plus a shared constant feature.
        rows=[("math",1,np.array([[1.,0.,1.],[1.,1.,1.]])),
              ("code",1,np.array([[-1.,0.,1.],[-1.,1.,1.]])),
              ("general",1,np.array([[-1.,0.,1.],[-1.,1.,1.]]))]
        coeff,rep=fit_factorized(rows)
        x=np.concatenate([k for _,_,k in rows])
        result=gains(x,coeff)
        np.testing.assert_array_equal(result["factorized"],(torch.nn.functional.silu(
            torch.from_numpy(result["gate"]))*torch.from_numpy(result["up"])).numpy())
        self.assertGreater(float(result["factorized"][1]),.5)
        self.assertLess(float(np.max(np.abs(result["factorized"][[0,2,3,4,5]]))),.15)
        self.assertFalse(rep["weights_written"])
        with self.assertRaises(ValueError):
            fit_factorized(rows[:2])
        with self.assertRaises(ValueError):
            gains(x,{"gate":coeff["gate"]})

    def test_fixed_gates_and_preference(self):
        groups=("math","math_prefix","code","general","prose")
        records={a:{g:[[1. if g=="math" or a=="uniform" else 0.] for _ in range(8)]
                    for g in groups} for a in ("linear","factorized","uniform")}
        self.assertEqual(evaluate(records)["selected"],"linear")
        records["linear"]["general"][0]=[.2]
        self.assertEqual(evaluate(records)["selected"],"factorized")
        records["factorized"]["prose"][0]=[.2]
        self.assertIsNone(evaluate(records)["selected"])
        records["factorized"]["prose"].pop()
        with self.assertRaises(ValueError):
            evaluate(records)


if __name__=="__main__":
    unittest.main()
