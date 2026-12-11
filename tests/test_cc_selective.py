import unittest

import numpy as np

from engine.cc_selective import fit_gain, gain_stats, evaluate_gate


class SelectiveGain(unittest.TestCase):
    def test_exact_protected_span_and_new_keys(self):
        target=[np.array([[1.,0.,1.],[1.,0.,2.]]),np.array([[1.,1.,0.]])]
        protect=[np.array([[0.,1.,0.],[0.,0.,1.]])]
        coeff,rep=fit_gain(target,protect,ridge=1e-6)
        np.testing.assert_allclose(coeff["selective"],[1,0,0],atol=1e-4)
        self.assertEqual(rep["preservation"]["preservation_rank"],2)
        self.assertFalse(rep["behavior_verified"])
        self.assertEqual(coeff["selective"].dtype,np.float32)
        self.assertLess(gain_stats([[0.,7.,-4.]],coeff["selective"],0)["max_error"],1e-7)
        self.assertLess(gain_stats([[1.,7.,-4.]],coeff["selective"],1)["max_error"],1e-4)

    def test_incompatible_target_fails_without_fabricated_solution(self):
        coeff,rep=fit_gain([np.eye(2)],[np.eye(2)])
        np.testing.assert_array_equal(coeff["selective"],[0,0])
        self.assertAlmostEqual(rep["fit"]["selective"]["target_rmse"],1.)
        with self.assertRaises(ValueError):
            fit_gain([np.eye(2)],[np.zeros((1,2))])
        with self.assertRaises(ValueError):
            fit_gain([np.eye(2)],[np.eye(3)])

    def test_fixed_gates(self):
        keys={"math":np.array([[1.,0.]]),"math_prefix":np.array([[0.,1.]]),
              "code":np.array([[0.,1.]]),"general":np.array([[0.,1.]])}
        data={arm:{g:[gain_stats(k,c,int(g=="math")) for _ in range(8)]
                    for g,k in keys.items()}
              for arm,c in (("uniform",[1.,1.]),("selective",[1.,0.]))}
        self.assertTrue(evaluate_gate(data)["passed"])
        data["selective"]["code"][0]=gain_stats([[0.,1.]],[1.,.2],0)
        self.assertFalse(evaluate_gate(data)["passed"])


if __name__=="__main__":
    unittest.main()
