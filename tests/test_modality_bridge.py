import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from engine.modality_bridge import AffineBridge, fit_bridge

BINDING=dict(source_sha256="a"*64,target_sha256="b"*64,feature="synthetic frame features",
             layer=5,hook="post_block",visit=0)


class BridgeTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(20261202)
        self.groups=np.repeat(np.arange(12),10).tolist()
        self.x=rng.normal(size=(120,8))+np.repeat(rng.normal(size=(12,8)),10,axis=0)+3
        self.q=np.linalg.qr(rng.normal(size=(12,8)))[0].T
        self.shift=rng.normal(size=12)+2
        self.iso=self.x@self.q+self.shift
        self.affine=self.x@(np.diag(np.linspace(.5,2.,8))@self.q)+self.shift
        self.train=list(range(8))
        self.test=list(range(8,12))

    def fit(self,y,method="ridge",**kwargs):
        return fit_bridge(self.x,y,self.groups,self.train,self.test,BINDING,method=method,**kwargs)

    def test_isometry_and_nonisometric_affine(self):
        summary={}
        for name,y in (("isometric",self.iso),("affine",self.affine)):
            for method in ("ridge","procrustes"):
                bridge,r=self.fit(y,method)
                self.assertEqual((r["train_rows"],r["test_rows"]),(80,40))
                self.assertEqual(len(r["groups"]),4)
                self.assertFalse(r["behavior_certified"])
                err=r["test"]["relative_error"]
                if name=="isometric" or method=="ridge":
                    self.assertLessEqual(err,1e-5)
                else:
                    self.assertGreater(err,.1)
                if method=="ridge":
                    for control in ("wrong","random"):
                        self.assertGreaterEqual(r[control]["relative_error"],.1)
                        self.assertGreaterEqual(r[control]["relative_error"]-err,.1)
                    self.assertAlmostEqual(r["frobenius_norm"],r["random_norm"],places=12)
                else:
                    self.assertLessEqual(r["row_orthogonality_error"],1e-10)
                self.assertEqual(bridge.manifest["binding"],BINDING)
                summary[name+"_"+method]=r
        print("M2W_M1_METRICS",json.dumps(summary,sort_keys=True),flush=True)

    def test_reload_time_order_and_heldout_independence(self):
        a,_=self.fit(self.affine)
        changed=self.affine.copy()
        changed[80:]+=100
        b,_=self.fit(changed)
        frames=self.x[80:100].reshape(2,10,8)
        out=a.apply(frames,binding=BINDING)
        self.assertEqual(out.shape,(2,10,12))
        self.assertTrue(np.array_equal(out,b.apply(frames,binding=BINDING)))
        np.testing.assert_allclose(a.apply(frames[:,::-1],binding=BINDING),out[:,::-1],rtol=0,atol=1e-12)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"bridge.npz"
            digest=a.save(p)
            clone=AffineBridge.load(p,expected_sha256=digest,binding=BINDING)
            self.assertEqual(clone.manifest,a.manifest)
            self.assertTrue(np.array_equal(clone.apply(frames,binding=BINDING),out))
            with np.load(p,allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw["source_mean"],self.x[:80].mean(0))
                np.testing.assert_array_equal(raw["target_mean"],self.affine[:80].mean(0))
            with self.assertRaises(FileExistsError):
                a.save(p)
            with self.assertRaises(ValueError):
                AffineBridge.load(p,expected_sha256="0"*64,binding=BINDING)
            with self.assertRaises(ValueError):
                AffineBridge.load(p,expected_sha256=digest,binding={**BINDING,"visit":1})
        with self.assertRaises(ValueError):
            a.apply(frames,binding={**BINDING,"source_sha256":"c"*64})

    def test_wide_ridge_matches_primal(self):
        rng=np.random.default_rng(20261202)
        x=rng.normal(size=(36,96))+2
        y=x@rng.normal(size=(96,6))+3
        groups=np.repeat(np.arange(3),12).tolist()
        bridge,_=fit_bridge(x,y,groups,[0,1],[2],BINDING,reg_lambda=1e-6)
        a=x[:24]-x[:24].mean(0)
        b=y[:24]-y[:24].mean(0)
        w=np.linalg.solve(a.T@a+1e-6*np.eye(96),a.T@b)
        expect=(x[24:]-x[:24].mean(0))@w+y[:24].mean(0)
        np.testing.assert_allclose(bridge.apply(x[24:],binding=BINDING),expect,rtol=1e-6,atol=1e-6)
        with self.assertRaises(ValueError):
            fit_bridge(x,y,groups,[0,1],[2],BINDING,method="procrustes")

    def test_fail_closed_inputs(self):
        for train,test in (([0,1],[1,2]),(self.train+[0],self.test),(self.train,[8]),([],list(range(12)))):
            with self.assertRaises(ValueError):
                fit_bridge(self.x,self.iso,self.groups,train,test,BINDING)
        x=self.x.copy()
        x[0,0]=np.nan
        with self.assertRaises(ValueError):
            fit_bridge(x,self.iso,self.groups,self.train,self.test,BINDING)
        with self.assertRaises(ValueError):
            fit_bridge(self.x,self.iso,[True]+self.groups[1:],self.train,self.test,BINDING)
        with self.assertRaises(ValueError):
            fit_bridge(self.x,self.iso,self.groups,self.train,self.test,{**BINDING,"layer":-1})
        bridge,_=self.fit(self.iso)
        with self.assertRaises(ValueError):
            bridge.apply(np.zeros((3,7)),binding=BINDING)


if __name__=="__main__":
    unittest.main()
