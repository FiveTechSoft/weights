import itertools
import json
from pathlib import Path
import tempfile
import unittest

import torch

from engine import gate_matrix as gm


class FactorGeometry(unittest.TestCase):
    def test_exact_dense_reference(self):
        g=torch.Generator().manual_seed(17)
        for r,s in ((1,1),(2,3),(4,2),(7,8)):
            a=torch.randn(r,4,generator=g,dtype=torch.float64)
            b=torch.randn(5,r,generator=g,dtype=torch.float64)
            c=torch.randn(s,4,generator=g,dtype=torch.float64)
            d=torch.randn(5,s,generator=g,dtype=torch.float64)
            x,y=gm.compact(a,b,.7),gm.compact(c,d,1.3)
            X,Y=.7*(b@a),1.3*(d@c)
            self.assertAlmostEqual(gm.norm2(x),float(X.square().sum()),places=9)
            self.assertAlmostEqual(gm.dot(x,y),float((X*Y).sum()),places=9)
            rep=gm.summarize(gm.norm2(x),gm.norm2(y),gm.dot(x,y))
            self.assertAlmostEqual(rep["sum_norm"],float((X+Y).norm()),places=9)

    def test_alignment_and_cancellation(self):
        a=torch.tensor([[1.,0.]])
        b=torch.tensor([[1.],[0.]])
        x=gm.compact(a,b,1.)
        y=gm.compact(a,-b,1.)
        z=gm.compact(torch.tensor([[0.,1.]]),b,1.)
        self.assertAlmostEqual(gm.summarize(1.,1.,gm.dot(x,y))["cosine"],-1.)
        self.assertAlmostEqual(gm.summarize(1.,1.,gm.dot(x,y))["sum_norm"],0.)
        self.assertAlmostEqual(gm.dot(x,z),0.)
        self.assertIsNone(gm.summarize(0.,1.,0.)["cosine"])
        with self.assertRaises(ValueError):
            gm.compact(torch.tensor([[float("nan"),0.]]),b,1.)


class AdapterFiles(unittest.TestCase):
    def adapter(self,root,name,matrices,**extra):
        from safetensors.torch import save_file
        d=root/name
        d.mkdir()
        cfg=dict(peft_type="LORA",base_model_name_or_path="toy",r=1,lora_alpha=1,bias="none")
        cfg.update(extra)
        (d/"adapter_config.json").write_text(json.dumps(cfg))
        weights={}
        for module,(A,B) in matrices.items():
            weights[module+gm.A_SUFFIX]=torch.tensor(A,dtype=torch.float32)
            weights[module+gm.B_SUFFIX]=torch.tensor(B,dtype=torch.float32)
        save_file(weights,str(d/"adapter_model.safetensors"))
        return dict(id=name,path=str(d))

    def manifest(self,root,entries):
        p=root/"manifest.json"
        p.write_text(json.dumps(dict(base_model="toy",adapters=entries)))
        return p

    def test_support_scaling_and_dispatch(self):
        from engine import wsplang as w
        from engine import wsplang_ops as ops
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            inputs=root/"inputs"
            inputs.mkdir()
            a=self.adapter(inputs,"a",{"m":([[1.,0.]],[[1.],[0.]]),"only_a":([[1.,0.]],[[2.],[0.]])})
            b=self.adapter(inputs,"b",{"m":([[1.,0.]],[[1.],[0.]])},lora_alpha=2,use_rslora=True)
            path=self.manifest(inputs,[a,b])
            report=gm.analyze(path)
            pair=report["pairs"][0]
            self.assertEqual(pair["shared_modules"],1)
            self.assertEqual(pair["union_modules"],2)
            self.assertAlmostEqual(pair["dot"],2.)
            self.assertAlmostEqual(pair["norm_left"],5**.5)
            self.assertAlmostEqual(pair["norm_right"],2.)
            self.assertAlmostEqual(pair["sum_norm"],13**.5)
            self.assertFalse(report["behavior_certified"])
            out=root/"report.json"
            prog=w.parse_args_lines(f"experiment gates:\nsteps:\n  step gate_matrix file={path} out={out}\n")
            steps,errors=w.validate(prog)
            self.assertFalse(errors)
            self.assertFalse(w.check_feasibility(prog,steps)[0])
            args=dict(file=str(path),out=str(out))
            ops.dispatch(SimpleNamespace(dry_run=True),"gate_matrix",[],args,{})
            self.assertFalse(out.exists())
            ops.dispatch(SimpleNamespace(dry_run=False),"gate_matrix",[],args,{})
            self.assertEqual(json.loads(out.read_text())["pair_count"],1)
            with self.assertRaises(ValueError):
                ops.dispatch(SimpleNamespace(dry_run=False),"gate_matrix",[],args,{})
            self.assertTrue(w.OP_REGISTRY["gate_matrix"]["read_only"])

    def test_231_unique_pairs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            entries=[self.adapter(root,f"a{i:02d}",{"m":([[1.,0.]],[[float(i+1)],[0.]])})
                     for i in range(22)]
            report=gm.analyze(self.manifest(root,entries))
            self.assertEqual(report["pair_count"],231)
            self.assertEqual([(p["left"],p["right"]) for p in report["pairs"]],
                             list(itertools.combinations([a["id"] for a in entries],2)))
            self.assertTrue(all(abs(p["cosine"]-1.)<1e-10 for p in report["pairs"]))

    def test_reject_unsupported_and_base_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            m={"m":([[1.,0.]],[[1.],[0.]])}
            a=self.adapter(root,"a",m)
            b=self.adapter(root,"b",m,use_dora=True)
            with self.assertRaises(ValueError):
                gm.analyze(self.manifest(root,[a,b]))
            c=self.adapter(root,"c",m,base_model_name_or_path="different")
            with self.assertRaises(ValueError):
                gm.analyze(self.manifest(root,[a,c]))
            with self.assertRaises(ValueError):
                gm.analyze(self.manifest(root,[a,a]))


if __name__=="__main__":
    unittest.main()
