import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from engine import balanced_governance as bg


class GeometryTests(unittest.TestCase):
    def test_depth_partition(self):
        for count in (4,24,28,31,32,64):
            scopes=[bg.world_scope(count,w) for w in bg.WORLDS]
            self.assertEqual(sum(scopes,[]),list(range(count)))
            self.assertTrue(all(scopes))
        self.assertEqual(bg.world_scope(24,"beriah"),list(range(12,18)))
        self.assertEqual(bg.world_scope(32,"beriah"),list(range(16,24)))
        self.assertEqual(bg.world_scope(64,"beriah"),list(range(32,48)))

    def test_config(self):
        with tempfile.TemporaryDirectory() as d:
            config=Path(d)/"config.json"
            config.write_text(json.dumps({"text_config":{"num_hidden_layers":24,"model_type":"qwen2"}}))
            self.assertEqual(bg.depth_report(config,"asiyah")["llama_control_vector_layers"],list(range(1,6)))
        for count in (True,0,3,24.0):
            with self.assertRaises(ValueError):
                bg.world_scope(count,"beriah")

    def test_projection(self):
        v=np.array([2.,3.,4.])
        p=np.array([[1.,0.,0.],[2.,0.,0.],[0.,1.,0.]])
        out,report=bg.project(v,p)
        np.testing.assert_array_equal(out,[0,0,4])
        self.assertEqual(report["rank"],2)
        self.assertLess(report["protected_leakage"],1e-6)
        self.assertLessEqual(report["relative_norm"],1)
        np.testing.assert_array_equal(bg.project([1.,0.],[[1.,0.]])[0],[0,0])
        with self.assertRaises(ValueError):
            bg.project(v,[[0.,0.,0.]])
        with self.assertRaises(ValueError):
            bg.balance_vectors({1:v},{2:v})

    def test_measured_dose(self):
        base=np.zeros((2,2))
        edited=np.array([base,[[.2,0],[.2,0]],[[0,0],[5,0]],[[.1,0],[.1,0]]])
        doses=[[0,0],[.35,.2],[.5,.5],[1.,1.]]
        utility=[0.,2.,10.,3.]
        ratios=[[0,0],[.01,.01],[.01,.01],[.2,.01]]
        r=bg.select_dose(base,edited,doses,utility,ratios,.04,.05)
        self.assertEqual(r["selected"]["index"],1)
        self.assertFalse(r["candidates"][2]["feasible"])
        self.assertFalse(r["candidates"][3]["feasible"])
        self.assertAlmostEqual(r["candidates"][1]["max_kl"],np.log(np.cosh(.1)))
        self.assertEqual(bg.select_dose(base,edited,doses,utility,ratios,0.,0.)["selected"]["index"],0)
        with self.assertRaises(ValueError):
            bg.select_dose(base,edited[1:],doses[1:],utility[1:],ratios[1:],.04,.05)
        with self.assertRaises(ValueError):
            bg.select_dose(base,edited,doses,utility,ratios,float("nan"),.05)

    def test_json_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"report.json"
            bg.write_json_new(path,{"ok":True})
            with self.assertRaises(FileExistsError):
                bg.write_json_new(path,{"ok":False})
            self.assertEqual(json.loads(path.read_text()),{"ok":True})


class RuntimeTests(unittest.TestCase):
    def test_control_vector_roundtrip(self):
        from engine.contrast_vector import write_gguf
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            left,right=d/"left.gguf",d/"right.gguf"
            write_gguf({1:np.array([2,3],dtype=np.float32)},left,"toy")
            write_gguf({1:np.array([1,0],dtype=np.float32)},right,"toy")
            old=left.read_bytes(),right.read_bytes()
            report=bg.write_balanced(left,right,d/"output","toy")
            np.testing.assert_array_equal(bg.read_control_vector(d/"output"/"vector.gguf")[1],[0,3])
            self.assertFalse(report["behavior_certified"])
            self.assertEqual(old,(left.read_bytes(),right.read_bytes()))
            with self.assertRaises(FileExistsError):
                bg.write_balanced(left,right,d/"output","toy")

    def test_registered_and_dispatched(self):
        from engine import wsplang as w
        from engine import wsplang_ops as ops
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            (d/"inputs").mkdir()
            config=d/"inputs"/"config.json"
            config.write_text(json.dumps({"num_hidden_layers":24}))
            out=d/"report.json"
            prog=w.parse_args_lines(f"experiment test:\nsteps:\n  step world_scope file={config} world=beriah out={out}\n")
            steps,errors=w.validate(prog)
            self.assertFalse(errors)
            self.assertEqual(len(steps),1)
            self.assertFalse(w.check_feasibility(prog,steps)[0])
            self.assertTrue(all(w.OP_REGISTRY[op]["implemented"] for op in ("world_scope","balanced_steer","vessel_cap")))
            args={"file":str(config),"world":"beriah","out":str(out)}
            res={}
            ops.dispatch(SimpleNamespace(dry_run=True),"world_scope",[],args,res)
            self.assertEqual(res["status"],"simulated")
            self.assertFalse(out.exists())
            ops.dispatch(SimpleNamespace(dry_run=False),"world_scope",[],args,{})
            self.assertEqual(json.loads(out.read_text())["layers"],list(range(12,18)))
            with self.assertRaises(FileExistsError):
                ops.dispatch(SimpleNamespace(dry_run=False),"world_scope",[],args,{})
            self.assertTrue(w.validate_step_args("vessel_cap","file=x.npz max_kl=nan max_ratio=.1 out=x.json"))
            self.assertTrue(w.validate_step_args("world_scope","file=x.json world=unknown out=y.json"))


if __name__=="__main__":
    unittest.main()
