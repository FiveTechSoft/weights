import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine import wsplang as w
from engine import wsplang_ops as ops
from engine.compiled_memory import sha_file
from engine.compiled_memory_eval import inputs


class MemoryEvalTests(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root=Path(td.name)
        d=root/"inputs"
        d.mkdir()
        model=d/"model"
        model.mkdir()
        memory=d/"memory.safetensors"
        memory.write_bytes(b"fixture")
        queries=d/"queries.json"
        queries.write_text("[[1,2],[3]]")
        spec=d/"spec.json"
        spec.write_text(json.dumps(dict(base_sha256="a"*64,memory_sha256=sha_file(memory),
                                        queries_sha256=sha_file(queries))))
        self.args={k:str(v) for k,v in dict(model=model,memory=memory,queries=queries,spec=spec).items()}
        self.out=root/"report.json"

    def test_parser_dispatch_and_dry_run(self):
        named={**self.args,"out":str(self.out)}
        body=" ".join(f"{k}={v}" for k,v in named.items())
        prog=w.parse_args_lines("experiment memory:\nsteps:\n    step evaluate_memory "+body+"\n")
        steps,errors=w.validate(prog)
        self.assertFalse(errors)
        self.assertFalse(w.check_feasibility(prog,steps)[0])
        self.assertTrue(w.OP_REGISTRY["evaluate_memory"]["read_only"])
        res={}
        ops.dispatch(SimpleNamespace(dry_run=True),"evaluate_memory",[],named,res)
        self.assertEqual(res["status"],"simulated")
        self.assertFalse(self.out.exists())
        with patch("engine.compiled_memory_eval.evaluate",return_value={"rows":2}) as mock:
            ops.dispatch(SimpleNamespace(dry_run=False),"evaluate_memory",[],named,{})
            mock.assert_called_once()
        self.assertEqual(json.loads(self.out.read_text()),{"rows":2})
        with self.assertRaises(FileExistsError):
            ops.dispatch(SimpleNamespace(dry_run=False),"evaluate_memory",[],named,{})

    def test_input_binding_and_query_guards(self):
        _,_,rows=inputs(**self.args)
        self.assertEqual(rows,[[1,2],[3]])
        q=Path(self.args["queries"])
        q.write_text("[[9]]")
        with self.assertRaises(ValueError):
            inputs(**self.args)
        q.write_text("[[true]]")
        p=Path(self.args["spec"])
        spec=json.loads(p.read_text())
        spec["queries_sha256"]=sha_file(q)
        p.write_text(json.dumps(spec))
        with self.assertRaises(ValueError):
            inputs(**self.args)

    def test_output_guard_and_remote_model(self):
        self.assertTrue(w.validate_step_args("evaluate_memory",
            "model=hf:example memory=x.safetensors queries=q.json spec=s.json out=o.json"))
        named={**self.args,"out":str(Path(self.args["spec"]).parent/"inside.json")}
        with self.assertRaises(w.WriteGuardError):
            ops.dispatch(SimpleNamespace(dry_run=True),"evaluate_memory",[],named,{})


if __name__=="__main__":
    unittest.main()
