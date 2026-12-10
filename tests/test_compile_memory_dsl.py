import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine import wsplang as w
from engine import wsplang_ops as ops
from engine.compact_memory import SOURCE_SHA
from engine.compiled_memory import sha_file


class CompileMemoryDSLTests(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root=Path(td.name)
        d=root/"inputs"
        d.mkdir()
        model=d/"model"
        model.mkdir()
        prior=d/"prior.safetensors"
        prior.write_bytes(b"fixture")
        spec=d/"spec.json"
        spec.write_text(json.dumps(dict(version=1,base_sha256=SOURCE_SHA,memory_sha256=sha_file(prior),
                                        facts=[dict(entity="Neruvak",color="red")])))
        self.args={k:str(v) for k,v in dict(model=model,prior=prior,spec=spec,out=root/"candidate").items()}

    def test_parser_dispatch_and_permissions(self):
        body=" ".join(f"{k}={v}" for k,v in self.args.items())
        prog=w.parse_args_lines("experiment memory:\nbudgets:\n    allow_write=true\nsteps:\n    step compile_memory "+body+"\n")
        steps,errors=w.validate(prog)
        self.assertFalse(errors)
        self.assertFalse(w.check_feasibility(prog,steps)[0])
        self.assertFalse(w.OP_REGISTRY["compile_memory"]["read_only"])
        res={}
        with patch("engine.compact_memory_compile.compile_memory",return_value={"status":"CANDIDATE_COMPILED"}) as compile:
            ops.dispatch(SimpleNamespace(dry_run=True,allow_write=False),"compile_memory",[],self.args,res)
            self.assertEqual(res["status"],"simulated")
            self.assertFalse(Path(self.args["out"]).exists())
            with self.assertRaises(w.WriteGuardError):
                ops.dispatch(SimpleNamespace(dry_run=False,allow_write=False),"compile_memory",[],self.args,{})
            compile.assert_not_called()
            res={}
            ops.dispatch(SimpleNamespace(dry_run=False,allow_write=True),"compile_memory",[],self.args,res)
            compile.assert_called_once()
            self.assertEqual(res["result"]["status"],"CANDIDATE_COMPILED")

    def test_input_and_output_guards(self):
        self.assertTrue(w.validate_step_args("compile_memory","model=hf:example prior=p.safetensors spec=s.json out=candidate"))
        self.assertTrue(w.validate_step_args("compile_memory","model=local prior=p.gguf spec=s.json out=candidate"))
        ctx=SimpleNamespace(dry_run=True,allow_write=False)
        with self.assertRaises(w.WriteGuardError):
            ops.dispatch(ctx,"compile_memory",[],{**self.args,"out":str(Path(self.args["prior"]).parent/"inside")},{})
        Path(self.args["out"]).mkdir()
        with self.assertRaises(w.WriteGuardError):
            ops.dispatch(ctx,"compile_memory",[],self.args,{})
        Path(self.args["out"]).rmdir()
        Path(self.args["prior"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            ops.dispatch(ctx,"compile_memory",[],self.args,{})
        self.assertFalse(Path(self.args["out"]).exists())


if __name__=="__main__":
    unittest.main()
