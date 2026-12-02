"""Falsifiable unit tests for WSP-Lang runtime hardening (dry-run isolation, diff safety, budgets, feasibility, MCP)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gguf
import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import engine.comparative_drift as comparative_drift  # noqa: E402
import engine.weight_diff as wd  # noqa: E402
import engine.wsp_mcp_server as mcp_server  # noqa: E402
import engine.wsplang as wsplang  # noqa: E402


def _write_tiny_gguf(path: Path) -> None:
    w = gguf.GGUFWriter(str(path), arch="qwen35")
    w.add_block_count(1)
    w.add_tensor("blk.0.attn_q.weight", np.ones((4, 4), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class TestFormatSafetyAndDiff(unittest.TestCase):
    def test_range_safetensors_rejects_gguf_header(self):
        with tempfile.TemporaryDirectory() as d:
            gp = Path(d) / "tiny.gguf"
            _write_tiny_gguf(gp)
            with self.assertRaises(ValueError):
                wd.LocalSafetensors(gp)

    def test_op_diff_rejects_gguf_base_against_safetensors_target(self):
        with tempfile.TemporaryDirectory() as d:
            d_path = Path(d)
            sf_dir = d_path / "sf"
            sf_dir.mkdir()
            save_file({"w": torch.zeros((4, 4))}, str(sf_dir / "model.safetensors"))
            gp = d_path / "base.gguf"
            _write_tiny_gguf(gp)
            code = f"experiment t:\nsteps:\n    step diff w base={gp.as_posix()}\n"
            prog = wsplang.parse_args_lines(code)
            steps, errs = wsplang.validate(prog)
            self.assertEqual(errs, [])
            res = wsplang.execute_plan_v4(wsplang.plan_run(prog, steps), prog, model_path=str(sf_dir), dry_run=True)[0]
            self.assertEqual(res["status"], "error")
            self.assertIn("cannot compare", res["error"])

    def test_comparative_drift_does_not_silently_fallback_on_empty_dir(self):
        with tempfile.TemporaryDirectory() as d:
            empty_dir = Path(d) / "empty"
            empty_dir.mkdir()
            base = Path(d) / "missing_base.gguf"
            with self.assertRaises(FileNotFoundError):
                comparative_drift.compute_ssm_dynamics_diff(empty_dir, base, layer_idx=1)


class TestDryRunIsolation(unittest.TestCase):
    def test_dry_run_writes_no_files_across_artifact_ops(self):
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            sf = dp / "sf"
            sf.mkdir()
            save_file({"w": torch.randn(8, 8)}, str(sf / "model.safetensors"))
            vec = dp / "v.npy"
            np.save(vec, np.ones(8, dtype=np.float32))
            idx = dp / "index.json"
            idx.write_text(json.dumps({"runs": [], "comparisons": []}), encoding="utf-8")
            table_out = dp / "table.md"
            overlay_out = dp / "overlay.npz"
            env_out = dp / "env.gguf"
            col_out = dp / "col_out"
            lora_out = dp / "lora_out"
            q_out = dp / "q.gguf"
            gp = dp / "m.gguf"
            _write_tiny_gguf(gp)

            code = (
                "experiment dry_iso:\n"
                "budgets:\n"
                "    allow_write = true\n"
                "steps:\n"
                f"    step bench_table index={idx.as_posix()} out={table_out.as_posix()}\n"
                f"    step fwp_overlay w vector={vec.as_posix()} out={overlay_out.as_posix()}\n"
                f"    step layer_envelope 0..1 vector={vec.as_posix()} out_gguf={env_out.as_posix()}\n"
                f"    step edit_column model={sf.as_posix()} tensor=w column=0 direction={vec.as_posix()} mode=add out={col_out.as_posix()}\n"
                f"    step delta_to_lora base={sf.as_posix()} model={sf.as_posix()} out={lora_out.as_posix()}\n"
                f"    step quantize model={gp.as_posix()} type=Q2_K out={q_out.as_posix()}\n"
            )
            prog = wsplang.parse_args_lines(code)
            steps, errs = wsplang.validate(prog)
            self.assertEqual(errs, [], errs)
            results = wsplang.execute_plan_v4(wsplang.plan_run(prog, steps), prog, model_path=str(sf), dry_run=True)
            self.assertEqual(len(results), 6)
            for r in results:
                self.assertEqual(r["status"], "simulated", r)
            for p in (table_out, overlay_out, env_out, col_out, lora_out, q_out):
                self.assertFalse(p.exists(), f"dry_run unexpectedly created {p}")

    def test_cli_dry_run_does_not_write_manifest_in_dir_pl(self):
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            prog_p = dp / "p.wspl"
            prog_p.write_text("experiment no_manifest_on_dry:\nsteps:\n    step list_patches\n", encoding="utf-8")
            dir_pl = dp / "pl"
            with mock.patch.object(sys, "argv", ["wsplang", str(prog_p), "--dry-run"]), \
                    mock.patch.object(wsplang, "DIR_PL", dir_pl), \
                    mock.patch("builtins.print"):
                with self.assertRaises(SystemExit) as cm:
                    wsplang.main()
            self.assertEqual(cm.exception.code, 0)
            self.assertFalse((dir_pl / "no_manifest_on_dry.manifest.json").exists())


class TestBudgetsCommentsAndFeasibility(unittest.TestCase):
    def test_inline_comments_and_budget_aliases_and_unknown_keys(self):
        code = (
            "experiment c:\n"
            "budgets: # safety block\n"
            "    allow_write = true # comment\n"
            "    max_norm_delta = 0.25 # spec alias\n"
            'steps:\n'
            '    step list_patches # keep "#1" safe\n'
        )
        prog = wsplang.parse_args_lines(code)
        steps, errs = wsplang.validate(prog)
        self.assertEqual(errs, [], errs)
        b = wsplang.extract_budgets(prog)
        self.assertTrue(b["allow_write"])
        self.assertEqual(b["max_delta_norm"], 0.25)

        bad = "experiment bad_b:\nbudgets:\n    max_bogus_limit = 5\nsteps:\n    step list_patches\n"
        _, bad_errs = wsplang.validate(wsplang.parse_args_lines(bad))
        self.assertTrue(any("max_bogus_limit" in e for e in bad_errs), bad_errs)

    def test_target_parameter_fraction_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            src = dp / "model.safetensors"
            save_file({"w": torch.zeros(10, 10)}, str(src))
            cand = {"w": torch.ones(10, 10)}
            with self.assertRaises(wsplang.WriteGuardError):
                wsplang.guard_model_write(cand, dp / "out.safetensors", src,
                                          {"target_parameter_fraction": 0.05}, set())

    def test_unlock_tensors_respected_in_project_out(self):
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            src = dp / "model.safetensors"
            save_file({"lm_head.weight": torch.ones(4, 4)}, str(src))
            vec = dp / "u.npy"
            np.save(vec, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
            code = (
                "experiment unlock_test:\n"
                "budgets:\n"
                "    allow_write = true\n"
                "    unlock_tensors = lm_head.weight\n"
                "steps:\n"
                f"    step project_out lm_head.weight vector={vec.as_posix()} alpha=0.1 top_cols=1.0 top_rows=0 out={(dp / 'out.safetensors').as_posix()}\n"
            )
            prog = wsplang.parse_args_lines(code)
            steps, errs = wsplang.validate(prog)
            self.assertEqual(errs, [])
            res = wsplang.execute_plan_v4(wsplang.plan_run(prog, steps), prog, model_path=str(src))[0]
            self.assertEqual(res["status"], "ok", res)

    def test_feasibility_catches_missing_npy_and_defers_earlier_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            prog = wsplang.parse_args_lines(
                f"experiment f:\nsteps:\n    step edit_column model={(dp / 'm').as_posix()} "
                f"tensor=w column=0 direction={(dp / 'missing.npy').as_posix()} out={(dp / 'o').as_posix()}\n"
            )
            steps, errs = wsplang.validate(prog)
            self.assertEqual(errs, [])
            ferrs, _ = wsplang.check_feasibility(prog, steps)
            self.assertTrue(any("missing.npy" in e for e in ferrs), ferrs)

            # Deferred output created by an earlier step
            existing_vec = dp / "v.npy"
            np.save(existing_vec, np.ones(4, dtype=np.float32))
            prog2 = wsplang.parse_args_lines(
                "experiment f2:\nsteps:\n"
                f"    step delta_signature base={(dp / 'a').as_posix()} model={(dp / 'b').as_posix()} out={(dp / 'sig.pt').as_posix()}\n"
                f"    step delta_compare a={(dp / 'sig.pt').as_posix()} b={(dp / 'sig.pt').as_posix()}\n"
            )
            s2, _ = wsplang.validate(prog2)
            ferrs2, _ = wsplang.check_feasibility(prog2, s2)
            self.assertFalse(any("sig.pt" in e for e in ferrs2), ferrs2)


class TestMcpFeasibilityGate(unittest.TestCase):
    def test_mcp_rejects_unimplemented_poke_and_missing_artifact(self):
        res_poke = mcp_server.execute_wsplang_code("experiment p:\nsteps:\n    step poke w 0 0 1.0\n")
        self.assertFalse(res_poke["valid"])
        self.assertEqual(res_poke["ejecucion"][0]["status"], "aborted")

        res_miss = mcp_server.execute_wsplang_code("experiment m:\nsteps:\n    step compare no_such_file.json\n")
        self.assertFalse(res_miss["valid"])
        self.assertEqual(res_miss["ejecucion"][0]["status"], "aborted")


if __name__ == "__main__":
    unittest.main()
