"""Scientific verification tests for WSP-Lang 0.9.1:
- Paired assert_behavioral_drift (real ppl_after / ppl_before ratio vs max_ppl_increase).
- End-to-end declarative pipeline: probe_columns -> materialize_candidates -> freeze_evaluation
  against real SafeTensors + real GGUF files (checking exact weight deltas & SHA-256 provenance).
- Closed-form geometric bridges (rosetta_align method=procrustes|ridge) with held-out split,
  same-Frobenius-norm random placebo, and null-control falsification.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gguf
import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wsp  # noqa: E402
from engine import wsplang as w  # noqa: E402
from engine import wsplang_bench as wb  # noqa: E402
from engine import wsplang_eval as we  # noqa: E402
from engine.nanowsp3_runtime import NanoWSP3  # noqa: E402


TENSOR_HF = "model.layers.0.mlp.down_proj.weight"
TENSOR_GGUF = "blk.0.ffn_down.weight"


def _write_tiny_gguf(path: Path, weight_2d: np.ndarray) -> Path:
    wr = gguf.GGUFWriter(str(path), "llama")
    wr.add_name("tiny-test")
    # GGUF stores tensors in C-contiguous float32; gguf reader reports shape matching numpy array
    wr.add_tensor(TENSOR_GGUF, np.ascontiguousarray(weight_2d, dtype=np.float32))
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    return path


class TestPairedBehavioralDrift(unittest.TestCase):
    def test_paired_ratio_passes_identical_and_fails_corrupted_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            torch.manual_seed(0)
            base_ckpt = d / "base.safetensors"
            NanoWSP3().save_checkpoint(base_ckpt)

            # Corrupt weights severely so perplexity increases sharply relative to base
            sd = load_file(str(base_ckpt))
            sd["layers.1.mlp_out.weight"] = sd["layers.1.mlp_out.weight"] + 50.0 * torch.randn_like(sd["layers.1.mlp_out.weight"])
            bad_ckpt = d / "bad.safetensors"
            save_file(sd, str(bad_ckpt))

            # 1. Identical base vs base -> ppl_ratio == 1.0 -> PASSES
            code_ok = (
                "experiment drift_ok:\n"
                "steps:\n"
                f"    step assert_behavioral_drift base={base_ckpt.as_posix()} model={base_ckpt.as_posix()} max_ppl_increase=1.01\n"
            )
            prog = w.parse_args_lines(code_ok)
            steps, errs = w.validate(prog)
            self.assertEqual(errs, [])
            res = w.execute_plan_v4(w.plan_run(prog, steps), prog, dry_run=False)[0]
            self.assertEqual(res["status"], "ok", res)
            self.assertEqual(res["result"]["comparison_mode"], "paired_ratio")
            self.assertAlmostEqual(res["result"]["ppl_ratio"], 1.0, places=5)
            self.assertTrue(res["result"]["behavioral_drift_pass"])

            # 2. Corrupted model vs base -> ppl_ratio > 1.05 -> assertion_failed + stops downstream step
            code_bad = (
                "experiment drift_bad:\n"
                "steps:\n"
                f"    step assert_behavioral_drift base={base_ckpt.as_posix()} model={bad_ckpt.as_posix()} max_ppl_increase=1.05\n"
                "    step list_patches\n"
            )
            prog2 = w.parse_args_lines(code_bad)
            steps2, errs2 = w.validate(prog2)
            self.assertEqual(errs2, [])
            res2 = w.execute_plan_v4(w.plan_run(prog2, steps2), prog2, dry_run=False)
            self.assertEqual(res2[0]["status"], "assertion_failed")
            self.assertGreater(res2[0]["result"]["ppl_ratio"], 1.05)
            self.assertFalse(res2[0]["result"]["behavioral_drift_pass"])
            self.assertEqual(w.run_exit_code(res2), 1)
            self.assertEqual(res2[1]["status"], "skipped_after_failure")


class TestMaterializeCandidatesEndToEnd(unittest.TestCase):
    def test_probe_to_materialize_to_freeze_preregistration_on_real_gguf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            W = (rng.standard_normal((8, 16)) * 0.5).astype(np.float32)
            W[:, 3] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            W[:, 7] = np.array([-2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

            sf_dir = root / "hf_base"
            sf_dir.mkdir()
            save_file({TENSOR_HF: torch.from_numpy(W)}, str(sf_dir / "model.safetensors"), metadata={"format": "pt"})
            (sf_dir / "config.json").write_text('{"model_type": "test"}', encoding="utf-8")

            base_gguf = _write_tiny_gguf(root / "base.gguf", W)
            base_sha_before = wb.sha_file(base_gguf)

            vec_path = root / "dir.npy"
            np.save(vec_path, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))

            probe_out = root / "probe"
            mat_out = root / "materialized"

            code = (
                "experiment e2e_materialize:\n"
                "budgets:\n"
                "    allow_write = true\n"
                "steps:\n"
                f"    step probe_columns model={sf_dir.as_posix()} tensor={TENSOR_HF} "
                f"direction={vec_path.as_posix()} out={probe_out.as_posix()} top_k=2 alpha=0.25 mode=subtract_direction\n"
                f"    step materialize_candidates candidates={(probe_out / 'candidates.json').as_posix()} "
                f"base_gguf={base_gguf.as_posix()} out={mat_out.as_posix()}\n"
            )
            prog = w.parse_args_lines(code)
            steps, errs = w.validate(prog)
            self.assertEqual(errs, [])
            ferrs, _ = w.check_feasibility(prog, steps)
            self.assertEqual(ferrs, [])

            # Isolate wsp journal so test never touches repo challenges/journal.jsonl
            with mock.patch.object(wsp, "PATH_JRNL", root / "journal.jsonl"):
                # dry-run writes nothing
                dry_res = w.execute_plan_v4(w.plan_run(prog, steps), prog, dry_run=True)
                self.assertEqual(dry_res[0]["execution_state"], "simulated")
                self.assertFalse(probe_out.exists())
                self.assertFalse(mat_out.exists())

                # real run executes probe + materialize_candidates end-to-end
                run_res = w.execute_plan_v4(w.plan_run(prog, steps), prog, dry_run=False)
                self.assertEqual([r["status"] for r in run_res], ["ok", "ok"], run_res)
                self.assertTrue(run_res[1]["result"]["materialized"])
                arms_path = Path(run_res[1]["result"]["arms_manifest"])
                self.assertTrue(arms_path.is_file())

                # Base GGUF is byte-for-byte untouched
                self.assertEqual(wb.sha_file(base_gguf), base_sha_before)

                # Verify exact tensor delta inside materialized edit.gguf vs .npz
                cand_doc = json.loads((probe_out / "candidates.json").read_text(encoding="utf-8"))
                cid0 = cand_doc["candidates"][0]["id"]
                edit_gguf = mat_out / cid0 / "edit.gguf"
                m0 = json.loads((probe_out / cand_doc["candidates"][0]["edit_manifest"]).read_text(encoding="utf-8"))
                with np.load(m0["program"]["npz"], allow_pickle=False) as z:
                    cols_expected = z["cols_0"]
                    vec_expected = z["vec_0"]
                try:
                    rd_base = wsp.reader_of(base_gguf)
                    rd_edit = wsp.reader_of(edit_gguf)
                    t_base = wsp.tensor_map(rd_base)[TENSOR_GGUF]
                    t_edit = wsp.tensor_map(rd_edit)[TENSOR_GGUF]
                    W_base_g = np.array(t_base.data, dtype=np.float32, copy=True).reshape(W.shape)
                    W_edit_g = np.array(t_edit.data, dtype=np.float32, copy=True).reshape(W.shape)
                finally:
                    wsp.close_readers()
                diff = W_edit_g - W_base_g
                np.testing.assert_allclose(diff[:, cols_expected], vec_expected, atol=1e-5)

                # Feed directly into freeze_preregistration -> proves schema & SHA provenance parity!
                dev_s = wb.make_suite("dev-tiny", gsm_idx=[0, 1], math_idx=[], max_tokens=64, preservation=False)
                s1 = wb.make_suite("sealed-1", gsm_idx=[0, 1], math_idx=[], max_tokens=64,
                                   preservation=False, sealed_file="s1.json", sealed_sha256="a" * 64)
                s2 = wb.make_suite("sealed-2", gsm_idx=[0, 1], math_idx=[], max_tokens=64,
                                   preservation=False, sealed_file="s2.json", sealed_sha256="b" * 64)
                smap = {"dev-tiny": dev_s, "sealed-1": s1, "sealed-2": s2}
                with mock.patch.object(wb, "resolve_suite", side_effect=lambda ref: dict(smap[ref])), \
                        mock.patch.object(wb, "ROOT", root):
                    frozen = we.freeze_preregistration(
                        probe_out / "candidates.json", arms_path, base_gguf,
                        "reduce loops cleanly", "dev-tiny", "sealed-1", "sealed-2",
                        root / "prereg.json", write=True, root=root,
                    )
                self.assertTrue(frozen["frozen"])
                self.assertEqual(frozen["candidate_count"], 2)


class TestGeometricBridgeRosetta(unittest.TestCase):
    def test_procrustes_and_ridge_beat_placebo_on_signal_and_fail_on_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            g = torch.Generator().manual_seed(123)
            # 1. Correlated signal: E_t = E_s @ A^T + small noise
            Es = torch.randn(120, 16, generator=g)
            A = torch.randn(12, 16, generator=g) * 0.5
            Et_signal = Es @ A.t() + 0.05 * torch.randn(120, 12, generator=g)
            # 2. Pure noise null control
            Et_noise = torch.randn(120, 12, generator=g)

            src_p = d / "src.npz"
            sig_p = d / "sig.npz"
            noi_p = d / "noi.npz"
            np.savez(src_p, X=Es.numpy())
            np.savez(sig_p, Y=Et_signal.numpy())
            np.savez(noi_p, Y=Et_noise.numpy())

            for method in ("procrustes", "ridge"):
                out_npz = d / f"bridge_{method}.npz"
                code = (
                    f"experiment bridge_{method}:\n"
                    "budgets:\n"
                    "    allow_write = true\n"
                    "steps:\n"
                    f"    step rosetta_align source={src_p.as_posix()} target={sig_p.as_posix()} "
                    f"method={method} reg_lambda=0.01 holdout=0.25 placebo_seed=7 out={out_npz.as_posix()}\n"
                )
                prog = w.parse_args_lines(code)
                steps, errs = w.validate(prog)
                self.assertEqual(errs, [])

                # dry-run writes nothing
                dry = w.execute_plan_v4(w.plan_run(prog, steps), prog, dry_run=True)[0]
                self.assertFalse(out_npz.exists())
                self.assertFalse(dry["result"]["written_to_disk"])

                # real run writes T and T_placebo with equal Frobenius norm and beats placebo on held-out
                res = w.execute_plan_v4(w.plan_run(prog, steps), prog, dry_run=False)[0]
                self.assertEqual(res["status"], "ok", res)
                r = res["result"]
                self.assertEqual(r["method"], method)
                self.assertEqual(r["n_holdout"], 30)
                self.assertTrue(r["beats_placebo"])
                self.assertGreater(r["holdout_mean_cosine"], 0.70)
                self.assertGreater(r["holdout_gain_over_placebo"], 0.50)
                self.assertAlmostEqual(r["matrix_frobenius_norm"], r["placebo_frobenius_norm"], places=4)
                self.assertTrue(out_npz.is_file())
                with np.load(out_npz) as z:
                    self.assertIn("T", z.files)
                    self.assertIn("T_placebo", z.files)

            # Null falsification: Ridge on uncorrelated random noise must NOT achieve positive held-out R2
            null_res = w.compute_geometric_bridge(Es, Et_noise, method="ridge", reg_lambda=0.01, holdout_frac=0.25)
            self.assertLess(null_res["holdout_r2"], 0.05)
            self.assertLess(abs(null_res["holdout_mean_cosine"]), 0.25)


if __name__ == "__main__":
    unittest.main()
