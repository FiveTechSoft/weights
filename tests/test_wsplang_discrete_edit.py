"""tests/test_wsplang_discrete_edit.py — the WSP-Lang 0.9 op discrete_edit (engine/discrete_edit.py,
roadmap §45.24 / gap 20). Realise a target delta with native bf16 moves per entry (sign flip, x2, x1/2),
solving row by row, with a separable threshold objective or the coupled-on-activations objective.
Written against the engine module; the solver itself is pre-registered in tests/test_discrete_writer.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

import engine.wsplang as wsplang  # noqa: E402
import engine.wsplang_ops as wops  # noqa: E402
import engine.discrete_edit as de  # noqa: E402
from engine import ternary as tn  # noqa: E402


def _bf16_matrix(seed=0, shape=(8, 16)):
    """bf16 values held as float32, as model weights are."""
    return de.to_bf16(np.random.default_rng(seed).normal(size=shape).astype(np.float32) * 0.05)


def _target_from_codes(W, code):
    """T = move(W) - W for a per-entry code in {0 none, 1 flip, 2 x2, 3 half}."""
    moved = np.where(code == 1, -W, np.where(code == 2, 2.0 * W, np.where(code == 3, W / 2.0, W)))
    return (moved - W).astype(np.float32)


class SolveSeparableTest(unittest.TestCase):
    def test_recovers_a_target_made_of_admissible_moves(self):
        rng = np.random.default_rng(0)
        W = _bf16_matrix(1)
        code = rng.integers(0, 4, size=W.shape).astype(np.int8)
        T = _target_from_codes(W, code)
        sol = de.solve(W, T, lam=0.0)
        np.testing.assert_array_equal(sol["delta"], T)          # exact recovery
        np.testing.assert_array_equal(sol["chosen"], code)
        self.assertEqual(sol["objective"], "separable")
        self.assertFalse(sol["magnitude_carrying"])             # §45.24: separable does not carry magnitude
        self.assertEqual(sol["changed"], int((code != 0).sum()))
        self.assertAlmostEqual(sol["cos"], 1.0, places=5)
        self.assertAlmostEqual(sol["alpha"], 1.0, places=5)

    def test_metrics_match_ternary_overlap(self):
        rng = np.random.default_rng(2)
        W = _bf16_matrix(3)
        T = (rng.normal(size=W.shape) * 0.01).astype(np.float32)
        sol = de.solve(W, T, lam=0.0)
        alpha, noise, cos = tn.overlap(sol["delta"], T)
        self.assertAlmostEqual(sol["alpha"], alpha, places=6)
        self.assertAlmostEqual(sol["noise"], noise, places=6)
        self.assertAlmostEqual(sol["cos"], cos, places=6)

    def test_lambda_large_changes_nothing_and_quota_hits_fraction(self):
        rng = np.random.default_rng(1)
        W = _bf16_matrix(4, shape=(8, 256))
        T = (rng.normal(size=W.shape) * 0.02).astype(np.float32)
        big = de.solve(W, T, lam=1e9)
        self.assertEqual(big["changed"], 0)
        self.assertTrue(np.all(big["delta"] == 0))
        q = de.solve(W, T, quota=0.05)
        self.assertAlmostEqual(q["changed_frac"], 0.05, delta=0.02)

    def test_invalid_inputs_rejected(self):
        W = _bf16_matrix(5, shape=(4, 8))
        with self.assertRaises(ValueError):                      # 1-D W
            de.solve(W.ravel(), np.zeros(32, dtype=np.float32))
        with self.assertRaises(ValueError):                      # shape mismatch
            de.solve(W, np.zeros((4, 7), dtype=np.float32))
        with self.assertRaises(ValueError):                      # negative lam
            de.solve(W, np.zeros_like(W), lam=-1.0)
        with self.assertRaises(ValueError):                      # quota out of range
            de.solve(W, np.zeros_like(W), quota=1.5)


class SolveCoupledTest(unittest.TestCase):
    def test_coupled_objective_is_no_worse_than_doing_nothing(self):
        rng = np.random.default_rng(3)
        W = _bf16_matrix(6, shape=(6, 24))
        T = (rng.normal(size=W.shape) * 0.02).astype(np.float32)
        X = rng.normal(size=(32, 24)).astype(np.float32)         # (positions, n_in)
        sol = de.solve(W, T, X=X, lam=0.0, sweeps=3, seed=0)
        self.assertEqual(sol["objective"], "coupled")
        self.assertTrue(sol["magnitude_carrying"])
        d = sol["delta"]
        obj = sum(float(((X @ (d[i] - T[i])) ** 2).sum()) for i in range(W.shape[0]))
        baseline = sum(float(((X @ (0.0 - T[i])) ** 2).sum()) for i in range(W.shape[0]))
        self.assertLessEqual(obj, baseline + 1e-6)               # greedy never increases the objective

    def test_coupled_rejects_quota_and_bad_X(self):
        W = _bf16_matrix(7, shape=(4, 12))
        T = np.zeros_like(W)
        X = np.random.default_rng(0).normal(size=(8, 12)).astype(np.float32)
        with self.assertRaises(ValueError):                      # quota is separable-only
            de.solve(W, T, X=X, quota=0.1)
        with self.assertRaises(ValueError):                      # X with wrong n_in
            de.solve(W, T, X=np.zeros((8, 11), dtype=np.float32))


class RunDiscreteEditTest(unittest.TestCase):
    """Integration on a tiny bf16 safetensors model (same shape as the column_edit test)."""

    NAME = "model.language_model.layers.0.mlp.down_proj.weight"

    def _make_model(self, d, seed=0, shape=(8, 16)):
        import torch
        from safetensors.torch import save_file
        (d / "m").mkdir()
        W0 = torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
        save_file({self.NAME: W0}, str(d / "m" / "model.safetensors"), metadata={"format": "pt"})
        return W0

    def test_separable_write_is_realised_weights_plus_report_and_manifest(self):
        import torch
        from engine import wsplpatch as wp
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            W0 = self._make_model(d, seed=0)
            W0f = W0.float().numpy()
            code = np.random.default_rng(1).integers(0, 4, size=W0f.shape).astype(np.int8)
            T = _target_from_codes(W0f, code)
            np.save(d / "T.npy", T)
            res = de.run_discrete_edit(model=d / "m", tensor=self.NAME, target=d / "T.npy",
                                       out=d / "out", budget_params=2000)
            rep = res["report"]
            self.assertEqual(rep["objective"], "separable")
            self.assertFalse(rep["magnitude_carrying"])
            self.assertEqual(rep["changed"], int((code != 0).sum()))
            self.assertAlmostEqual(rep["cos"], 1.0, places=5)
            # input untouched, new dir written
            self.assertTrue(torch.equal(wp.read_tensor(d / "m", self.NAME), W0))
            self.assertTrue((d / "out" / "model.safetensors").exists())
            moved = torch.from_numpy(W0f + T).to(torch.bfloat16)
            self.assertTrue(torch.equal(wp.read_tensor(d / "out", self.NAME), moved))
            # report + manifest on disk
            self.assertTrue((d / "out" / "discrete_edit.report.json").exists())
            man = json.loads((d / "out" / "discrete_edit.manifest.json").read_text(encoding="utf-8"))
            self.assertIn("base", man["tensor_hashes"])
            self.assertIn("edit", man["tensor_hashes"])
            self.assertNotEqual(man["tensor_hashes"]["base"], man["tensor_hashes"]["edit"])

    def test_coupled_write_flags_magnitude_carrying(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            W0 = self._make_model(d, seed=2)
            W0f = W0.float().numpy()
            T = (np.random.default_rng(3).normal(size=W0f.shape) * 0.01).astype(np.float32)
            np.save(d / "T.npy", T)
            np.savez(d / "X.npz", X=np.random.default_rng(4).normal(size=(16, W0f.shape[1])).astype(np.float32))
            res = de.run_discrete_edit(model=d / "m", tensor=self.NAME, target=d / "T.npy",
                                       X=d / "X.npz", out=d / "out", sweeps=2, seed=0)
            self.assertEqual(res["report"]["objective"], "coupled")
            self.assertTrue(res["report"]["magnitude_carrying"])
            self.assertTrue((d / "out" / "model.safetensors").exists())

    def test_budget_guard_aborts_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._make_model(d, seed=5)
            T = (np.random.default_rng(6).normal(size=(8, 16)) * 0.02).astype(np.float32)
            np.save(d / "T.npy", T)
            with self.assertRaises(ValueError):
                de.run_discrete_edit(model=d / "m", tensor=self.NAME, target=d / "T.npy",
                                     out=d / "out2", budget_params=1)
            self.assertFalse((d / "out2").exists())               # nothing written

    def test_out_inside_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._make_model(d, seed=7)
            T = np.zeros((8, 16), dtype=np.float32)
            np.save(d / "T.npy", T)
            with self.assertRaises(Exception):
                de.run_discrete_edit(model=d / "m", tensor=self.NAME, target=d / "T.npy", out=d / "m")


class RegistrationAndValidationTest(unittest.TestCase):
    def test_op_is_registered(self):
        self.assertIn("discrete_edit", wsplang.OPS_ALLOWED)
        self.assertIn("discrete_edit", wsplang.IMPLEMENTED_OPS)
        self.assertTrue(hasattr(wops, "_op_discrete_edit"))

    def test_program_with_discrete_edit_validates(self):
        code = """experiment test_discrete:
    model: TinyModel
    steps:
        step discrete_edit model=models/tiny tensor=model.language_model.layers.0.mlp.down_proj.weight target=delta.npy out=edits/tiny
"""
        prog = wsplang.parse_args_lines(code)
        items, errors = wsplang.validate(prog)
        self.assertEqual(errors, [], f"validation errors: {errors}")
        steps = [s for s in items if s.get("op") == "discrete_edit"]
        self.assertEqual(len(steps), 1)


if __name__ == "__main__":
    unittest.main()
