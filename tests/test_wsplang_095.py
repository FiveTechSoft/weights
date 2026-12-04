"""Falsifiable unit tests for WSP-Lang 0.9.5 (engine/state_bridge.py + step state_bridge)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from engine import state_bridge as sb
from engine import wsplang


class _TinyTokenizer:
    """Minimal word-level tokenizer for deterministic synthetic depth-sweep tests."""

    def __init__(self):
        self.vocab = {
            "<unk>": 0, "_": 1, "Item:": 2, "Answer:": 3,
            "dog": 4, "cat": 5, "rock": 6, "lamp": 7,
            "animal": 8, "object": 9,
        }

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = [self.vocab.get(tok, 0) for tok in text.strip().split()]
        return SimpleNamespace(input_ids=ids)


class _MixIntoLastLayer(nn.Module):
    """Pre-core mixing layer: pools all preceding token states into the final token."""

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = h.clone()
        out[:, -1, :] = h[:, -1, :] + h[:, :-1, :].sum(dim=1)
        return out


class _IdentityLayer(nn.Module):
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h


class _TinyCausalModel(nn.Module):
    """4-layer synthetic model: L0 (pre-core) -> L1 (mixes tokens into last pos) -> L2, L3 (post-core)."""

    def __init__(self, vocab_size: int = 10, d: int = 8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d)
        with torch.no_grad():
            self.embed.weight.zero_()
            # Animal tokens (+e0), Object tokens (-e0)
            self.embed.weight[4, 0] = 3.0  # dog
            self.embed.weight[5, 0] = 3.0  # cat
            self.embed.weight[6, 0] = -3.0  # rock
            self.embed.weight[7, 0] = -3.0  # lamp
        self.layers = nn.ModuleList([
            _IdentityLayer(),      # L0: before L1 mixing (pre-core)
            _MixIntoLastLayer(),   # L1: core mixing layer
            _IdentityLayer(),      # L2: post-core
            _IdentityLayer(),      # L3: post-core
        ])
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[8, 0] = 1.0   # animal
            self.lm_head.weight[9, 0] = -1.0  # object

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


def test_version_is_at_least_095():
    parts = tuple(int(x) for x in wsplang.__version__.split(".")[:3])
    assert parts >= (0, 9, 5)
    assert "state_bridge" in wsplang.OPS_ALLOWED
    assert "state_bridge" in wsplang.READ_ONLY_OPS
    assert "state_bridge" in wsplang.IMPLEMENTED_OPS


def test_matched_norm_placebo_matches_exact_per_row_l2_norm():
    vecs = torch.tensor([[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 5.0, 12.0]])
    pl = sb.matched_norm_placebo(vecs, seed=123)
    assert pl.shape == vecs.shape
    assert torch.allclose(pl.norm(dim=-1), vecs.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(pl, vecs)


def test_evaluate_state_depth_sweep_separates_pre_core_from_post_core():
    model = _TinyCausalModel()
    tok = _TinyTokenizer()
    items = [
        ("dog", "animal", "object"),
        ("cat", "animal", "object"),
        ("rock", "object", "animal"),
        ("lamp", "object", "animal"),
    ]
    res = sb.evaluate_state_depth_sweep(
        model, tok, items,
        layers=[0, 3],
        k_values=[1, 2],
        prefix="Item:",
        suffix=" Answer:",
        item_prefix="Item:",
        placeholder="_",
        seed=7,
    )
    assert res["oracle_accuracy"] == 1.0
    assert res["oracle_mean_margin"] > 5.0
    # Pre-core (L0) recovers 100% of oracle margin; post-core (L3) recovers 0.0!
    assert res["best_layer"] == 0
    assert res["grid"]["K=2"]["L0"]["margin_recovery"] >= 0.99
    assert res["grid"]["K=2"]["L0"]["accuracy"] == 1.0
    assert abs(res["grid"]["K=2"]["L3"]["margin_recovery"]) < 1e-4
    assert abs(res["grid"]["K=2"]["L0"]["placebo_margin_recovery"]) < 0.5


def test_fit_state_bridge_and_project_k_states_beats_placebo_and_falsifies_noise():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(60, 16, generator=g)
    W_true = torch.randn(32, 16, generator=g) * 0.5
    Y = X @ W_true.t() + 0.02 * torch.randn(60, 32, generator=g)

    bridge = sb.fit_state_bridge(X, Y, method="ridge", reg_lambda=0.05, holdout_frac=0.2, placebo_seed=42)
    assert bridge["beats_placebo"] is True
    assert bridge["holdout_mean_cosine"] > 0.95
    assert abs(bridge["matrix_frobenius_norm"] - bridge["placebo_frobenius_norm"]) < 1e-4

    proj = sb.project_k_states(X[0], bridge, k=4)
    proj_pl = sb.project_k_states(X[0], bridge, k=4, use_placebo=True)
    assert proj.shape == (4, 8)
    assert proj_pl.shape == (4, 8)
    assert not torch.allclose(proj, proj_pl)

    # Pure uncorrelated noise must not achieve high held-out cosine
    Y_noise = torch.randn(60, 32, generator=g)
    noise_bridge = sb.fit_state_bridge(X, Y_noise, method="ridge", reg_lambda=1.0, holdout_frac=0.2, placebo_seed=42)
    assert noise_bridge["holdout_mean_cosine"] < 0.35


def test_step_state_bridge_cli_api_dry_run_and_run(tmp_path):
    g = torch.Generator().manual_seed(11)
    X = torch.randn(40, 8, generator=g).numpy()
    W = torch.randn(16, 8, generator=g).numpy()
    Y = X @ W.T + 0.01 * torch.randn(40, 16, generator=g).numpy()

    np.save(tmp_path / "src.npy", X)
    np.save(tmp_path / "tgt.npy", Y)
    spec_p = tmp_path / "bridge_spec.json"
    spec_p.write_text(
        json.dumps({
            "mode": "anchors",
            "source_anchors": "src.npy",
            "target_anchors": "tgt.npy",
            "k": 2,
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "bridge_out"

    program = (
        "experiment state_bridge_test:\n"
        "budgets:\n"
        "    forbid_stubs = true\n"
        "steps:\n"
        f"    step state_bridge spec={spec_p.as_posix()} out={out_dir.as_posix()} method=ridge reg_lambda=0.05 holdout=0.2 seed=42\n"
    )

    dr = wsplang.run_program_text(program, mode="dry-run")
    assert dr["validated"] is True
    assert dr["exit_code"] == 0
    assert dr["steps"][0]["result"]["written_to_disk"] is False
    assert dr["steps"][0]["result"]["beats_placebo"] is True
    assert not out_dir.exists()

    run = wsplang.run_program_text(program, mode="run")
    assert run["validated"] is True
    assert run["exit_code"] == 0
    r = run["steps"][0]["result"]
    assert r["written_to_disk"] is True
    assert r["weights_modified"] is False
    assert r["behavior_claim"] is None
    assert r["beats_placebo"] is True
    assert (out_dir / "state_bridge.pt").is_file()
    assert (out_dir / "state_bridge_report.json").is_file()
    assert "state_bridge" in run["compute_summary"]["per_op_seconds"]


def test_state_bridge_arg_schema_validation():
    assert any("missing required arguments ['spec']" in e for e in wsplang.validate_step_args("state_bridge", "out=o"))
    assert any("method must be ridge, procrustes, or procrustes_scaled" in e for e in wsplang.validate_step_args("state_bridge", "spec=s.json method=ols"))
    assert any("holdout must be in [0.0, 0.8)" in e for e in wsplang.validate_step_args("state_bridge", "spec=s.json holdout=0.9"))
    assert any("reg_lambda must be a positive" in e for e in wsplang.validate_step_args("state_bridge", "spec=s.json reg_lambda=0"))
    assert any("seed must be an integer" in e for e in wsplang.validate_step_args("state_bridge", "spec=s.json seed=abc"))
    assert wsplang.validate_step_args("state_bridge", "spec=s.json method=ridge reg_lambda=0.1 holdout=0.2 seed=42") == []
    assert wsplang.validate_step_args("state_bridge", "spec=s.json method=procrustes_scaled holdout=0.2 seed=42") == []


def test_procrustes_scaled_preserves_global_scale_and_matches_placebo_norm():
    g = torch.Generator().manual_seed(99)
    X = torch.randn(80, 12, generator=g)
    # Random orthogonal Q in R^{16 x 12} scaled by 3.5x
    M = torch.randn(16, 12, generator=g)
    Q, _ = torch.linalg.qr(M)
    Y = 3.5 * (X @ Q.t()) + 0.01 * torch.randn(80, 16, generator=g)

    br = sb.fit_state_bridge(X, Y, method="procrustes_scaled", holdout_frac=0.2, placebo_seed=42)
    assert br["method"] == "procrustes_scaled"
    assert abs(br["global_scale"] - 3.5) < 0.05
    assert br["beats_placebo"] is True
    assert abs(br["matrix_frobenius_norm"] - br["placebo_frobenius_norm"]) < 1e-4
    proj = sb.project_k_states(X[0], br, k=2)
    assert proj.shape == (2, 8)
