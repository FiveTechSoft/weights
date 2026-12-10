"""Unit tests for Qwen4/Inkling2-inspired WSP-Lang primitives:
1. Off-weight N-gram associative EngramTable + native `step compile_engram` op.
2. Data-dependent residual gate (`fit_residual_gate`) and entropy-adaptive depth gate
   (`entropy_gate`, `apply_gated_bridge`) in `engine/state_bridge.py`.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from engine import wsplang
from engine.engram import EngramTable
from engine.state_bridge import (
    apply_gated_bridge,
    entropy_gate,
    fit_residual_gate,
    fit_state_bridge,
)


def test_engram_zero_drift_on_non_trigger_tokens():
    tbl = EngramTable(d_model=16, inject_layer=2, gate_beta=10.0, gate_tau=0.2)
    vec = torch.ones(16)
    mu = torch.zeros(16)
    mu[0] = 1.0
    tbl.put([42, 99], vec, mu, label="fact1")

    hidden = torch.randn(1, 5, 16)
    non_trigger_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    out, hits = tbl.apply_to_hidden(hidden, non_trigger_ids)
    assert hits == 0
    assert torch.equal(out, hidden)


def test_engram_longest_match_and_context_gate():
    tbl = EngramTable(d_model=32, inject_layer=2, gate_beta=12.0, gate_tau=0.3)
    mu_pos = torch.zeros(32)
    mu_pos[0] = 1.0
    v_long = torch.zeros(32)
    v_long[1] = 2.0
    v_short = torch.zeros(32)
    v_short[2] = 5.0

    tbl.put([10, 20], v_short, mu_pos, label="short")
    tbl.put([5, 10, 20], v_long, mu_pos, label="long")

    # Longest match (5, 10, 20) wins at position 2
    assert tbl.match_at_position([5, 10, 20], 2) == (5, 10, 20)

    # Matching context -> gate near 1.0
    h_match = torch.zeros(1, 3, 32)
    h_match[0, 2, 0] = 1.0
    out_m, hits_m = tbl.apply_to_hidden(h_match, torch.tensor([[5, 10, 20]]))
    assert hits_m == 1
    assert out_m[0, 2, 1].item() > 1.9  # v_long injected
    assert abs(out_m[0, 2, 2].item()) < 1e-6  # v_short NOT injected

    # Orthogonal unrelated context -> gate strongly suppressed (homonym protection)
    h_orth = torch.zeros(1, 3, 32)
    h_orth[0, 2, 10] = 1.0
    out_o, hits_o = tbl.apply_to_hidden(h_orth, torch.tensor([[5, 10, 20]]))
    assert hits_o == 1
    assert out_o[0, 2, 1].item() < 0.1


def test_engram_placebo_cold_reload_merge_and_remove(tmp_path: Path):
    torch.manual_seed(7)
    tbl_a = EngramTable(d_model=64, inject_layer=2)
    tbl_a.put([11, 12], torch.randn(64) * 3.0, torch.randn(64), label="a")
    tbl_a.put([13, 14], torch.randn(64) * 2.0, torch.randn(64), label="b")

    # Matched-norm placebo shares keys and exact per-entry L2 norms
    placebo = tbl_a.make_placebo(seed=123)
    assert set(placebo.entries.keys()) == set(tbl_a.entries.keys())
    for k in tbl_a.entries:
        n_true = tbl_a.entries[k]["vector"].norm().item()
        n_plac = placebo.entries[k]["vector"].norm().item()
        assert abs(n_true - n_plac) < 1e-4

    # Cold-reload round-trip
    out_pt = tmp_path / "test.engram.pt"
    meta = tbl_a.save(out_pt)
    assert meta["n_entries"] == 2 and len(meta["sha256"]) == 64
    reloaded = EngramTable.load(out_pt)
    assert len(reloaded) == 2
    for k in tbl_a.entries:
        assert torch.allclose(reloaded.entries[k]["vector"], tbl_a.entries[k]["vector"])

    # Merge + remove
    tbl_b = EngramTable(d_model=64, inject_layer=2)
    tbl_b.put([15, 16], torch.randn(64), torch.randn(64), label="c")
    merged = reloaded.merge(tbl_b)
    assert len(merged) == 3
    assert merged.remove_keys([[11, 12]]) == 1
    assert len(merged) == 2


def test_wsplang_compile_engram_schema_and_dry_run(tmp_path: Path):
    assert any("missing required arguments" in e for e in wsplang.validate_step_args("compile_engram", "spec=s.json"))
    assert wsplang.validate_step_args("compile_engram", "model=m spec=s.json out=o inject_layer=2 steps=4") == []

    spec = tmp_path / "engram_spec.json"
    spec.write_text(
        json.dumps({
            "facts": [{
                "trigger": "Zorblax",
                "answer": "Mars",
                "distractor": "Venus",
                "fit_prompts": ["Fact: Zorblax is on"],
                "unseen_prompts": ["The planet of Zorblax is"],
            }]
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_engram"
    prog_text = (
        "experiment compile_engram_test:\n"
        "budgets:\n"
        "    forbid_stubs = true\n"
        "steps:\n"
        f"    step compile_engram model={tmp_path.as_posix()} spec={spec.as_posix()} out={out_dir.as_posix()} inject_layer=2 steps=4\n"
    )
    res = wsplang.run_program_text(prog_text, mode="dry-run")
    assert res["validated"] is True
    assert res["exit_code"] == 0
    assert res["steps"][0]["status"] == "ok"
    assert res["steps"][0]["result"]["weights_modified"] is False
    assert res["steps"][0]["result"]["status"] == "dry_run"


def test_residual_and_entropy_gated_state_bridge():
    torch.manual_seed(0)
    d = 16
    # Linearly separable positive vs negative states
    h_pos = torch.randn(24, d) + 2.0
    h_neg = torch.randn(24, d) - 2.0
    gate = fit_residual_gate(h_pos, h_neg, reg_lambda=0.1, sharpness=4.0)
    assert gate["mean_gate_pos"] > 0.9
    assert gate["mean_gate_neg"] < 0.1
    assert gate["gate_separation"] > 0.8

    # Entropy gate: peaked vs uniform logits
    peaked = torch.tensor([10.0, -5.0, -5.0, -5.0, -5.0])
    uniform = torch.zeros(10)
    assert entropy_gate(peaked, threshold=1.0, hard=True).item() == 0.0
    assert entropy_gate(uniform, threshold=1.0, hard=True).item() == 1.0

    # Gated bridge: exact identity on confident tokens, blends on uncertain tokens
    X = torch.randn(32, d)
    Y = X * 0.5 + 1.0
    bridge = fit_state_bridge(X, Y, method="procrustes_scaled", holdout_frac=0.2, placebo_seed=42)
    h_src = torch.randn(d)
    h_base = torch.randn(d)

    out_conf, eff_conf = apply_gated_bridge(
        h_src, h_base, bridge, entropy_logits=peaked, entropy_threshold=1.0, entropy_hard=True
    )
    assert eff_conf == 0.0
    assert torch.equal(out_conf, h_base)

    out_unc, eff_unc = apply_gated_bridge(
        h_src, h_base, bridge, entropy_logits=uniform, entropy_threshold=1.0, entropy_hard=True
    )
    assert eff_unc == 1.0
    assert not torch.equal(out_unc, h_base)
