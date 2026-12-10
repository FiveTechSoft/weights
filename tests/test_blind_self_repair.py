"""Unit tests for gradient-free blind self-repair primitives in lab/probes/blind_self_repair_qwen4.py."""
from __future__ import annotations

import torch

from lab.probes.blind_self_repair_qwen4 import apply_repair_delta


def test_apply_repair_delta_svd_denoise_removes_rank4_spike():
    gen = torch.Generator().manual_seed(0)
    W_clean = torch.randn((32, 64), generator=gen) * 0.1
    A = torch.linalg.qr(torch.randn((32, 4), generator=gen)).Q
    B = torch.linalg.qr(torch.randn((64, 4), generator=gen)).Q.T
    spike = (A * 50.0) @ B
    W_corr = W_clean + spike

    dW = apply_repair_delta(W_corr, {"repair_op": "svd_denoise", "k": 4})
    W_rep = W_corr + dW
    assert float(torch.linalg.norm(W_rep - W_clean)) < 0.025 * float(torch.linalg.norm(W_corr - W_clean))


def test_apply_repair_delta_rescale_restores_frobenius_norm():
    gen = torch.Generator().manual_seed(1)
    W_clean = torch.randn((32, 64), generator=gen)
    clean_frob = float(torch.linalg.norm(W_clean).item())
    W_corr = W_clean * 8.0

    dW = apply_repair_delta(W_corr, {"repair_op": "rescale", "target_frob": clean_frob})
    W_rep = W_corr + dW
    assert torch.allclose(W_rep, W_clean, atol=1e-4)
