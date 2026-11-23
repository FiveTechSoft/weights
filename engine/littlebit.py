"""engine/littlebit.py - LittleBit binary latent factorisation (Lee, Kim, You, Kim, Samsung Research; arXiv 2506.13771,
NeurIPS 2025), the training-free part plus a trainable layer for QAT.

A weight W (d_out x d_in) becomes  W_pri + W_res,  each path  diag(h) sign(U) diag(l) sign(V)^T diag(g)
(paper Eq. 4 and 9): U (d_out x r), V (d_in x r) are latent full-precision factors whose signs are kept (1 bit per entry),
h (d_out), g (d_in), l (r) are 16-bit scales. Forward (Eq. 5): Y = ((((X * g) V_s) * l) U_s^T) * h.

Dual-SVID initialisation (Section 3.2): truncated SVD W ~ U' V'^T; signs of U', V'; |U'| ~ h0 l_u^T and |V'| ~ g0 l_v^T
(best rank-1 approximations); l0 = l_u * l_v. The residual path is Dual-SVID of W - W_pri,0 (Section 3.3).
Choices not stated in the paper text, made here: the singular values are split as sqrt(S) into U' and V'; the rank-1
factor of a magnitude matrix keeps its singular value in h0 / g0 (l_u, l_v unit-norm, made non-negative); sign(0) = +1.

Bits per weight (paper Eq. 16, two paths): b = (2 r (d_out + d_in) + 32 (d_out + d_in) + 32 r) / (d_out d_in); without
the residual path the leading 2 and the second 16-bit scale set go (one path: r (d_out + d_in) + 16 (d_out + d_in + r)).
"""
import math
import re
from typing import Dict, Optional, Tuple

import torch

SKIP_DEFAULT = r"(^|\.)(wte|wpe|embed_tokens|lm_head|embed)(\.|$)"


def bpw(d_out: int, d_in: int, r: int, residual: bool = True) -> float:
    """Bits per weight of one factorised matrix (paper Eq. 16; one path if residual is False)."""
    if residual:
        return (2 * r * (d_out + d_in) + 32 * (d_out + d_in) + 32 * r) / (d_out * d_in)
    return (r * (d_out + d_in) + 16 * (d_out + d_in + r)) / (d_out * d_in)


def rank_for_bpw(d_out: int, d_in: int, b: float, residual: bool = True) -> Optional[int]:
    """Largest rank whose bits per weight do not exceed b (paper Eq. 17, floored); None if even rank 1 exceeds b
    (small matrices: the 16-bit scales alone cost 32 (d_out + d_in) / (d_out d_in) bits per weight)."""
    if residual:
        r = (b * d_out * d_in - 32 * (d_out + d_in)) / (2 * (d_out + d_in) + 32)
    else:
        r = (b * d_out * d_in - 16 * (d_out + d_in)) / ((d_out + d_in) + 16)
    r = int(math.floor(r + 1e-9))
    return r if r >= 1 else None


def _sign(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def _rank1_nonneg(M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Best rank-1 approximation of a non-negative matrix: (a * s, b) with a, b unit and non-negative (Perron)."""
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    a, b = U[:, 0].abs(), Vh[0].abs()
    return a * S[0], b


def dual_svid(W: torch.Tensor, r: int) -> Dict[str, torch.Tensor]:
    """One binary path initialised from W (paper Eq. 6-8). Returns latent U, V and scales h, g, l (float32)."""
    W = W.float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    r = min(r, S.numel())
    sq = S[:r].sqrt()
    Up, Vp = U[:, :r] * sq, Vh[:r].T * sq
    h, lu = _rank1_nonneg(Up.abs())
    g, lv = _rank1_nonneg(Vp.abs())
    return {"U": Up, "V": Vp, "h": h, "g": g, "l": lu * lv}


def path_weight(p: Dict[str, torch.Tensor]) -> torch.Tensor:
    """diag(h) sign(U) diag(l) sign(V)^T diag(g)."""
    return (p["h"][:, None] * _sign(p["U"]) * p["l"]) @ (_sign(p["V"]) * p["g"][:, None]).T


def factor(W: torch.Tensor, r: int, residual: bool = True) -> Dict[str, Dict[str, torch.Tensor]]:
    pri = dual_svid(W, r)
    out = {"pri": pri}
    if residual:
        out["res"] = dual_svid(W.float() - path_weight(pri), r)
    return out


def reconstruct(f: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
    W = path_weight(f["pri"])
    return W + path_weight(f["res"]) if "res" in f else W


def svd_truncate(W: torch.Tensor, r: int) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vh[:r]


def compress_state_dict(sd: Dict[str, torch.Tensor], bits: Optional[float] = None, rank: Optional[int] = None,
                        residual: bool = True, method: str = "littlebit", include: Optional[str] = None,
                        skip: str = SKIP_DEFAULT, base: Optional[Dict[str, torch.Tensor]] = None):
    """Every 2-D weight matching `include` (default: all) and not `skip` (embeddings, lm_head) replaced by its
    reconstruction. bits= sets the rank per matrix (Eq. 17), rank= fixes it. With base=, the change sd - base is
    factorised and added back to base (an edit compressed, not a model). method=svd: float truncated SVD at the
    rank the binary form would use in total (2 r with the residual path, r without), as the rank-only control.
    Returns (new state dict, report)."""
    if (bits is None) == (rank is None):
        raise ValueError("littlebit: give exactly one of bits= or rank=")
    if method not in ("littlebit", "svd"):
        raise ValueError("littlebit: method must be littlebit or svd")
    out, rows, skipped = {}, [], []
    for name, W in sd.items():
        take = (W.dim() == 2 and name.endswith("weight") and not re.search(skip, name)
                and (include is None or re.search(include, name)))
        if not take:
            out[name] = W
            continue
        target = W.float() - base[name].float() if base is not None else W.float()
        d_out, d_in = target.shape
        r = rank if rank is not None else rank_for_bpw(d_out, d_in, bits, residual)
        if r is None:
            skipped.append({"name": name, "shape": [d_out, d_in], "reason": f"rank 1 already exceeds {bits} bpw"})
            out[name] = W
            continue
        if method == "littlebit":
            approx = reconstruct(factor(target, r, residual))
        else:
            approx = svd_truncate(target, 2 * r if residual else r)
        err = float((target - approx).norm() / target.norm().clamp_min(1e-30))
        new = (base[name].float() + approx) if base is not None else approx
        out[name] = new.to(W.dtype)
        rows.append({"name": name, "shape": [d_out, d_in], "rank": r, "bpw": bpw(d_out, d_in, r, residual),
                     "rel_err": err, "energy_kept": 1 - err ** 2})
    n = sum(x["shape"][0] * x["shape"][1] for x in rows)
    rep = {"method": method, "residual": residual, "bits_target": bits, "rank_fixed": rank, "delta_mode": base is not None,
           "n_matrices": len(rows), "n_weights": n,
           "bpw_weighted": sum(x["bpw"] * x["shape"][0] * x["shape"][1] for x in rows) / max(n, 1),
           "energy_kept_weighted": sum(x["energy_kept"] * x["shape"][0] * x["shape"][1] for x in rows) / max(n, 1),
           "matrices": rows, "skipped": skipped,
           "note": ("method=svd keeps float factors (16 bits per entry): it isolates the cost of the rank, its bits per "
                    "weight are not the bpw column" if method == "svd" else "training-free (Dual-SVID); the paper's "
                    "results all follow quantisation-aware training")}
    return out, rep


class SmoothSign(torch.autograd.Function):
    """Forward sign(x); backward d tanh(k x) / dx (paper: k = 100)."""

    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x)
        ctx.k = k
        return _sign(x)

    @staticmethod
    def backward(ctx, gout):
        (x,) = ctx.saved_tensors
        t = torch.tanh(ctx.k * x)
        return gout * ctx.k * (1 - t * t), None


class LittleBitLinear(torch.nn.Module):
    """A linear layer in LittleBit form, initialised by Dual-SVID from W (and bias), trainable (QAT)."""

    def __init__(self, W: torch.Tensor, bias: Optional[torch.Tensor], r: int, residual: bool = True, k: float = 100.0):
        super().__init__()
        self.k, self.paths = k, torch.nn.ModuleList()
        for p in factor(W, r, residual).values():
            m = torch.nn.Module()
            for key, val in p.items():
                setattr(m, key, torch.nn.Parameter(val.clone()))
            self.paths.append(m)
        self.bias = torch.nn.Parameter(bias.detach().float().clone()) if bias is not None else None

    def forward(self, x):
        y = 0
        for p in self.paths:
            us, vs = SmoothSign.apply(p.U, self.k), SmoothSign.apply(p.V, self.k)
            y = y + (((x * p.g) @ vs) * p.l) @ us.T * p.h
        return y + self.bias if self.bias is not None else y

    def weight(self) -> torch.Tensor:
        with torch.no_grad():
            return sum(path_weight({k: getattr(p, k) for k in ("U", "V", "h", "g", "l")}) for p in self.paths)
