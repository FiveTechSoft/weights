"""Null-space projected closed-form weight writer (AlphaEdit / MEMIT style) for WSP-Lang.

Algebraic formulation (exact in float64):
Given preservation covariance C0 = (1/N) P P^T in R^{d_in x d_in}:
  - Hard null-space projector: P_null = U_null U_null^T, keeping eigenvectors of C0
    with eigenvalue <= null_threshold * mean(eigvals) (or bottom `null_frac` spectrum).
  - Soft preservation whitener: W_s = (I + mu * C0 / mean_diag)^{-1/2}.

For target keys K in R^{d_in x n} and desired output shifts R in R^{d_out x n}:
  Let K_tilde = P_null @ K.
  Using the exact dual identity (push-through) since P_null^2 = P_null = P_null^T:
      dW = R @ (K_tilde^T @ K_tilde + lam * s * I_n)^{-1} @ K_tilde^T

Properties:
  1. For every protected direction u in span(U_preserve): dW @ u == 0 (machine precision).
  2. dW @ K = R @ (K_tilde^T K_tilde + lam * s * I_n)^{-1} @ (K_tilde^T K_tilde) ~= R.
  3. Only an n x n linear system is solved (milliseconds even for d_in = 14336).
  4. Minimum Frobenius norm among all updates in the null space.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Optional

import torch


@dataclass
class NullSpaceProjector:
    """Compact representation of P_null = I - U_preserve @ U_preserve^T."""
    U_preserve: torch.Tensor  # (d_in, r) float64 orthonormal columns
    kept_dim: int
    total_dim: int
    preserved_variance_frac: float

    def project(self, X: torch.Tensor) -> torch.Tensor:
        """Apply P_null @ X for X of shape (d_in, n) in float64."""
        Xd = X.double()
        if self.U_preserve.numel() == 0:
            return Xd
        return Xd - self.U_preserve @ (self.U_preserve.T @ Xd)


def build_nullspace_projector_from_samples(
    X: torch.Tensor,
    *,
    variance_keep: float = 0.99,
    max_preserve_frac: float = 0.75,
    normalize_rows: bool = True,
) -> NullSpaceProjector:
    """Fast exact P_null = I - U_preserve U_preserve^T via thin SVD on samples X (N x d_in).

    Exact equivalent of eigh(X^T X / N), but O(N^2 d_in) instead of O(d_in^3) when N < d_in.
    When `normalize_rows=True` (default), each sample row is unit-L2 normalized prior to SVD
    so a single massive-activation outlier token cannot hijack >99% of trace(C0) and collapse
    the preserved subspace to r=1.
    """
    Xd = X.detach().to(dtype=torch.float64, device="cpu")
    n, d_in = Xd.shape
    if n == 0:
        return NullSpaceProjector(
            U_preserve=torch.empty((d_in, 0), dtype=torch.float64, device=X.device),
            kept_dim=d_in,
            total_dim=d_in,
            preserved_variance_frac=0.0,
        )
    if normalize_rows:
        norms = Xd.norm(dim=1, keepdim=True)
        valid = norms.squeeze(1) > 1e-12
        Xd = Xd[valid] / norms[valid]
        n = Xd.shape[0]
        if n == 0:
            return NullSpaceProjector(
                U_preserve=torch.empty((d_in, 0), dtype=torch.float64, device=X.device),
                kept_dim=d_in,
                total_dim=d_in,
                preserved_variance_frac=0.0,
            )
    _, s, vh = torch.linalg.svd(Xd, full_matrices=False)
    eigvals = (s * s) / max(n, 1)
    total_var = float(eigvals.sum().item())
    if total_var <= 1e-30:
        return NullSpaceProjector(
            U_preserve=torch.empty((d_in, 0), dtype=torch.float64, device=X.device),
            kept_dim=d_in,
            total_dim=d_in,
            preserved_variance_frac=0.0,
        )
    cum_var = torch.cumsum(eigvals, dim=0) / total_var
    above = (cum_var >= variance_keep).nonzero(as_tuple=False)
    r = int(above[0].item()) + 1 if len(above) > 0 else len(eigvals)
    r_cap = max(1, int(round(d_in * max_preserve_frac)))
    r = min(r, r_cap, len(eigvals))
    U_preserve = vh[:r].T.contiguous().to(device=X.device)
    pvar = float(eigvals[:r].sum().item() / total_var)
    return NullSpaceProjector(
        U_preserve=U_preserve,
        kept_dim=d_in - r,
        total_dim=d_in,
        preserved_variance_frac=pvar,
    )


def build_nullspace_projector(
    C0: torch.Tensor,
    *,
    variance_keep: float = 0.99,
    max_preserve_frac: float = 0.75,
) -> NullSpaceProjector:
    """Build orthogonal projector P_null = I - U_preserve U_preserve^T from C0 (d_in x d_in).

    Directions explaining up to `variance_keep` of trace(C0) (capped at `max_preserve_frac`
    of d_in so the null space always retains sufficient capacity) are placed in U_preserve.
    """
    dev = C0.device
    C = 0.5 * (C0.detach().to(dtype=torch.float64, device="cpu") + C0.detach().to(dtype=torch.float64, device="cpu").T)
    d_in = C.shape[0]
    eigvals, eigvecs = torch.linalg.eigh(C)
    # Sort descending
    eigvals = eigvals.flip(0).clamp_min(0.0)
    eigvecs = eigvecs.flip(1)

    total_var = float(eigvals.sum().item())
    if total_var <= 1e-30:
        return NullSpaceProjector(
            U_preserve=torch.empty((d_in, 0), dtype=torch.float64, device=dev),
            kept_dim=d_in,
            total_dim=d_in,
            preserved_variance_frac=0.0,
        )

    cum_var = torch.cumsum(eigvals, dim=0) / total_var
    # Number of top eigenvectors needed to reach variance_keep
    above = (cum_var >= variance_keep).nonzero(as_tuple=False)
    r = int(above[0].item()) + 1 if len(above) > 0 else d_in
    r_cap = max(1, int(round(d_in * max_preserve_frac)))
    r = min(r, r_cap)

    U_preserve = eigvecs[:, :r].contiguous().to(device=dev)
    pvar = float(eigvals[:r].sum().item() / total_var)
    return NullSpaceProjector(
        U_preserve=U_preserve,
        kept_dim=d_in - r,
        total_dim=d_in,
        preserved_variance_frac=pvar,
    )


def write_nullspace_factors(
    W: torch.Tensor,
    K: torch.Tensor,
    R: torch.Tensor,
    projector: Optional[NullSpaceProjector] = None,
    *,
    lam: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute closed-form null-space update dW and its exact low-rank factors (R_f32, X_f32).

    Returns (dW, R_f32, X_f32) where dW == (R_d @ X_d).to(W.dtype), R_f32 is (d_out, n),
    and X_f32 is (n, d_in) with rank n = K.shape[1] << min(d_out, d_in).
    """
    d_out, d_in = W.shape
    if K.shape[0] != d_in or R.shape != (d_out, K.shape[1]):
        raise ValueError(
            f"shape mismatch: W={tuple(W.shape)}, K={tuple(K.shape)}, R={tuple(R.shape)}"
        )
    n = K.shape[1]
    if n == 0:
        return (
            torch.zeros_like(W),
            torch.empty((d_out, 0), dtype=torch.float32, device="cpu"),
            torch.empty((0, d_in), dtype=torch.float32, device="cpu"),
        )

    Kt = projector.project(K) if projector is not None else K.double()
    Rd = R.double()
    gram = Kt.T @ Kt  # (n, n)
    scale = gram.diagonal().mean().clamp_min(1e-12)
    reg = gram + lam * scale * torch.eye(n, dtype=torch.float64, device=gram.device)
    # Solve (gram + reg) X = Kt^T  =>  dW = Rd @ X
    sol = torch.linalg.solve(reg, Kt.T)  # (n, d_in)
    dW = Rd @ sol
    if not torch.isfinite(dW).all():
        raise ValueError("non-finite update in write_nullspace")
    return (
        dW.to(dtype=W.dtype, device=W.device),
        Rd.detach().cpu().float().contiguous(),
        sol.detach().cpu().float().contiguous(),
    )


def write_nullspace(
    W: torch.Tensor,
    K: torch.Tensor,
    R: torch.Tensor,
    projector: Optional[NullSpaceProjector] = None,
    *,
    lam: float = 1e-2,
) -> torch.Tensor:
    """Compute closed-form null-space projected update dW (d_out x d_in)."""
    return write_nullspace_factors(W, K, R, projector=projector, lam=lam)[0]


def matched_norm_placebo(
    dW: torch.Tensor,
    projector: Optional[NullSpaceProjector] = None,
    *,
    seed: int = 0,
) -> torch.Tensor:
    """Generate a random perturbation with identical Frobenius norm (and same null-space if given)."""
    norm = float(dW.double().norm().item())
    if norm <= 1e-30:
        return torch.zeros_like(dW)
    gen = torch.Generator(device=dW.device)
    gen.manual_seed(seed)
    noise = torch.randn(dW.shape, generator=gen, device=dW.device, dtype=torch.float64)
    if projector is not None:
        # Project rows into null space: (P_null @ noise^T)^T
        noise = projector.project(noise.T).T
    n_norm = float(noise.norm().item())
    if n_norm <= 1e-30:
        return torch.zeros_like(dW)
    return (noise * (norm / n_norm)).to(dtype=dW.dtype)


def fit_diagnostics(
    W: torch.Tensor,
    dW: torch.Tensor,
    K: torch.Tensor,
    R: torch.Tensor,
    P: Optional[torch.Tensor] = None,
) -> dict[str, float]:
    """Return relative fit residual and protected-key drift."""
    def _n(t: torch.Tensor) -> float:
        return float(t.double().norm().item())

    out = {
        "fit_resid": _n(dW.double() @ K.double() - R.double()) / max(_n(R), 1e-30),
        "delta_rel_norm": _n(dW) / max(_n(W), 1e-30),
    }
    if P is not None and P.numel() > 0:
        out["protected_drift"] = _n(dW.double() @ P.double()) / max(_n(W.double() @ P.double()), 1e-30)
    return out


def _layers_of(model):
    """Return transformer layer list for standard CausalLM and multimodal/hybrid models (e.g. Qwen3.5)."""
    m = model.model
    tm = m.language_model if hasattr(m, "language_model") else m
    return tm.layers


def _hidden_size_of(model) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size") and cfg.hidden_size is not None:
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    return int(_layers_of(model)[0].mlp.down_proj.out_features)


TARGET_MODULE_ALIASES: dict[str, tuple[tuple[str, ...], str]] = {
    "mlp.down_proj": (
        ("mlp.down_proj",),
        "blk.{l}.ffn_down.weight",
    ),
    "shexp": (
        ("mlp.shared_expert.down_proj", "mlp.shared_experts.down_proj", "mlp.shexp.down_proj"),
        "blk.{l}.ffn_down_shexp.weight",
    ),
    "ple_value": (
        ("ple_value", "ple.value_proj", "ple.ple_value", "per_layer_projection"),
        "blk.{l}.ple_value.weight",
    ),
    "hc_ffn": (
        ("hc_ffn_up", "hc_ffn.up_proj", "hc_ffn_down_inject"),
        "blk.{l}.hc_ffn_up.weight",
    ),
    "hc_attn": (
        ("hc_attn_up", "hc_attn.up_proj", "hc_attn_down_inject"),
        "blk.{l}.hc_attn_up.weight",
    ),
}


def _resolve_dotted_attr(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def resolve_target_module(layer_mod: Any, target_module: str = "mlp.down_proj") -> tuple[Any, str]:
    """Resolve a target linear projection inside a transformer layer.

    Supports canonical aliases (`mlp.down_proj`, `shexp`, `ple_value`, `hc_ffn`, `hc_attn`)
    as well as explicit dotted attribute paths (e.g. `mlp.shared_expert.down_proj`).
    Returns `(submodule, canonical_hf_subpath)`.
    """
    spec = (target_module or "mlp.down_proj").strip()
    if not spec:
        raise ValueError("target_module must be non-empty")
    candidates = list(TARGET_MODULE_ALIASES[spec][0]) if spec in TARGET_MODULE_ALIASES else [spec]
    for cand in candidates:
        sub = _resolve_dotted_attr(layer_mod, cand)
        if sub is not None and hasattr(sub, "weight") and getattr(sub, "weight") is not None:
            w = sub.weight
            if getattr(w, "ndim", 0) != 2:
                raise ValueError(f"target_module {spec!r} resolved to {cand!r} with non-2D weight shape {tuple(w.shape)}")
            return sub, cand
    raise ValueError(
        f"target_module {spec!r} not found in layer (tried: {', '.join(candidates)})"
    )


def gguf_tensor_name_for_target(layer_idx: int, target_module: str = "mlp.down_proj") -> str:
    """Map `(layer_idx, target_module)` to its corresponding GGUF tensor name."""
    spec = (target_module or "mlp.down_proj").strip()
    if spec in TARGET_MODULE_ALIASES:
        return TARGET_MODULE_ALIASES[spec][1].format(l=layer_idx)
    if "{l}" in spec:
        return spec.format(l=layer_idx)
    if spec.startswith("blk."):
        return spec
    if "shared_expert" in spec or "shexp" in spec:
        return f"blk.{layer_idx}.ffn_down_shexp.weight"
    if "ple_value" in spec or "per_layer_projection" in spec:
        return f"blk.{layer_idx}.ple_value.weight"
    if "hc_ffn" in spec:
        return f"blk.{layer_idx}.hc_ffn_up.weight"
    if "hc_attn" in spec:
        return f"blk.{layer_idx}.hc_attn_up.weight"
    return f"blk.{layer_idx}.ffn_down.weight"


def _encode_gguf_tensor_bytes(t, updated: Any) -> bytes:
    """Encode float32 array `updated` back into the exact GGUF tensor type of `t`."""
    import gguf
    import numpy as np

    tt = t.tensor_type
    if tt == gguf.GGMLQuantizationType.F32:
        return np.ascontiguousarray(updated, dtype="<f4").tobytes()
    if tt == gguf.GGMLQuantizationType.F16:
        return np.ascontiguousarray(updated, dtype="<f2").tobytes()
    if tt == gguf.GGMLQuantizationType.BF16:
        bf = torch.from_numpy(np.ascontiguousarray(updated, dtype=np.float32)).to(torch.bfloat16)
        return bf.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
    if tt == gguf.GGMLQuantizationType.Q8_0:
        q = gguf.quantize(np.ascontiguousarray(updated, dtype=np.float32), gguf.GGMLQuantizationType.Q8_0)
        return bytes(q.tobytes())
    if tt == gguf.GGMLQuantizationType.Q6_K:
        import wsp

        nb = updated.shape[1] // 256
        return bytes(wsp._requant_blocks_bytes(t, {row: list(range(nb)) for row in range(updated.shape[0])}, updated))
    raise ValueError(
        f"tensor {t.name} has unsupported GGUF dtype {tt.name}; supported: F32, F16, BF16, Q8_0, Q6_K"
    )


def _decode_gguf_tensor_f32(t, raw_bytes: Optional[bytes] = None) -> Any:
    """Decode GGUF tensor (or raw byte buffer matching `t`) to float32."""
    import gguf
    import numpy as np

    tt = t.tensor_type
    buf = np.frombuffer(raw_bytes, dtype=t.data.dtype).reshape(t.data.shape) if raw_bytes is not None else t.data
    if tt == gguf.GGMLQuantizationType.BF16:
        u16 = np.frombuffer(buf.tobytes(), dtype="<u2").reshape(tuple(reversed(t.shape)))
        return torch.from_numpy(u16.copy()).view(torch.bfloat16).float().numpy()
    return gguf.dequantize(buf, tt).astype(np.float32)


def merge_deltas_gguf(
    base_gguf: str | os.PathLike[str],
    deltas_by_name: dict[str, torch.Tensor],
    dst: str | os.PathLike[str],
) -> dict[str, dict]:
    """Write dense dW matrices into named tensors of a GGUF copy (atomic .partial -> dst).

    Supports mixed-precision GGUF tensors: F32, F16, BF16 (zero quantizer loss on unquantized
    control/PLE/indexer tensors), Q8_0, and Q6_K. Never overwrites existing `dst`.
    """
    import gc
    import shutil
    import time
    from pathlib import Path
    import gguf
    import numpy as np

    base_p, dst_p = Path(base_gguf), Path(dst)
    if dst_p.exists():
        raise FileExistsError(f"merge_deltas_gguf: {dst_p} already exists; merged models are never overwritten")

    supported = {
        gguf.GGMLQuantizationType.F32,
        gguf.GGMLQuantizationType.F16,
        gguf.GGMLQuantizationType.BF16,
        gguf.GGMLQuantizationType.Q8_0,
        gguf.GGMLQuantizationType.Q6_K,
    }
    r = gguf.GGUFReader(str(base_p))
    try:
        tm = {t.name: t for t in r.tensors}
        for name in deltas_by_name:
            t = tm.get(name)
            if t is None:
                raise ValueError(f"{base_p.name} has no tensor {name!r}")
            if t.tensor_type not in supported:
                raise ValueError(
                    f"{name} is {t.tensor_type.name}; supported dtypes: F32, F16, BF16, Q8_0, Q6_K"
                )
        tmp = Path(str(dst_p) + ".partial")
        shutil.copyfile(base_p, tmp)
        stats: dict[str, dict] = {}
        with open(tmp, "r+b") as f:
            for name in sorted(deltas_by_name):
                t0 = time.time()
                t = tm[name]
                W = _decode_gguf_tensor_f32(t)
                dW = deltas_by_name[name].detach().cpu().float().numpy()
                if W.shape != dW.shape:
                    raise ValueError(f"{name}: GGUF tensor is {W.shape}, dW is {dW.shape}")
                new_bytes = _encode_gguf_tensor_bytes(t, W + dW)
                if len(new_bytes) != t.n_bytes:
                    raise ValueError(f"{name}: encoded {len(new_bytes)} bytes != tensor n_bytes {t.n_bytes}")
                f.seek(t.data_offset)
                f.write(new_bytes)
                Wq = _decode_gguf_tensor_f32(t, new_bytes)
                got = Wq - W
                dn = float(np.linalg.norm(dW))
                gn = float(np.linalg.norm(got))
                stats[name] = {
                    "dtype": t.tensor_type.name,
                    "dW_norm": dn,
                    "rel_err_written_vs_dW": float(np.linalg.norm(got - dW) / max(dn, 1e-30)),
                    "cos_written_dW": float((got * dW).sum() / max(gn * dn, 1e-30)),
                    "seconds": round(time.time() - t0, 3),
                }
    finally:
        try:
            import wsp

            if hasattr(wsp, "_close_gguf_reader"):
                wsp._close_gguf_reader(r)
        except Exception:
            pass
        del r
        gc.collect()
    tmp.rename(dst_p)
    return stats


def merge_deltas_q6k(base_gguf: str | os.PathLike[str], deltas_by_layer: dict[int, torch.Tensor], dst: str | os.PathLike[str]) -> dict[str, dict]:
    """Write dense dW matrices into blk.N.ffn_down.weight of a Q6_K GGUF copy (atomic .partial -> dst)."""
    import gguf

    r = gguf.GGUFReader(str(base_gguf))
    try:
        tm = {t.name: t for t in r.tensors}
        for l in deltas_by_layer:
            t = tm.get(f"blk.{l}.ffn_down.weight")
            if t is None:
                raise ValueError(f"{os.path.basename(str(base_gguf))} has no blk.{l}.ffn_down.weight")
            if t.tensor_type != gguf.GGMLQuantizationType.Q6_K:
                raise ValueError(f"blk.{l}.ffn_down.weight is {t.tensor_type.name}; only Q6_K is supported")
    finally:
        try:
            import wsp

            if hasattr(wsp, "_close_gguf_reader"):
                wsp._close_gguf_reader(r)
        except Exception:
            pass
        del r
    named = {f"blk.{l}.ffn_down.weight": dW for l, dW in deltas_by_layer.items()}
    raw_stats = merge_deltas_gguf(base_gguf, named, dst)
    return {str(l): raw_stats[f"blk.{l}.ffn_down.weight"] for l in sorted(deltas_by_layer)}


def _find_subject_last_token_idx(tokenizer, prompt: str, subj: str) -> int:
    idx = prompt.find(subj)
    if idx < 0:
        raise ValueError(f"Subject {subj!r} not found in {prompt!r}")
    prefix = prompt[: idx + len(subj)]
    prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    full_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    return min(len(prefix_ids) - 1, len(full_ids) - 1)


def _resolve_local_model_path(model_path: str | os.PathLike[str]) -> str:
    from pathlib import Path

    p = Path(model_path)
    if p.exists():
        return str(p)
    s = str(model_path)
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{s.replace('/', '--')}" / "snapshots"
    if cache_dir.is_dir():
        snaps = sorted([d for d in cache_dir.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
        for snap in snaps:
            if (snap / "config.json").is_file():
                return str(snap)
    return s


def compile_knowledge_hf(
    model_path: str,
    spec_path: str,
    out_dir: str,
    *,
    layers: Optional[list[int]] = None,
    variance_keep: float = 0.99,
    max_preserve_frac: float = 0.70,
    lam: float = 5e-2,
    steps: int = 35,
    lr: float = 0.25,
    kl_weight: float = 0.1,
    clamp_ratio: float = 0.75,
    margin_weight: float = 0.0,
    bidirectional: bool = False,
    batch_size: Optional[int] = None,
    cumulative_nullspace: bool = True,
    base_gguf: Optional[str] = None,
    dtype: str = "fp32",
    device: Optional[str] = None,
    seed: int = 20261202,
    verify_cold_reload: bool = True,
    include_placebo: bool = True,
    export_target_vectors: bool = False,
    diagnose_fit_feasibility: bool = False,
    target_module: str = "mlp.down_proj",
) -> dict:
    """Compile single- or multi-token factual associations into mid-early SwiGLU down_proj layers
    using exact null-space projection (P_null), optional sequential batches with cumulative P_null,
    cold-reload SafeTensors verification, and matched-norm placebo control.

    Spec JSON schema:
      {
        "facts": [{"id": "f0", "rel": "capital", "subj": "Zorvathia", "ans": " New Zealand"}, ...],
        "templates": {"capital": {"fit": [...], "unseen": [...]}, ...},
        "preservation_corpus": ["...", ...],
        "unknown_entities": [{"rel": "capital", "subj": "Quorvia"}, ...],
        "same_rel_preserve": [["The capital of France is", " Paris"], ...],
        "general_preserve": [["The Earth orbits around the", " Sun"], ...],
        "two_hop_probes": [["...", "..."], ...],   // optional
        "heldout_prose": ["...", ...]              // optional perplexity check
      }
    """
    import gc
    import json
    import math
    from pathlib import Path
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_p = Path(out_dir)
    if out_p.exists():
        raise FileExistsError(f"compile_knowledge_hf: {out_p} already exists; outputs are never overwritten")

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    raw_facts = spec["facts"]
    templates = dict(spec["templates"])
    inverse_templates = spec.get("inverse_templates") or {}
    c0_corpus = spec.get("preservation_corpus") or []
    unknown_entities = spec.get("unknown_entities") or []
    same_rel_preserve = spec.get("same_rel_preserve") or []
    general_preserve = spec.get("general_preserve") or []
    two_hop_probes = spec.get("two_hop_probes") or []
    heldout_prose = spec.get("heldout_prose") or []

    # Build inverse fact descriptors whenever inverse_templates are provided
    inv_facts: list[dict] = []
    for rel, inv_t in inverse_templates.items():
        templates[f"{rel}__inv"] = {
            "fit": [t.replace("{obj}", "{subj}") for t in inv_t.get("fit", [])],
            "unseen": [t.replace("{obj}", "{subj}") for t in inv_t.get("unseen", [])],
        }
    for f in raw_facts:
        if f["rel"] in inverse_templates:
            obj_clean = f["ans"].strip()
            inv_ans = f" {f['subj'].strip()}"
            inv_facts.append({"id": f"{f['id']}__inv", "rel": f"{f['rel']}__inv", "subj": obj_clean, "ans": inv_ans})

    facts = list(raw_facts) + (inv_facts if bidirectional else [])

    torch.manual_seed(seed)
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    load_dtype = torch.bfloat16 if dtype in ("bf16", "bfloat16") else torch.float32
    resolved = _resolve_local_model_path(model_path)
    from engine.repair_patch import model_id
    base_sha256 = model_id(resolved)

    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(resolved, dtype=load_dtype, local_files_only=True).to(dev)
    model.eval()

    edit_layers = list(layers) if layers else [4, 5, 6, 7, 8]
    target_layer = edit_layers[-1]

    fact_ans_ids: dict[str, list[int]] = {}
    injected_seqs: list[tuple[int, ...]] = []
    for f in list(raw_facts) + inv_facts:
        toks = tokenizer(f["ans"], add_special_tokens=False).input_ids
        if not toks:
            raise ValueError(f"compile_knowledge: empty tokenization for answer {f['ans']!r}")
        fact_ans_ids[f["id"]] = toks
        if f in facts:
            injected_seqs.append(tuple(toks))
    max_ans_len = max((len(s) for s in injected_seqs), default=1)

    @torch.no_grad()
    def _predict_first(m, prompt: str):
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        logits = m(ids).logits[0, -1].float()
        return int(logits.argmax().item()), logits

    @torch.no_grad()
    def _greedy_tokens(m, prompt: str, n_tokens: int) -> tuple[list[int], torch.Tensor]:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        out = m(ids, use_cache=False)
        first_logits = out.logits[0, -1].float()
        nxt = int(first_logits.argmax().item())
        gen = [nxt]
        cur = ids
        for _ in range(n_tokens - 1):
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
            out = m(cur, use_cache=False)
            nxt = int(out.logits[0, -1].argmax().item())
            gen.append(nxt)
        return gen, first_logits

    @torch.no_grad()
    def _eval_ppl(m) -> Optional[float]:
        if not heldout_prose:
            return None
        total_nll, total_toks = 0.0, 0
        for text in heldout_prose:
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            out = m(ids, labels=ids)
            n = ids.shape[1] - 1
            total_nll += float(out.loss.item()) * n
            total_toks += n
        return math.exp(total_nll / max(total_toks, 1))

    @torch.no_grad()
    def _eval_facts_subset(m, subset: list[dict]) -> dict:
        d_hits, d_tot, u_hits, u_tot, u_ranks = 0, 0, 0, 0, []
        for f in subset:
            ans_ids = fact_ans_ids[f["id"]]
            for tmpl in templates[f["rel"]]["fit"]:
                gen, _ = _greedy_tokens(m, tmpl.format(subj=f["subj"]), len(ans_ids))
                d_hits += int(gen == ans_ids)
                d_tot += 1
            for tmpl in templates[f["rel"]].get("unseen", []):
                gen, first_logits = _greedy_tokens(m, tmpl.format(subj=f["subj"]), len(ans_ids))
                u_hits += int(gen == ans_ids)
                u_tot += 1
                u_ranks.append(int((first_logits > first_logits[ans_ids[0]]).sum().item()) + 1)
        return {
            "direct_hits": d_hits,
            "direct_total": d_tot,
            "direct_acc": d_hits / max(d_tot, 1),
            "unseen_hits": u_hits,
            "unseen_total": u_tot,
            "unseen_acc": u_hits / max(u_tot, 1),
            "unseen_median_rank": float(sorted(u_ranks)[len(u_ranks) // 2]) if u_ranks else None,
        }

    @torch.no_grad()
    def _evaluate(m) -> dict:
        res = _eval_facts_subset(m, raw_facts)
        if inv_facts:
            inv_eval = _eval_facts_subset(m, inv_facts)
            res["inverse_direct_hits"] = inv_eval["direct_hits"]
            res["inverse_direct_total"] = inv_eval["direct_total"]
            res["inverse_direct_acc"] = inv_eval["direct_acc"]
            res["inverse_unseen_hits"] = inv_eval["unseen_hits"]
            res["inverse_unseen_total"] = inv_eval["unseen_total"]
            res["inverse_unseen_acc"] = inv_eval["unseen_acc"]
            res["inverse_unseen_median_rank"] = inv_eval["unseen_median_rank"]

        unk_false, unk_tot = 0, 0
        for u in unknown_entities:
            cand_tmpls = templates[u["rel"]]["fit"][:1] + templates[u["rel"]].get("unseen", [])[:1]
            for tmpl in cand_tmpls:
                gen, _ = _greedy_tokens(m, tmpl.format(subj=u["subj"]), max_ans_len)
                hit = any(tuple(gen[: len(seq)]) == seq for seq in injected_seqs)
                unk_false += int(hit)
                unk_tot += 1

        sr_hits = []
        for p, a in same_rel_preserve:
            a_ids = tokenizer(a, add_special_tokens=False).input_ids
            gen, _ = _greedy_tokens(m, p, len(a_ids))
            sr_hits.append(int(gen == a_ids))

        gen_hits = []
        for p, a in general_preserve:
            a_ids = tokenizer(a, add_special_tokens=False).input_ids
            gen, _ = _greedy_tokens(m, p, len(a_ids))
            gen_hits.append(int(gen == a_ids))

        th_hits, th_ranks = 0, []
        for p, a in two_hop_probes:
            a_ids = tokenizer(a, add_special_tokens=False).input_ids
            gen, first_logits = _greedy_tokens(m, p, len(a_ids))
            th_hits += int(gen == a_ids)
            th_ranks.append(int((first_logits > first_logits[a_ids[0]]).sum().item()) + 1)

        res.update({
            "unknown_false_hits": unk_false,
            "unknown_total": unk_tot,
            "unknown_false_rate": unk_false / max(unk_tot, 1),
            "same_rel_hits": sr_hits,
            "general_hits": gen_hits,
            "two_hop_hits": th_hits,
            "two_hop_total": len(two_hop_probes),
            "two_hop_median_rank": float(sorted(th_ranks)[len(th_ranks) // 2]) if th_ranks else None,
            "heldout_perplexity": _eval_ppl(m),
        })
        return res

    def _pres_ratio(base_h, new_h):
        ok = [i for i, v in enumerate(base_h) if v == 1]
        if not ok:
            return 1.0, 0, 0
        kept = sum(new_h[i] for i in ok)
        return kept / len(ok), kept, len(ok)

    model_layers = _layers_of(model)
    target_mods = {}
    target_subpaths: dict[int, str] = {}
    for l in edit_layers:
        sub_mod, sub_path = resolve_target_module(model_layers[l], target_module)
        target_mods[l] = sub_mod
        target_subpaths[l] = sub_path
    base_weights = {l: target_mods[l].weight.detach().clone() for l in edit_layers}
    base_res = _evaluate(model)

    # 1. Build initial P_null per layer via thin SVD on preservation corpus
    samples = {l: [] for l in edit_layers}
    p_samples = {l: [] for l in edit_layers}
    hooks = []
    for l in edit_layers:
        d_in_l = int(target_mods[l].weight.shape[1])

        def _mk(layer_idx, d_in_layer):
            def _hk(_mod, args):
                x = args[0].detach().cpu().reshape(-1, d_in_layer)
                samples[layer_idx].append(x)
                if len(p_samples[layer_idx]) < 20:
                    p_samples[layer_idx].append(x[-1])
            return _hk
        hooks.append(target_mods[l].register_forward_pre_hook(_mk(l, d_in_l)))
    try:
        with torch.no_grad():
            for text in c0_corpus:
                ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
                model(ids)
    finally:
        for h in hooks:
            h.remove()

    def _rebuild_projectors():
        projs = {}
        for l in edit_layers:
            if samples[l]:
                X = torch.cat(samples[l], dim=0).to(dev)
                projs[l] = build_nullspace_projector_from_samples(
                    X, variance_keep=variance_keep, max_preserve_frac=max_preserve_frac
                )
            else:
                projs[l] = None
        return projs

    projectors = _rebuild_projectors()
    P_map = {l: (torch.stack(p_samples[l], dim=1).to(dev) if p_samples[l] else None) for l in edit_layers}

    # 2 & 3. Compile facts in 1 or more sequential batches (with optional cumulative P_null)
    for p in model.parameters():
        p.requires_grad_(False)
    d_model = _hidden_size_of(model)
    bs = batch_size if (batch_size is not None and batch_size > 0) else max(len(facts), 1)
    fact_batches = [facts[i : i + bs] for i in range(0, len(facts), bs)]
    if export_target_vectors and len(fact_batches) != 1:
        raise ValueError("target-vector diagnostic supports exactly one batch")
    target_vectors = {}

    applied_dWs = {l: torch.zeros_like(base_weights[l]) for l in edit_layers}
    delta_tensors: dict[str, torch.Tensor] = {}
    delta_batches_meta: list[dict] = []
    diags: dict[str, dict] = {}
    feasibility = {}
    batch_history: list[dict] = []

    for b_idx, batch_facts in enumerate(fact_batches):
        deltas = {}
        for f in batch_facts:
            ans_ids = fact_ans_ids[f["id"]]
            ans_t = torch.tensor(ans_ids, dtype=torch.long, device=dev)
            prompts = [t.format(subj=f["subj"]) for t in templates[f["rel"]]["fit"]]
            batches = []
            for p in prompts:
                p_ids = tokenizer(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
                pos = _find_subject_last_token_idx(tokenizer, p, f["subj"])
                full_ids = torch.cat([p_ids, ans_t.unsqueeze(0)], dim=1)
                batches.append((p_ids, full_ids, pos, p_ids.shape[1]))

            kl_prompt = f"{f['subj']} is a"
            kl_ids = tokenizer(kl_prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            kl_pos = _find_subject_last_token_idx(tokenizer, kl_prompt, f["subj"])

            base_norms = []
            with torch.no_grad():
                for p_ids, _full, pos, _plen in batches:
                    def _grab(_m, _i, out):
                        h = out[0] if isinstance(out, tuple) else out
                        base_norms.append(h[0, pos].float().norm().item())
                    hk = model_layers[target_layer].register_forward_hook(_grab)
                    model(p_ids)
                    hk.remove()
                base_kl_logp = F.log_softmax(model(kl_ids).logits[0, -1].float(), dim=-1)

            max_norm = clamp_ratio * (sum(base_norms) / len(base_norms))
            delta = torch.zeros(d_model, dtype=torch.float32, device=dev, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=lr)
            for _ in range(steps):
                opt.zero_grad()
                loss = 0.0
                for _p_ids, full_ids, pos, plen in batches:
                    def _add(_m, _i, out):
                        if isinstance(out, tuple):
                            h = out[0].clone()
                            h[0, pos] = h[0, pos] + delta.to(h.dtype)
                            return (h,) + out[1:]
                        h = out.clone()
                        h[0, pos] = h[0, pos] + delta.to(h.dtype)
                        return h
                    hk = model_layers[target_layer].register_forward_hook(_add)
                    logits = model(full_ids).logits[0, plen - 1 : plen - 1 + len(ans_ids)].float()
                    hk.remove()
                    ce = F.cross_entropy(logits, ans_t)
                    if margin_weight > 0.0:
                        tgt_z = logits.gather(1, ans_t.unsqueeze(1)).squeeze(1)
                        masked = logits.clone()
                        masked.scatter_(1, ans_t.unsqueeze(1), float("-inf"))
                        rival_z = masked.max(dim=1).values
                        margin_loss = F.relu(2.0 - (tgt_z - rival_z)).mean()
                        ce = ce + margin_weight * margin_loss
                    loss = loss + ce / len(batches)
                def _add_kl(_m, _i, out):
                    if isinstance(out, tuple):
                        h = out[0].clone()
                        h[0, kl_pos] = h[0, kl_pos] + delta.to(h.dtype)
                        return (h,) + out[1:]
                    h = out.clone()
                    h[0, kl_pos] = h[0, kl_pos] + delta.to(h.dtype)
                    return h
                hk = model_layers[target_layer].register_forward_hook(_add_kl)
                kl_logits = model(kl_ids).logits[0, -1].float()
                hk.remove()
                kl_loss = F.kl_div(F.log_softmax(kl_logits, dim=-1), base_kl_logp.exp(), reduction="sum")
                (loss + kl_weight * kl_loss).backward()
                opt.step()
                with torch.no_grad():
                    nrm = delta.norm().item()
                    if nrm > max_norm:
                        delta.mul_(max_norm / nrm)
            deltas[f["id"]] = delta.detach().clone()
            if export_target_vectors:
                target_vectors[f["id"]] = delta.detach().cpu().float().contiguous()

        items = []
        for f in batch_facts:
            for tmpl in templates[f["rel"]]["fit"]:
                p = tmpl.format(subj=f["subj"])
                ids = tokenizer(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
                pos = _find_subject_last_token_idx(tokenizer, p, f["subj"])
                items.append((f["id"], ids, pos))

        h_target = []
        batch_keys_per_layer: dict[int, torch.Tensor] = {}
        with torch.no_grad():
            for fid, ids, pos in items:
                cap = []
                def _grab(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cap.append(h[0, pos].detach().double())
                hk = model_layers[target_layer].register_forward_hook(_grab)
                model(ids)
                hk.remove()
                h_target.append(cap[0] + deltas[fid].double())

            for idx_l, l in enumerate(edit_layers):
                rem = len(edit_layers) - idx_l
                K_cols, R_cols = [], []
                for item_i, (fid, ids, pos) in enumerate(items):
                    k_cap, h_cap = [], []
                    hk_k = target_mods[l].register_forward_pre_hook(
                        lambda _m, a, _c=k_cap: _c.append(a[0][0, pos].detach().double())
                    )
                    hk_h = model_layers[target_layer].register_forward_hook(
                        lambda _m, _i, o, _c=h_cap: _c.append((o[0] if isinstance(o, tuple) else o)[0, pos].detach().double())
                    )
                    model(ids)
                    hk_k.remove()
                    hk_h.remove()
                    K_cols.append(k_cap[0])
                    R_cols.append((h_target[item_i] - h_cap[0]) / rem)
                K = torch.stack(K_cols, dim=1)
                R = torch.stack(R_cols, dim=1)
                batch_keys_per_layer[l] = K.detach().cpu()
                W = target_mods[l].weight
                if diagnose_fit_feasibility:
                    from engine.knowledge_feasibility import fit_feasibility
                    weight_norm = float(W.detach().double().norm())
                    relative_caps = (0.01, 0.05)
                    diagnostic = fit_feasibility(
                        K, R, projectors[l], norm_caps=[weight_norm*c for c in relative_caps])
                    diagnostic["source_weight_norm"] = weight_norm
                    for entry, fraction in zip(diagnostic["norm_budget_curve"], relative_caps):
                        entry["relative_weight_cap"] = fraction
                    diagnostic["columns"] = [{"fact_id": fid, "item_index": i, "position": int(pos)}
                                             for i, (fid, _, pos) in enumerate(items)]
                    feasibility[f"b{b_idx}.l{l}"] = diagnostic
                dW, R_f32, X_f32 = write_nullspace_factors(W, K, R, projector=projectors[l], lam=lam)
                delta_tensors[f"b{b_idx}.l{l}.R"] = R_f32
                delta_tensors[f"b{b_idx}.l{l}.X"] = X_f32
                diags[str(l)] = fit_diagnostics(W, dW, K, R, P=P_map[l])
                if diagnose_fit_feasibility:
                    feasibility[f"b{b_idx}.l{l}"]["written_relative_residual"] = diags[str(l)]["fit_resid"]
                W.add_(dW)
                applied_dWs[l].add_(dW)
        delta_batches_meta.append({
            "batch_id": f"b{b_idx}",
            "fact_ids": [f["id"] for f in batch_facts],
            "rank": len(items),
        })

        if len(fact_batches) > 1:
            seen_facts = [f for bf in fact_batches[: b_idx + 1] for f in bf]
            b1_eval = _eval_facts_subset(model, fact_batches[0])
            cum_eval = _eval_facts_subset(model, seen_facts)
            batch_history.append({
                "batch": b_idx + 1,
                "facts_written": len(seen_facts),
                "batch1_unseen_acc": b1_eval["unseen_acc"],
                "cum_direct_acc": cum_eval["direct_acc"],
                "cum_unseen_acc": cum_eval["unseen_acc"],
                "heldout_perplexity": _eval_ppl(model),
            })
            if cumulative_nullspace and (b_idx + 1) < len(fact_batches):
                for l in edit_layers:
                    samples[l].append(batch_keys_per_layer[l].T.to(dtype=torch.float32))
                projectors = _rebuild_projectors()

    # 4. Persist compact signed low-rank knowledge deltas + edited model to out_p
    if model_id(resolved) != base_sha256:
        raise RuntimeError("knowledge compiler source checkpoint changed")
    import hashlib
    from safetensors.torch import save_file as _save_safetensors

    out_p.mkdir(parents=True, exist_ok=False)
    deltas_sf_p = out_p / "knowledge_deltas.safetensors"
    _save_safetensors(delta_tensors, str(deltas_sf_p))
    if export_target_vectors:
        _save_safetensors(target_vectors, str(out_p / "diagnostic_target_vectors.safetensors"),
                          metadata={"target_layer": str(target_layer), "source_sha256": base_sha256,
                                    "purpose": "oracle subject-position diagnostic; not native inference"})
    deltas_sha = hashlib.sha256(deltas_sf_p.read_bytes()).hexdigest()
    tensor_prefix = "model.language_model.layers" if hasattr(model.model, "language_model") else "model.layers"
    deltas_manifest = {
        "version": "1.1" if target_module != "mlp.down_proj" else "1.0",
        "base_model": str(model_path),
        "base_sha256": base_sha256,
        "tensor_prefix": tensor_prefix,
        "target_module": target_module,
        "target_subpaths": {str(l): target_subpaths[l] for l in edit_layers},
        "layers": edit_layers,
        "deltas_file": deltas_sf_p.name,
        "deltas_sha256": deltas_sha,
        "batches": delta_batches_meta,
    }
    deltas_manifest_p = out_p / "knowledge_deltas.json"
    deltas_manifest_p.write_text(json.dumps(deltas_manifest, indent=2), encoding="utf-8")

    model_out = out_p / "model"
    probe_prompt = templates[facts[0]["rel"]].get("unseen", templates[facts[0]["rel"]]["fit"])[0].format(subj=facts[0]["subj"])
    _, ref_logits = _predict_first(model, probe_prompt)
    ref_logits = ref_logits.cpu()

    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.save_pretrained(model_out, safe_serialization=True)
    tokenizer.save_pretrained(model_out)

    cold_max_diff = None
    if verify_cold_reload:
        cold_model = AutoModelForCausalLM.from_pretrained(model_out, dtype=load_dtype, local_files_only=True).to(dev)
        cold_model.eval()
        eval_res = _evaluate(cold_model)
        _, cold_logits = _predict_first(cold_model, probe_prompt)
        cold_max_diff = float((ref_logits - cold_logits.cpu()).abs().max().item())
        del cold_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        model.to(dev)
        eval_res = _evaluate(model)

    # 5. Optional Q6_K GGUF export (compiled + placebo)
    gguf_export = None
    placebo_dWs: dict[int, torch.Tensor] = {}
    if include_placebo:
        for l in edit_layers:
            placebo_dWs[l] = matched_norm_placebo(applied_dWs[l], projector=projectors[l], seed=seed + l)

    if base_gguf:
        merged_dst = out_p / "merged-Q6_K.gguf"
        deltas_by_name = {gguf_tensor_name_for_target(l, target_module): dw for l, dw in applied_dWs.items()}
        compiled_merge = merge_deltas_gguf(base_gguf, deltas_by_name, merged_dst)
        gguf_export = {
            "base_gguf": str(base_gguf),
            "merged_gguf": str(merged_dst),
            "target_module": target_module,
            "compiled_layers": compiled_merge,
        }
        if include_placebo:
            pl_dst = out_p / "placebo_merged-Q6_K.gguf"
            pl_by_name = {gguf_tensor_name_for_target(l, target_module): dw for l, dw in placebo_dWs.items()}
            pl_merge = merge_deltas_gguf(base_gguf, pl_by_name, pl_dst)
            gguf_export["placebo_merged_gguf"] = str(pl_dst)
            gguf_export["placebo_layers"] = pl_merge

    # 6. Matched-norm placebo control
    placebo_res = None
    if include_placebo:
        model.to(dev)
        with torch.no_grad():
            for l, w0 in base_weights.items():
                target_mods[l].weight.copy_(w0)
                target_mods[l].weight.add_(placebo_dWs[l].to(dev))
        placebo_res = _evaluate(model)

    sr_r, sr_k, sr_n = _pres_ratio(base_res["same_rel_hits"], eval_res["same_rel_hits"])
    gn_r, gn_k, gn_n = _pres_ratio(base_res["general_hits"], eval_res["general_hits"])
    ppl_rel_drift = None
    if base_res["heldout_perplexity"] and eval_res["heldout_perplexity"]:
        ppl_rel_drift = (eval_res["heldout_perplexity"] / base_res["heldout_perplexity"]) - 1.0

    gates = {
        "direct_ge_85": eval_res["direct_acc"] >= 0.85,
        "unseen_ge_75": (eval_res["unseen_acc"] >= 0.75) if eval_res["unseen_total"] > 0 else True,
        "unknown_false_le_15": (eval_res["unknown_false_rate"] <= 0.15) if eval_res["unknown_total"] > 0 else True,
        "same_rel_pres_ge_90": sr_r >= 0.90,
        "general_pres_ge_90": gn_r >= 0.90,
        "cold_reload_exact": (cold_max_diff < 1e-4) if cold_max_diff is not None else True,
    }
    if ppl_rel_drift is not None:
        gates["perplexity_drift_le_5pct"] = ppl_rel_drift <= 0.05
    if bidirectional and inv_facts and eval_res.get("inverse_unseen_total", 0) > 0:
        gates["inverse_unseen_ge_75"] = eval_res["inverse_unseen_acc"] >= 0.75
    if batch_history and batch_history[0]["batch1_unseen_acc"] > 0:
        b1_ret = batch_history[-1]["batch1_unseen_acc"] / batch_history[0]["batch1_unseen_acc"]
        gates["batch1_retention_ge_85pct"] = b1_ret >= 0.85
    if placebo_res is not None and eval_res["unseen_total"] > 0:
        gates["unseen_margin_ge_50pp"] = (eval_res["unseen_acc"] - max(base_res["unseen_acc"], placebo_res["unseen_acc"])) >= 0.50

    report = {
        "operation": "compile_knowledge",
        "model": str(model_path),
        "out_model": str(model_out),
        "layers": edit_layers,
        "target_module": target_module,
        "target_subpaths": {str(l): target_subpaths[l] for l in edit_layers},
        "dtype": dtype,
        "n_facts": len(facts),
        "batch_size": bs,
        "n_batches": len(fact_batches),
        "cumulative_nullspace": cumulative_nullspace,
        "max_answer_tokens": max_ans_len,
        "base": base_res,
        "compiled": eval_res,
        "placebo": placebo_res,
        "batch_history": batch_history,
        "same_rel_preserved": f"{sr_k}/{sr_n}",
        "general_preserved": f"{gn_k}/{gn_n}",
        "perplexity_rel_drift": ppl_rel_drift,
        "cold_reload_max_logit_diff": cold_max_diff,
        "delta_bundle": {
            "manifest": str(deltas_manifest_p),
            "safetensors": str(deltas_sf_p),
            "bytes": deltas_sf_p.stat().st_size,
            "sha256": deltas_sha,
            "batches": len(delta_batches_meta),
        },
        "gguf_export": gguf_export,
        "diagnostics": diags,
        "gates": gates,
        "verdict": "SUPPORTED" if all(gates.values()) else "NOT_SUPPORTED",
        "written_to_disk": True,
    }
    if diagnose_fit_feasibility:
        report["fit_feasibility"] = feasibility
    (out_p / "compile_knowledge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _tensor_sha256(t: torch.Tensor) -> str:
    import hashlib
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _apply_knowledge_delta_signed(
    model_dir: str | os.PathLike[str],
    delta_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    sign: float,
    batch_ids: Optional[list[str]] = None,
    operation: str = "uncompile_knowledge",
) -> dict:
    """Apply (+1.0) or subtract (-1.0) compact low-rank knowledge deltas on a SafeTensors HF directory.

    Fail-closed: verifies deltas_sha256 before touching disk, never overwrites inputs or existing out_dir,
    and works on both single-file and sharded SafeTensors checkpoints.
    """
    import hashlib
    import json
    import shutil
    import tempfile
    from pathlib import Path
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    src_p = Path(_resolve_local_model_path(model_dir)).resolve()
    ddir = Path(delta_dir).resolve()
    out_p = Path(out_dir).resolve()
    if out_p.exists():
        raise FileExistsError(f"{operation}: {out_p} already exists; outputs are never overwritten")
    delta_root = ddir if ddir.is_dir() else ddir.parent
    if any(out_p == p or p in out_p.parents for p in (src_p, delta_root)):
        raise ValueError(f"{operation}: out_dir must be outside inputs")

    manifest_p = ddir / "knowledge_deltas.json" if ddir.is_dir() else ddir
    if not manifest_p.is_file():
        raise FileNotFoundError(f"{operation}: missing {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    delta_file = manifest["deltas_file"]
    if not isinstance(delta_file, str) or Path(delta_file).name != delta_file or delta_file in ("", ".", ".."):
        raise ValueError(f"{operation}: invalid deltas_file name")
    sf_p = manifest_p.parent / delta_file
    if sf_p.resolve().parent != manifest_p.parent.resolve():
        raise ValueError(f"{operation}: delta file outside bundle")
    if not sf_p.is_file():
        raise FileNotFoundError(f"{operation}: missing {sf_p}")
    actual_sha = hashlib.sha256(sf_p.read_bytes()).hexdigest()
    if actual_sha != manifest.get("deltas_sha256"):
        raise ValueError(
            f"{operation}: deltas_sha256 mismatch (expected {manifest.get('deltas_sha256')}, got {actual_sha})"
        )

    batches = manifest.get("batches", [])
    batch_keys = [b["batch_id"] for b in batches]
    if any(not isinstance(bid, str) or not bid for bid in batch_keys) or len(set(batch_keys)) != len(batch_keys):
        raise ValueError(f"{operation}: invalid or duplicate manifest batch IDs")
    avail_batches = {b["batch_id"]: b for b in batches}
    selected = list(avail_batches.keys()) if batch_ids is None else list(batch_ids)
    if not selected:
        raise ValueError(f"{operation}: no batches selected")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{operation}: duplicate selected batch IDs")
    unknown = [bid for bid in selected if bid not in avail_batches]
    if unknown:
        raise ValueError(f"{operation}: unknown batch_ids {unknown}; available={list(avail_batches)}")

    layers = manifest["layers"]
    if not isinstance(layers, list) or not layers or any(type(l) is not int or l < 0 for l in layers) or len(set(layers)) != len(layers):
        raise ValueError(f"{operation}: invalid or duplicate layers")
    prefix = manifest.get("tensor_prefix", "model.layers")
    if prefix not in ("model.layers", "model.language_model.layers"):
        raise ValueError(f"{operation}: unsupported tensor prefix")
    delta_tensors = load_file(str(sf_p))
    if hashlib.sha256(sf_p.read_bytes()).hexdigest() != actual_sha:
        raise ValueError(f"{operation}: delta file changed during load")

    # Reconstruct combined per-layer signed delta in float64
    subpaths = manifest.get("target_subpaths") or {}
    target_names: dict[str, torch.Tensor] = {}
    for l in layers:
        subpath = str(subpaths.get(str(l), "mlp.down_proj")).strip()
        if not subpath or "/" in subpath or "\\" in subpath or ".." in subpath:
            raise ValueError(f"{operation}: invalid target subpath {subpath!r} for layer {l}")
        tname = f"{prefix}.{l}.{subpath}.weight"
        acc = None
        for bid in selected:
            R = delta_tensors[f"{bid}.l{l}.R"]
            X = delta_tensors[f"{bid}.l{l}.X"]
            rank = avail_batches[bid]["rank"]
            if (type(rank) is not int or rank < 1 or R.ndim != 2 or X.ndim != 2
                    or R.shape[1] != rank or X.shape[0] != rank
                    or not R.is_floating_point() or not X.is_floating_point()
                    or not torch.isfinite(R).all() or not torch.isfinite(X).all()):
                raise ValueError(f"{operation}: invalid low-rank factors for {bid} layer {l}")
            dW = R.double() @ X.double()
            if acc is not None and acc.shape != dW.shape:
                raise ValueError(f"{operation}: inconsistent delta shapes for layer {l}")
            acc = dW if acc is None else (acc + dW)
        if not torch.isfinite(acc).all():
            raise ValueError(f"{operation}: nonfinite combined delta for layer {l}")
        target_names[tname] = sign * acc

    # Locate which SafeTensors shard(s) hold target_names
    index_p = src_p / "model.safetensors.index.json"
    single_p = src_p / "model.safetensors"
    if index_p.is_file():
        idx_doc = json.loads(index_p.read_text(encoding="utf-8"))
        wmap = idx_doc["weight_map"]
        shards_to_edit: dict[str, list[str]] = {}
        for tname in target_names:
            if tname not in wmap:
                raise KeyError(f"{operation}: tensor {tname} not found in {index_p}")
            shards_to_edit.setdefault(wmap[tname], []).append(tname)
    elif single_p.is_file():
        shards_to_edit = {"model.safetensors": list(target_names.keys())}
    else:
        raise FileNotFoundError(f"{operation}: no model.safetensors or index found in {src_p}")

    for shard_name in shards_to_edit:
        # HF snapshot files are often symlinks to the local blob cache.
        # Only the lexical basename is used to write the fresh candidate.
        if Path(shard_name).name != shard_name or shard_name in ("", ".", ".."):
            raise ValueError(f"{operation}: invalid shard path")

    layer_stats: dict[str, dict] = {}
    # Stage in a sibling temporary directory; a failed tensor check must not
    # leave a partially written candidate at the requested destination.
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".knowledge-delta-", dir=out_p.parent) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        for item in src_p.iterdir():
            if item.is_file() and item.name not in shards_to_edit:
                shutil.copy2(item, stage / item.name)
        for shard_name, tnames in shards_to_edit.items():
            tensors = load_file(str(src_p / shard_name))
            for tname in tnames:
                if tname not in tensors:
                    raise KeyError(f"{operation}: tensor {tname} missing from shard {shard_name}")
                W = tensors[tname]
                dW = target_names[tname]
                if tuple(W.shape) != tuple(dW.shape):
                    raise ValueError(f"{operation}: shape mismatch on {tname}: W={tuple(W.shape)}, dW={tuple(dW.shape)}")
                if not W.is_floating_point() or not torch.isfinite(W).all():
                    raise ValueError(f"{operation}: invalid source weights for {tname}")
                pre_sha = _tensor_sha256(W)
                W_new = (W.double() + dW).to(dtype=W.dtype).contiguous()
                if not torch.isfinite(W_new).all():
                    raise ValueError(f"{operation}: nonfinite edited weights for {tname}")
                post_sha = _tensor_sha256(W_new)
                tensors[tname] = W_new
                layer_stats[tname] = {
                    "delta_frobenius": float(dW.norm().item()),
                    "pre_sha256": pre_sha,
                    "post_sha256": post_sha,
                }
            with safe_open(str(src_p / shard_name), framework="pt", device="cpu") as source_shard:
                metadata = source_shard.metadata()
            save_file(tensors, str(stage / shard_name), metadata=metadata)

        report = {
            "operation": operation,
            "sign": sign,
            "model_in": str(src_p),
            "delta_manifest": str(manifest_p),
            "out_model": str(out_p),
            "selected_batches": selected,
            "fact_ids": [fid for bid in selected for fid in avail_batches[bid].get("fact_ids", [])],
            "layers_modified": len(layer_stats),
            "layer_stats": layer_stats,
            "deltas_sha256": actual_sha,
            "written_to_disk": True,
        }
        (stage / f"{operation}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if out_p.exists():
            raise FileExistsError(f"{operation}: {out_p} already exists")
        stage.rename(out_p)
    return report


def apply_knowledge_delta(
    model_dir: str | os.PathLike[str],
    delta_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    batch_ids: Optional[list[str]] = None,
) -> dict:
    """Apply compact signed low-rank knowledge delta batch(es) to a SafeTensors model directory."""
    return _apply_knowledge_delta_signed(
        model_dir, delta_dir, out_dir, sign=+1.0, batch_ids=batch_ids, operation="apply_knowledge_delta"
    )


def uncompile_knowledge(
    model_dir: str | os.PathLike[str],
    delta_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    batch_ids: Optional[list[str]] = None,
) -> dict:
    """Subtract compact signed low-rank knowledge delta batch(es) to revert compiled knowledge."""
    return _apply_knowledge_delta_signed(
        model_dir, delta_dir, out_dir, sign=-1.0, batch_ids=batch_ids, operation="uncompile_knowledge"
    )
