"""fit_tensor_closed_form: ajuste cerrado de una rebanada de tensor.

La op que faltaba para expresar wspx-anime en WSP-Lang: dada una
matriz de pesos W0 (rebanada de un tensor convolucional aplanada
como (out, in*kh*kw)), parches de activacion de entrada X (N, d) y
activaciones objetivo Y (N, out) capturadas de un maestro pareado,
resuelve sin gradiente

    min_W ||X W^T - Y||^2 + lambda * ||W - W0||^2

regularizado hacia la base (ridge hacia W0, no hacia cero), con
placebo de misma norma Frobenius obligatorio y manifiesto con
hashes. Nunca escribe sobre el modelo de entrada: artefacto nuevo
al lado, como el resto de ops de escritura de WSP-Lang.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def fit_closed_form(w0: np.ndarray, x: np.ndarray, y: np.ndarray,
                    lam: float) -> tuple[np.ndarray, dict]:
    """Ridge cerrado hacia la base. w0:(out,d) x:(N,d) y:(N,out)."""
    w0 = np.asarray(w0, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if w0.ndim != 2 or x.ndim != 2 or y.ndim != 2:
        raise ValueError("w0, x, y deben ser 2D")
    if x.shape[1] != w0.shape[1] or y.shape[1] != w0.shape[0] \
            or x.shape[0] != y.shape[0]:
        raise ValueError(f"formas incompatibles w0{w0.shape} x{x.shape} y{y.shape}")
    if lam <= 0:
        raise ValueError("lambda debe ser > 0")
    d = w0.shape[1]
    gram = x.T @ x + lam * np.eye(d)
    rhs = x.T @ y + lam * w0.T          # (d, out)
    w = np.linalg.solve(gram, rhs).T    # (out, d)
    delta = w - w0
    info = {
        "lambda": float(lam),
        "n_patches": int(x.shape[0]),
        "delta_frobenius": float(np.linalg.norm(delta)),
        "base_frobenius": float(np.linalg.norm(w0)),
        "residual_before": float(np.mean((x @ w0.T - y) ** 2)),
        "residual_after": float(np.mean((x @ w.T - y) ** 2)),
        "sha256_before": _sha256(w0.astype(np.float32)),
        "sha256_after": _sha256(w.astype(np.float32)),
    }
    return w.astype(np.float32), info


def placebo_same_norm(w0: np.ndarray, delta_norm: float,
                      seed: int = 42) -> np.ndarray:
    """Delta aleatorio con la misma norma Frobenius que el real."""
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(w0.shape)
    d *= delta_norm / (np.linalg.norm(d) + 1e-12)
    return (w0.astype(np.float64) + d).astype(np.float32)


def constant_same_norm(w0: np.ndarray, delta_norm: float) -> np.ndarray:
    d = np.full(w0.shape, delta_norm / np.sqrt(w0.size))
    return (w0.astype(np.float64) + d).astype(np.float32)


def run_fit_tensor_closed_form(model, tensors, activations, out,
                               lam: float = 1.0, placebo_seed: int = 42,
                               slice_name: str = "all") -> dict:
    """Nivel fichero: safetensors + npz de parches/objetivos por tensor.

    activations: .npz con claves '<tensor>::x' (N,d) y '<tensor>::y'
    (N,out). Escribe out/ con model.safetensors editado,
    placebo.safetensors de misma norma y manifest.json con hashes.
    Solo cambian los tensores declarados; el resto byte-identico.
    """
    from safetensors.numpy import load_file, save_file

    weights = load_file(str(model))
    acts = np.load(str(activations))
    names = [t.strip() for t in str(tensors).split(",") if t.strip()]
    # Copias reales: safetensors corrompe tensores que comparten
    # memoria entre los dos artefactos (verificado en tests).
    edited = {k: np.array(v, copy=True) for k, v in weights.items()}
    placebo = {k: np.array(v, copy=True) for k, v in weights.items()}
    per_tensor = {}
    for name in names:
        if name not in weights:
            raise KeyError(f"tensor no encontrado: {name}")
        w0 = weights[name]
        flat = w0.reshape(w0.shape[0], -1)
        x, y = acts[f"{name}::x"], acts[f"{name}::y"]
        w, info = fit_closed_form(flat, x, y, lam)
        edited[name] = np.ascontiguousarray(w.reshape(w0.shape))
        placebo[name] = np.ascontiguousarray(placebo_same_norm(
            flat, info["delta_frobenius"], placebo_seed).reshape(w0.shape))
        info["shape"] = list(w0.shape)
        info["bytes_edited_fp16"] = int(w0.size * 2)
        per_tensor[name] = info
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(edited, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    save_file(placebo, str(out_dir / "placebo.safetensors"), metadata={"format": "pt"})
    untouched = [n for n in weights if n not in names]
    manifest = {
        "op": "fit_tensor_closed_form",
        "slice": slice_name,
        "lambda": float(lam),
        "placebo_seed": int(placebo_seed),
        "tensors": per_tensor,
        "untouched_tensors": len(untouched),
        "untouched_sha256": {n: _sha256(weights[n]) for n in untouched},
        "bytes_edited_fp16": sum(v["bytes_edited_fp16"] for v in per_tensor.values()),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
