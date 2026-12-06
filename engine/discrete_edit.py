"""WSP-Lang op discrete_edit (0.9 "discovery + reliability", roadmap §45.24 / gap 20).

Realise a target delta T on a base matrix W using only the native bf16 moves per entry
(sign flip, x2, x1/2; Tree-Ising's admissible set), solving row by row. The solver is
copied from lab/probes/discrete_writer/writer.py (engine code does not import lab code,
see engine/cc_compile.py:32); the two objectives are:

  separable  sum_j (d_j - t_j)^2 + lam * [m_j != none]   -> exact per-entry threshold solve
  coupled    ||X (d - t)||^2 + lam * #changed            -> greedy coordinate descent,
             X = calibration down_proj inputs (positions x n_in), entries interact through X

§45.24 reading: the separable solve does NOT carry magnitude (alpha 0.26-0.46, cos caps
~0.7) because any native move overshies whenever |w| >~ |t|; a discrete edit for these
edits is only viable with the coupled objective (X from a forward pass). Supply X for the
supported coupled path; without X the op still solves separably but flags
magnitude_carrying=false so the limitation is never silently swallowed.

Nothing is written over an input: with out= the realised weights go to a NEW safetensors
dir beside the model (write_safetensors_dir guards: new dir, never inside the input),
with a report and a manifest. No behaviour is claimed here: that needs dev + placebo +
sealed set under its own plan.
"""
import json
import time
from pathlib import Path

import numpy as np

MOVE_NAMES = ("none", "flip", "x2", "half")


# ---- solver primitives (copied from lab/probes/discrete_writer/writer.py) ----

def to_bf16(x):
    """float32 -> nearest-even bf16, returned as float32 (exactly representable)."""
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    u = x.view(np.uint32)
    rounded = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return rounded.view(np.float32)


def moves(w):
    """(3, ...) candidate new values: sign flip, x2, x1/2. Exact in bf16 (exponent +-1,
    sign bit) away from the exponent range ends, which these weights never reach."""
    w = np.asarray(w, dtype=np.float32)
    return np.stack([-w, 2.0 * w, 0.5 * w]).astype(np.float32)


def bit_flips(a, b):
    """Hamming distance between the bf16 codes of a and b (both bf16-representable float32)."""
    ca = (np.ascontiguousarray(np.asarray(a, dtype=np.float32)).view(np.uint32) >> 16).astype(np.uint16)
    cb = (np.ascontiguousarray(np.asarray(b, dtype=np.float32)).view(np.uint32) >> 16).astype(np.uint16)
    x = (ca ^ cb).astype(np.uint16)
    return int(np.unpackbits(x.view(np.uint8)).sum())


def _costs(w, t):
    """-> (cost_none, cost_moves (3, ...), d_moves (3, ...)): squared errors per entry/candidate."""
    w = np.asarray(w, dtype=np.float32)
    t = np.asarray(t, dtype=np.float32)
    d = moves(w) - w
    return t.astype(np.float64) ** 2, (d.astype(np.float64) - t) ** 2, d


def gains(w, t):
    """t^2 - min over moves of (d - t)^2, per entry (> 0 means some move helps)."""
    c0, cm, _ = _costs(w, t)
    return c0 - cm.min(axis=0)


def discrete_threshold(w, t, lam):
    """Exact separable solve on an array of any shape. -> (d realised change, chosen codes, info)."""
    c0, cm, d = _costs(w, t)
    best = cm.argmin(axis=0)
    gain = c0 - np.take_along_axis(cm, best[None], 0)[0]
    take = gain > lam
    chosen = np.where(take, best + 1, 0).astype(np.int8)
    dd = np.where(take, np.take_along_axis(d, best[None], 0)[0], 0.0).astype(np.float32)
    info = {"changed": int(take.sum()), "n": int(take.size), "lam": float(lam),
            "moves": {MOVE_NAMES[k]: int((chosen == k).sum()) for k in (1, 2, 3)}}
    return dd, chosen, info


def lam_for_fraction(w, t, frac):
    """lam such that about `frac` of the entries change (quantile of positive gains)."""
    g = gains(w, t).ravel()
    pos = g[g > 0]
    if pos.size <= frac * g.size:
        return 0.0
    k = int(round(frac * g.size))
    return float(np.partition(pos, pos.size - k)[pos.size - k]) if k > 0 else float(pos.max())


def discrete_row_anneal(w_row, t_row, X, lam=0.0, sweeps=3, seed=0):
    """Coupled objective ||X (d - t)||^2 + lam * #changed on one row, greedy coordinate
    descent. Deterministic visiting order from `seed`. -> (d, chosen, objective trace)."""
    w = np.asarray(w_row, dtype=np.float32)
    t = np.asarray(t_row, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n = w.size
    d_all = (moves(w) - w).astype(np.float64)          # (3, n)
    d = np.zeros(n)
    chosen = np.zeros(n, dtype=np.int8)
    r = X @ (d - t)                                     # residual
    xx = (X ** 2).sum(axis=0)
    obj = float(r @ r)
    trace = [obj]
    rng = np.random.default_rng(seed)
    for _ in range(sweeps):
        improved = False
        for j in rng.permutation(n):
            cur = d[j]
            xj = X[:, j]
            cands = np.concatenate([[0.0], d_all[:, j]])
            step = cands - cur
            delta = step * (2.0 * (xj @ r) + step * xx[j])
            delta += lam * ((cands != 0.0).astype(float) - float(cur != 0.0))
            k = int(np.argmin(delta))
            if delta[k] < -1e-12:
                r = r + step[k] * xj
                d[j] = cands[k]
                chosen[j] = k
                obj = float(r @ r) + lam * int((chosen != 0).sum())
                trace.append(obj)
                improved = True
        if not improved:
            break
    return d.astype(np.float32), chosen, trace


# ---- op-level ----

def _load_array(path, keys=("delta", "dW", "T", "target", "X", "activations", "x", "calib")):
    """Load a 2-D array from a .npy or .npz file (first matching key, else the first array)."""
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            for k in keys:
                if k in z.files:
                    return np.asarray(z[k])
            if z.files:
                return np.asarray(z[z.files[0]])
        raise ValueError(f"no array found in {p}")
    raise ValueError(f"unsupported array file type (need .npy or .npz): {p}")


def solve(W, T, X=None, lam=None, quota=None, sweeps=3, seed=0):
    """Row-wise discrete solve of a target delta T on base matrix W in the bf16 alphabet.

    X=None -> separable threshold solve (exact, but does not carry magnitude, §45.24).
    X given -> coupled objective on calibration activations (the supported path).
    quota (separable only) fixes the changed fraction via lam_for_fraction.
    -> dict with delta/chosen arrays and scalar metrics; JSON-unsafe arrays are kept here
       and stripped by run_discrete_edit before reporting.
    """
    from engine.ternary import overlap
    W = np.asarray(W, dtype=np.float32)
    T = np.asarray(T, dtype=np.float32)
    if W.ndim != 2:
        raise ValueError(f"discrete_edit needs a 2-D matrix, got ndim {W.ndim}")
    if W.shape != T.shape:
        raise ValueError(f"target shape {T.shape} != W shape {W.shape}")
    n_rows, n_in = W.shape

    coupled = X is not None
    if coupled:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != n_in:
            raise ValueError(f"X shape {X.shape} must be (positions, {n_in})")
    if lam is not None:
        lam = float(lam)
        if lam < 0:
            raise ValueError("lam must be >= 0")
    if quota is not None:
        if coupled:
            raise ValueError("quota is a separable-solve concept; for the coupled objective supply lam=")
        quota = float(quota)
        if not 0 < quota <= 1:
            raise ValueError("quota must be in (0, 1]")
        if lam is None:
            lam = lam_for_fraction(W, T, quota)
    if lam is None:
        lam = 0.0

    d = np.zeros_like(W)
    chosen = np.zeros(W.shape, dtype=np.int8)
    for i in range(n_rows):
        if coupled:
            di, ci, _ = discrete_row_anneal(W[i], T[i], X, lam=lam, sweeps=sweeps, seed=seed + i)
        else:
            di, ci, _ = discrete_threshold(W[i], T[i], lam)
        d[i] = di
        chosen[i] = ci

    alpha, noise, cos = overlap(d, T)
    changed = int((chosen != 0).sum())
    flips = bit_flips(to_bf16(W), to_bf16(W + d))
    note = ("coupled objective on calibration activations (the supported path, §45.24)"
            if coupled else
            "separable threshold objective; §45.24 found it does NOT carry magnitude "
            "(alpha 0.26-0.46, cos caps ~0.7) - supply X=<activations> for the coupled solve")
    return {
        "objective": "coupled" if coupled else "separable",
        "magnitude_carrying": bool(coupled),
        "shape": list(W.shape),
        "lam": lam, "quota": quota, "sweeps": int(sweeps), "seed": int(seed),
        "changed": changed, "changed_frac": (changed / W.size) if W.size else 0.0,
        "cos": float(cos), "alpha": float(alpha), "noise": float(noise), "bit_flips": flips,
        "moves": {MOVE_NAMES[k]: int((chosen == k).sum()) for k in (1, 2, 3)},
        "note": note,
        "delta": d, "chosen": chosen,
    }


def check_budget(changed, budget_params):
    if budget_params is not None and changed > int(budget_params):
        raise ValueError(f"changed {changed} > budget_params {int(budget_params)}: nothing written")
    return changed


def run_discrete_edit(model, tensor, target, X=None, lam=None, quota=None, sweeps=3, seed=0,
                      out=None, budget_params=None, experiment_id=None, op="discrete_edit"):
    """Solve a discrete edit on model/tensor towards target T; with out= write the realised
    weights to a NEW dir (+ report + manifest). Guards run before anything is written:
    budget, out is new and never inside the model. Returns {"report": ..., "out"?: ...}."""
    from engine import wsplpatch as wp
    model = Path(model)
    W0t = wp.read_tensor(model, tensor)
    W0 = W0t.float().numpy()
    T = _load_array(target)
    Xa = None if X is None else _load_array(X, keys=("X", "activations", "x", "calib"))
    sol = solve(W0, T, X=Xa, lam=lam, quota=quota, sweeps=sweeps, seed=seed)
    check_budget(sol["changed"], budget_params)

    report = {k: v for k, v in sol.items() if k not in ("delta", "chosen")}
    report = {"op": op, "tensor": tensor, "model": str(model), **report}
    res = {"report": report}

    if out is not None:
        import torch
        out_p = Path(out)
        # write_safetensors_dir raises if out holds a model or is inside the input.
        W1 = torch.from_numpy(np.ascontiguousarray(W0 + sol["delta"], dtype=np.float32)).to(W0t.dtype)
        wp.write_safetensors_dir(model, out_p, {tensor: W1})
        (out_p / "discrete_edit.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        manifest = {
            "op": op, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": str(model),
            "tensor": tensor, "report": report,
            "tensor_hashes": {"base": wp.tensor_hash(model, tensor), "edit": wp.tensor_hash(out_p, tensor)},
            "behaviour_claim": "none: dev + placebo + sealed set under a separate plan",
        }
        if experiment_id:
            manifest["experiment_id"] = experiment_id
        (out_p / "discrete_edit.manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        res["out"] = str(out_p)
        res["manifest"] = str(out_p / "discrete_edit.manifest.json")
    return res
