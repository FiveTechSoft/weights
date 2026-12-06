"""LAB train_local: NanoWSP-3 REAL training (char-level, 6 capas, d=256) — LOCAL/honest.

Materializa un LLM caracter genuino desde cero en este workspace: mismos init
(orthogonal / normalizado), misma arquitectura del trace original, misma receta
(batch 16, seq 128, lr 8e-4, AdamW betas (0.9, 0.95) wd 0.01, warmup 100, clip 1.0).
Guarda checkpoint SafeTensors + trace npz + reporte. Salida en lab/runs/nanowsp3_local/.
USO: python lab/train_nanowsp3_local.py --steps 1500
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "lab"))
from engine.nanowsp3_runtime import NanoWSP3, NanoWSP3Config  # noqa: E402

OUT = R / "lab" / "runs" / "nanowsp3_local"
OUT.mkdir(parents=True, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--seq", type=int, default=128)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=8e-4)
ap.add_argument("--corpus", default=str(R / "lab" / "data" / "corpus.txt"))
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.set_num_threads(args.threads)

# ---- data: corpus (Alice) split train/holdout tail ----
data = Path(args.corpus).read_text(encoding="utf-8", errors="replace")
data = data.encode("ascii", "ignore").decode()
ids = np.frombuffer(data.encode("ascii", "ignore"), dtype=np.uint8).astype(np.int64)
n_hold = max(len(ids) // 10, 1000)
train_ids, hold_ids = ids[:-n_hold], ids[-n_hold:]
print(f"corpus chars: {len(ids):,} (train {len(train_ids):,}, hold {len(hold_ids):,})")

# ---- model (same architecture as the original trace) ----
c = NanoWSP3Config()
engine = NanoWSP3(c)
W0 = {k: v.clone() for k, v in engine.weights.items()}

class Par(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = nn.Parameter(w)

arch = NanoWSP3Config()
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = Par(W0["embedding.weight"])
        self.out = Par(W0["output.weight"])
        self.q = nn.ParameterList([nn.Parameter(W0[f"layers.{l}.attention.q_proj.weight"]) for l in range(6)])
        self.k = nn.ParameterList([nn.Parameter(W0[f"layers.{l}.attention.k_proj.weight"]) for l in range(6)])
        self.v = nn.ParameterList([nn.Parameter(W0[f"layers.{l}.attention.v_proj.weight"]) for l in range(6)])
        self.o = nn.ParameterList([nn.Parameter(W0[f"layers.{l}.attention.out_proj.weight"]) for l in range(6)])
        self.min_ = nn.ParameterList([nn.Parameter(W0[f"layers.{l}.mlp_in.weight"]) for l in range(6)])
        self.mout = nn.ParameterList([nn.Parameter(W0[f"layers.{l}.mlp_out.weight"]) for l in range(6)])
        self.an = nn.ParameterList([nn.Parameter(W0[f"layers.{l}.attn_norm.weight"]) for l in range(6)])
        self.mn = nn.ParameterList([nn.Parameter(W0[f"layers.{l}.mlp_norm.weight"]) for l in range(6)])
        self.fn = Par(W0["final_norm.weight"])

m = M()
_c = arch

def rms(x, g):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _c.eps) * g

def apply_rope_batch(x, S):
    b, s, h, d = x.shape
    theta = _c.rope_theta
    inv = 1.0 / (theta ** (torch.arange(0, d, 2).float() / d))
    t = torch.arange(s, dtype=torch.float32)
    ang = torch.outer(t, inv)
    fcs = torch.polar(torch.ones_like(ang), ang)
    xc = torch.view_as_complex(x.float().reshape(b, s, h, d // 2, 2))
    xout = torch.view_as_real(xc * fcs.view(1, s, 1, d // 2)).flatten(3)
    return xout.type_as(x)

def fwd(x):
    B, S = x.shape
    h = F.embedding(x, m.embed.weight)
    for l in range(_c.n_layers):
        hn = rms(h, m.an[l])
        q = (hn @ m.q[l].T).view(B, S, _c.n_heads, _c.d_head)
        k = (hn @ m.k[l].T).view(B, S, _c.n_heads, _c.d_head)
        v = (hn @ m.v[l].T).view(B, S, _c.n_heads, _c.d_head)
        q, k = apply_rope_batch(q, S), apply_rope_batch(k, S)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        sc = q @ k.transpose(-2, -1) / math.sqrt(_c.d_head)
        mask = torch.triu(torch.full((S, S), float("-inf")), 1)
        att = torch.softmax(sc + mask, dim=-1)
        h = h + (att @ v).transpose(1, 2).contiguous().view(B, S, _c.d_model) @ m.o[l].T
        hm = rms(h, m.mn[l])
        h = h + F.gelu(hm @ m.min_[l].T) @ m.mout[l].T
    hf = rms(h, m.fn.weight)
    return hf @ m.out.weight.T

hold_in = torch.tensor(
    np.array([hold_ids[i:i + args.seq] for i in range(0, len(hold_ids) - args.seq - 1, args.seq)]),
    dtype=torch.long,
)

opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 100))

def ppl_hold():
    m.eval()
    tot, ntok = 0.0, 0
    with torch.no_grad():
        for i in range(0, hold_in.shape[0], 8):
            x = hold_in[i:i + 8]
            lg = fwd(x)
            tot += float(F.cross_entropy(lg[:, :-1].flatten(0, 1), x[:, 1:].flatten(), reduction="sum"))
            ntok += (x.shape[1] - 1) * x.shape[0]
    m.train()
    return math.exp(tot / max(ntok, 1))

W0_flat = np.concatenate([p.detach().flatten().numpy() for p in m.parameters()])
t0 = time.time()
ppl0 = ppl_hold()
print(f"holdout PPL inicial: {ppl0:.2f}", flush=True)
losses, ppls, snap_steps, snap_flats = [], [], [], []
for t in range(args.steps):
    ix = torch.randint(0, len(train_ids) - args.seq - 1, (args.batch,))
    x = torch.tensor(np.stack([train_ids[i:i + args.seq] for i in ix]), dtype=torch.long)
    lg = fwd(x)
    loss = F.cross_entropy(lg[:, :-1].flatten(0, 1), x[:, 1:].flatten())
    opt.zero_grad()
    loss.backward()
    gn = float(torch.sqrt(sum((p.grad.norm() ** 2) if p.grad is not None else torch.tensor(0.0).float() for p in m.parameters())))
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    sched.step()
    losses.append(float(loss.detach()))
    if t % 50 == 0:
        print(f"step {t}: loss {loss:.4f} ppl_hold={ppl_hold():.2f} t={time.time()-t0:.0f}s", flush=True)
    if (t + 1) % 300 == 0 or t == args.steps - 1:
        snap_flats.append(np.concatenate([p.detach().flatten().numpy() for p in m.parameters()]))
        snap_steps.append(t + 1)
        ppls.append(ppl_hold())

print(f"PPL final holdout: {ppls[-1]:.2f}")

# ---- export checkpoint (engine-compatible) + trace npz (trace-compatible) ----
engine.weights = {k: v.clone() for k, v in m.state_dict().items()}
# rename trace-style keys to engine-style keys for the checkpoint
key_map = {
    "embed.weight": "embedding.weight",
    "out.weight": "output.weight",
    "fn.weight": "final_norm.weight",
}
def rename(sd):
    out = {}
    for k, v in sd.items():
        if k in key_map:
            out[key_map[k]] = v
            continue
        parts = k.split(".")
        if len(parts) == 2 and parts[1].isdigit():
            p, l = parts
            m_map = {"q": "attention.q_proj.weight", "k": "attention.k_proj.weight",
                     "v": "attention.v_proj.weight", "o": "attention.out_proj.weight",
                     "min_": "mlp_in.weight", "mout": "mlp_out.weight",
                     "an": "attn_norm.weight", "mn": "mlp_norm.weight"}
            if p in m_map:
                out[f"layers.{l}.{m_map[p]}"] = v
                continue
        out[k] = v
    return out

engine_weights = rename({k: v.clone() for k, v in m.state_dict().items()})
# sanity check: engine's forward keys
missing = []
for l in range(6):
    for kind in ("attention.q_proj.weight", "attention.k_proj.weight", "attention.v_proj.weight",
                 "attention.out_proj.weight", "mlp_in.weight", "mlp_out.weight",
                 "attn_norm.weight", "mlp_norm.weight"):
        if f"layers.{l}.{kind}" not in engine_weights:
            missing.append(f"layers.{l}.{kind}")
if missing:
    raise RuntimeError(f"missing engine keys: {missing}")
for k in ("embedding.weight", "output.weight", "final_norm.weight"):
    if k not in engine_weights:
        raise RuntimeError(f"missing engine key {k}")
engine.weights = engine_weights
engine.save_checkpoint(OUT / "nanowsp3_local.safetensors")

names = list(m.state_dict().keys())
shapes = {k: list(v.shape) for k, v in m.state_dict().items()}
final_flat = np.concatenate([p.detach().flatten().numpy() for p in m.parameters()])
trace = {
    "W0_flat": W0_flat,
    "snapshots_flat": np.stack(snap_flats),
    "snap_steps": np.array(snap_steps),
    "ppls": np.array(ppls),
    "loss": np.array(losses),
    "names": json.dumps(names),
    "shapes": json.dumps(shapes),
}
np.savez_compressed(OUT / "nanowsp3_local_trace.npz", **trace)

rep = {
    "corpus": str(args.corpus),
    "n_chars": int(len(ids)),
    "steps": args.steps,
    "seq": args.seq,
    "batch": args.batch,
    "lr": args.lr,
    "seed": args.seed,
    "ppl_start": ppl0,
    "ppl_final": float(ppls[-1]) if ppls else None,
    "loss_start": float(losses[0]),
    "loss_final": float(losses[-1]),
    "seconds": round(time.time() - t0, 1),
    "n_snapshots": len(snap_steps),
}
(OUT / "nanowsp3_local_train.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
print(json.dumps(rep, indent=2))
