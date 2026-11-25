"""Row 62 (lab/probes/repair_script/PLAN.md): blind, gradient-free, LLM-free repair of residual-channel
permutation / sign bugs in nanoGPT Shakespeare-char, by comparing each tensor's channel Gram with its neighbours.

    python lab/probes/repair_script/run.py --out lab/runs/repair_script
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine.nanogpt_runtime import GPTConfig, NanoGPT  # noqa: E402

CKPT = ROOT / "models" / "nanogpt_shakespeare_char" / "model.safetensors"
TXT = ROOT / "lab" / "data" / "shakespeare_char" / "input.txt"
CTX, K, LAYERS_BUG, N_PER_FAMILY, TAU, TOL = 256, 96, (3, 4, 5), 8, 0.2, 0.0005
KINDS = ("attn.c_attn", "mlp.c_fc", "attn.c_proj", "mlp.c_proj")  # first two read (cols), last two write (rows)
READ = {"attn.c_attn": "ln_1", "mlp.c_fc": "ln_2"}


def load():
    m = NanoGPT(GPTConfig(bias=False))
    m.load_checkpoint(CKPT)
    m.model.eval()
    return m.model


def windows():
    text = TXT.read_text(encoding="utf-8")
    stoi = {c: i for i, c in enumerate(sorted(set(text)))}
    ids = torch.tensor([stoi[c] for c in text])
    val = ids[int(0.9 * len(ids)):]
    n = (len(val) - 1) // CTX
    X = torch.stack([val[i * CTX:(i + 1) * CTX] for i in range(n)])
    Y = torch.stack([val[i * CTX + 1:(i + 1) * CTX + 1] for i in range(n)])
    return (X[:32], Y[:32]), (X[33:], Y[33:])


class Counter:
    def __init__(self):
        self.n = 0


@torch.no_grad()
def loss(model, split, counter=None):
    if counter is not None:
        counter.n += 1
    X, Y = split
    tot = 0.0
    for k in range(0, len(X), 32):
        lg, _ = model(X[k:k + 32], Y[k:k + 32])
        tot += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), Y[k:k + 32].reshape(-1), reduction="sum"))
    return tot / Y.numel()


def tensor(model, layer, kind):
    a, b = kind.split(".")
    return getattr(getattr(model.transformer.h[layer], a), b).weight


def channel_view(model, layer, kind):
    """(rows, 384) matrix whose columns are residual channels; read tensors folded with their LN weight."""
    W = tensor(model, layer, kind).detach().double()
    if kind in READ:
        return W * getattr(model.transformer.h[layer], READ[kind]).weight.detach().double()
    return W.T


def gram(V):
    Vn = V / V.norm(dim=0, keepdim=True).clamp_min(1e-12)
    return Vn.T @ Vn


def hungarian(cost):
    """Minimum-cost assignment for a square numpy matrix (Kuhn-Munkres, O(n^3), inner loop vectorised)."""
    n = cost.shape[0]
    u, v, p, way = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1, int), np.zeros(n + 1, int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(n + 1, np.inf), np.zeros(n + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            upd = free & (cur < minv[1:])
            minv[1:][upd] = cur[upd]
            way[1:][upd] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(cand.argmin()) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = np.zeros(n, int)
    for j in range(1, n + 1):
        ans[p[j] - 1] = j - 1
    return ans  # ans[row] = column


def propose(model, layer, kind):
    """Blind proposal for one tensor: returns (src, sign) per channel or None if nothing is suspect.
    New channel c takes old channel src[c] times sign[c]."""
    G = gram(channel_view(model, layer, kind)).fill_diagonal_(0)  # the self entry (= 1) would favour identity
    R = torch.stack([gram(channel_view(model, j, kind)) for j in range(6) if j != layer]).mean(0).fill_diagonal_(0)
    n = G.shape[0]
    suspect = torch.zeros(n, dtype=torch.bool)
    for _ in range(2):
        keep = ~suspect
        A = G[:, keep] - G[:, keep].mean(1, keepdim=True)
        B = R[:, keep] - R[:, keep].mean(1, keepdim=True)
        C = (A / A.norm(dim=1, keepdim=True)) @ (B / B.norm(dim=1, keepdim=True)).T  # C[observed, reference]
        best = C.abs().argmax(1)
        new = (best != torch.arange(n)) | (C[torch.arange(n), torch.arange(n)] < 0)
        if not (new & ~suspect).any():
            break
        suspect |= new
    if not suspect.any():
        return None
    S = torch.nonzero(suspect).flatten()
    sub = C[S][:, S].numpy()
    assign = hungarian(-np.abs(sub))  # observed S[i] is reference S[assign[i]]
    # Keep only cycles of the assignment whose mean gain over "stay as is" is >= TAU.
    gain = np.abs(sub[np.arange(len(S)), assign]) - np.diag(sub)
    src, sign = torch.arange(n), torch.ones(n, dtype=torch.double)
    seen = np.zeros(len(S), bool)
    for start in range(len(S)):
        if seen[start]:
            continue
        cyc, i = [], start
        while not seen[i]:
            seen[i] = True
            cyc.append(i)
            i = assign[i]
        if np.mean(gain[cyc]) < TAU:
            continue
        for i in cyc:
            a = assign[i]
            src[S[a]] = S[i]
            sign[S[a]] = float(np.sign(sub[i, a]) or 1.0)
    if (src == torch.arange(n)).all() and (sign > 0).all():
        return None
    return src, sign


@torch.no_grad()
def apply_fix(model, layer, kind, src, sign):
    W = tensor(model, layer, kind)
    if kind in READ:
        W.copy_(W[:, src] * sign.float()[None, :])
    else:
        W.copy_(W[src, :] * sign.float()[:, None])


@torch.no_grad()
def repair(model, dev, budget=50):
    c = Counter()
    base = loss(model, dev, c)
    edits = []
    for _pass in range(2):
        for layer in range(6):
            for kind in KINDS:
                prop = propose(model, layer, kind)
                if prop is None or c.n >= budget:
                    continue
                W0 = tensor(model, layer, kind).detach().clone()
                apply_fix(model, layer, kind, *prop)
                new = loss(model, dev, c)
                if new <= base + TOL:
                    base = new
                    edits.append({"layer": layer, "kind": kind, "pass": _pass,
                                  "moved": int((prop[0] != torch.arange(len(prop[0]))).sum() + (prop[1] < 0).sum())})
                else:
                    tensor(model, layer, kind).copy_(W0)
    return edits, c.n


def bug_params(family, g):
    """A pure permutation or a pure sign flip on K random residual channels: (channels, src, sign)."""
    ch = torch.randperm(384, generator=g)[:K]
    src = torch.arange(384)
    sign = torch.ones(384, dtype=torch.double)
    if family == "perm":
        while True:
            p = torch.randperm(K, generator=g)
            if (p != torch.arange(K)).all():
                break
        src[ch] = ch[p]
    else:
        sign[ch] = -1
    return ch, src, sign


def build(bugs, which=(0, 1)):
    """Fresh model with the listed bugs applied."""
    m = load()
    for i in which:
        (l, k), _f, (_ch, src, sign) = bugs[i]
        apply_fix(m, l, k, src, sign)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="lab/runs/repair_script")
    a = ap.parse_args()
    torch.set_num_threads(8)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    dev, hidden = windows()
    clean = load()
    orig_state = {k: v.clone() for k, v in clean.state_dict().items()}
    L_orig = loss(clean, hidden)
    report = {"plan": "lab/probes/repair_script/PLAN.md", "original_hidden": L_orig, "problems": []}
    t0 = time.time()

    # Clean control
    m = load()
    edits, fw = repair(m, dev)
    report["clean_control"] = {"edits": edits, "forwards": fw, "hidden": loss(m, hidden),
                               "changed": any(not torch.equal(v, orig_state[k]) for k, v in m.state_dict().items())}
    print("CLEAN", json.dumps(report["clean_control"]), flush=True)

    seed, redrawn = 62_000, 0
    for fam in ("perm+perm", "perm+sign", "sign+sign"):
        made = 0
        while made < N_PER_FAMILY:
            seed += 1
            g = torch.Generator().manual_seed(seed)
            spots = [(l, k) for l in LAYERS_BUG for k in KINDS]
            pick = torch.randperm(len(spots), generator=g)[:2].tolist()
            bugs = [(spots[pick[0]], fam.split("+")[0]), (spots[pick[1]], fam.split("+")[1])]
            bugs = [(s, f, bug_params(f, g)) for s, f in bugs]
            m = build(bugs)
            L_mod = loss(m, hidden)
            span = L_mod - L_orig
            tests = {"damage": span >= 0.02}
            for idx in (0, 1):  # undo one bug alone = only the other bug present
                tests[f"single_undo_{idx}"] = span > 0 and (L_mod - loss(build(bugs, (1 - idx,)), hidden)) / span < 0.20
            z = build(bugs)
            with torch.no_grad():
                for (l, k), _f, (ch, _s, _g) in bugs:
                    W = tensor(z, l, k)
                    if k in READ:
                        W[:, ch] = 0
                    else:
                        W[ch, :] = 0
            tests["zero_shortcut"] = span > 0 and (L_mod - loss(z, hidden)) / span < 0.50
            if not (tests["damage"] and tests["zero_shortcut"]):  # cover test reported only (PLAN, changes)
                redrawn += 1
                continue
            made += 1
            edits, fw = repair(m, dev)
            L_rep = loss(m, hidden)
            rec = (L_mod - L_rep) / span
            restored = []
            for (l, k), _f, _p in bugs:
                W0 = orig_state[f"transformer.h.{l}.{k}.weight"]
                disp = float((tensor(build(bugs), l, k).detach() - W0).norm())
                restored.append(float((tensor(m, l, k).detach() - W0).norm()) <= 0.10 * disp)
            row = {"seed": seed, "family": fam, "bugs": [[l, k, f] for (l, k), f, _p in bugs], "modified_hidden": L_mod,
                   "repaired_hidden": L_rep, "recovery": rec, "solved": rec >= 0.75, "forwards": fw,
                   "edits": edits, "restored": restored, "tests": tests}
            report["problems"].append(row)
            print("PROB", json.dumps({k: v for k, v in row.items() if k != "edits"}), flush=True)
            (out / "results.json").write_text(json.dumps(report, indent=1))
    P = report["problems"]
    fam_mean = {f: float(np.mean([p["recovery"] for p in P if p["family"] == f])) for f in ("perm+perm", "perm+sign", "sign+sign")}
    report["summary"] = {"redrawn": redrawn, "solved": sum(p["solved"] for p in P), "n": len(P),
                         "mean_recovery": float(np.mean([p["recovery"] for p in P])), "family_mean": fam_mean,
                         "all_restored_and_solved_agree": sum((all(p["restored"]) == p["solved"]) for p in P),
                         "seconds": round(time.time() - t0, 1)}
    report["readings"] = {"R1": report["summary"]["solved"] >= 18,
                          "R2": fam_mean["sign+sign"] >= fam_mean["perm+perm"],
                          "R3": not report["clean_control"]["changed"],
                          "R4": report["summary"]["all_restored_and_solved_agree"] == len(P)}
    (out / "results.json").write_text(json.dumps(report, indent=1))
    print("SUMMARY", json.dumps(report["summary"]), "READINGS", json.dumps(report["readings"]), flush=True)


if __name__ == "__main__":
    main()
