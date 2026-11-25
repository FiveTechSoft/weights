"""Row 61 (lab/probes/looped_written/PLAN.md): a hand-written looped transformer block for 1D reachability, and
training that starts from it. CPU only.

usage: python lab/probes/looped_written/run.py --check          # W on training lengths only (allowed while writing)
       python lab/probes/looped_written/run.py --out lab/runs/looped_written
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

BOUND, WALL, OPEN, SRC = 0, 1, 2, 3
D, H, DH, FF, K = 8, 2, 2, 8, 4  # width, heads, head dim, MLP width, relative offsets -K..K (+1 far bucket)
O_, R_, RL, RR = 0, 1, 2, 3  # residual dims: open, reached, readL, readR


def sample(n, lo, hi, gen, p_wall=0.25):
    """Returns tokens (n, Lmax+2) padded with BOUND, targets, lengths. Each strip framed by BOUND tokens."""
    Ls = torch.randint(lo, hi + 1, (n,), generator=gen)
    W = int(Ls.max()) + 2
    tok = torch.full((n, W), BOUND, dtype=torch.long)
    tgt = torch.zeros(n, W)
    for i, L in enumerate(Ls.tolist()):
        cells = torch.where(torch.rand(L, generator=gen) < p_wall, WALL, OPEN)
        opens = torch.nonzero(cells == OPEN).flatten()
        if len(opens) == 0:
            cells[0] = OPEN
            opens = torch.tensor([0])
        s = int(opens[torch.randint(len(opens), (1,), generator=gen)])
        cells[s] = SRC
        a = s
        while a - 1 >= 0 and cells[a - 1] != WALL:
            a -= 1
        b = s
        while b + 1 < L and cells[b + 1] != WALL:
            b += 1
        tok[i, 1:L + 1] = cells
        tgt[i, 1 + a:1 + b + 1] = 1
    return tok, tgt, Ls


class Looped(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(4, D)
        self.q = nn.Linear(D, H * DH, bias=False)
        self.k = nn.Linear(D, H * DH, bias=False)
        self.v = nn.Linear(D, H * DH, bias=False)
        self.o = nn.Linear(H * DH, D, bias=False)
        self.rel = nn.Parameter(torch.zeros(H, 2 * K + 2))  # offsets -K..K, last = far
        self.fc1 = nn.Linear(D, FF)
        self.fc2 = nn.Linear(FF, D)
        self.out = nn.Linear(D, 1)

    def bias(self, n):
        off = torch.arange(n)[None, :] - torch.arange(n)[:, None]  # key - query
        idx = torch.where(off.abs() <= K, off + K, torch.full_like(off, 2 * K + 1))
        return self.rel[:, idx]  # H, n, n

    def forward(self, tok, T):
        x = self.emb(tok)
        B, n, _ = x.shape
        bias = self.bias(n)
        for _ in range(T):
            q = self.q(x).view(B, n, H, DH).transpose(1, 2)
            k = self.k(x).view(B, n, H, DH).transpose(1, 2)
            v = self.v(x).view(B, n, H, DH).transpose(1, 2)
            att = torch.softmax(q @ k.transpose(-1, -2) + bias, -1)
            x = x + self.o((att @ v).transpose(1, 2).reshape(B, n, H * DH))
            x = x + self.fc2(torch.relu(self.fc1(x)))
        return self.out(x)[..., 0]


@torch.no_grad()
def write(m):
    for p in m.parameters():
        p.zero_()
    m.emb.weight[OPEN, O_] = 1
    m.emb.weight[SRC, O_] = 1
    m.emb.weight[SRC, R_] = 1
    m.rel[0, K - 1] = 20  # head 0 reads offset -1 (left)
    m.rel[1, K + 1] = 20  # head 1 reads offset +1 (right)
    m.v.weight[0, R_] = 1  # head 0 value dim 0 = reached
    m.v.weight[DH, R_] = 1  # head 1 value dim 0 = reached
    m.o.weight[RL, 0] = 1
    m.o.weight[RR, DH] = 1
    # neurons: 0 relu(2s-0.5), 1 relu(2s-1.5), 2 relu(reached), 3 relu(readL), 4 relu(readR);
    # s = reached + readL + readR + 2 open - 2
    s = torch.zeros(D)
    s[R_], s[RL], s[RR], s[O_] = 1, 1, 1, 2
    m.fc1.weight[0] = 2 * s
    m.fc1.bias[0] = -4 - 0.5
    m.fc1.weight[1] = 2 * s
    m.fc1.bias[1] = -4 - 1.5
    m.fc1.weight[2, R_] = 1
    m.fc1.weight[3, RL] = 1
    m.fc1.weight[4, RR] = 1
    m.fc2.weight[R_, 0] = 1
    m.fc2.weight[R_, 1] = -1
    m.fc2.weight[R_, 2] = -1
    m.fc2.weight[RL, 3] = -1
    m.fc2.weight[RR, 4] = -1
    m.out.weight[0, R_] = 10
    m.out.bias[0] = -5
    return m


@torch.no_grad()
def accuracy(m, tok, tgt, Ls, T_of, bs=100):
    ok = 0
    for i in range(0, len(tok), bs):
        t, y, L = tok[i:i + bs], tgt[i:i + bs], Ls[i:i + bs]
        T = T_of(int(L.max()))
        pred = (m(t, T) > 0).float()
        n = t.shape[1]
        mask = torch.arange(n)[None, :] < (L[:, None] + 2)
        ok += int(((pred == y) | ~mask).all(1).sum())
    return ok / len(tok)


def evalsets():
    g = torch.Generator().manual_seed(61_000)
    return {"id_4_16": (sample(1000, 4, 16, g), lambda L: L + 2),
            "ood_64": (sample(500, 64, 64, g), lambda L: L + 2),
            "ood_256": (sample(200, 256, 256, g), lambda L: L + 2),
            "overthink_64": (sample(500, 64, 64, g), lambda L: 4 * (L + 2))}


def flat(m):
    return torch.cat([p.detach().flatten() for p in m.parameters()])


def train(m, lr, seed, steps=3000, bs=64):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for step in range(steps):
        tok, tgt, Ls = sample(bs, 4, 16, g)
        n = tok.shape[1]
        logit = m(tok, int(Ls.max()) + 2)
        mask = (torch.arange(n)[None, :] < (Ls[:, None] + 2)).float()
        loss = (nn.functional.binary_cross_entropy_with_logits(logit, tgt, reduction="none") * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if not torch.isfinite(loss):
            losses.append(float("nan"))
            break
        if step % 500 == 0 or step == steps - 1:
            losses.append(round(float(loss), 6))
            print(f"  step {step} loss {float(loss):.6f}", flush=True)
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="lab/runs/looped_written")
    a = ap.parse_args()
    torch.set_num_threads(8)
    if a.check:
        g = torch.Generator().manual_seed(7)  # training-length data only, not an eval seed
        m = write(Looped())
        tok, tgt, Ls = sample(2000, 4, 16, g)
        print("W on training lengths:", accuracy(m, tok, tgt, Ls, lambda L: L + 2),
              "params", sum(p.numel() for p in m.parameters()))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    E = evalsets()
    W = write(Looped())
    wflat = flat(W)
    report = {"plan": "lab/probes/looped_written/PLAN.md", "params": int(wflat.numel()), "arms": {}}

    def evaluate(m):
        return {k: accuracy(m, *d, T) for k, (d, T) in E.items()}

    t0 = time.time()
    report["arms"]["W"] = [{"seed": None, **evaluate(W)}]
    print("W", report["arms"]["W"], flush=True)
    for arm, lr in (("WT_lo", 1e-4), ("WT_hi", 3e-3), ("WN_hi", 3e-3), ("R", 3e-3)):
        report["arms"][arm] = []
        for seed in (0, 1, 2):
            torch.manual_seed(1000 + seed)
            m = Looped()
            if arm == "R":
                with torch.no_grad():
                    m.emb.weight.normal_(0, 0.5)
                    m.out.weight.normal_(0, 0.5)
            else:
                write(m)
                if arm == "WN_hi":
                    with torch.no_grad():
                        for p in m.parameters():
                            p.add_(torch.randn_like(p) * 0.1)
            print(arm, "seed", seed, flush=True)
            losses = train(m, lr, seed)
            r = {"seed": seed, "lr": lr, "losses": losses, **evaluate(m),
                 "rel_dist_from_W": float((flat(m) - wflat).norm() / wflat.norm())}
            report["arms"][arm].append(r)
            print(arm, json.dumps({k: v for k, v in r.items() if k != "losses"}), flush=True)
            (out / "results.json").write_text(json.dumps(report, indent=1))
    report["seconds"] = round(time.time() - t0, 1)
    ood = {k: [r["ood_256"] for r in v] for k, v in report["arms"].items()}
    idd = {k: [r["id_4_16"] for r in v] for k, v in report["arms"].items()}
    w = report["arms"]["W"][0]
    report["readings"] = {
        "G1_written_exact": all(w[k] == 1.0 for k in E),
        "G2_washout_WT_hi": sum(o < 0.9 and i >= 0.99 for o, i in zip(ood["WT_hi"], idd["WT_hi"])) >= 2,
        "G3_WT_lo_keeps": all(o >= 0.99 for o in ood["WT_lo"]),
        "G4_R_does_not_find": sum(o < 0.5 for o in ood["R"]) >= 2,
        "G5_WN_hi_repairs": sum(o >= 0.99 for o in ood["WN_hi"]) >= 2,
    }
    (out / "results.json").write_text(json.dumps(report, indent=1))
    print("READINGS", json.dumps(report["readings"]), flush=True)


if __name__ == "__main__":
    main()
