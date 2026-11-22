"""Row 57 (lab/probes/loop_ctl/PLAN.md): per-channel gains trained on a repeated block of Qwen3.5 0.8B, against the
same gains trained on the base order without the loop.

    python lab/probes/loop_ctl/run.py --smoke               # time one training step per arm (nothing saved)
    python lab/probes/loop_ctl/run.py --train [--steps 200] [--budget 540]   # resumable, both arms in turn
    python lab/probes/loop_ctl/run.py --eval [--budget 540]  # resumable, row 56 measures on 4 arms
    python lab/probes/loop_ctl/run.py --summary              # tables + readings -> lab/runs/loop_ctl/results.json

CPU, bf16 frozen weights, fp32 gains, no cache.
"""
import argparse
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
MDIR = ROOT / "hf_cache" / "qwen35-08b-hf"
OUT = ROOT / "lab" / "runs" / "loop_ctl"
PART = OUT / "partial.jsonl"

R = lambda a, b: list(range(a, b + 1))  # noqa: E731
CTL = R(4, 19)
# arm -> (execution order, positions in that order that carry a gain)
ARMS = {
    "base": (R(0, 23), []),
    "span16x2": (R(0, 19) + R(4, 23), []),
    "ctl_base": (R(0, 23), [4 + k for k in range(16)]),          # layers 4-19, their only pass
    "ctl_loop": (R(0, 19) + R(4, 23), [20 + k for k in range(16)]),  # layers 4-19 of the second pass
}
TRAINED = ("ctl_base", "ctl_loop")
N_CHUNKS, CTX, N_HS, LR, SEED = 32, 512, 200, 5e-3, 0


class Gained(torch.nn.Module):
    """h_out = h + g * (layer(h) - h); g per channel, fp32."""

    def __init__(self, layer, g):
        super().__init__()
        self.layer, self.g = layer, g
        self.layer_type = layer.layer_type

    def forward(self, hidden_states, *a, **k):
        out = self.layer(hidden_states, *a, **k)
        return hidden_states + self.g.to(out.dtype) * (out - hidden_states)


def load():
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    model = AutoModelForCausalLM.from_pretrained(str(MDIR), dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    core = model.model.language_model if hasattr(model.model, "language_model") else model.model
    return model, core, Tokenizer.from_file(str(MDIR / "tokenizer.json"))


class Arms:
    def __init__(self, core):
        self.core, self.layers, self.types = core, list(core.layers), list(core.config.layer_types)
        assert core.config.num_hidden_layers == 24
        self.gains = {a: torch.nn.Parameter(torch.ones(16, self.layers[0].input_layernorm.weight.numel()))
                      for a in TRAINED}

    def set(self, arm):
        order, pos = ARMS[arm]
        mods = []
        for j, i in enumerate(order):
            if j in pos:
                mods.append(Gained(self.layers[i], self.gains[arm][pos.index(j)]))
            else:
                mods.append(self.layers[i])
        self.core.layers = torch.nn.ModuleList(mods)
        self.core.config.layer_types = [self.types[i] for i in order]
        self.core.config.num_hidden_layers = len(order)


def ckpt(arm):
    return OUT / f"gains_{arm}.pt"


def train_chunks(tok, n):
    with zipfile.ZipFile(ROOT / "data" / "bench" / "wikitext-2-raw-v1.zip") as z:
        text = z.read("wikitext-2-raw/wiki.train.raw").decode("utf-8")
    ids = tok.encode(text, add_special_tokens=False).ids
    m = len(ids) // CTX
    perm = torch.randperm(m, generator=torch.Generator().manual_seed(SEED))[:n].tolist()
    return [ids[i * CTX:(i + 1) * CTX] for i in perm]


def step(model, arms, arm, opt, x):
    arms.set(arm)
    opt.zero_grad()
    t = torch.tensor([x])
    lg = model(input_ids=t, use_cache=False).logits[0, :-1].float()
    loss = torch.nn.functional.cross_entropy(lg, t[0, 1:])
    loss.backward()
    opt.step()
    return float(loss)


def smoke():
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))
    model, core, tok = load()
    arms = Arms(core)
    x = train_chunks(tok, 1)[0]
    for arm in TRAINED:
        opt = torch.optim.Adam([arms.gains[arm]], lr=LR)
        t0 = time.time()
        loss = step(model, arms, arm, opt, x)
        print(f"{arm}: one step {time.time() - t0:.1f} s, loss {loss:.3f}, "
              f"grad-moved gains {float((arms.gains[arm] - 1).abs().max()):.4f}", flush=True)


def train(steps, budget):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))
    model, core, tok = load()
    arms = Arms(core)
    chunks = train_chunks(tok, steps)
    for arm in TRAINED:
        opt = torch.optim.Adam([arms.gains[arm]], lr=LR)
        s, log = 0, []
        if ckpt(arm).exists():
            st = torch.load(ckpt(arm))
            with torch.no_grad():
                arms.gains[arm].copy_(st["g"])
            opt.load_state_dict(st["opt"])
            s, log = st["step"], st["log"]
        while s < steps:
            log.append(step(model, arms, arm, opt, chunks[s]))
            s += 1
            if s % 10 == 0 or s == steps:
                torch.save({"g": arms.gains[arm].detach().clone(), "opt": opt.state_dict(), "step": s, "log": log},
                           ckpt(arm))
                g = arms.gains[arm].detach()
                print(f"{arm} step {s}/{steps} loss(last 10) {sum(log[-10:]) / len(log[-10:]):.3f} "
                      f"gain mean {float(g.mean()):.3f} ({time.time() - t0:.0f} s)", flush=True)
                if time.time() - t0 > budget and s < steps:
                    return False
    return True


def hellaswag_tasks():
    lines = (ROOT / "data" / "bench" / "hellaswag_val_full.txt").read_text(encoding="utf-8").splitlines()
    return [(lines[6 * k], int(lines[6 * k + 1]), lines[6 * k + 2: 6 * k + 6]) for k in range(N_HS)]


def done_keys():
    if not PART.exists():
        return set()
    return {(r["kind"], r["i"]) for r in map(json.loads, PART.read_text(encoding="utf-8").splitlines())}


@torch.no_grad()
def evaluate(steps, budget):
    t0 = time.time()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))
    model, core, tok = load()
    arms = Arms(core)
    for arm in TRAINED:
        st = torch.load(ckpt(arm))
        assert st["step"] == steps, f"{arm} trained {st['step']} of {steps} steps"
        arms.gains[arm].copy_(st["g"])
    have = done_keys()
    ids = tok.encode((ROOT / "data" / "bench" / "wikitext2_test.txt").read_text(encoding="utf-8"),
                     add_special_tokens=False).ids
    with PART.open("a", encoding="utf-8") as fh:
        for i in range(N_CHUNKS):
            if ("ppl", i) in have:
                continue
            x = ids[i * CTX:(i + 1) * CTX]
            tgt = torch.tensor(x[1:])
            rec, base_lp = {"kind": "ppl", "i": i}, None
            for arm in ARMS:
                arms.set(arm)
                lp = torch.log_softmax(model(input_ids=torch.tensor([x]), use_cache=False).logits[0, :-1].float(), -1)
                nll = float(-lp.gather(1, tgt[:, None]).sum())
                rec[arm] = {"nll": nll, "n": len(tgt)}
                if arm == "base":
                    base_lp = lp
                else:
                    rec[arm]["kl_sum"] = float((base_lp.exp() * (base_lp - lp)).sum(-1).sum())
                    rec[arm]["top1"] = int((base_lp.argmax(-1) == lp.argmax(-1)).sum())
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"ppl chunk {i + 1}/{N_CHUNKS} ({time.time() - t0:.0f} s)", flush=True)
            if time.time() - t0 > budget:
                return False
        for k, (ctx, label, ends) in enumerate(hellaswag_tasks()):
            if ("hs", k) in have:
                continue
            c_ids = tok.encode(ctx, add_special_tokens=False).ids
            seqs = [(c_ids + tok.encode(" " + e, add_special_tokens=False).ids) for e in ends]
            L = max(map(len, seqs))
            batch = torch.tensor([s + [s[-1]] * (L - len(s)) for s in seqs])
            rec = {"kind": "hs", "i": k, "label": label}
            for arm in ARMS:
                arms.set(arm)
                lg = model(input_ids=batch, use_cache=False).logits.float()
                scores = []
                for j, s in enumerate(seqs):
                    lp = torch.log_softmax(lg[j, :len(s) - 1], -1)
                    tok_lp = lp.gather(1, torch.tensor(s[1:])[:, None])[:, 0][len(c_ids) - 1:]
                    scores.append(float(tok_lp.mean()))
                rec[arm] = {"pick": int(max(range(4), key=lambda j: scores[j]))}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if (k + 1) % 10 == 0:
                print(f"hellaswag {k + 1}/{N_HS} ({time.time() - t0:.0f} s)", flush=True)
            if time.time() - t0 > budget:
                return False
    return True


def binom_two_sided(w, l):
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(0, min(w, l) + 1)) / 2 ** n)


def summary():
    recs = [json.loads(line) for line in PART.read_text(encoding="utf-8").splitlines()]
    ppl = [r for r in recs if r["kind"] == "ppl"]
    hs = [r for r in recs if r["kind"] == "hs"]
    P = lambda arm: math.exp(sum(r[arm]["nll"] for r in ppl) / sum(r[arm]["n"] for r in ppl))  # noqa: E731
    acc = {arm: [r[arm]["pick"] == r["label"] for r in hs] for arm in ARMS}
    out = {"n_chunks": len(ppl), "n_hellaswag": len(hs), "arms": {}}
    for arm in ARMS:
        n = sum(r[arm]["n"] for r in ppl)
        a = {"ppl": P(arm), "ppl_ratio": P(arm) / P("base"), "hellaswag": sum(acc[arm]) / max(len(hs), 1)}
        if arm != "base":
            a["kl"] = sum(r[arm]["kl_sum"] for r in ppl) / n
            a["top1"] = sum(r[arm]["top1"] for r in ppl) / n
        if arm in TRAINED:
            st = torch.load(ckpt(arm))
            g = st["g"]
            a["gain_mean"], a["gain_layer_means"] = float(g.mean()), [round(float(x), 3) for x in g.mean(1)]
            a["train_loss_first10_last10"] = [sum(st["log"][:10]) / 10, sum(st["log"][-10:]) / 10]
        out["arms"][arm] = a

    def paired(x, y):
        w = sum(1 for p, q in zip(acc[x], acc[y]) if p and not q)
        lo = sum(1 for p, q in zip(acc[x], acc[y]) if q and not p)
        return {"won": w, "lost": lo, "p": binom_two_sided(w, lo)}
    better = sum(1 for r in ppl if r["ctl_loop"]["nll"] < r["ctl_base"]["nll"])
    A = out["arms"]
    out["readings"] = {
        "G0_base_ppl": round(A["base"]["ppl"], 2), "G0_span16x2_ratio": round(A["span16x2"]["ppl_ratio"], 2),
        "K1_chunks_loop_better": better, "K1_sign_p": binom_two_sided(better, len(ppl) - better),
        "K1_loop_adds": better >= 24 and A["ctl_loop"]["ppl"] < A["ctl_base"]["ppl"],
        "K2_recovers": A["ctl_loop"]["ppl"] <= A["base"]["ppl"],
        "K3_collapse": A["ctl_loop"]["gain_mean"] < 0.25,
        "K4_hs_loop_vs_base": paired("ctl_loop", "base"), "K4_hs_loop_vs_ctl_base": paired("ctl_loop", "ctl_base"),
        "hs_ctl_base_vs_base": paired("ctl_base", "base"),
    }
    (OUT / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"WikiText-2 {len(ppl)} x {CTX}; HellaSwag {len(hs)}")
    for k, a in A.items():
        print(f"{k:9} ppl {a['ppl']:7.2f} x{a['ppl_ratio']:.3f} KL {a.get('kl', 0):.3f} top1 {a.get('top1', 1):.1%} "
              f"HS {a['hellaswag']:.1%} gain {a.get('gain_mean', float('nan')):.3f}")
    print(json.dumps(out["readings"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--budget", type=float, default=540)
    a = ap.parse_args()
    if a.smoke:
        smoke()
    elif a.train:
        print("FINISHED" if train(a.steps, a.budget) else "BUDGET (rerun to continue)")
    elif a.eval:
        print("FINISHED" if evaluate(a.steps, a.budget) else "BUDGET (rerun to continue)")
    elif a.summary:
        summary()
