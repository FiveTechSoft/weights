"""Row 58 (lab/probes/littlebit_nano/PLAN.md): LittleBit on nanoGPT Shakespeare-char, CPU.

    python lab/probes/littlebit_nano/run.py --smoke            # time 5 QAT steps at 0.55 (nothing saved)
    python lab/probes/littlebit_nano/run.py --static           # original, sign1, svd and lb_init at every target
    python lab/probes/littlebit_nano/run.py --qat [--budget s] # QAT per target, resumable (state every 100 steps)
    python lab/probes/littlebit_nano/run.py --summary          # tables + readings -> lab/runs/littlebit_nano/results.json

lb_init goes through the same function `step binary_factor` uses (engine.littlebit.compress_state_dict).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
from engine import littlebit as lb  # noqa: E402
from engine.nanogpt_runtime import GPTConfig, NanoGPT  # noqa: E402

CKPT = ROOT / "models" / "nanogpt_shakespeare_char" / "model.safetensors"
TXT = ROOT / "lab" / "data" / "shakespeare_char" / "input.txt"
OUT = ROOT / "lab" / "runs" / "littlebit_nano"
TARGETS = (1.0, 0.55, 0.3, 0.2)
STEPS, BATCH, CTX, LR, WARM, LAMBDA, SEED = 1500, 32, 256, 5e-4, 0.02, 10.0, 0
PROMPT = "ROMEO:\n"


def data():
    text = TXT.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(ids))
    return ids[:n], ids[n:], chars


def load_model():
    m = NanoGPT(GPTConfig(bias=False))
    m.load_checkpoint(CKPT)
    m.model.eval()
    return m


def linear_names(model):
    return [n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear) and n.startswith("transformer.h.")]


@torch.no_grad()
def val_eval(model, val, ref_top=None):
    """Mean cross-entropy over every non-overlapping 256-char val window; top-1 per position (and agreement)."""
    n = (len(val) - 1) // CTX
    X = torch.stack([val[i * CTX:(i + 1) * CTX] for i in range(n)])
    Y = torch.stack([val[i * CTX + 1:(i + 1) * CTX + 1] for i in range(n)])
    tot, tops = 0.0, []
    for k in range(0, n, 32):
        lg, _ = model(X[k:k + 32], Y[k:k + 32])
        tot += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), Y[k:k + 32].reshape(-1), reduction="sum"))
        tops.append(lg.argmax(-1))
    top = torch.cat(tops)
    out = {"val_loss": tot / Y.numel(), "n_chars": int(Y.numel())}
    if ref_top is not None:
        out["top1_agree"] = float((top == ref_top).float().mean())
    return out, top


@torch.no_grad()
def sample(model, chars, n=300):
    stoi = {c: i for i, c in enumerate(chars)}
    g = torch.Generator().manual_seed(SEED)
    idx = torch.tensor([[stoi[c] for c in PROMPT]])
    for _ in range(n):
        lg, _ = model(idx[:, -CTX:], torch.zeros_like(idx[:, -CTX:]))
        p = F.softmax(lg[0, -1] / 0.8, -1)
        v, _ = torch.topk(p, min(200, p.numel()))
        p[p < v[-1]] = 0
        idx = torch.cat([idx, torch.multinomial(p / p.sum(), 1, generator=g)[None]], 1)
    return "".join(chars[i] for i in idx[0].tolist())


def with_state(sd):
    m = load_model()
    m.model.load_state_dict({k: v for k, v in sd.items() if k != "lm_head.weight"}, strict=False)
    m.model.transformer.wte.weight = m.model.lm_head.weight
    return m.model.eval()


def sign1(sd, names):
    out = dict(sd)
    for n in names:
        W = sd[n + ".weight"].float()
        out[n + ".weight"] = torch.where(W >= 0, 1.0, -1.0) * W.abs().mean(1, keepdim=True)
    return out


def static():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    _, val, chars = data()
    teacher = load_model().model
    names = linear_names(teacher)
    sd = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    res = {}
    r, top = val_eval(teacher, val)
    res["original"] = {**r, "sample": sample(teacher, chars)}
    print(f"original val {r['val_loss']:.4f}", flush=True)
    m = with_state(sign1(sd, names))
    r, _ = val_eval(m, val, top)
    res["sign1"] = {**r, "bpw": sum(16 * (W.shape[0]) + W.numel() for W in (sd[n + '.weight'] for n in names))
                    / sum(sd[n + '.weight'].numel() for n in names), "sample": sample(m, chars)}
    print(f"sign1 val {r['val_loss']:.4f}", flush=True)
    for b in TARGETS:
        for method, arm in (("svd", "svd"), ("littlebit", "lb_init")):
            new, rep = lb.compress_state_dict(sd, bits=b, method=method)
            m = with_state(new)
            r, _ = val_eval(m, val, top)
            res[f"{arm}@{b}"] = {**r, "bpw": rep["bpw_weighted"], "energy_kept": rep["energy_kept_weighted"],
                                 "n_matrices": rep["n_matrices"], "skipped": len(rep["skipped"]),
                                 "ranks": sorted({x["rank"] for x in rep["matrices"]}), "sample": sample(m, chars)}
            print(f"{arm}@{b} val {r['val_loss']:.4f} top1 {r['top1_agree']:.3f} energy {rep['energy_kept_weighted']:.3f}",
                  flush=True)
    (OUT / "static.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def student_of(b):
    m = load_model().model
    for p in m.parameters():
        p.requires_grad_(False)
    for n in linear_names(m):
        parent, attr = n.rsplit(".", 1)
        mod = m.get_submodule(n)
        r = lb.rank_for_bpw(mod.weight.shape[0], mod.weight.shape[1], b)
        setattr(m.get_submodule(parent), attr, lb.LittleBitLinear(mod.weight.detach(), mod.bias, r))
    return m


def block_outputs(model):
    acts = []
    hooks = [blk.register_forward_hook(lambda mod, i, o: acts.append(o)) for blk in model.transformer.h]
    return acts, hooks


def lr_at(s):
    w = int(WARM * STEPS)
    if s < w:
        return LR * (s + 1) / w
    return LR * 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, STEPS - w)))


def batches(train):
    g = torch.Generator().manual_seed(SEED)
    for _ in range(STEPS):
        ix = torch.randint(len(train) - CTX - 1, (BATCH,), generator=g)
        yield torch.stack([train[i:i + CTX] for i in ix]), torch.stack([train[i + 1:i + CTX + 1] for i in ix])


def qat(budget, smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(SEED)
    train, val, chars = data()
    teacher = load_model().model
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_acts, _ = block_outputs(teacher)
    for b in ((0.55,) if smoke else TARGETS):
        ck = OUT / f"qat_{b}.pt"
        if not smoke and ck.exists() and torch.load(ck)["step"] >= STEPS:
            continue
        student = student_of(b).train()
        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=LR, betas=(0.9, 0.999))
        s, log = 0, []
        if not smoke and ck.exists():
            st = torch.load(ck)
            student.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            s, log = st["step"], st["log"]
        s_acts, _ = block_outputs(student)
        for k, (x, y) in enumerate(batches(train)):
            if k < s:
                continue
            for gq in opt.param_groups:
                gq["lr"] = lr_at(k)
            t_acts.clear(); s_acts.clear()
            with torch.no_grad():
                tl, _ = teacher(x, y)
            sl, _ = student(x, y)
            kl = F.kl_div(F.log_softmax(sl, -1), F.log_softmax(tl, -1), log_target=True, reduction="batchmean") / CTX
            mse = sum(F.mse_loss(a, t) for a, t in zip(s_acts, t_acts)) / len(s_acts)
            loss = kl + LAMBDA * mse
            opt.zero_grad(); loss.backward(); opt.step()
            log.append([float(kl), float(mse)])
            s = k + 1
            if smoke and s == 5:
                print(f"smoke: 5 steps at 0.55 in {time.time() - t0:.1f} s, kl {log[-1][0]:.3f} mse {log[-1][1]:.4f}")
                return True
            if s % 100 == 0 or s == STEPS:
                torch.save({"model": student.state_dict(), "opt": opt.state_dict(), "step": s, "log": log}, ck)
                print(f"qat {b} step {s}/{STEPS} kl {sum(x[0] for x in log[-100:]) / len(log[-100:]):.4f} "
                      f"mse {sum(x[1] for x in log[-100:]) / len(log[-100:]):.5f} ({time.time() - t0:.0f} s)", flush=True)
                if time.time() - t0 > budget and s < STEPS:
                    return False
        student.eval()
        _, top = val_eval(teacher, val)
        r, _ = val_eval(student, val, top)
        res = {**r, "bpw": b, "sample": sample(student, chars), "train_log_first_last": [log[0], log[-1]]}
        (OUT / f"qat_{b}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"lb_qat@{b} val {r['val_loss']:.4f} top1 {r['top1_agree']:.3f}", flush=True)
    return True


def summary():
    st = json.loads((OUT / "static.json").read_text(encoding="utf-8"))
    q = {b: json.loads((OUT / f"qat_{b}.json").read_text(encoding="utf-8")) for b in TARGETS}
    orig = st["original"]["val_loss"]
    rows = {"original": {"val_loss": orig}, "sign1": {k: st["sign1"][k] for k in ("val_loss", "top1_agree", "bpw")}}
    for b in TARGETS:
        for arm in ("svd", "lb_init"):
            rows[f"{arm}@{b}"] = {k: st[f"{arm}@{b}"][k] for k in ("val_loss", "top1_agree", "bpw", "energy_kept", "ranks")}
        rows[f"lb_qat@{b}"] = {k: q[b][k] for k in ("val_loss", "top1_agree")}
    L = lambda a, b: rows[f"{a}@{b}"]["val_loss"]  # noqa: E731
    readings = {
        "B1_init_collapses": all(L("lb_init", b) >= 2.5 for b in (0.55, 0.3, 0.2)),
        "B2_qat_recovers": L("lb_qat", 1.0) - orig <= 0.15 and L("lb_qat", 0.55) - orig <= 0.30,
        "B3_cliff_0.3_to_0.2": (L("lb_qat", 0.2) - L("lb_qat", 0.3)) > (L("lb_qat", 0.3) - L("lb_qat", 0.55)),
        "B4_init_minus_svd": {b: L("lb_init", b) - L("svd", b) for b in TARGETS},
        "B5_qat1_better_than_sign1": L("lb_qat", 1.0) < rows["sign1"]["val_loss"],
    }
    out = {"rows": rows, "readings": readings,
           "samples": {k: (st[k]["sample"] if k in st else q[float(k.split('@')[1])]["sample"])
                       for k in ["original", "sign1"] + [f"{a}@{b}" for b in TARGETS for a in ("lb_init", "lb_qat")]}}
    (OUT / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in rows.items():
        print(f"{k:14} val {v['val_loss']:.4f}  top1 {v.get('top1_agree', 1):.3f}  bpw {v.get('bpw', float('nan')):.3f}")
    print(json.dumps(readings))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in ("smoke", "static", "qat", "summary"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--budget", type=float, default=1e9)
    a = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))
    if a.smoke:
        qat(0, smoke=True)
    elif a.static:
        static()
    elif a.qat:
        print("FINISHED" if qat(a.budget) else "BUDGET (rerun to continue)")
    elif a.summary:
        summary()
