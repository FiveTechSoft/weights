"""Row 56 (lab/probes/loop_repeat/PLAN.md): a block of Qwen3.5 0.8B's layers run again, no training, no weight change.

    python lab/probes/loop_repeat/run.py [--budget 540]     # resumable: stops cleanly after ~budget s, rerun continues
    python lab/probes/loop_repeat/run.py --summary          # tables + readings from the finished partial file

CPU, bf16, no cache. The same layer objects are called again in the order of each arm; config.layer_types and
num_hidden_layers follow the order so each layer gets its own mask type.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
MDIR = ROOT / "hf_cache" / "qwen35-08b-hf"
OUT = ROOT / "lab" / "runs" / "loop_repeat"
PART = OUT / "partial.jsonl"

R = lambda a, b: list(range(a, b + 1))  # noqa: E731
ARMS = {
    "base": R(0, 23),
    "mid8x2": R(0, 15) + R(8, 23),
    "mid8x3": R(0, 15) + R(8, 15) + R(8, 23),
    "span16x2": R(0, 19) + R(4, 23),
    "early8x2": R(0, 7) + R(0, 23),
    "late8x2": R(0, 23) + R(16, 23),
}
N_CHUNKS, CTX, N_HS = 32, 512, 200


def load():
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    model = AutoModelForCausalLM.from_pretrained(str(MDIR), dtype=torch.bfloat16).eval()
    core = model.model.language_model if hasattr(model.model, "language_model") else model.model
    return model, core, Tokenizer.from_file(str(MDIR / "tokenizer.json"))


class Order:
    def __init__(self, core):
        self.core, self.layers, self.types = core, list(core.layers), list(core.config.layer_types)
        self.n = core.config.num_hidden_layers

    def set(self, order):
        self.core.layers = torch.nn.ModuleList([self.layers[i] for i in order])
        self.core.config.layer_types = [self.types[i] for i in order]
        self.core.config.num_hidden_layers = len(order)


def done_keys():
    if not PART.exists():
        return set()
    return {(r["kind"], r["i"]) for r in map(json.loads, PART.read_text(encoding="utf-8").splitlines())}


def hellaswag_tasks():
    lines = (ROOT / "data" / "bench" / "hellaswag_val_full.txt").read_text(encoding="utf-8").splitlines()
    return [(lines[6 * k], int(lines[6 * k + 1]), lines[6 * k + 2: 6 * k + 6]) for k in range(N_HS)]


@torch.no_grad()
def logits(model, ids):
    return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float()


def run(budget):
    OUT.mkdir(parents=True, exist_ok=True)
    have = done_keys()
    t0 = time.time()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))
    model, core, tok = load()
    order = Order(core)
    assert order.n == 24, order.n
    text = (ROOT / "data" / "bench" / "wikitext2_test.txt").read_text(encoding="utf-8")
    ids = tok.encode(text, add_special_tokens=False).ids
    with PART.open("a", encoding="utf-8") as fh:
        for i in range(N_CHUNKS):
            if ("ppl", i) in have:
                continue
            x = ids[i * CTX:(i + 1) * CTX]
            tgt = torch.tensor(x[1:])
            rec, base_lp = {"kind": "ppl", "i": i}, None
            for arm, o in ARMS.items():
                order.set(o)
                lp = torch.log_softmax(logits(model, x)[:-1], -1)
                nll = float(-lp.gather(1, tgt[:, None]).sum())
                if arm == "base":
                    base_lp = lp
                    rec[arm] = {"nll": nll, "n": len(tgt)}
                else:
                    kl = float((base_lp.exp() * (base_lp - lp)).sum(-1).sum())
                    top = int((base_lp.argmax(-1) == lp.argmax(-1)).sum())
                    rec[arm] = {"nll": nll, "n": len(tgt), "kl_sum": kl, "top1": top}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"ppl chunk {i + 1}/{N_CHUNKS} ({time.time() - t0:.0f} s)", flush=True)
            if time.time() - t0 > budget:
                return False
        for k, (ctx, label, ends) in enumerate(hellaswag_tasks()):
            if ("hs", k) in have:
                continue
            c_ids = tok.encode(ctx, add_special_tokens=False).ids
            seqs = [(c_ids + tok.encode(" " + e, add_special_tokens=False).ids) for e in ends]
            rec = {"kind": "hs", "i": k, "label": label}
            for arm, o in ARMS.items():
                order.set(o)
                # the 4 endings in one batch, right-padded: causal attention and the linear-attention recurrence
                # never let a later (pad) position change an earlier one
                L = max(map(len, seqs))
                batch = torch.tensor([s + [s[-1]] * (L - len(s)) for s in seqs])
                with torch.no_grad():
                    lg = model(input_ids=batch, use_cache=False).logits.float()
                scores = []
                for j, s in enumerate(seqs):
                    lp = torch.log_softmax(lg[j, :len(s) - 1], -1)
                    t = torch.tensor(s[1:])
                    tok_lp = lp.gather(1, t[:, None])[:, 0][len(c_ids) - 1:]
                    scores.append(float(tok_lp.mean()))
                rec[arm] = {"pick": int(max(range(4), key=lambda j: scores[j]))}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if (k + 1) % 10 == 0:
                print(f"hellaswag {k + 1}/{N_HS} ({time.time() - t0:.0f} s)", flush=True)
            if time.time() - t0 > budget:
                return False
    order.set(ARMS["base"])
    return True


def binom_two_sided(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p = sum(math.comb(n, j) for j in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summary():
    recs = [json.loads(l) for l in PART.read_text(encoding="utf-8").splitlines()]
    ppl = [r for r in recs if r["kind"] == "ppl"]
    hs = [r for r in recs if r["kind"] == "hs"]
    out = {"n_chunks": len(ppl), "ctx": CTX, "n_hellaswag": len(hs), "arms": {}}
    base_ppl = math.exp(sum(r["base"]["nll"] for r in ppl) / sum(r["base"]["n"] for r in ppl))
    base_hs = [r["base"]["pick"] == r["label"] for r in hs]
    for arm in ARMS:
        n = sum(r[arm]["n"] for r in ppl)
        p = math.exp(sum(r[arm]["nll"] for r in ppl) / n)
        a = {"layer_passes": len(ARMS[arm]), "ppl": p, "ppl_ratio": p / base_ppl}
        if arm != "base":
            a["kl"] = sum(r[arm]["kl_sum"] for r in ppl) / n
            a["top1"] = sum(r[arm]["top1"] for r in ppl) / n
        ok = [r[arm]["pick"] == r["label"] for r in hs]
        a["hellaswag"] = sum(ok) / max(len(ok), 1)
        if arm != "base":
            w = sum(1 for x, y in zip(ok, base_hs) if x and not y)
            l = sum(1 for x, y in zip(ok, base_hs) if y and not x)
            a["hs_won_lost"] = [w, l]
            a["hs_p"] = binom_two_sided(w, l)
            a["tolerated"] = a["ppl_ratio"] <= 1.10 and not (l > w and a["hs_p"] < 0.05)
        out["arms"][arm] = a
    A = out["arms"]
    out["readings"] = {
        "L1_any_tolerated": any(A[k].get("tolerated") for k in A if k != "base"),
        "L2_kl_order": sorted(["early8x2", "mid8x2", "late8x2"], key=lambda k: A[k]["kl"]),
        "L2_early_and_late_above_mid": A["early8x2"]["kl"] > A["mid8x2"]["kl"] and A["late8x2"]["kl"] > A["mid8x2"]["kl"],
        "L3_more_passes_and_longer_block_raise_kl": A["mid8x3"]["kl"] > A["mid8x2"]["kl"] and A["span16x2"]["kl"] > A["mid8x2"]["kl"],
    }
    (OUT / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"WikiText-2 {len(ppl)} x {CTX} tokens; HellaSwag {len(hs)} tasks")
    print(f"{'arm':10} {'passes':>6} {'ppl':>8} {'xbase':>6} {'KL':>7} {'top1':>6} {'HS':>6} {'won/lost':>9} {'p':>7}")
    for k, a in A.items():
        print(f"{k:10} {a['layer_passes']:6} {a['ppl']:8.2f} {a['ppl_ratio']:6.2f} {a.get('kl', 0):7.3f} "
              f"{a.get('top1', 1):6.1%} {a['hellaswag']:6.1%} {str(a.get('hs_won_lost', '')):>9} {a.get('hs_p', 1):7.3g}")
    print(json.dumps(out["readings"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=540)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    else:
        print("FINISHED" if run(a.budget) else "BUDGET (rerun to continue)")
