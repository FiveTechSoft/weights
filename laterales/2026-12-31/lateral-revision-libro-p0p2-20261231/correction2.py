"""Segunda correccion C1/C2/C3. Ver PLAN-CORRECCION2.md."""
import json, os, random, string, sys, time

sys.path.insert(0, "/home/hatch/workspace/weights-improvement/weights")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from engine.nanowsp_runtime import NanoWSP
from experiment import extract, logits_for, accuracy, gen_sealed
from correction import delta_dual64, mixed_pairs

here = os.path.dirname(os.path.abspath(__file__))


def c1_fix(model):
    pairs = mixed_pairs()
    used = {p["prompt"] for p in pairs}
    plain = [{"prompt": p["prompt"], "target": p["target"]} for p in pairs]
    rev = []
    for p in pairs:
        u = p["universe"]
        rev.append({"prompt": p["prompt"],
                    "target": u[(u.index(p["target"]) + 1) % len(u)]})
    X, Y, _ = extract(model, plain)
    Xr, Yr, _ = extract(model, rev)
    d, d_rev = delta_dual64(X, Y), delta_dual64(Xr, Yr)
    sealed_c = gen_sealed(2, used)  # misma secuencia, salta impresos
    _, _, pre = extract(model, sealed_c)
    acc, margin = accuracy(model, sealed_c, pre, d)
    acc_rev, _ = accuracy(model, sealed_c, pre, d_rev)
    acc_base, _ = accuracy(model, sealed_c, pre, torch.zeros_like(d))
    prev = json.load(open(os.path.join(here, "results-correccion.json")))["C1_mixto"]
    media = (prev["familias"]["A_digitos"]["acc"]
             + prev["familias"]["B_letras"]["acc"] + acc) / 3
    media_rev = (prev["familias"]["A_digitos"]["control_revuelto"]
                 + prev["familias"]["B_letras"]["control_revuelto"]
                 + acc_rev) / 3
    return {"C_corregida_acc": acc, "C_margen_medio": margin,
            "C_control_revuelto": acc_rev, "C_base": acc_base,
            "C_solape": sum(p["prompt"] in used for p in sealed_c),
            "media_ABC": media, "media_revuelto": media_rev,
            "I": (media - media_rev) / prev["bytes_mixto"] * 1000}


def c2_eta50(model):
    rng = random.Random(2026123300)
    alphabet = string.ascii_letters + string.digits
    prompts, seen = [], set()
    while len(prompts) < 10000:
        p = "".join(rng.choice(alphabet) for _ in range(6)) + ">"
        if p not in seen:
            seen.add(p); prompts.append(p)
    targets = [str(rng.randrange(1, 10)) for _ in range(10000)]
    pairs = [{"prompt": p, "target": t} for p, t in zip(prompts, targets)]
    X, Y, pre = extract(model, pairs)
    checkpoints = [100, 500, 1000, 2000, 5000, 10000]

    def curve(order):
        rows, first100 = [], order[:100]
        for cp in checkpoints:
            idx = order[:cp]
            delta = delta_dual64(X[:, idx], Y[:, idx], eta=50.0)
            sample = idx[::max(1, cp // 500)][:500]
            acc_first, _ = accuracy(model, [pairs[i] for i in first100],
                                    [pre[i] for i in first100], delta)
            acc_sample, _ = accuracy(model, [pairs[i] for i in sample],
                                     [pre[i] for i in sample], delta)
            rows.append({"acumuladas": cp, "primeras100": acc_first,
                         "muestra500": acc_sample,
                         "delta_frobenius": float(torch.norm(delta))})
        return rows

    order1 = list(range(10000))
    order2 = list(range(10000)); random.Random(999).shuffle(order2)
    return {"orden1_eta50": curve(order1), "orden2_eta50": curve(order2)}


def c3_two_step(model):
    chars = [chr(c) for c in range(33, 127) if chr(c) not in "PGB>"]
    rng = random.Random(2026123500)
    rng.shuffle(chars)
    chars = chars[:90]
    chains = [chars[3 * i:3 * i + 3] for i in range(30)]
    pairs = []
    for child, parent, grand in chains:
        pairs.append({"prompt": f"{child}P=", "target": parent})
        pairs.append({"prompt": f"{parent}P=", "target": grand})
    for child, parent, grand in chains[:15]:
        pairs.append({"prompt": f"{child}G=", "target": grand})
    rev = [{"prompt": p["prompt"],
            "target": chains[(i + 1) % 30][2]} for i, p in enumerate(pairs)]
    X, Y, _ = extract(model, pairs)
    Xr, Yr, _ = extract(model, rev)
    deltas = {"principal": delta_dual64(X, Y),
              "control_revuelto": delta_dual64(Xr, Yr)}

    def ask(delta, prompt):
        _, _, pre = extract(model, [{"prompt": prompt, "target": "1"}])
        tid = int(logits_for(model, pre, delta).argmax())
        return model.tokenizer.id_to_char.get(tid, "")

    out = {}
    for name, delta in deltas.items():
        ok, step1_ok = 0, 0
        for child, parent, grand in chains[15:]:
            mid = ask(delta, f"{child}P=")
            step1_ok += int(mid == parent)
            final = ask(delta, f"{mid}P=")
            ok += int(final == grand)
        out[name] = {"abuelo_dos_pasos_acc": 100.0 * ok / 15,
                     "paso1_padre_acc": 100.0 * step1_ok / 15}
    return out


def main():
    t0 = time.perf_counter()
    model = NanoWSP(seed=42)
    out = {"C1_fix": c1_fix(model), "C3_dos_pasos": c3_two_step(model),
           "C2_eta50": c2_eta50(model),
           "cpu_seconds": time.perf_counter() - t0}
    json.dump(out, open(os.path.join(here, "results-correccion2.json"), "w"),
              indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
