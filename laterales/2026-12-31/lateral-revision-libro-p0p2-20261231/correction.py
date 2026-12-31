"""Correccion C0-C3 revision libro. Ver PLAN-CORRECCION.md
(puerta validada con MCP antes de medir). Scratch, repo intacto."""
import importlib.util, json, os, random, shutil, string, sys, time

sys.path.insert(0, "/home/hatch/workspace/weights-improvement/weights")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from engine.nanowsp_runtime import NanoWSP
from experiment import (ETA, LAM, LAYER, extract, delta_primal, delta_dual,
                        logits_for, accuracy, gen_sealed)

here = os.path.dirname(os.path.abspath(__file__))


def delta_dual64(X, Y, eta=ETA, lam=LAM):
    Xd, Yd = X.double(), Y.double()
    d = X.shape[0]
    gram = Xd @ Xd.t() + lam * torch.eye(d, dtype=torch.float64)
    return (eta * Yd @ Xd.t()
            @ torch.linalg.solve(gram, torch.eye(d, dtype=torch.float64))).float()


# ---------- C0 ----------
def make_patched_copies():
    """Copia parcheada en scratch de ambos runtimes + parche .patch."""
    outdir = os.path.join(here, "patched")
    os.makedirs(outdir, exist_ok=True)
    src = "/home/hatch/workspace/weights-improvement/weights/engine/"
    # NanoWSP
    txt = open(src + "nanowsp_runtime.py", encoding="utf-8").read()
    old = '''        """Imprint multiple associations simultaneously via Moore-Penrose pseudo-inverse.
        Cancels out cross-talk between memories via (X^T X + lambda I)^-1.
        Delta W = eta * Y @ (X^T X + lambda I)^-1 X^T
        """'''
    new = '''        """Imprint multiple associations simultaneously via regularized
        least squares (ridge), not the unregularized Moore-Penrose
        pseudo-inverse. Dual form, same regularized solution:
        Delta W = eta * Y @ X^T (X X^T + lambda I)^-1, computed in
        float64 with a linear solve (no explicit inverse); the Gram
        matrix is d_ff x d_ff instead of M x M.
        """'''
    assert old in txt; txt = txt.replace(old, new)
    old = '''        if ridge_lambda > 0.0:
            M = X.shape[1]
            XtX = torch.matmul(X.t(), X) + ridge_lambda * torch.eye(M)
            X_pinv = torch.matmul(torch.linalg.inv(XtX), X.t())  # [M, d_ff]
        else:
            X_pinv = torch.pinverse(X)  # [M, d_ff]

        delta = eta * torch.matmul(Y, X_pinv)  # [d_model, d_ff]'''
    new = '''        if ridge_lambda > 0.0:
            Xd, Yd = X.double(), Y.double()
            d = X.shape[0]
            gram = Xd @ Xd.t() + ridge_lambda * torch.eye(d, dtype=torch.float64)
            delta = (eta * Yd @ Xd.t() @ torch.linalg.solve(
                gram, torch.eye(d, dtype=torch.float64))).float()
        else:
            delta = eta * torch.matmul(Y, torch.pinverse(X))  # [d_model, d_ff]'''
    assert old in txt; txt = txt.replace(old, new)
    open(os.path.join(outdir, "nanowsp_runtime.py"), "w").write(txt)
    # NanoWSP2
    txt2 = open(src + "nanowsp2_runtime.py", encoding="utf-8").read()
    old2 = '''        # Inversion with Tikhonov regularization
        KtK = torch.matmul(K.t(), K)
        unreg_cond = float(torch.linalg.cond(KtK).item())
        inv_gram = torch.linalg.inv(KtK + reg_lambda * C0)
        reg_cond = float(torch.linalg.cond(KtK + reg_lambda * C0).item())

        # Delta W = eta * (V - W0 @ K) @ inv_gram @ K^T
        residual = V - torch.matmul(W0, K)
        delta = eta * torch.matmul(torch.matmul(residual, inv_gram), K.t())'''
    new2 = '''        # Regularized least squares; dual form when C0 = I (default):
        # (K^T K + lambda I)^-1 K^T = K^T (K K^T + lambda I)^-1, solved
        # in float64 without explicit inverse, Gram d_ff x d_ff.
        KtK = torch.matmul(K.t(), K)
        unreg_cond = float(torch.linalg.cond(KtK).item())
        reg_cond = float(torch.linalg.cond(KtK + reg_lambda * C0).item())
        residual = V - torch.matmul(W0, K)
        if torch.equal(C0, torch.eye(M, dtype=C0.dtype)):
            Kd, Rd = K.double(), residual.double()
            d = K.shape[0]
            gram = Kd @ Kd.t() + reg_lambda * torch.eye(d, dtype=torch.float64)
            delta = (eta * Rd @ Kd.t() @ torch.linalg.solve(
                gram, torch.eye(d, dtype=torch.float64))).float()
        else:
            delta = eta * residual @ torch.linalg.solve(
                KtK + reg_lambda * C0, K.t())'''
    assert old2 in txt2; txt2 = txt2.replace(old2, new2)
    open(os.path.join(outdir, "nanowsp2_runtime.py"), "w").write(txt2)
    return outdir


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def c0(model, X, Y, sealed_a, pre_a):
    rows = []
    for M in (10, 100, 900, 3000):
        g = torch.Generator().manual_seed(777 + M)
        Xx = torch.randn(128, M, generator=g)
        Xx = Xx / torch.norm(Xx, dim=0, keepdim=True)
        Yy = torch.randn(64, M, generator=g)
        Yy = Yy / torch.norm(Yy, dim=0, keepdim=True)
        ref = delta_primal(Xx.double(), Yy.double()).float()
        dd = delta_dual64(Xx, Yy)
        row = {"M": M,
               "rel_dual64_vs_ref64": float(torch.norm(dd - ref) / torch.norm(ref))}
        ts = []
        for _ in range(3):
            t0 = time.perf_counter(); delta_dual64(Xx, Yy)
            ts.append(time.perf_counter() - t0)
        row["t_dual64_s"] = sorted(ts)[1]
        rows.append(row)
    d = delta_dual64(X, Y)
    ref = delta_primal(X.double(), Y.double()).float()
    acc, margin = accuracy(model, sealed_a, pre_a, d)
    pred = logits_for(model, pre_a, d).argmax(1).tolist()
    pred_ref = logits_for(model, pre_a, ref).argmax(1).tolist()
    err = torch.norm(d @ X - ETA * Y, dim=0)
    sens = {}
    for rel_noise in (1e-3, 1e-2):
        g = torch.Generator().manual_seed(4242)
        noise = torch.randn(d.shape, generator=g)
        noise = noise / torch.norm(noise) * torch.norm(d) * rel_noise
        sens[str(rel_noise)], _ = accuracy(model, sealed_a, pre_a, d + noise)
    # copias parcheadas
    outdir = make_patched_copies()
    pairs = json.load(open(os.path.join(here, "pairs-principal.json")))
    mod = load_module("nanowsp_patched", os.path.join(outdir, "nanowsp_runtime.py"))
    m2 = mod.NanoWSP(seed=42)
    m2.imprint_associative_batch([(p["prompt"], p["target"]) for p in pairs],
                                 layer_idx=1, eta=ETA)
    dm = m2.weights["layers.1.mlp_out.weight"] - model.weights["layers.1.mlp_out.weight"]
    acc_patched, _ = accuracy(model, sealed_a, pre_a, dm)
    mod2 = load_module("nanowsp2_patched", os.path.join(outdir, "nanowsp2_runtime.py"))
    m3 = mod2.NanoWSP2(seed=42)
    r3 = m3.imprint_associative_batch([(p["prompt"], p["target"]) for p in pairs[:50]],
                                      layer_idx=1, eta=ETA)
    return {"sintetico": rows, "real_rel_vs_ref64":
            float(torch.norm(d - ref) / torch.norm(ref)),
            "acc_sellado_A": acc, "margen_medio": margin,
            "predicciones_identicas_ref": sum(int(a == b) for a, b in zip(pred, pred_ref)),
            "error_asociacion_medio": float(err.mean()),
            "error_asociacion_max": float(err.max()),
            "sensibilidad_ruido_rel": sens,
            "parcheado_nanowsp_acc_A": acc_patched,
            "parcheado_nanowsp_delta_rel_vs_ref":
                float(torch.norm(dm - ref) / torch.norm(ref)),
            "parcheado_nanowsp2_smoke50": r3.get("status")}


# ---------- C1 ----------
def mixed_pairs(seed0=2026123400):
    pairs, used = [], set()

    def add(universe, n, tag):
        per, i = {}, 0
        while sum(per.values()) < n:
            r = random.Random(seed0 + tag * 100000 + i); i += 1
            ans = r.choice(universe)
            if per.get(ans, 0) >= math_ceil(n, len(universe)):
                continue
            present = [c for c in universe if c != ans]
            r.shuffle(present)
            p = "".join(present) + "="
            if p in used:
                continue
            used.add(p); per[ans] = per.get(ans, 0) + 1
            pairs.append({"prompt": p, "target": ans, "universe": universe})

    def math_ceil(a, b):
        return -(-a // b)

    add([str(d) for d in range(1, 10)], 300, 1)
    add(list("abcdefghi"), 300, 2)
    for j, nn in enumerate((5, 6, 7, 8, 10)):
        universe = [str(d) for d in range(0, 10)] if nn == 10 \
            else [str(d) for d in range(1, nn + 1)]
        add(universe, 60, 3 + j)
    random.Random(11).shuffle(pairs)
    return pairs


def c1(model):
    pairs = mixed_pairs()
    used = {p["prompt"] for p in pairs}
    plain = [{"prompt": p["prompt"], "target": p["target"]} for p in pairs]
    rev = []
    for p in pairs:
        u = p["universe"]
        rev.append({"prompt": p["prompt"],
                    "target": u[(u.index(p["target"]) + 1) % len(u)]})
    json.dump(plain, open(os.path.join(here, "pairs-mixto.json"), "w"))
    json.dump(rev, open(os.path.join(here, "pairs-mixto-revuelto.json"), "w"))
    X, Y, _ = extract(model, plain)
    Xr, Yr, _ = extract(model, rev)
    d, d_rev = delta_dual64(X, Y), delta_dual64(Xr, Yr)
    d2 = delta_dual64(X, Y)
    fams = {}
    used_principal = {p["prompt"] for p in json.load(
        open(os.path.join(here, "pairs-principal.json")))}
    for fam, name in ((0, "A_digitos"), (1, "B_letras"), (2, "C_cardinalidad"),
                      (3, "D_mayusculas_retenido")):
        sealed = gen_sealed(fam, used_principal)  # mismas selladas del principal
        _, _, pre = extract(model, sealed)
        acc, margin = accuracy(model, sealed, pre, d)
        acc_rev, _ = accuracy(model, sealed, pre, d_rev)
        acc_base, _ = accuracy(model, sealed, pre, torch.zeros_like(d))
        fams[name] = {"acc": acc, "margen_medio": margin,
                      "control_revuelto": acc_rev, "base": acc_base,
                      "solape_imprint_mixto":
                          sum(p["prompt"] in used for p in sealed)}
        if name == "A_digitos":
            fams[name]["determinismo_identico"] = (
                logits_for(model, pre, d).argmax(1).tolist()
                == logits_for(model, pre, d2).argmax(1).tolist())
    media = sum(fams[n]["acc"] for n in ("A_digitos", "B_letras", "C_cardinalidad")) / 3
    media_rev = sum(fams[n]["control_revuelto"]
                    for n in ("A_digitos", "B_letras", "C_cardinalidad")) / 3
    bytes_mix = os.path.getsize(os.path.join(here, "pairs-mixto.json"))
    return {"familias": fams, "media_ABC": media, "media_revuelto": media_rev,
            "bytes_mixto": bytes_mix,
            "I": (media - media_rev) / bytes_mix * 1000}


# ---------- C2 ----------
def c2(model):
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
        rows = []
        first100 = order[:100]
        for cp in checkpoints:
            idx = order[:cp]
            delta = delta_dual64(X[:, idx], Y[:, idx])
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
    return {"orden1_reensayo": curve(order1), "orden2_reensayo": curve(order2)}


# ---------- C3 ----------
def c3(model):
    chars = [chr(c) for c in range(33, 127) if chr(c) not in "PGB>"]
    rng = random.Random(2026123500)
    rng.shuffle(chars)
    chars = chars[:90]
    chains = [chars[3 * i:3 * i + 3] for i in range(30)]  # hijo,padre,abuelo
    pairs = []
    for child, parent, grand in chains:
        pairs.append({"prompt": f"{child}P=", "target": parent})
        pairs.append({"prompt": f"{parent}P=", "target": grand})
    for child, parent, grand in chains[:15]:
        pairs.append({"prompt": f"{child}G=", "target": grand})
    sealed = [{"prompt": f"{c}G=", "target": g} for c, p, g in chains[15:]]
    rev = [{"prompt": p["prompt"],
            "target": chains[(i + 1) % 30][2]} for i, p in enumerate(pairs)]
    X, Y, _ = extract(model, pairs)
    Xr, Yr, _ = extract(model, rev)
    _, _, pre = extract(model, sealed)
    _, _, pre_pairs = extract(model, pairs)
    d, d_rev = delta_dual64(X, Y), delta_dual64(Xr, Yr)
    acc, margin = accuracy(model, sealed, pre, d)
    acc_rev, _ = accuracy(model, sealed, pre, d_rev)
    acc_base, _ = accuracy(model, sealed, pre, torch.zeros_like(d))
    acc_imprinted, _ = accuracy(model, pairs, pre_pairs, d)
    return {"cadenas": 30, "pares_impresos": len(pairs),
            "abuelo_sellado_acc": acc, "margen_medio": margin,
            "control_revuelto": acc_rev, "base": acc_base,
            "constante": 100.0 * sum(p["target"] == sealed[0]["target"]
                                     for p in sealed) / len(sealed),
            "acierto_sobre_impreso": acc_imprinted,
            "ejemplos_sellados": sealed[:3]}


def main():
    t0 = time.perf_counter()
    model = NanoWSP(seed=42)
    pairs = json.load(open(os.path.join(here, "pairs-principal.json")))
    X, Y, _ = extract(model, pairs)
    sealed_a = gen_sealed(0, {p["prompt"] for p in pairs})
    _, _, pre_a = extract(model, sealed_a)
    out = {"C0_dual64_parche": c0(model, X, Y, sealed_a, pre_a),
           "C1_mixto": c1(model),
           "C3_composicion": c3(model),
           "C2_reensayo": c2(model),
           "cpu_seconds": time.perf_counter() - t0}
    json.dump(out, open(os.path.join(here, "results-correccion.json"), "w"),
              indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False)[:9000])


if __name__ == "__main__":
    main()
