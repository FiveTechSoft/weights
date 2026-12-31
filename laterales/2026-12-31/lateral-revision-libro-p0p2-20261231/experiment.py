"""Lateral revision libro P0-P2 (2026-12-31). Ver PLAN.md (puerta
validada con MCP antes de medir). Modos:
  gen   genera pares P1 principal/revuelto y el .wspl principal
  main  P0 dual, P1 familias selladas, P2 acumulativa 10.000
Todo en scratch; repo weights solo se lee (import del runtime).
"""
import json, math, os, random, string, sys, time

sys.path.insert(0, "/home/hatch/workspace/weights-improvement/weights")
import torch
from engine.nanowsp_runtime import NanoWSP, rms_norm

here = os.path.dirname(os.path.abspath(__file__))
ETA, LAM, LAYER = 5.0, 1e-4, 1


# ---------- datos P1 ----------
def gen_pairs(seed0, n_per=100):
    pairs, used = [], set()
    per = {d: 0 for d in range(1, 10)}
    i = 0
    while len(pairs) < 9 * n_per:
        r = random.Random(seed0 + i); i += 1
        ans = r.randrange(1, 10)
        if per[ans] >= n_per:
            continue
        present = [d for d in range(1, 10) if d != ans]
        r.shuffle(present)
        p = "".join(map(str, present)) + "="
        if p in used:
            continue
        used.add(p); per[ans] += 1
        pairs.append({"prompt": p, "target": str(ans)})
    random.Random(11).shuffle(pairs)
    return pairs


def gen_sealed(family, used_prompts, n=100):
    """100 selladas por familia, permutaciones nunca impresas."""
    out, seen = [], set()
    i = 0
    while len(out) < n:
        r = random.Random(2026123200 + 1000 * family + i); i += 1
        if family == 0:      # A digitos 1-9
            universe = [str(d) for d in range(1, 10)]
        elif family == 1:    # B letras a-i
            universe = list("abcdefghi")
        elif family == 3:    # D mayusculas A-I
            universe = list("ABCDEFGHI")
        else:                # C cardinalidades variables
            nn = [5, 6, 7, 8, 10][len(out) % 5]
            universe = [str(d) for d in range(0, 10)] if nn == 10 \
                else [str(d) for d in range(1, nn + 1)]
        ans = r.choice(universe)
        present = [c for c in universe if c != ans]
        r.shuffle(present)
        p = "".join(present) + "="
        if p in used_prompts or p in seen:
            continue
        seen.add(p)
        out.append({"prompt": p, "target": ans})
    return out


def mode_gen():
    pairs = gen_pairs(2026123111)
    json.dump(pairs, open(os.path.join(here, "pairs-principal.json"), "w"))
    rev = [{"prompt": p["prompt"],
            "target": str(int(p["target"]) % 9 + 1)} for p in pairs]
    json.dump(rev, open(os.path.join(here, "pairs-revuelto.json"), "w"))
    wspl = f"""# P1 principal revision libro 2026-12-31: NanoWSP + imprint_batch
experiment revision_p1_principal:
    model: NanoWSP
    objective: program_sudoku_missing_digit_deduction_into_weights
    budgets:
        max_modified_weights = 200000
        target_parameter_fraction = 1.0
        max_delta_norm = 100.0
        allow_write = true
    steps:
        step init_architecture model=NanoWSP layers=2 d_model=64 heads=2 d_ff=128 vocab=100 seed=42 out={here}/base.safetensors
        step imprint_batch file={here}/pairs-principal.json layer=1 eta=5.0 out={here}/model-principal.safetensors
"""
    open(os.path.join(here, "principal.wspl"), "w").write(wspl)
    print("pairs", len(pairs), "wspl ok")


# ---------- algebra imprint ----------
def extract(model, pairs):
    """Claves k (unitarias), valores v, y precomputo exacto de logits."""
    keys, vals, pre = [], [], []
    for p in pairs:
        ids = model.tokenizer.encode(p["prompt"], add_bos=True)
        _, tr = model.forward(ids, return_hidden=True)
        hidden = tr[f"layer_{LAYER}_mlp_hidden"][0, -1, :].clone()
        k = hidden / max(float(torch.norm(hidden)), 1e-6)
        keys.append(k)
        tid = model.tokenizer.encode(p["target"], add_bos=False)[0]
        v = model.weights["output.weight"][tid].clone()
        vals.append(v / max(float(torch.norm(v)), 1e-6))
        pre.append((tr[f"layer_{LAYER}_after_attn"][0, -1, :].clone(), hidden))
    return torch.stack(keys, 1), torch.stack(vals, 1), pre


def delta_primal(X, Y, eta=ETA, lam=LAM):
    M = X.shape[1]
    gram = X.t() @ X + lam * torch.eye(M, dtype=X.dtype)
    return eta * Y @ torch.linalg.solve(gram, X.t())


def delta_dual(X, Y, eta=ETA, lam=LAM):
    d = X.shape[0]
    gram = X @ X.t() + lam * torch.eye(d, dtype=X.dtype)
    return eta * Y @ X.t() @ torch.linalg.solve(gram, torch.eye(d, dtype=X.dtype))


def logits_for(model, pre, delta):
    W0 = model.weights[f"layers.{LAYER}.mlp_out.weight"]
    H = torch.stack([h for h, _ in pre])          # [N, d_model]
    Hid = torch.stack([x for _, x in pre])        # [N, d_ff]
    h = H + Hid @ (W0 + delta).t()
    h = rms_norm(h, model.weights["final_norm.weight"], eps=model.config.eps)
    return h @ model.weights["output.weight"].t()


def accuracy(model, pairs, pre, delta):
    logits = logits_for(model, pre, delta)
    pred = logits.argmax(1).tolist()
    ok, margins = 0, []
    for j, p in enumerate(pairs):
        tid = model.tokenizer.encode(p["target"], add_bos=False)[0]
        ok += int(pred[j] == tid)
        top = torch.topk(logits[j], 2).values
        margins.append(float(logits[j, tid] - top[0] if pred[j] != tid
                             else top[0] - top[1]))
    return 100.0 * ok / len(pairs), sum(margins) / len(margins)


# ---------- P0 ----------
def p0(model, X_real, Y_real, sealed_a, pre_a):
    rows = []
    for M in (10, 100, 900, 3000):
        for dtype in (torch.float64, torch.float32):
            g = torch.Generator().manual_seed(777 + M)
            X = torch.randn(128, M, generator=g, dtype=dtype)
            X = X / torch.norm(X, dim=0, keepdim=True)
            Y = torch.randn(64, M, generator=g, dtype=dtype)
            Y = Y / torch.norm(Y, dim=0, keepdim=True)
            dp, dd = delta_primal(X, Y), delta_dual(X, Y)
            rel = float(torch.norm(dp - dd) / torch.norm(dp))
            row = {"M": M, "dtype": str(dtype).split(".")[1],
                   "rel_frobenius": rel,
                   "max_abs": float((dp - dd).abs().max()),
                   "gram_bytes_primal": M * M * (8 if dtype == torch.float64 else 4),
                   "gram_bytes_dual": 128 * 128 * (8 if dtype == torch.float64 else 4)}
            if dtype == torch.float32:
                for name, fn in (("primal", delta_primal), ("dual", delta_dual)):
                    ts = []
                    for _ in range(3):
                        t0 = time.perf_counter(); fn(X, Y)
                        ts.append(time.perf_counter() - t0)
                    row[f"t_{name}_s"] = sorted(ts)[1]
            rows.append(row)
    # claves reales sudoku
    dp, dd = delta_primal(X_real, Y_real), delta_dual(X_real, Y_real)
    acc_p, margin = accuracy(model, sealed_a, pre_a, dp)
    acc_d, _ = accuracy(model, sealed_a, pre_a, dd)
    pred_p = logits_for(model, pre_a, dp).argmax(1).tolist()
    pred_d = logits_for(model, pre_a, dd).argmax(1).tolist()
    s = torch.linalg.svdvals(X_real.double())
    eff_rank = float((s.sum() ** 2) / (s ** 2).sum())
    recon = float(torch.norm(dp @ X_real - ETA * Y_real)
                  / torch.norm(ETA * Y_real))
    return {"sintetico": rows,
            "real_rel_frobenius": float(torch.norm(dp - dd) / torch.norm(dp)),
            "real_acc_primal": acc_p, "real_acc_dual": acc_d,
            "predicciones_identicas": sum(int(a == b) for a, b in zip(pred_p, pred_d)),
            "margen_medio": margin, "rango_efectivo": eff_rank,
            "s_max": float(s[0]), "s_min": float(s[-1]),
            "cond_X": float(s[0] / s[-1]),
            "error_reconstruccion_rel": recon,
            "delta_frobenius": float(torch.norm(dp))}


# ---------- P1 ----------
def p1(model):
    pairs = json.load(open(os.path.join(here, "pairs-principal.json")))
    rev = json.load(open(os.path.join(here, "pairs-revuelto.json")))
    used = {p["prompt"] for p in pairs}
    X, Y, _ = extract(model, pairs)
    Xr, Yr, _ = extract(model, rev)
    d_main, d_rev = delta_primal(X, Y), delta_primal(Xr, Yr)
    d_main2 = delta_primal(X, Y)  # determinismo
    fams = {}
    sealed_all = {}
    for fam, name in ((0, "A_digitos"), (1, "B_letras"), (2, "C_cardinalidad"),
                      (3, "D_mayusculas_retenido")):
        sealed = gen_sealed(fam, used)
        sealed_all[name] = sealed
        _, _, pre = extract(model, sealed)
        acc, margin = accuracy(model, sealed, pre, d_main)
        acc_rev, _ = accuracy(model, sealed, pre, d_rev)
        acc_base, _ = accuracy(model, sealed, pre, torch.zeros_like(d_main))
        const = 100.0 * sum(p["target"] == "1" for p in sealed) / len(sealed)
        fams[name] = {"acc": acc, "margen_medio": margin,
                      "control_revuelto": acc_rev, "base": acc_base,
                      "constante": const,
                      "solape_imprint": sum(p["prompt"] in used for p in sealed),
                      "ejemplos": sealed[:3]}
        if name == "A_digitos":
            pre_a, sealed_a = pre, sealed
            pred1 = logits_for(model, pre, d_main).argmax(1).tolist()
            pred2 = logits_for(model, pre, d_main2).argmax(1).tolist()
            fams[name]["determinismo_identico"] = pred1 == pred2
    bytes_main = os.path.getsize(os.path.join(here, "pairs-principal.json"))
    bytes_rev = os.path.getsize(os.path.join(here, "pairs-revuelto.json"))
    I = (fams["A_digitos"]["acc"] - fams["A_digitos"]["control_revuelto"]) \
        / bytes_main * 1000
    # modelo producido via MCP: delta debe coincidir con el primal
    mcp_delta_rel = None
    mp = os.path.join(here, "model-principal.safetensors")
    if os.path.exists(mp):
        m2 = NanoWSP(seed=42); m2.load_checkpoint(mp)
        dm = m2.weights[f"layers.{LAYER}.mlp_out.weight"] \
            - model.weights[f"layers.{LAYER}.mlp_out.weight"]
        mcp_delta_rel = float(torch.norm(dm - d_main) / torch.norm(d_main))
    return {"familias": fams, "bytes_principal": bytes_main,
            "bytes_revuelto": bytes_rev, "I": I,
            "mcp_modelo_delta_rel_vs_primal": mcp_delta_rel}, X, Y, sealed_a, pre_a


# ---------- P2 ----------
def p2(model):
    rng = random.Random(2026123300)
    alphabet = string.ascii_letters + string.digits
    prompts, seen = [], set()
    while len(prompts) < 10000:
        p = "".join(rng.choice(alphabet) for _ in range(6)) + ">"
        if p not in seen:
            seen.add(p); prompts.append(p)
    targets = [str(rng.randrange(1, 10)) for _ in range(10000)]
    pairs = [{"prompt": p, "target": t} for p, t in zip(prompts, targets)]
    t0 = time.perf_counter()
    X, Y, pre = extract(model, pairs)
    extract_s = time.perf_counter() - t0
    # verificacion evaluacion vectorizada vs generate (base, 50)
    agree = 0
    logits0 = logits_for(model, pre[:50], torch.zeros(64, 128))
    for j in range(50):
        out = model.generate(pairs[j]["prompt"], max_new_tokens=1)
        gen_char = out[len(pairs[j]["prompt"]):][:1]
        vec_char = model.tokenizer.id_to_char.get(int(logits0[j].argmax()), "")
        agree += int(gen_char == vec_char)
    checkpoints = [100, 500, 1000, 2000, 5000, 10000]

    def curve(order):
        delta = torch.zeros(64, 128)
        rows, done = [], 0
        first100 = order[:100]
        for cp in checkpoints:
            while done < cp:
                idx = order[done:done + 100]
                delta = delta + delta_dual(X[:, idx], Y[:, idx])
                done += 100
            seen_idx = order[:cp]
            sample = seen_idx[::max(1, cp // 500)][:500]
            acc_first, _ = accuracy(model, [pairs[i] for i in first100],
                                    [pre[i] for i in first100], delta)
            acc_sample, _ = accuracy(model, [pairs[i] for i in sample],
                                     [pre[i] for i in sample], delta)
            last = order[cp - 100:cp]
            acc_last, _ = accuracy(model, [pairs[i] for i in last],
                                   [pre[i] for i in last], delta)
            rows.append({"acumuladas": cp, "primeras100": acc_first,
                         "muestra500": acc_sample, "ultimo_lote": acc_last,
                         "delta_frobenius": float(torch.norm(delta))})
        return rows

    order1 = list(range(10000))
    order2 = list(range(10000)); random.Random(999).shuffle(order2)
    c1, c2 = curve(order1), curve(order2)
    base_acc, _ = accuracy(model, pairs[:100], pre[:100], torch.zeros(64, 128))
    const = 100.0 * sum(t == "1" for t in targets[:100]) / 100
    rev_targets = [str(int(t) % 9 + 1) for t in targets[:100]]
    Yr = torch.stack([model.weights["output.weight"][
        model.tokenizer.encode(t, add_bos=False)[0]] for t in rev_targets], 1)
    Yr = Yr / torch.norm(Yr, dim=0, keepdim=True)
    rev_acc, _ = accuracy(model, pairs[:100], pre[:100],
                          delta_dual(X[:, :100], Yr))
    return {"extraccion_claves_s": extract_s,
            "vectorizada_vs_generate_50": agree,
            "orden1": c1, "orden2": c2,
            "controles_primeras100": {"base": base_acc, "constante": const,
                                      "control_revuelto_primer_lote": rev_acc}}


def mode_main():
    t0 = time.perf_counter()
    model = NanoWSP(seed=42)
    res1, X, Y, sealed_a, pre_a = p1(model)
    res0 = p0(model, X, Y, sealed_a, pre_a)
    res2 = p2(model)
    out = {"P0_dual": res0, "P1_simbolos": res1, "P2_acumulativa": res2,
           "cpu_seconds": time.perf_counter() - t0}
    json.dump(out, open(os.path.join(here, "results.json"), "w"),
              indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False)[:9000])


if __name__ == "__main__":
    mode_gen() if sys.argv[1] == "gen" else mode_main()
