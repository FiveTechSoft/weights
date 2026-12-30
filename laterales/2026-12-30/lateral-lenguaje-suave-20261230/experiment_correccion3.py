"""Lenguaje integrado real: codigo PPMI+SVD desde frases reales ->
compresion pq4x16 libro int4 -> grupos -> primitiva/ley descubiertas
-> tabla minima hechos/excepciones -> una pasada sellada (enmascarada
real + nivel1 + composicion). Ver PLAN.md (MCP validate_plan 17/17
antes de medir). Determinista por semilla."""
import glob, json, os, re, time
from collections import Counter
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
MOD = 12
STOP = set(open(os.path.join(here, "..", "lateral-lenguaje-codigos-20261230",
                             "experiment.py"), encoding="utf-8").read()
           .split('STOP = set("""')[1].split('""".split())')[0].split())


def fold(w):
    return w.translate(str.maketrans("áéíóúüñ", "aeiouun"))


def sentences():
    out = []
    for path in sorted(glob.glob(os.path.join(
            here, "..", "lateral-*-2026122[6-9]", "INFORME.md"))):
        txt = open(path, encoding="utf-8", errors="ignore").read()
        txt = re.sub(r"```.*?```", " ", txt, flags=re.S)
        txt = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", txt)
        txt = re.sub(r"[#>*|`_]", " ", txt)
        for s in re.split(r"[.!?;\n]+", txt):
            toks = [fold(w) for w in re.findall(r"[a-záéíóúüñ]{3,}", s.lower())]
            toks = [w for w in toks if w not in STOP]
            if len(toks) >= 6:
                out.append(toks)
    seen, uniq = set(), []
    for s in out:
        k = tuple(s)
        if k not in seen:
            seen.add(k); uniq.append(s)
    return uniq


SENTS = sentences()


def kmeans(X, K, iters=60):
    mu = X.mean(0)
    first = int(np.argmin(((X - mu) ** 2).sum(1)))
    centers = [X[first]]
    dmin = ((X - centers[0]) ** 2).sum(1)
    for _ in range(K - 1):
        nxt = int(np.argmax(dmin))
        centers.append(X[nxt])
        dmin = np.minimum(dmin, ((X - X[nxt]) ** 2).sum(1))
    C = np.array(centers)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(2)
        lab = np.argmin(d, axis=1)
        newC = C.copy()
        for k in range(K):
            if (lab == k).any():
                newC[k] = X[lab == k].mean(0)
        if np.allclose(newC, C):
            C = newC
            break
        C = newC
    d = ((X[:, None, :] - C[None]) ** 2).sum(2)
    return C, np.argmin(d, axis=1)


def pq_decode(codes16):
    parts, books = [], []
    for s in range(4):
        X = codes16[:, s * 4:(s + 1) * 4]
        C, lab = kmeans(X, 16)
        books.append(C)
        parts.append((C, lab))
    book = np.concatenate([C.ravel() for C in books])
    scale = np.abs(book).max() / 7 or 1.0
    dec = np.zeros_like(codes16)
    for s, (C, lab) in enumerate(parts):
        Cq = np.clip(np.round(C / scale), -7, 7) * scale
        dec[:, s * 4:(s + 1) * 4] = Cq[lab]
    return dec


def refit_coef(va, vb, z, y):
    prim = (va % 3 == vb % 3).astype(int)
    cell = z * 2 + prim
    best, best_hits = None, -1
    for ca in range(MOD):
        for cb in range(MOD):
            r = (y - ca * va - cb * vb) % MOD
            hist = np.bincount(cell * MOD + r, minlength=4 * MOD).reshape(4, MOD)
            for cz in range(MOD):
                for cp in range(MOD):
                    hits = (hist[0, 0] + hist[1, cp] + hist[2, cz]
                            + hist[3, (cz + cp) % MOD])
                    if hits > best_hits:
                        best, best_hits = (ca, cb, cz, cp), int(hits)
    return best, best_hits


def score_assign(v, coef, ga, gb, z, y):
    va, vb = v[ga], v[gb]
    pred = (coef[0] * va + coef[1] * vb + coef[2] * z
            + coef[3] * (va % 3 == vb % 3)) % MOD
    return int((pred == y).sum())


def discover(ga, gb, z, y, rng):
    best_overall = None
    for restart in range(24):
        v = rng.permutation(MOD)
        coef = (int(rng.integers(1, MOD)), int(rng.integers(1, MOD)),
                int(rng.integers(0, MOD)), int(rng.integers(0, MOD)))
        hits = score_assign(v, coef, ga, gb, z, y)
        for _round in range(4):
            improved = True
            while improved:
                improved = False
                for i in range(MOD):
                    for j in range(i + 1, MOD):
                        v2 = v.copy()
                        v2[i], v2[j] = v[j], v[i]
                        h = score_assign(v2, coef, ga, gb, z, y)
                        if h > hits:
                            v, hits, improved = v2, h, True
            coef2, hits2 = refit_coef(v[ga], v[gb], z, y)
            if hits2 > hits:
                coef, hits = coef2, hits2
            else:
                break
        if best_overall is None or hits > best_overall[2]:
            best_overall = (v.copy(), coef, hits)
        if hits >= 0.97 * len(y):
            break
    return best_overall


def run_seed(seed):
    rng = np.random.default_rng(20261230 + seed)
    idx = rng.permutation(len(SENTS))
    n_test = len(SENTS) // 5
    test = [SENTS[i] for i in idx[:n_test]]
    train = [SENTS[i] for i in idx[n_test:]]
    freq = Counter(w for s in train for w in s)
    vocab = sorted([w for w, c in freq.items() if c >= 8])
    vi = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    co = np.zeros((V, V))
    for s in train:
        ids = [vi[w] for w in s if w in vi]
        for a, i in enumerate(ids):
            for b in range(max(0, a - 4), min(len(ids), a + 5)):
                if b != a:
                    co[i, ids[b]] += 1.0
    total = co.sum()
    pi = co.sum(1, keepdims=True) / total
    pj = co.sum(0, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((co / total) / (pi @ pj + 1e-12) + 1e-12)
    ppmi = np.maximum(pmi, 0.0)
    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
    codes = U[:, :16] * np.sqrt(S[:16])          # codigo real, sin prototipo
    _, true_group = kmeans(codes, MOD)           # verdad oculta declarada
    dec = pq_decode(codes)                       # 1. comprimido
    centers, group = kmeans(dec, MOD)            # 2. grupos de lo decodificado
    d2 = ((dec[:, None, :] - centers[None]) ** 2).sum(2)
    tau = float(np.median(d2.min(1))) or 1.0
    post = np.exp(-d2 / (2 * tau)); post /= post.sum(1, keepdims=True)
    majority = []
    for g in range(MOD):
        members = true_group[group == g]
        majority.append(Counter(members.tolist()).most_common(1)[0][0]
                        if len(members) else -1)
    purity = 100.0 * np.mean([majority[group[i]] == true_group[i]
                              for i in range(V)])
    # masa posterior en grupos cuya mayoria es la familia verdadera
    post_mass = 100.0 * float(np.mean([
        sum(post[i, g] for g in range(MOD) if majority[g] == true_group[i])
        for i in range(V)]))

    fact = rng.integers(0, V, size=V)
    exc = {}
    for a in range(V):
        for b in range(V):
            if rng.random() < 0.015:
                exc[(a, b)] = int(rng.integers(1, MOD))

    def R(a, b, z):
        xa, xb = int(true_group[a]), int(true_group[b])
        return int((xa + 2 * xb + 2 * z + 6 * (xa % 3 == xb % 3)
                    + exc.get((a, b), 0)) % MOD)

    lived_pairs, life = set(), []
    while len(life) < 800:
        a, b, z = int(rng.integers(V)), int(rng.integers(V)), int(rng.integers(2))
        if (a, b, z) in lived_pairs:
            continue
        lived_pairs.add((a, b, z))
        life.append((a, b, z, R(a, b, z)))
    n_lived = int(round(0.75 * V))
    lived_fact_entities = sorted(rng.choice(V, size=n_lived,
                                            replace=False).tolist())
    lived_facts = {a: int(fact[a]) for a in lived_fact_entities}
    unseen_fact_entities = [a for a in range(V) if a not in lived_facts]

    ga = np.array([group[a] for a, b, z, y in life])
    gb = np.array([group[b] for a, b, z, y in life])
    lz = np.array([z for a, b, z, y in life])
    ly = np.array([y for a, b, z, y in life])
    v, coef, life_hits = discover(ga, gb, lz, ly, rng)   # 3. primitiva+ley
    prim_exact = all(
        (v[g1] % 3 == v[g2] % 3) == (majority[g1] % 3 == majority[g2] % 3)
        for g1 in range(MOD) for g2 in range(MOD))

    def law(word_a, word_b, z, grp=group, val=v, cf=coef):
        va, vb = val[grp[word_a]], val[grp[word_b]]
        return int((cf[0] * va + cf[1] * vb + cf[2] * z
                    + cf[3] * (va % 3 == vb % 3)) % MOD)

    def law_soft(word_a, word_b, z, P=post, val=v, cf=coef):
        pa, pb = P[word_a], P[word_b]
        va, vb = val, val
        pred = (cf[0] * va[:, None] + cf[1] * vb[None, :] + cf[2] * z
                + cf[3] * (va[:, None] % 3 == vb[None, :] % 3)) % MOD
        dist = np.bincount(pred.ravel(), weights=np.outer(pa, pb).ravel(),
                           minlength=MOD)
        return int(np.argmax(dist))

    # correccion1: tau calibrado solo con vida, rejilla declarada
    best_mult, best_hits = None, -1
    for mult in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
        Pc = np.exp(-d2 / (2 * tau * mult)); Pc /= Pc.sum(1, keepdims=True)
        hits = sum(law_soft(a, b, z, P=Pc) == y for a, b, z, y in life)
        if hits > best_hits:
            best_mult, best_hits = mult, hits
    tau_mult = best_mult
    post = np.exp(-d2 / (2 * tau * tau_mult)); post /= post.sum(1, keepdims=True)
    post_mass = 100.0 * float(np.mean([
        sum(post[i, g] for g in range(MOD) if majority[g] == true_group[i])
        for i in range(V)]))

    # correccion3: descubrimiento suave, masa esperada en vida
    law_soft.__defaults__ = (post, v, coef)  # posterior calibrada de verdad
    Pa_life = post[[a for a, b, z, y in life]]
    Pb_life = post[[b for a, b, z, y in life]]
    z_life = np.array([z for a, b, z, y in life])
    y_life = np.array([y for a, b, z, y in life])

    def soft_score(vv, cf):
        pred = (cf[0] * vv[:, None] + cf[1] * vv[None, :]
                + cf[3] * (vv[:, None] % 3 == vv[None, :] % 3)) % MOD
        total = 0.0
        for z in (0, 1):
            pz = (pred + cf[2] * z) % MOD
            for yv in range(MOD):
                m = (z_life == z) & (y_life == yv)
                if m.any():
                    total += float(np.einsum(
                        'ng,nh,gh->', Pa_life[m], Pb_life[m],
                        (pz == yv).astype(float)))
        return total

    cur = soft_score(v, coef)
    improved = True
    while improved:
        improved = False
        for i in range(MOD):
            for j in range(i + 1, MOD):
                v2 = v.copy(); v2[i], v2[j] = v[j], v[i]
                sc = soft_score(v2, coef)
                if sc > cur + 1e-9:
                    v[:], cur, improved = v2, sc, True
        for k in range(4):
            for val_new in range(MOD):
                if val_new == coef[k]:
                    continue
                cf2 = list(coef); cf2[k] = val_new; cf2 = tuple(cf2)
                sc = soft_score(v, cf2)
                if sc > cur + 1e-9:
                    coef, cur, improved = cf2, sc, True
    law.__defaults__ = (group, v, coef)
    law_soft.__defaults__ = (post, v, coef)
    soft_life_mass = 100.0 * cur / len(life)

    # suave: excepcion confirmada con ambos z, mismo residuo
    resid_by_pair = {}
    for a, b, z, y in life:
        resid_by_pair.setdefault((a, b), {})[z] = (y - law(a, b, z)) % MOD
    exc_table = {pair: r[0] for pair, r in resid_by_pair.items()
                 if len(r) == 2 and r[0] == r[1] and r[0] != 0}

    perm = rng.permutation(V)
    group_shuf = group[perm]
    post_shuf = post[perm]
    dec_shuf = dec[perm]
    exc_vals = list(exc_table.values()); rng.shuffle(exc_vals)
    exc_shuf = dict(zip(exc_table.keys(), exc_vals))
    fact_vals = list(lived_facts.values()); rng.shuffle(fact_vals)
    fact_shuf = dict(zip(lived_facts.keys(), fact_vals))
    freq_class = Counter(ly.tolist()).most_common(1)[0][0]
    freq_fact = Counter(lived_facts.values()).most_common(1)[0][0]
    freq_arr = np.array([freq[w] for w in vocab], dtype=float)

    bytes_B = 2 * V + 128 + 16 + 96 + 16 + 1 + 3 * len(exc_table) + 12 + len(lived_facts)

    def ans(arm, a, b, z):
        if arm == "B":
            if (a, b) in exc_table:
                return (law(a, b, z) + exc_table[(a, b)]) % MOD
            return law_soft(a, b, z)
        if arm == "D":
            if (a, b) in exc_shuf:
                return (law(a, b, z, grp=group_shuf)
                        + exc_shuf[(a, b)]) % MOD
            return law_soft(a, b, z, P=post_shuf)
        if arm == "frecuencia":
            return freq_class
        return 0

    def fact_ans(arm, a):
        if arm == "B":
            return lived_facts.get(a)
        if arm == "D":
            return fact_shuf.get(a)
        if arm == "frecuencia":
            return freq_fact
        return 0

    def compose(arm, a, b, z, depth):
        cur = a
        for _ in range(depth - 1):
            nxt = fact_ans(arm, cur)
            if nxt is None:
                return None
            cur = nxt
        return ans(arm, cur, b, z)

    # enmascarada sellada en frases reales, candidatas +-15 rangos
    order_freq = np.argsort(freq_arr)
    qs, tries = [], 0
    while len(qs) < 200 and tries < 200 * 200:
        tries += 1
        s = test[rng.integers(len(test))]
        ids = [vi[w] for w in s if w in vi]
        if len(ids) < 5:
            continue
        pos = int(rng.integers(len(ids)))
        target = ids[pos]
        ctx = [ids[b] for b in range(len(ids)) if b != pos]
        if len(ctx) < 4:
            continue
        rank = int(np.searchsorted(freq_arr[order_freq], freq_arr[target]))
        lo, hi = max(0, rank - 15), min(V, rank + 16)
        pool = [int(order_freq[i]) for i in range(lo, hi)
                if order_freq[i] != target]
        if len(pool) < 7:
            continue
        cand = list(rng.choice(pool, size=7, replace=False)) + [target]
        rng.shuffle(cand)
        qs.append((ctx, cand, target))

    def masked(unit_mat):
        norms = np.linalg.norm(unit_mat, axis=1, keepdims=True)
        unit = unit_mat / np.maximum(norms, 1e-12)
        ok = 0
        for ctx, cand, target in qs:
            centroid = unit[ctx].mean(0)
            sims = unit[cand] @ centroid
            if cand[int(np.argmax(sims))] == target:
                ok += 1
        return 100.0 * ok / len(qs)

    enmascarada = {
        "B": masked(dec),
        "D": masked(dec_shuf),
        "frecuencia": 100.0 * np.mean(
            [cand[int(np.argmax(freq_arr[cand]))] == t for _, cand, t in qs]),
        "constante": 100.0 * np.mean([cand[0] == t for _, cand, t in qs]),
    }

    def sealed_level1(n=1000):
        out = []
        while len(out) < n:
            a, b, z = int(rng.integers(V)), int(rng.integers(V)), int(rng.integers(2))
            if (a, b, z) not in lived_pairs:
                out.append((a, b, z, R(a, b, z)))
        return out

    def sealed_comp(depth, n=1000):
        out, tries2 = [], 0
        while len(out) < n and tries2 < 200000:
            tries2 += 1
            a, b, z = int(rng.integers(V)), int(rng.integers(V)), int(rng.integers(2))
            cur, ok = a, True
            for _ in range(depth - 1):
                if cur not in lived_facts:
                    ok = False; break
                cur = int(fact[cur])
            if ok:
                out.append((a, b, z, R(cur, b, z)))
        return out

    exc_q = []
    for a, b in exc_table:
        zs = [z for z in (0, 1) if (a, b, z) not in lived_pairs]
        z = zs[0] if zs else int(rng.integers(2))
        exc_q.append((a, b, z, R(a, b, z)))
    streams = {"nivel1": (sealed_level1(), 1), "prof2": (sealed_comp(2), 2),
               "prof3": (sealed_comp(3), 3), "excepciones": (exc_q, 1)}
    arms = ["B", "D", "frecuencia", "constante"]
    res = {"seed": seed, "vocab": V, "purity_pct": purity, "post_mass_pct": post_mass, "tau": tau, "tau_mult": tau_mult, "soft_life_mass_pct": soft_life_mass,
           "prim_exact": bool(prim_exact), "coef": list(coef),
           "life_hits_pct": 100.0 * life_hits / len(life),
           "exc_entries": len(exc_table), "bytes_B": bytes_B,
           "code_bytes_per_word": (2 * V + 128 + 16) / V,
           "enmascarada": enmascarada}
    for name, (qq, depth) in streams.items():
        res[name] = {}
        for arm in arms:
            hits = sum(compose(arm, a, b, z, depth) == y for a, b, z, y in qq)
            res[name][arm] = 100.0 * hits / len(qq) if qq else 0.0
    res["hechos_vividos"] = {arm: 100.0 * np.mean(
        [fact_ans(arm, a) == fact[a] for a in lived_fact_entities])
        for arm in arms}
    res["abstencion_B"] = 100.0 * np.mean(
        [fact_ans("B", a) is None for a in unseen_fact_entities])
    return res


def main():
    t0 = time.time()
    seeds = [run_seed(s) for s in range(10)]
    seeds2 = [run_seed(s) for s in range(10)]

    def mean_of(rows, path):
        vals = []
        for r in rows:
            val = r
            for k in path:
                val = val[k]
            vals.append(val)
        return float(np.mean(vals))

    det = all(abs(mean_of(seeds, p) - mean_of(seeds2, p)) < 1e-9
              for p in (["nivel1", "B"], ["prof3", "B"],
                        ["enmascarada", "B"], ["purity_pct"]))
    agg = {"vocab_mean": mean_of(seeds, ["vocab"]),
           "corpus_sentences": len(SENTS),
           "purity_pct": mean_of(seeds, ["purity_pct"]),
           "post_mass_pct": mean_of(seeds, ["post_mass_pct"]),
           "tau_mult_mean": mean_of(seeds, ["tau_mult"]),
           "soft_life_mass_pct": mean_of(seeds, ["soft_life_mass_pct"]),
           "prim_exact_pct_seeds": 10.0 * sum(r["prim_exact"] for r in seeds),
           "life_hits_pct": mean_of(seeds, ["life_hits_pct"]),
           "exc_entries_mean": mean_of(seeds, ["exc_entries"]),
           "bytes_B_mean": mean_of(seeds, ["bytes_B"]),
           "code_bytes_per_word": mean_of(seeds, ["code_bytes_per_word"]),
           "abstencion_B": mean_of(seeds, ["abstencion_B"]),
           "determinismo": bool(det)}
    for name in ["enmascarada", "nivel1", "prof2", "prof3", "excepciones",
                 "hechos_vividos"]:
        agg[name] = {a: mean_of(seeds, [name, a]) for a in
                     ["B", "D", "frecuencia", "constante"]}
    agg["I_prof3"] = ((agg["prof3"]["B"] - agg["prof3"]["D"])
                      / agg["bytes_B_mean"] * 1000)
    gate = {
        "1_codigo_real": agg["enmascarada"]["B"] >= 35
            and agg["purity_pct"] >= 65
            and agg["code_bytes_per_word"] <= 4.5,
        "2_ley": agg["nivel1"]["B"] >= 55,
        "3_hechos_excepciones": agg["hechos_vividos"]["B"] >= 95
            and agg["excepciones"]["B"] >= 90 and agg["abstencion_B"] >= 95,
        "4_composicion": agg["prof2"]["B"] >= 50 and agg["prof3"]["B"] >= 45,
        "5_controles_I": agg["prof3"]["D"] <= 20
            and agg["prof3"]["frecuencia"] <= 20
            and agg["prof3"]["constante"] <= 20
            and agg["enmascarada"]["D"] <= 22
            and agg["enmascarada"]["frecuencia"] <= 22
            and agg["enmascarada"]["constante"] <= 22
            and agg["I_prof3"] >= 40,
    }
    verdict = ("POSITIVO" if all(gate.values()) else
               "PARCIAL" if gate["1_codigo_real"]
               and gate["3_hechos_excepciones"] and gate["5_controles_I"]
               else "NEGATIVO")
    out = {"agg": agg, "gate": gate, "verdict": verdict,
           "cpu_seconds": time.time() - t0, "seeds": seeds}
    with open(os.path.join(here, "results-correccion3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"agg": agg, "gate": gate, "verdict": verdict,
                      "cpu_seconds": out["cpu_seconds"]}, indent=2,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
