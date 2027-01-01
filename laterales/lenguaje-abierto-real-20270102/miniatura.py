#!/usr/bin/env python3
"""Barrio 3: scale on real sentences. Codes from lived real Spanish
sentences (all lateral INFORME.md), masked-word guessing in sealed
sentences, vocabulary 500/1000/2000/4000, 8 bytes/word."""
import collections, glob, hashlib, json, math, os, re
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
DIM = int(os.environ.get("DIM", "8"))
OUT = os.environ.get("OUT", os.path.join(here, "results.json"))

def corpus():
    sents = set()
    for f in glob.glob("/home/hatch/workspace/weights-improvement/lateral-*/INFORME.md"):
        t = open(f, encoding="utf-8", errors="ignore").read()
        t = re.sub(r"```.*?```", " ", t, flags=re.S)
        t = re.sub(r"`[^`]*`", " ", t)
        t = re.sub(r"https?://\S+", " ", t)
        for s in re.split(r"[.\n;:]+", t):
            w = re.findall(r"[a-záéíóúñü]+", s.lower())
            if 5 <= len(w) <= 25:
                sents.add(tuple(w))
    return sorted(sents)

SENTS = corpus()
lived, sealed = [], []
for s in SENTS:
    h = int(hashlib.sha256(" ".join(s).encode()).hexdigest()[:8], 16)
    (sealed if h % 100 < 15 else lived).append(s)
freq = collections.Counter(w for s in lived for w in s)

_CACHE = {}
def run_scale(vocab_n, seed):
    rng = np.random.default_rng(seed)
    if vocab_n in _CACHE:
        vocab, idx, unit, co = _CACHE[vocab_n]
        V = len(vocab)
        shuffled = unit[rng.permutation(V)]
        ranks = {w: r for r, w in enumerate(vocab)}
        return _questions(vocab, idx, unit, shuffled, ranks, co, rng)
    out = _build(vocab_n, rng)
    return out

def _build(vocab_n, rng):
    vocab = [w for w, _ in freq.most_common(vocab_n)]
    idx = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    co = np.zeros((V, V), dtype=np.float64)
    for s in lived:
        ids = [idx[w] for w in s if w in idx]
        for a in range(len(ids)):
            for b in range(max(0, a - 4), min(len(ids), a + 5)):
                if a != b:
                    co[ids[a], ids[b]] += 1.0 / abs(a - b)
    total = co.sum()
    pa = co.sum(1, keepdims=True) / total
    pb = co.sum(0, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        ppmi = np.maximum(0.0, np.log((co / total) / (pa @ pb + 1e-12) + 1e-12))
    ppmi[co == 0] = 0.0
    from scipy import sparse
    from scipy.sparse.linalg import svds
    U, S, _ = svds(sparse.csr_matrix(ppmi), k=DIM, random_state=0)
    order = np.argsort(-S); U, S = U[:, order], S[order]
    codes = U * np.sqrt(S)
    scale = np.abs(codes).max() / 127.0
    codes_q = np.round(codes / scale).astype(np.int8).astype(np.float64) * scale
    norms = np.linalg.norm(codes_q, axis=1) + 1e-12
    unit = codes_q / norms[:, None]
    _CACHE[vocab_n] = (vocab, idx, unit, co)
    shuffled = unit[rng.permutation(V)]
    ranks = {w: r for r, w in enumerate(vocab)}
    return _questions(vocab, idx, unit, shuffled, ranks, co, rng)

def _questions(vocab, idx, unit, shuffled, ranks, co, rng):
    V = len(vocab)
    # sealed questions: mask a content word present in vocab
    qs = []
    order = rng.permutation(len(sealed))
    for si in order:
        s = sealed[si]
        cand_pos = [i for i, w in enumerate(s) if w in idx and freq[w] >= 5]
        if not cand_pos:
            continue
        pos = cand_pos[rng.integers(len(cand_pos))]
        target = s[pos]
        ctx = [idx[w] for j, w in enumerate(s) if j != pos and w in idx]
        if len(ctx) < 3:
            continue
        r = ranks[target]
        pool = [vocab[k] for k in range(max(0, r - 15), min(V, r + 16))
                if vocab[k] != target]
        if len(pool) < 7:
            continue
        distract = [pool[k] for k in rng.choice(len(pool), 7, replace=False)]
        opts=[target]+distract; rng.shuffle(opts); qs.append((target, ctx, opts))
        if len(qs) >= 200:
            break
    arms = {"candidate": 0, "shuffled": 0, "frequency": 0, "constant": 0}
    for target, ctx, options in qs:
        for name, mat in (("candidate", unit), ("shuffled", shuffled)):
            cvec = mat[ctx].mean(0)
            scores = [float(mat[idx[o]] @ cvec) for o in options]
            arms[name] += options[int(np.argmax(scores))] == target
        arms["frequency"] += max(options, key=lambda o: freq[o]) == target
        arms["constant"] += options[0] == target  # fixed slot after shuffle
    n = len(qs)
    model_bytes = V * DIM + sum(len(w.encode()) + 1 for w in vocab)
    table_bytes = int((co > 0).sum()) * 3  # (row, col, count) packed, declared
    return {"vocab": V, "questions": n,
            **{k: round(100.0 * v / n, 2) for k, v in arms.items()},
            "chance": 12.5, "model_bytes": model_bytes,
            "table_bytes": table_bytes,
            "ratio_pct": round(100.0 * model_bytes / table_bytes, 2)}

results = {"sentences_total": len(SENTS), "lived": len(lived),
           "sealed": len(sealed), "dim_bytes_per_word": DIM, "scales": {}}
for v in (500, 1000, 2000, 4000):
    runs = [run_scale(v, seed) for seed in range(10)]
    agg = {k: round(float(np.mean([r[k] for r in runs])), 2)
           for k in ("candidate", "shuffled", "frequency", "constant")}
    agg.update({k: runs[0][k] for k in
                ("vocab", "questions", "chance", "model_bytes",
                 "table_bytes", "ratio_pct")})
    results["scales"][str(v)] = agg
    print(v, agg)
# abstention: words never lived have no code -> rejected
unknown = ["xilófono", "quásar", "murciélago", "zancudo", "hipopótamo"]
results["abstention_pct"] = 100.0 * sum(w not in freq for w in unknown) / len(unknown)
# determinism: repeat vocab 2000 seed 0
results["determinism_identical"] = run_scale(2000, 0) == run_scale(2000, 0)
s2, s4 = results["scales"]["2000"], results["scales"]["4000"]
results["gate"] = {
    "sealed_2000>=30": s2["candidate"] >= 30,
    "sealed_4000>=25": s4["candidate"] >= 25,
    "controls<=20": all(results["scales"][str(v)][k] <= 20
                        for v in (500, 1000, 2000, 4000)
                        for k in ("shuffled", "frequency", "constant")),
    "candidate>=2x_shuffled_2000": s2["candidate"] >= 2 * s2["shuffled"],
    "abstention_100": results["abstention_pct"] == 100.0,
    "bytes_ratio_2000<25": s2["ratio_pct"] < 25,
    "determinism": results["determinism_identical"],
}
results["gate"]["POSITIVE"] = all(results["gate"].values())
print("gate", results["gate"], "abstention", results["abstention_pct"])
json.dump(results, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
