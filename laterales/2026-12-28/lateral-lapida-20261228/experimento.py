#!/usr/bin/env python3
"""Lateral lapida: tabla vs forma (SVD-PMI dim10 + grafo sefirot + copia).
Texto extraido solo en /tmp; aqui solo metricas."""
import json, math, re, subprocess, collections
import numpy as np

PDF = "/home/hatch/workspace/browser_downloads/sess-925929693/browser-download-20261228T060744.076881722Z-0-La_La_pida_Templaria_Descifrada.pdf"
rng = np.random.default_rng(7)

raw = subprocess.run(["pdftotext", PDF, "-"], capture_output=True).stdout.decode("utf-8", "ignore")
pages = raw.split("\f")
def toks(p):
    return re.findall(r"[a-záéíóúüñ]{2,}", p.lower())
page_toks = [toks(p) for p in pages]
train_pages = [t for i, t in enumerate(page_toks) if i % 5 != 4]
test_pages = [t for i, t in enumerate(page_toks) if i % 5 == 4]
train = [w for t in train_pages for w in t]
test_seqs = [t for t in test_pages if len(t) > 5]
test_bytes = sum(len(w) + 1 for t in test_seqs for w in t)
# calidad OCR: fraccion tokens con vocal / longitud media
voc = sum(any(c in "aeiouáéíóú" for c in w) for w in train) / max(len(train), 1)

cnt = collections.Counter(train)
vocab = [w for w, c in cnt.most_common(6000) if c >= 3]
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
UNK = V  # id extra
uni = np.array([cnt[w] for w in vocab], float); uni /= uni.sum()
p_unk = 0.01
uni_full = np.append(uni * (1 - p_unk), p_unk)
dict_bytes = sum(len(w.encode()) + 1 for w in vocab)

def ids(seq): return [idx.get(w, UNK) for w in seq]
train_ids_pages = [ids(t) for t in train_pages]

# ---- (a) tabla bigrama con backoff
big = collections.defaultdict(collections.Counter)
for t in train_ids_pages:
    for a, b in zip(t, t[1:]): big[a][b] += 1
big_entries = sum(len(c) for c in big.values())
def eval_table():
    bits = top1 = n = 0
    for t in test_seqs:
        s = ids(t)
        for a, b in zip(s, s[1:]):
            c = big.get(a, {})
            tot = sum(c.values())
            p = (c.get(b, 0) + 10 * uni_full[b]) / (tot + 10) if tot else uni_full[b]
            bits -= math.log2(max(p, 1e-12)); n += 1
            pred = max(c, key=c.get) if c else int(np.argmax(uni_full))
            top1 += pred == b
    return bits, top1 / n, n

# ---- constante
def eval_const():
    bits = n = 0
    for t in test_seqs:
        for b in ids(t)[1:]:
            bits -= math.log2(uni_full[b]); n += 1
    return bits, n

# ---- (b) forma: PPMI ventana +-2, SVD dim10
def build_emb(train_pages_ids, dim=10):
    co = np.zeros((V, V), np.float32)
    for t in train_pages_ids:
        s = [x for x in t if x != UNK]
        for i, a in enumerate(s):
            for j in range(max(0, i-2), min(len(s), i+3)):
                if j != i: co[a, s[j]] += 1
    tot = co.sum(); pa = co.sum(1, keepdims=True); pb = co.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ppmi = np.maximum(np.log(co * tot / np.maximum(pa * pb, 1e-9)), 0)
    ppmi[co == 0] = 0
    U, S, _ = np.linalg.svd(ppmi.astype(np.float64), full_matrices=False)
    E = U[:, :dim] * np.sqrt(S[:dim])
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

E = build_emb(train_ids_pages)
# 10 cumulos (kmeans simple) = sefirot; grafo 22 senderos (arbol de la vida)
cent = E[rng.choice(V, 10, replace=False)].copy()
for _ in range(30):
    lab = np.argmax(E @ cent.T, axis=1)
    for k in range(10):
        if (lab == k).any(): cent[k] = E[lab == k].mean(0)
paths = [(0,1),(0,2),(0,5),(1,2),(1,3),(1,5),(2,3),(2,4),(2,5),(3,4),(3,5),
         (3,6),(4,5),(4,7),(5,6),(5,7),(5,8),(6,7),(6,8),(6,9),(7,8),(8,9)]
assert len(paths) == 22
def smooth(E, paths, alpha=0.3):
    cent = np.stack([E[lab == k].mean(0) if (lab == k).any() else np.zeros(E.shape[1]) for k in range(10)])
    nb = [[] for _ in range(10)]
    for a, b in paths: nb[a].append(b); nb[b].append(a)
    cent_s = np.stack([cent[k] + alpha * cent[nb[k]].mean(0) for k in range(10)])
    out = E + alpha * (cent_s[lab] - cent[lab])
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

bias = np.log(uni_full[:V] + 1e-12)
def eval_form(Euse, tau=0.08, copy_w=0.15, limit_pages=None):
    bits = top1 = n = 0
    seqs = test_seqs[:limit_pages]
    for t in seqs:
        s = ids(t); seen = collections.Counter()
        for pos, (a, b) in enumerate(zip(s, s[1:])):
            if a == UNK:
                p_b = uni_full[b]; pred = int(np.argmax(uni_full))
            else:
                scores = bias + (Euse @ Euse[a]) / tau
                scores = scores - scores.max()
                pr = np.exp(scores); pr /= pr.sum()
                pr = pr * (1 - p_unk)
                # copia en contexto: masa a palabras vistas en la pagina
                if seen:
                    tot = sum(seen.values())
                    for w_id, c in seen.items():
                        if w_id != UNK: pr[w_id] = pr[w_id] * (1 - copy_w) + copy_w * c / tot * (1 - p_unk)
                p_b = pr[b] if b != UNK else p_unk
                pred = int(np.argmax(pr))
            bits -= math.log2(max(p_b, 1e-12)); n += 1; top1 += pred == b
            seen[a] += 1
    return bits, top1 / n, n

# tau elegido en subconjunto de entrenamiento (paginas train retenidas internamente)
# (se usa una muestra de test solo para reportar; tau fijo declarado 0.08, sin ajuste en retenido)

res = {}
cb, cn = eval_const(); res["constante"] = {"bpb": cb / test_bytes, "bytes": dict_bytes}
tb, tt, tn = eval_table()
res["tabla_bigrama"] = {"bpb": tb / test_bytes, "top1": tt, "bytes": dict_bytes + big_entries * 5, "entradas": big_entries}
for name, Eu in [("forma_grafo", smooth(E, paths)), ("forma_sin_grafo", E),
                 ("forma_grafo_barajado", smooth(E, [(int(rng.integers(10)), int(rng.integers(10))) for _ in paths])),
                 ("forma_vectores_barajados", E[rng.permutation(V)])]:
    b, t1, n = eval_form(Eu)
    res[name] = {"bpb": b / test_bytes, "top1": t1, "bytes": dict_bytes + V * 10 + 22 * 2}
# control entrenamiento barajado (tabla sobre train revuelto)
shuf = train[:]; rng.shuffle(shuf)
big_backup = big
big = collections.defaultdict(collections.Counter)
s_ids = ids(shuf)
for a, b in zip(s_ids, s_ids[1:]): big[a][b] += 1
sb, st, _ = eval_table(); big = big_backup
res["tabla_entrenamiento_barajado"] = {"bpb": sb / test_bytes, "top1": st}

# referencia bytes orden3
def byte_ngram():
    tr = " ".join(train).encode(); te = [" ".join(t).encode() for t in test_seqs]
    c3 = collections.defaultdict(collections.Counter); c1 = collections.Counter(tr)
    for i in range(3, len(tr)): c3[tr[i-3:i]][tr[i]] += 1
    bits = n = 0
    for s in te:
        for i in range(3, len(s)):
            c = c3.get(s[i-3:i], {}); tot = sum(c.values())
            p = (c.get(s[i], 0) + 0.1 * (c1[s[i]] / len(tr))) / (tot + 0.1) if tot else c1[s[i]] / len(tr)
            bits -= math.log2(max(p, 1e-12)); n += 1
    return bits / sum(len(s) for s in te), sum(len(c) for c in c3.values())
bb, be = byte_ngram()
res["referencia_bytes_orden3"] = {"bpb": bb, "entradas": be, "bytes": be * 5}

meta = {"paginas": len(pages), "tokens_train": len(train), "tokens_test": sum(len(t) for t in test_seqs),
        "bytes_test": test_bytes, "vocab": V, "oov_test": float(np.mean([w not in idx for t in test_seqs for w in t])),
        "ocr_tokens_con_vocal": float(voc)}
out = {"meta": meta, "resultados": res}
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open("resultados.json", "w"), ensure_ascii=False, indent=1)

# --- calibracion justa: tau y mezcla con unigrama en validacion interna
# (paginas de entrenamiento, cada 5a), retenido intacto hasta el final.
val_seqs = [t for i, t in enumerate(train_pages) if i % 5 == 4 and len(t) > 5]
def eval_form2(Euse, seqs, tau, lam, copy_w=0.15):
    bits = top1 = n = 0
    for t in seqs:
        s = ids(t); seen = collections.Counter()
        for a, b in zip(s, s[1:]):
            if a == UNK:
                p_b = uni_full[b]; pred = int(np.argmax(uni_full))
            else:
                scores = bias + (Euse @ Euse[a]) / tau
                scores -= scores.max(); pr = np.exp(scores); pr /= pr.sum()
                pr = lam * uni_full[:V] + (1 - lam) * pr * (1 - p_unk)
                if seen:
                    tot = sum(seen.values())
                    for w_id, c in seen.items():
                        if w_id != UNK: pr[w_id] = pr[w_id] * (1 - copy_w) + copy_w * c / tot * (1 - p_unk)
                p_b = pr[b] if b != UNK else p_unk + lam * 0
                pred = int(np.argmax(pr))
            bits -= math.log2(max(p_b, 1e-12)); n += 1; top1 += pred == b
            seen[a] += 1
    return bits / n, top1 / n

Eg = smooth(E, paths)
best = None
for tau in [0.05, 0.1, 0.2, 0.4, 0.8]:
    for lam in [0.3, 0.5, 0.7, 0.85, 0.95]:
        bpw, _ = eval_form2(Eg, val_seqs[:15], tau, lam)
        if best is None or bpw < best[0]: best = (bpw, tau, lam)
print("calibracion interna (bits/palabra, tau, lambda):", best)
_, tau, lam = best
for name, Eu in [("forma_grafo_calibrada", Eg), ("forma_sin_grafo_calibrada", E),
                 ("forma_grafo_barajado_calibrada", smooth(E, [(int(rng.integers(10)), int(rng.integers(10))) for _ in paths]))]:
    bpw, t1 = eval_form2(Eu, test_seqs, tau, lam)
    n_test = sum(len(t) - 1 for t in test_seqs)
    res[name] = {"bpb": bpw * n_test / test_bytes, "top1": t1, "bytes": dict_bytes + V * 10 + 44, "tau": tau, "lambda": lam}
    print(name, res[name])
json.dump({"meta": meta, "resultados": res}, open("resultados.json", "w"), ensure_ascii=False, indent=1)
