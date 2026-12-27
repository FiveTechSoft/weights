"""Vectores que paguen: dim8 factores separados A/B SVD-PMI, artefacto unico.
Puerta en PLAN.md validada MCP 17/17 antes de medir. Sin backprop."""
import json, struct, time
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
rng = np.random.default_rng(0)
K, DIM, TOPCOPY = 16, 8, 40
PROFILES = [(1,0,0,0),(0.7,0.3,0,0),(0.6,0.25,0.1,0.05),(0.5,0.25,0.15,0.10)]
R = {}
data = (Path.home() / "workspace/weights-improvement/weights/WSP-LANG.md").read_bytes()
cut = int(len(data) * 0.8)
train, test = data[:cut], data[cut:]
R["sizes"] = {"total": len(data), "train": len(train), "test": len(test)}

def qlog(p):
    return np.clip(np.round(np.log(np.maximum(p, 1e-9)) * 16), -127, 0).astype(np.int8)
def dqlog(a):
    return np.exp(a.astype(float) / 16)

def build(tr):
    b = np.frombuffer(tr, np.uint8)
    uni = np.bincount(b, minlength=256).astype(float)
    p_uni = (uni + 0.1) / (uni.sum() + 25.6)
    vocab = np.where(uni > 0)[0].astype(np.uint8)
    cnt = np.zeros((256, 256))
    np.add.at(cnt, (b[:-1], b[1:]), 1)
    tot = cnt.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cnt + 0.1) * tot / ((cnt.sum(1, keepdims=True) + 25.6) * (cnt.sum(0, keepdims=True) + 25.6)))
    pmi = np.clip(np.nan_to_num(pmi), -3, 6)
    U, S, Vt = np.linalg.svd(pmi, full_matrices=False)
    A = (U[:, :DIM] * np.sqrt(S[:DIM]))[vocab]
    B = (Vt[:DIM].T * np.sqrt(S[:DIM]))[vocab]
    def quant(M):
        s = np.abs(M).max() / 127 or 1.0
        return np.clip(np.round(M / s), -127, 127).astype(np.int8), float(s)
    A_q, A_scale = quant(A); B_q, B_scale = quant(B)
    A_d = A_q.astype(float) * A_scale; B_d = B_q.astype(float) * B_scale
    feat = np.hstack([A_d, B_d])
    cents = [feat[np.argmax(uni[vocab])]]
    for _ in range(K - 1):
        d = np.min([((feat - c) ** 2).sum(1) for c in cents], axis=0)
        cents.append(feat[np.argmax(d)])
    cents = np.array(cents)
    for _ in range(50):
        lab = np.argmin(((feat[:, None, :] - cents[None]) ** 2).sum(-1), axis=1)
        new = np.array([feat[lab == k].mean(0) if (lab == k).any() else cents[k] for k in range(K)])
        if np.allclose(new, cents): break
        cents = new
    byte2sym_vocab = np.argmin(((feat[:, None, :] - cents[None]) ** 2).sum(-1), axis=1).astype(np.uint8)
    byte2sym = np.zeros(256, np.uint8); byte2sym[vocab] = byte2sym_vocab
    sym = byte2sym[b]
    c1 = np.ones((K, K)) * 0.5
    np.add.at(c1, (sym[:-1], sym[1:]), 1)
    p1 = c1 / c1.sum(1, keepdims=True)
    c2 = np.ones((K * K, K)) * 0.25
    np.add.at(c2, (sym[:-2] * K + sym[1:-1], sym[2:]), 1)
    p2 = c2 / c2.sum(1, keepdims=True)
    top2 = np.argsort(-p2, axis=1)[:, :2]
    top2p = np.take_along_axis(p2, top2, axis=1)
    arr = np.frombuffer(tr, np.uint8)
    win = np.lib.stride_tricks.sliding_window_view(arr, 7)[:-1]
    void = np.ascontiguousarray(win[:, :6]).view(np.dtype((np.void, 6))).ravel()
    uniq, counts = np.unique(void, return_counts=True)
    top = uniq[np.argsort(-counts, kind="stable")[:TOPCOPY]]
    topset = {bytes(t): Counter() for t in top}
    for i in range(len(tr) - 6):
        ctx = tr[i:i + 6]
        if ctx in topset:
            topset[ctx][tr[i + 6]] += 1
    copy = [(ctx, c.most_common(1)[0][0]) for ctx, c in topset.items()]
    unseen_p = 0.1 / (uni.sum() + 25.6)
    return dict(vocab=vocab, p_uni_q=qlog(p_uni[vocab]), unseen_q=qlog(np.array([unseen_p]))[0],
                A_q=A_q, A_scale=A_scale, B_q=B_q, B_scale=B_scale,
                byte2sym_vocab=byte2sym_vocab, p1_q=qlog(p1),
                top2=top2.astype(np.uint8),
                top2p=np.clip(np.round(top2p * 255), 0, 255).astype(np.uint8), copy=copy)

def pack(comp, weights, vec_scale, profile_idx):
    out = [b"NWSP2", struct.pack("<BBBBH", K, DIM, TOPCOPY, 6, len(comp["vocab"])),
           struct.pack("<fff", comp["A_scale"], comp["B_scale"], vec_scale),
           bytes([profile_idx, int(comp["unseen_q"]) & 0xFF]),
           bytes(int(round(w * 100)) for w in weights)]
    out += [comp["vocab"].tobytes(), comp["p_uni_q"].tobytes(), comp["A_q"].tobytes(),
            comp["B_q"].tobytes(), comp["byte2sym_vocab"].tobytes(), comp["p1_q"].tobytes(),
            comp["top2"].tobytes(), comp["top2p"].tobytes()]
    for ctx, nb in comp["copy"]:
        out.append(ctx + bytes([nb]))
    return b"".join(out)

def unpack(blob):
    assert blob[:5] == b"NWSP2"
    off = 5
    k, dim, top, clen, vlen = struct.unpack_from("<BBBBH", blob, off); off += 6
    A_scale, B_scale, vec_scale = struct.unpack_from("<fff", blob, off); off += 12
    profile_idx = blob[off]; unseen_q = np.int8(blob[off + 1] if blob[off + 1] < 128 else blob[off + 1] - 256); off += 2
    weights = np.frombuffer(blob[off:off + 4], np.uint8).astype(float) / 100; off += 4
    def take(n, dt):
        nonlocal off
        a = np.frombuffer(blob[off:off + n], dt).copy(); off += n; return a
    comp = dict(vocab=take(vlen, np.uint8), p_uni_q=take(vlen, np.int8),
                A_q=take(vlen * dim, np.int8).reshape(vlen, dim), A_scale=A_scale,
                B_q=take(vlen * dim, np.int8).reshape(vlen, dim), B_scale=B_scale,
                byte2sym_vocab=take(vlen, np.uint8),
                p1_q=take(k * k, np.int8).reshape(k, k),
                top2=take(k * k * 2, np.uint8).reshape(k * k, 2),
                top2p=take(k * k * 2, np.uint8).reshape(k * k, 2),
                unseen_q=unseen_q,
                copy=[(blob[off + i * 7:off + i * 7 + 6], blob[off + i * 7 + 6]) for i in range(top)])
    assert off + top * 7 == len(blob), (off, len(blob))
    return comp, weights, vec_scale, profile_idx

def component_p(comp, vec_scale, profile_idx, lo, hi):
    b = np.frombuffer(data, np.uint8)
    y = b[lo:hi]
    vocab = comp["vocab"]; vlen = len(vocab)
    idx = np.full(256, -1); idx[vocab] = np.arange(vlen)
    p_uni_all = np.full(256, float(dqlog(np.array([comp["unseen_q"]]))[0]))
    p_uni_all[vocab] = dqlog(comp["p_uni_q"])
    p_uni_all /= p_uni_all.sum()
    A = np.zeros((256, DIM)); A[vocab] = comp["A_q"].astype(float) * comp["A_scale"]
    B = comp["B_q"].astype(float) * comp["B_scale"]
    prof = PROFILES[profile_idx]
    ctx = sum(w * A[b[lo - 1 - j:hi - 1 - j]] for j, w in enumerate(prof) if w)
    scores = ctx @ B.T * vec_scale + np.log(p_uni_all[vocab])
    scores -= scores.max(1, keepdims=True)
    P = np.exp(scores); P /= P.sum(1, keepdims=True)
    yi = idx[y]
    p_vec = np.where(yi >= 0, P[np.arange(len(y)), np.maximum(yi, 0)], p_uni_all[y])
    byte2sym = np.zeros(256, np.uint8); byte2sym[vocab] = comp["byte2sym_vocab"]
    sym = byte2sym[b]
    p1 = dqlog(comp["p1_q"]); p1 /= p1.sum(1, keepdims=True)
    pair = sym[lo - 2:hi - 2] * K + sym[lo - 1:hi - 1]
    p_next_sym = 0.3 * p1[sym[lo - 1:hi - 1]]
    rows = np.arange(len(y))
    for t in range(2):
        np.add.at(p_next_sym, (rows, comp["top2"][pair, t]),
                  0.7 * comp["top2p"][pair, t].astype(float) / 255)
    emis = p_uni_all.copy()
    for s in range(K):
        m = byte2sym == s
        if m.any(): emis[m] = p_uni_all[m] / p_uni_all[m].sum()
    p_sym = np.where(yi >= 0, p_next_sym[rows, byte2sym[y]] * emis[y], p_uni_all[y])
    copyd = dict(comp["copy"])
    p_copy = p_uni_all[y].copy()
    for i, pos in enumerate(range(lo, hi)):
        nb = copyd.get(data[pos - 6:pos])
        if nb is not None:
            p_copy[i] = 0.85 * (nb == y[i]) + 0.15 * p_uni_all[y[i]]
    return np.stack([p_copy, p_sym, p_vec, p_uni_all[y]])

def bpb(p):
    return float(-np.log2(np.maximum(p, 1e-12)).mean())

t0 = time.time()
vcut = int(len(train) * 0.9)
comp_v = build(train[:vcut])
best = None
for pi in range(len(PROFILES)):
    for vs in (0.25, 0.5, 1.0, 2.0, 4.0):
        Pv = component_p(comp_v, vs, pi, vcut, len(train))
        for a in range(11):
            for bb in range(11 - a):
                for c in range(11 - a - bb):
                    w = np.array([a, bb, c, 10 - a - bb - c]) / 10
                    val = bpb(w @ Pv)
                    if best is None or val < best[0]:
                        best = (val, vs, w, pi)
R["validacion"] = {"bpb": round(best[0], 4), "vec_scale": best[1],
                   "pesos_copia_simbolos_vectores_unigrama": best[2].tolist(),
                   "perfil_contexto": list(PROFILES[best[3]])}
weights, vec_scale, profile_idx = best[2], best[1], best[3]

blob = pack(build(train), weights, vec_scale, profile_idx)
(HERE / "nanowsp2.bin").write_bytes(blob)
comp, w_rec, vs_rec, pi_rec = unpack((HERE / "nanowsp2.bin").read_bytes())
R["bytes_viajan_artefacto"] = len(blob)
R["vocabulario"] = int(len(comp["vocab"]))
R["bytes_no_vistos_en_retenido"] = int(sum(1 for x in test if x not in set(comp["vocab"].tolist())))
R["materializado_aprox_B"] = int((comp["A_q"].size + comp["B_q"].size + comp["p1_q"].size) * 8
                                 + comp["top2"].size * 8 + 256 * 8 * 4)

P = component_p(comp, vs_rec, pi_rec, cut, len(data))
names = ["copia", "simbolos", "vectores", "unigrama"]
arms = {"completo": bpb(w_rec @ P)}
for i, n in enumerate(names):
    arms[f"solo_{n}"] = bpb(P[i])
for i, n in enumerate(names[:3]):
    w = w_rec.copy(); w[i] = 0
    if w.sum() == 0:
        w[:] = 1; w[i] = 0
    arms[f"sin_{n}"] = bpb((w / w.sum()) @ P)
arms["sin_forma_uniforme"] = bpb(np.full(4, 0.25) @ P)
arms["constante_unigrama"] = arms["solo_unigrama"]

shuf = bytes(rng.permutation(np.frombuffer(train, np.uint8)))
comp_r, _, _, _ = unpack(pack(build(shuf), weights, vec_scale, profile_idx))
arms["control_revuelto"] = bpb(w_rec @ component_p(comp_r, vs_rec, pi_rec, cut, len(data)))
comp_a = dict(comp)
comp_a["A_q"] = rng.integers(-127, 127, comp["A_q"].shape).astype(np.int8)
comp_a["B_q"] = rng.integers(-127, 127, comp["B_q"].shape).astype(np.int8)
comp_a["byte2sym_vocab"] = rng.integers(0, K, len(comp["vocab"])).astype(np.uint8)
comp_a["p1_q"] = qlog(np.full((K, K), 1 / K) + rng.random((K, K)) * 0.01)
arms["pesos_aleatorios"] = bpb(w_rec @ component_p(comp_a, vs_rec, pi_rec, cut, len(data)))
R["bpb_retenido"] = {k: round(v, 4) for k, v in arms.items()}
R["segundos"] = round(time.time() - t0, 1)

best_solo = min(arms[f"solo_{n}"] for n in names)
gate = {
    "1_completo<=4.20": arms["completo"] <= 4.20,
    "2_supera_mejor_solo>=0.03_y_constante>=0.50":
        best_solo - arms["completo"] >= 0.03 and arms["constante_unigrama"] - arms["completo"] >= 0.50,
    "3_bytes<=4096_y_materializado<=65536":
        R["bytes_viajan_artefacto"] <= 4096 and R["materializado_aprox_B"] <= 65536,
    "4_ablaciones_pagan": arms["sin_vectores"] - arms["completo"] >= 0.01
        and arms["sin_simbolos"] - arms["completo"] >= 0.01
        and arms["sin_copia"] - arms["completo"] >= 0.005,
    "5_controles": arms["control_revuelto"] >= arms["completo"] + 0.50
        and arms["pesos_aleatorios"] >= arms["completo"] + 0.50
        and abs(arms["constante_unigrama"] - 4.927) <= 0.05,
}
R["puerta"] = gate
R["veredicto"] = ("POSITIVO" if all(gate.values()) else
                  "PARCIAL" if arms["completo"] <= 4.60 and arms["constante_unigrama"] - arms["completo"] >= 0.25
                  else "NEGATIVO")
(HERE / "results.json").write_text(json.dumps(R, indent=2, ensure_ascii=False))
print(json.dumps(R, indent=2, ensure_ascii=False))
