"""nanoWSP vectores+simbolos en un solo artefacto. Puerta en PLAN.md,
validada MCP 17/17 antes de medir. Sin backprop, nada ajustado en retenido."""
import json, struct, time
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
rng = np.random.default_rng(0)
K, DIM, CTXW, TOPCOPY = 16, 4, (0.5, 0.25, 0.15, 0.10), 96
R = {}

data = (Path.home() / "workspace/weights-improvement/weights/WSP-LANG.md").read_bytes()
cut = int(len(data) * 0.8)
train, test = data[:cut], data[cut:]
R["sizes"] = {"total": len(data), "train": len(train), "test": len(test)}

def qlog(p):  # int8 log-prob, paso 1/16
    return np.clip(np.round(np.log(np.maximum(p, 1e-9)) * 16), -127, 0).astype(np.int8)
def dqlog(a):
    return np.exp(a.astype(float) / 16)

def build(tr):
    b = np.frombuffer(tr, np.uint8)
    uni = np.bincount(b, minlength=256).astype(float)
    p_uni = (uni + 0.1) / (uni.sum() + 25.6)
    # vectores: SVD de PMI byte -> byte siguiente, sin backprop
    cnt = np.zeros((256, 256))
    np.add.at(cnt, (b[:-1], b[1:]), 1)
    tot = cnt.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cnt + 0.1) * tot / ((cnt.sum(1, keepdims=True) + 25.6) * (cnt.sum(0, keepdims=True) + 25.6)))
    pmi = np.clip(np.nan_to_num(pmi), -3, 6)
    U, S, _ = np.linalg.svd(pmi, full_matrices=False)
    emb = U[:, :DIM] * np.sqrt(S[:DIM])
    scale = np.abs(emb).max() / 127 or 1.0
    emb_q = np.clip(np.round(emb / scale), -127, 127).astype(np.int8)
    emb_d = emb_q.astype(float) * scale
    # simbolos: k-means determinista sobre vectores de bytes presentes
    present = np.where(uni > 0)[0]
    cents = [emb_d[present[np.argmax(uni[present])]]]
    for _ in range(K - 1):
        d = np.min([((emb_d[present] - c) ** 2).sum(1) for c in cents], axis=0)
        cents.append(emb_d[present[np.argmax(d)]])
    cents = np.array(cents)
    for _ in range(50):
        lab = np.argmin(((emb_d[present][:, None, :] - cents[None]) ** 2).sum(-1), axis=1)
        new = np.array([emb_d[present[lab == k]].mean(0) if (lab == k).any() else cents[k] for k in range(K)])
        if np.allclose(new, cents):
            break
        cents = new
    byte2sym = np.argmin(((emb_d[:, None, :] - cents[None]) ** 2).sum(-1), axis=1).astype(np.uint8)
    sym = byte2sym[b]
    # escalera nivel1 simbolo->simbolo, nivel2 pareja->simbolo top2, emision
    c1 = np.ones((K, K)) * 0.5
    np.add.at(c1, (sym[:-1], sym[1:]), 1)
    p1 = c1 / c1.sum(1, keepdims=True)
    c2 = np.ones((K * K, K)) * 0.25
    np.add.at(c2, (sym[:-2] * K + sym[1:-1], sym[2:]), 1)
    p2 = c2 / c2.sum(1, keepdims=True)
    top2 = np.argsort(-p2, axis=1)[:, :2]
    top2p = np.take_along_axis(p2, top2, axis=1)
    emis = np.zeros(256)
    for s in range(K):
        m = byte2sym == s
        emis[m] = (uni[m] + 0.1) / (uni[m].sum() + 0.1 * m.sum())
    # copia que viaja: top contextos exactos de 6 bytes
    # conteo vectorizado de contextos (mismo top-96 declarado; desempate lexicografico)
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
    return dict(p_uni_q=qlog(p_uni), emb_q=emb_q, emb_scale=float(scale),
                byte2sym=byte2sym, p1_q=qlog(p1), top2=top2.astype(np.uint8),
                top2p=np.clip(np.round(top2p * 255), 0, 255).astype(np.uint8),
                emis_q=qlog(emis), copy=copy)

def pack(comp, weights, vec_scale):
    out = [b"NWSP1", struct.pack("<BBBB", K, DIM, TOPCOPY, 6),
           struct.pack("<f", comp["emb_scale"]), struct.pack("<f", vec_scale),
           bytes(int(round(w * 100)) for w in weights)]
    out += [comp["p_uni_q"].tobytes(), comp["emb_q"].tobytes(), comp["byte2sym"].tobytes(),
            comp["p1_q"].tobytes(), comp["top2"].tobytes(), comp["top2p"].tobytes(),
            comp["emis_q"].tobytes()]
    for ctx, nb in comp["copy"]:
        out.append(ctx + bytes([nb]))
    return b"".join(out)

def unpack(blob):
    assert blob[:5] == b"NWSP1"
    off = 5
    k, dim, top, clen = struct.unpack_from("<BBBB", blob, off); off += 4
    emb_scale, vec_scale = struct.unpack_from("<ff", blob, off); off += 8
    weights = np.frombuffer(blob[off:off + 4], np.uint8).astype(float) / 100; off += 4
    def take(n, dt):
        nonlocal off
        a = np.frombuffer(blob[off:off + n], dt).copy(); off += n; return a
    comp = dict(p_uni_q=take(256, np.int8), emb_q=take(256 * dim, np.int8).reshape(256, dim),
                emb_scale=emb_scale, byte2sym=take(256, np.uint8),
                p1_q=take(k * k, np.int8).reshape(k, k),
                top2=take(k * k * 2, np.uint8).reshape(k * k, 2),
                top2p=take(k * k * 2, np.uint8).reshape(k * k, 2),
                emis_q=take(256, np.int8),
                copy=[(blob[off + i * 7:off + i * 7 + 6], blob[off + i * 7 + 6]) for i in range(top)])
    return comp, weights, vec_scale

def component_p(comp, vec_scale, lo, hi):
    """p del byte verdadero en posiciones [lo,hi) de data, por componente."""
    b = np.frombuffer(data, np.uint8)
    y = b[lo:hi]
    p_uni_all = dqlog(comp["p_uni_q"]); p_uni_all /= p_uni_all.sum()
    emb = comp["emb_q"].astype(float) * comp["emb_scale"]
    ctx = sum(w * emb[b[lo - 1 - j:hi - 1 - j]] for j, w in enumerate(CTXW))
    scores = ctx @ emb.T * vec_scale + np.log(p_uni_all)
    scores -= scores.max(1, keepdims=True)
    P = np.exp(scores); P /= P.sum(1, keepdims=True)
    p_vec = P[np.arange(len(y)), y]
    # simbolos escalera: 0.7 nivel2 top2 + 0.3 nivel1 (forma declarada en codigo)
    sym = comp["byte2sym"][b]
    p1 = dqlog(comp["p1_q"]); p1 /= p1.sum(1, keepdims=True)
    pair = sym[lo - 2:hi - 2] * K + sym[lo - 1:hi - 1]
    p_next_sym = 0.3 * p1[sym[lo - 1:hi - 1]]
    rows = np.arange(len(y))
    for t in range(2):
        np.add.at(p_next_sym, (rows, comp["top2"][pair, t]),
                  0.7 * comp["top2p"][pair, t].astype(float) / 255)
    emis = dqlog(comp["emis_q"])
    for s in range(K):
        m = comp["byte2sym"] == s
        emis[m] /= emis[m].sum()
    p_sym = p_next_sym[np.arange(len(y)), comp["byte2sym"][y]] * emis[y]
    copyd = dict(comp["copy"])
    p_copy = p_uni_all[y].copy()
    for i, pos in enumerate(range(lo, hi)):
        nb = copyd.get(data[pos - 6:pos])
        if nb is not None:
            p_copy[i] = 0.85 * (nb == y[i]) + 0.15 * p_uni_all[y[i]]
    return np.stack([p_copy, p_sym, p_vec, p_uni_all[y]])  # orden: copia, simbolos, vectores, unigrama

def bpb(p):
    return float(-np.log2(np.maximum(p, 1e-12)).mean())

t0 = time.time()
# validacion interna: ultimo 10% del entrenamiento
vcut = int(len(train) * 0.9)
comp_v = build(train[:vcut])
best = None
for vs in (0.25, 0.5, 1.0, 2.0, 4.0):
    Pv = component_p(comp_v, vs, vcut, len(train))
    for a in range(11):
        for bb in range(11 - a):
            for c in range(11 - a - bb):
                w = np.array([a, bb, c, 10 - a - bb - c]) / 10
                val = bpb(w @ Pv)
                if best is None or val < best[0]:
                    best = (val, vs, w)
R["validacion"] = {"bpb": round(best[0], 4), "vec_scale": best[1],
                   "pesos_copia_simbolos_vectores_unigrama": best[2].tolist()}
weights, vec_scale = best[2], best[1]

# artefacto final con todo el entrenamiento, empaquetado y recargado
blob = pack(build(train), weights, vec_scale)
(HERE / "nanowsp.bin").write_bytes(blob)
comp, w_rec, vs_rec = unpack((HERE / "nanowsp.bin").read_bytes())
R["bytes_viajan_artefacto"] = len(blob)
R["materializado_aprox_B"] = int(sum(a.nbytes * 8 for a in
    [comp["emb_q"], comp["p1_q"], comp["top2"], comp["top2p"]]) + 256 * 8 * 4)

P = component_p(comp, vs_rec, cut, len(data))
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

# controles misma forma y presupuesto
shuf = bytes(rng.permutation(np.frombuffer(train, np.uint8)))
blob_r = pack(build(shuf), weights, vec_scale)
comp_r, _, _ = unpack(blob_r)
arms["control_revuelto"] = bpb(w_rec @ component_p(comp_r, vs_rec, cut, len(data)))
comp_a = dict(comp)
comp_a["emb_q"] = rng.integers(-127, 127, comp["emb_q"].shape).astype(np.int8)
comp_a["byte2sym"] = rng.integers(0, K, 256).astype(np.uint8)
comp_a["p1_q"] = qlog(np.full((K, K), 1 / K) + rng.random((K, K)) * 0.01)
arms["pesos_aleatorios"] = bpb(w_rec @ component_p(comp_a, vs_rec, cut, len(data)))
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
        and abs(arms["constante_unigrama"] - 4.85) <= 0.05,
}
R["puerta"] = gate
R["veredicto"] = ("POSITIVO" if all(gate.values()) else
                  "PARCIAL" if arms["completo"] <= 4.60 and arms["constante_unigrama"] - arms["completo"] >= 0.25
                  else "NEGATIVO")
(HERE / "results.json").write_text(json.dumps(R, indent=2, ensure_ascii=False))
print(json.dumps(R, indent=2, ensure_ascii=False))
