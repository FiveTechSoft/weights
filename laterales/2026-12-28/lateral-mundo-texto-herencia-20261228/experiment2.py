"""Mundo texto: herencia con deriva de vocabulario (2026-12-28).

Artefacto padre vectores+copia+simbolos+unigrama sin backprop sobre
WSP-LANG.md (texto propio del proyecto). Heredero: 96 palabras
sustituidas por superficies nuevas; candidato re-etiqueta por firma
de vecinos ancla (Hungarian), artefacto congelado, rollback si no
mejora al ciego en validacion del heredero. Puerta en PLAN.md,
validada MCP 17/17 antes de medir. Sin commit/push, ronda 187
intacta."""
import json, math, os, re, time
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = "/home/hatch/workspace/weights-improvement/weights/WSP-LANG.md"
V_WORDS, DIM, K, COPY_TOP, N_DRIFT = 384, 8, 24, 256, 96
UNK = V_WORDS
V = V_WORDS + 1

words = re.findall(r"[a-záéíóúñü]+", open(TEXT, encoding="utf-8").read().lower())
n = len(words)
cuts = [int(n * f) for f in (0.60, 0.70, 0.80)]
parent_words, probe_words = words[:cuts[0]], words[cuts[0]:cuts[1]]
val_words, held_words = words[cuts[1]:cuts[2]], words[cuts[2]:]
vocab = [w for w, _ in Counter(parent_words).most_common(V_WORDS)]
wid = {w: i for i, w in enumerate(vocab)}


def encode(ws):
    return np.array([wid.get(w, UNK) for w in ws], dtype=np.int64)


def byte_lens(ws):
    return np.array([len(w.encode("utf-8")) + 1 for w in ws], dtype=np.float64)


parent_ids = encode(parent_words)


def quantize_int8(M):
    scale = np.abs(M).max() / 127.0 if np.abs(M).max() > 0 else 1.0
    q = np.clip(np.round(M / scale), -127, 127)
    return q * scale


def kmeans(X, k, seed=0, iters=50):
    rng = np.random.default_rng(seed)
    cent = X[rng.choice(len(X), size=k, replace=False)].copy()
    lab = np.zeros(len(X), dtype=np.int64)
    for _ in range(iters):
        d = ((X[:, None, :] - cent[None]) ** 2).sum(-1)
        new = d.argmin(1)
        if (new == lab).all():
            break
        lab = new
        for j in range(k):
            if (lab == j).any():
                cent[j] = X[lab == j].mean(0)
    return lab


class Artefact:
    def __init__(self, ids, vsize):
        self.vsize = vsize
        cnt = np.bincount(ids, minlength=vsize).astype(np.float64)
        self.uni = (cnt + 0.1) / (cnt + 0.1).sum()
        # vectores: SVD de PPMI prev -> next, factores separados
        C = np.zeros((vsize, vsize))
        np.add.at(C, (ids[:-1], ids[1:]), 1.0)
        tot = C.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log(C * tot / np.outer(C.sum(1), C.sum(0)))
        ppmi = np.where(C > 0, np.maximum(pmi, 0.0), 0.0)
        U, S, Vt = np.linalg.svd(ppmi, full_matrices=False)
        A = U[:, :DIM] * np.sqrt(S[:DIM])
        B = Vt.T[:, :DIM] * np.sqrt(S[:DIM])
        self.A, self.B = quantize_int8(A), quantize_int8(B)
        # simbolos
        self.sym = kmeans(self.A + self.B, K)
        trans = np.full((K, K), 0.1)
        np.add.at(trans, (self.sym[ids[:-1]], self.sym[ids[1:]]), 1.0)
        trans /= trans.sum(1, keepdims=True)
        mass = np.bincount(self.sym, weights=self.uni, minlength=K)
        emit = self.uni / np.maximum(mass[self.sym], 1e-12)
        self.sym_prob = trans[:, self.sym] * emit[None, :]
        self.sym_prob /= self.sym_prob.sum(1, keepdims=True)
        # copia top contextos exactos de dos previas
        ctx = defaultdict(Counter)
        for a, b, c in zip(ids[:-2], ids[1:-1], ids[2:]):
            ctx[(int(a), int(b))][int(c)] += 1
        ranked = sorted(ctx.items(),
                        key=lambda kv: (-sum(kv[1].values()), kv[0]))
        self.copy = {}
        for key, counter in ranked[:COPY_TOP]:
            self.copy[key] = counter.most_common(1)[0][0]
        self._vec_cache = {}

    def vec_prob_matrix(self, scale):
        if scale not in self._vec_cache:
            scores = scale * (self.A @ self.B.T) + np.log(self.uni)[None, :]
            scores -= scores.max(1, keepdims=True)
            p = np.exp(scores)
            self._vec_cache[scale] = p / p.sum(1, keepdims=True)
        return self._vec_cache[scale]

    def component_probs(self, ids, scale):
        """Prob. del token real por componente [vec, copia, sim, uni]."""
        prev2, prev1, cur = ids[:-2], ids[1:-1], ids[2:]
        vec = self.vec_prob_matrix(scale)[prev1, cur]
        sym = self.sym_prob[self.sym[prev1], cur]
        uni = self.uni[cur]
        copia = uni.copy()
        for i, (a, b, c) in enumerate(zip(prev2, prev1, cur)):
            stored = self.copy.get((int(a), int(b)))
            if stored is not None:
                copia[i] = 0.85 * (1.0 if stored == c else 0.0) + 0.15 * uni[i]
        return np.column_stack([vec, copia, sym, uni])


def bpb(comp, weights, blens, mask=None):
    p = np.maximum(comp @ np.asarray(weights), 1e-12)
    if mask is None:
        return float(-np.log2(p).sum() / blens[2:].sum())
    return float(-np.log2(p[mask]).sum() / blens[2:][mask].sum())


def arm_bpb(comp, weights, blens, actual_ids, drift_set, divide_novel=False):
    """Intento 2: OOV verdadero excluido; ciego/constante P(UNK)/96."""
    mask = actual_ids[2:] != UNK
    adj = comp
    if divide_novel:
        adj = comp.copy()
        novel_pos = np.isin(actual_ids[2:], list(drift_set))
        adj[novel_pos] /= N_DRIFT
    return bpb(adj, weights, blens, mask)


def select_mixture(art, val_ids, val_blens, val_mask=None):
    best = None
    steps = [i / 10 for i in range(11)]
    for scale in (0.5, 1.0, 2.0):
        comp = art.component_probs(val_ids, scale)
        for w0 in steps:
            for w1 in steps:
                for w2 in steps:
                    w3 = 1.0 - w0 - w1 - w2
                    if w3 < -1e-9:
                        continue
                    w = (w0, w1, w2, round(w3, 10))
                    val = bpb(comp, w, val_blens, val_mask)
                    if best is None or val < best[0]:
                        best = (val, scale, w)
    return best  # (bpb_val, escala, pesos)


# Padre: seleccion en su validacion interna, reconstruccion con todo
split = int(len(parent_ids) * 0.9)
core = Artefact(parent_ids[:split], V)
sel_bpb, scale, weights = select_mixture(
    core, parent_ids[split:], byte_lens(parent_words[split:]),
    parent_ids[split:][2:] != UNK)
parent = Artefact(parent_ids, V)
weights = np.array(weights)
print(f"padre: mezcla vec/copia/sim/uni={weights} escala={scale} "
      f"bpb_val_interna={sel_bpb:.4f}")

bytes_travelling = (2 * V * DIM + 8 + COPY_TOP * 7 + V + K * K + V)
vocab_bytes = sum(len(w.encode('utf-8')) + 1 for w in vocab)
print(f"bytes que viajan={bytes_travelling} vocabulario aparte={vocab_bytes}")

ranked_ids = list(range(V_WORDS))  # vocab ya ordenado por frecuencia


def drift_ids(ids, drift_set, novel_of):
    out = ids.copy()
    for d, j in novel_of.items():
        out[ids == d] = V + j
    return out


def signatures(ids, targets, drift_set):
    """Firma de vecinos ancla (previa/siguiente) por objetivo."""
    pos = {t: i for i, t in enumerate(targets)}
    sig = np.zeros((len(targets), 2 * V))
    for i, tok in enumerate(ids):
        if tok not in pos:
            continue
        row = sig[pos[tok]]
        if i > 0 and ids[i - 1] not in drift_set and ids[i - 1] < V:
            row[ids[i - 1]] += 1
        if i + 1 < len(ids) and ids[i + 1] not in drift_set and ids[i + 1] < V:
            row[V + ids[i + 1]] += 1
    return sig


def translate(ids, mapping):
    """mapping: id novel (V+j) -> id padre. Resto intacto."""
    out = ids.copy()
    for novel, pid in mapping.items():
        out[ids == novel] = pid
    return out


def run_seed(seed):
    rng = np.random.default_rng(seed)
    drift = sorted(rng.choice(ranked_ids[15:180], size=N_DRIFT,
                               replace=False).tolist())
    drift_set = set(drift)
    novel_of = {d: j for j, d in enumerate(drift)}
    probe_d = drift_ids(encode(probe_words), drift_set, novel_of)
    val_d = drift_ids(encode(val_words), drift_set, novel_of)
    held_d = drift_ids(encode(held_words), drift_set, novel_of)
    held_bl, val_bl = byte_lens(held_words), byte_lens(val_words)

    # emparejamiento por firma ancla
    sig_parent = signatures(parent_ids, drift, drift_set)
    sig_heir = signatures(probe_d, [V + j for j in range(N_DRIFT)],
                          set(range(V, V + N_DRIFT)))
    def norm(M):
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        return M / np.maximum(nrm, 1e-12)
    sim = norm(sig_heir) @ norm(sig_parent).T
    rows, cols = linear_sum_assignment(-sim)
    mapping = {V + int(r): drift[int(c)] for r, c in zip(rows, cols)}
    exact_initial = float(np.mean([mapping[V + j] == drift[j]
                                   for j in range(N_DRIFT)]))
    # refinamiento iterativo declarado: firma con vecinos traducidos
    sig_parent_all = signatures(parent_ids, drift, set())
    for _ in range(2):
        sig_h = np.zeros((N_DRIFT, 2 * V))
        for i, tok in enumerate(probe_d):
            if tok < V:
                continue
            row = sig_h[tok - V]
            if i > 0:
                nb = mapping.get(int(probe_d[i - 1]), int(probe_d[i - 1]))
                if nb < V:
                    row[nb] += 1
            if i + 1 < len(probe_d):
                nb = mapping.get(int(probe_d[i + 1]), int(probe_d[i + 1]))
                if nb < V:
                    row[V + nb] += 1
        sim = norm(sig_h) @ norm(sig_parent_all).T
        rows, cols = linear_sum_assignment(-sim)
        mapping = {V + int(r): drift[int(c)] for r, c in zip(rows, cols)}
    exact = float(np.mean([mapping[V + j] == drift[j]
                           for j in range(N_DRIFT)]))
    rng_b = np.random.default_rng(70000 + seed)
    perm = rng_b.permutation(N_DRIFT)
    mapping_shuffled = {V + j: drift[int(perm[j])] for j in range(N_DRIFT)}
    mapping_oracle = {V + j: drift[j] for j in range(N_DRIFT)}
    mapping_blind = {V + j: UNK for j in range(N_DRIFT)}

    held_actual, val_actual = encode(held_words), encode(val_words)
    arms = {}
    comps = {}
    for name, mp in [("candidato", mapping), ("ciego", mapping_blind),
                     ("barajado", mapping_shuffled),
                     ("oraculo", mapping_oracle)]:
        comp = parent.component_probs(translate(held_d, mp), scale)
        comps[name] = comp
        arms[name] = arm_bpb(comp, weights, held_bl, held_actual,
                             drift_set, divide_novel=(name == "ciego"))
    # rollback segun validacion del heredero
    cand_val = arm_bpb(parent.component_probs(translate(val_d, mapping),
                                              scale),
                       weights, val_bl, val_actual, drift_set)
    blind_val = arm_bpb(parent.component_probs(translate(val_d,
                                                         mapping_blind),
                                               scale),
                        weights, val_bl, val_actual, drift_set,
                        divide_novel=True)
    rollback = cand_val >= blind_val
    if rollback:
        arms["candidato"] = arms["ciego"]
        comps["candidato"] = comps["ciego"]
    # constante: unigrama del padre
    arms["constante"] = arm_bpb(comps["ciego"], (0, 0, 0, 1), held_bl,
                                held_actual, drift_set, divide_novel=True)
    # todo: re-elaborar desde la sonda escasa, mezcla en validacion heredero
    todo = Artefact(probe_d, V + N_DRIFT)
    _, todo_scale, todo_w = select_mixture(todo, val_d, val_bl,
                                           val_actual[2:] != UNK)
    arms["todo"] = arm_bpb(todo.component_probs(held_d, todo_scale),
                           np.array(todo_w), held_bl, held_actual, drift_set)
    # ablaciones del candidato (pesos renormalizados)
    for i, name in enumerate(["sin_vectores", "sin_copia", "sin_simbolos"]):
        w = weights.copy()
        w[i] = 0.0
        arms[name] = arm_bpb(comps["candidato"], w / w.sum(), held_bl,
                             held_actual, drift_set,
                             divide_novel=rollback)
    return {"seed": seed, "arms_bpb": arms, "matching_exact": exact,
            "matching_exact_initial": exact_initial,
            "rollback": bool(rollback), "cand_val_bpb": cand_val,
            "blind_val_bpb": blind_val}


t0 = time.time()
results = [run_seed(s) for s in range(5)]
repeat0 = run_seed(0)
deterministic = (repeat0["arms_bpb"]["candidato"]
                 == results[0]["arms_bpb"]["candidato"])
names = list(results[0]["arms_bpb"])
means = {k: float(np.mean([r["arms_bpb"][k] for r in results]))
         for k in names}
exact_mean = float(np.mean([r["matching_exact"] for r in results]))

# rechazo fuera de mundo: token fuera de padre + superficies nuevas
allowed = set(range(V + N_DRIFT))
def interrogate(seq):
    return "RECHAZADO" if any(t not in allowed for t in seq) else "OK"
oov_tests = [[9999, 3, 4], [1, 2, 12345], [V + N_DRIFT, 0, 1],
             [7, 8888, 9], [0, 1, 7777]]
reject = float(np.mean([interrogate(s) == "RECHAZADO" for s in oov_tests]))
in_world_ok = interrogate([3, 40, V + 2, 17]) == "OK"

clauses = {
    "1_candidato_supera_ciego_barajado_todo": bool(
        means["candidato"] <= means["ciego"] - 0.10
        and means["candidato"] <= means["barajado"] - 0.10
        and means["candidato"] <= means["todo"] - 0.03),
    "2_recupera_oraculo": bool(means["candidato"] <= means["oraculo"] + 0.20),
    "3_bytes_y_ablaciones_pagan": bool(
        bytes_travelling <= 10240
        and all(means[a] >= means["candidato"] + 0.005
                for a in ("sin_vectores", "sin_copia", "sin_simbolos"))),
    "4_rechazo_y_constante": bool(
        reject == 1.0 and in_world_ok
        and means["constante"] >= means["candidato"] + 0.10),
}
if all(clauses.values()):
    verdict = "POSITIVO"
elif (means["candidato"] <= means["ciego"] - 0.05
      and means["candidato"] <= means["barajado"] - 0.05
      and reject == 1.0):
    verdict = "PARCIAL"
else:
    verdict = "NEGATIVO"

out = {
    "tokens_total": n, "splits": {"padre": len(parent_words),
    "sonda": len(probe_words), "validacion": len(val_words),
    "retenido": len(held_words)},
    "mixture_weights_vec_copia_sim_uni": weights.tolist(),
    "vector_scale": scale, "parent_internal_val_bpb": sel_bpb,
    "bytes_travelling": bytes_travelling, "vocab_bytes_separate": vocab_bytes,
    "map_bytes_local": N_DRIFT * 2,
    "per_seed": results, "means_bpb": means,
    "matching_exact_mean": exact_mean,
    "reject_oov": reject, "in_world_ok": in_world_ok,
    "deterministic_seed0": deterministic,
    "clauses": clauses, "verdict": verdict,
    "cpu_seconds": round(time.time() - t0, 2),
}
with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(json.dumps({k: out[k] for k in
                  ("means_bpb", "matching_exact_mean", "clauses",
                   "verdict", "deterministic_seed0")},
                 indent=2, ensure_ascii=False))
for r in results:
    print(r["seed"], {k: round(v, 4) for k, v in r["arms_bpb"].items()},
          "exact", round(r["matching_exact"], 3), "rollback", r["rollback"])
