"""Texto refrescado: herencia re-elaborando solo el peldaño rancio.

Tras mundo texto NEGATIVO. Firma de segundo orden (identidad +
simbolos de vecinos + media de vectores de vecinos), mas vida de
sonda (15%), deteccion de peldaño rancio en validacion (5%):
refrescar desde la sonda traducida solo el componente cuyo bpb
solo mejora >=0,02; resto congelado; mezcla re-seleccionada en
validacion; rollback a sin_refresco. Puerta en PLAN.md validada
MCP 17/17 antes de medir. Texto propio WSP-LANG.md. Sin
commit/push, ronda 187 intacta.
"""
import copy as copy_mod
import json, math, os, re, time
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = "/home/hatch/workspace/weights-improvement/weights/WSP-LANG.md"
V_WORDS, DIM, K, COPY_TOP, N_DRIFT = 384, 8, 24, 256, 96
UNK = V_WORDS
V = V_WORDS + 1
STALE_EPS = 0.02
RUNGS = ["vectores", "copia", "simbolos", "unigrama"]

words = re.findall(r"[a-záéíóúñü]+", open(TEXT, encoding="utf-8").read().lower())
n = len(words)
cuts = [int(n * f) for f in (0.60, 0.75, 0.80)]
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
        self.sym = kmeans(self.A + self.B, K)
        self.sym_prob = sym_prob_from(ids, self.sym, self.uni, vsize)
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


def sym_prob_from(ids, sym, uni, vsize):
    trans = np.full((K, K), 0.1)
    np.add.at(trans, (sym[ids[:-1]], sym[ids[1:]]), 1.0)
    trans /= trans.sum(1, keepdims=True)
    mass = np.bincount(sym, weights=uni, minlength=K)
    emit = uni / np.maximum(mass[sym], 1e-12)
    sp = trans[:, sym] * emit[None, :]
    sp /= sp.sum(1, keepdims=True)
    return sp


def bpb(comp, weights, blens, mask=None):
    p = np.maximum(comp @ np.asarray(weights, dtype=np.float64), 1e-12)
    if mask is None:
        return float(-np.log2(p).sum() / blens[2:].sum())
    return float(-np.log2(p[mask]).sum() / blens[2:][mask].sum())


def arm_bpb(comp, weights, blens, actual_ids, drift_set, divide_novel=False):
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
    return best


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

ranked_ids = list(range(V_WORDS))
EMB = parent.A + parent.B  # vectores del padre para firma segundo orden


def drift_ids(ids, novel_of):
    out = ids.copy()
    for d, j in novel_of.items():
        out[ids == d] = V + j
    return out


def translate(ids, mapping):
    out = ids.copy()
    for novel, pid in mapping.items():
        out[ids == novel] = pid
    return out


def features(ids, targets, exclude, mapping=None):
    """Bloques identidad / simbolos de vecinos / media vectores vecinos.

    exclude: conjunto de ids vecinos a ignorar (deriva/novelas en
    ronda ancla). mapping: traducir vecinos novela->padre antes de
    contar (refinamiento); vecinos sin traducir y >=V se ignoran.
    """
    pos = {t: i for i, t in enumerate(targets)}
    ident = np.zeros((len(targets), 2 * V))
    symb = np.zeros((len(targets), 2 * K))
    emb = np.zeros((len(targets), 2 * DIM))
    emb_cnt = np.zeros((len(targets), 2))
    for i, tok in enumerate(ids):
        if tok not in pos:
            continue
        r = pos[tok]
        for side, j in ((0, i - 1), (1, i + 1)):
            if j < 0 or j >= len(ids):
                continue
            nb = int(ids[j])
            if mapping is not None:
                nb = mapping.get(nb, nb)
            if nb in exclude or nb >= V:
                continue
            ident[r, side * V + nb] += 1
            symb[r, side * K + parent.sym[nb]] += 1
            emb[r, side * DIM:(side + 1) * DIM] += EMB[nb]
            emb_cnt[r, side] += 1
    for side in (0, 1):
        m = emb_cnt[:, side] > 0
        emb[m, side * DIM:(side + 1) * DIM] /= emb_cnt[m, side][:, None]
    return ident, symb, emb


def cos_sim(X, Y):
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
    return Xn @ Yn.T


def similarity(heir_feats, parent_feats):
    return (0.5 * cos_sim(heir_feats[0], parent_feats[0])
            + 0.25 * cos_sim(heir_feats[1], parent_feats[1])
            + 0.25 * cos_sim(heir_feats[2], parent_feats[2]))


def match(probe_d, drift):
    drift_set = set(drift)
    novel_set = set(range(V, V + N_DRIFT))
    pf = features(parent_ids, drift, drift_set)
    hf = features(probe_d, [V + j for j in range(N_DRIFT)], novel_set)
    rows, cols = linear_sum_assignment(-similarity(hf, pf))
    mapping = {V + int(r): drift[int(c)] for r, c in zip(rows, cols)}
    exact0 = float(np.mean([mapping[V + j] == drift[j]
                            for j in range(N_DRIFT)]))
    pf_all = features(parent_ids, drift, set())
    for _ in range(2):
        hf = features(probe_d, [V + j for j in range(N_DRIFT)], set(),
                      mapping=mapping)
        rows, cols = linear_sum_assignment(-similarity(hf, pf_all))
        mapping = {V + int(r): drift[int(c)] for r, c in zip(rows, cols)}
    exact = float(np.mean([mapping[V + j] == drift[j]
                           for j in range(N_DRIFT)]))
    return mapping, exact0, exact


def refreshed_rungs(probe_t):
    """Versiones refrescadas de cada peldaño desde la sonda traducida."""
    probe_art = Artefact(probe_t, V)
    return {
        "vectores": (probe_art.A, probe_art.B),
        "copia": probe_art.copy,
        "simbolos": sym_prob_from(probe_t, parent.sym, probe_art.uni, V),
        "unigrama": probe_art.uni,
    }


def hybrid(rungs_fresh, stale):
    art = copy_mod.copy(parent)
    art._vec_cache = {}
    if "vectores" in stale:
        art.A, art.B = rungs_fresh["vectores"]
    if "copia" in stale:
        art.copy = rungs_fresh["copia"]
    if "simbolos" in stale:
        art.sym_prob = rungs_fresh["simbolos"]
    if "unigrama" in stale:
        art.uni = rungs_fresh["unigrama"]
    return art


def component_val_bpb(art, val_t, val_bl, val_actual, drift_set):
    comp = art.component_probs(val_t, scale)
    out = []
    for i in range(4):
        w = np.zeros(4); w[i] = 1.0
        out.append(arm_bpb(comp, w, val_bl, val_actual, drift_set))
    return out


def refreshed_arm(mapping, probe_d, val_d, held_d, val_bl, held_bl,
                  val_actual, held_actual, drift_set):
    """Deteccion de rancio + refresco solo de lo rancio + mezcla.

    Devuelve (bpb_retenido, bpb_validacion, stale, mezcla, escala,
    comp_retenido, comp_validacion_componentes_heredado/refrescado).
    """
    probe_t = translate(probe_d, mapping)
    val_t = translate(val_d, mapping)
    held_t = translate(held_d, mapping)
    fresh = refreshed_rungs(probe_t)
    base_comp_val = component_val_bpb(parent, val_t, val_bl,
                                      val_actual, drift_set)
    stale = []
    fresh_comp_val = {}
    for rung in RUNGS:
        art1 = hybrid(fresh, [rung])
        cv = component_val_bpb(art1, val_t, val_bl, val_actual, drift_set)
        fresh_comp_val[rung] = cv[RUNGS.index(rung)]
        if cv[RUNGS.index(rung)] <= base_comp_val[RUNGS.index(rung)] - STALE_EPS:
            stale.append(rung)
    art = hybrid(fresh, stale)
    val_bpb_mix, sc, w = select_mixture(art, val_t, val_bl,
                                        val_actual[2:] != UNK)
    comp_held = art.component_probs(held_t, sc)
    held_bpb = arm_bpb(comp_held, np.array(w), held_bl, held_actual,
                       drift_set)
    diag = {"component_val_inherited": dict(zip(RUNGS, base_comp_val)),
            "component_val_refreshed": fresh_comp_val}
    return held_bpb, val_bpb_mix, stale, list(w), sc, comp_held, diag


def run_seed(seed):
    rng = np.random.default_rng(seed)
    drift = sorted(rng.choice(ranked_ids[15:180], size=N_DRIFT,
                               replace=False).tolist())
    drift_set = set(drift)
    novel_of = {d: j for j, d in enumerate(drift)}
    probe_d = drift_ids(encode(probe_words), novel_of)
    val_d = drift_ids(encode(val_words), novel_of)
    held_d = drift_ids(encode(held_words), novel_of)
    held_bl, val_bl = byte_lens(held_words), byte_lens(val_words)
    held_actual, val_actual = encode(held_words), encode(val_words)

    mapping, exact0, exact = match(probe_d, drift)
    rng_b = np.random.default_rng(70000 + seed)
    perm = rng_b.permutation(N_DRIFT)
    mapping_shuffled = {V + j: drift[int(perm[j])] for j in range(N_DRIFT)}
    mapping_oracle = {V + j: drift[j] for j in range(N_DRIFT)}
    mapping_blind = {V + j: UNK for j in range(N_DRIFT)}

    arms, comps = {}, {}
    for name, mp in [("sin_refresco", mapping), ("ciego", mapping_blind),
                     ("oraculo", mapping_oracle)]:
        comp = parent.component_probs(translate(held_d, mp), scale)
        comps[name] = comp
        arms[name] = arm_bpb(comp, weights, held_bl, held_actual,
                             drift_set, divide_novel=(name == "ciego"))
    # candidato refrescado y barajado refrescado: mismo procedimiento
    (cand_held, cand_val, stale, cand_w, cand_sc,
     cand_comp, diag) = refreshed_arm(
        mapping, probe_d, val_d, held_d, val_bl, held_bl,
        val_actual, held_actual, drift_set)
    (shuf_held, shuf_val, stale_shuf, shuf_w, shuf_sc,
     _sc, _sd) = refreshed_arm(
        mapping_shuffled, probe_d, val_d, held_d, val_bl, held_bl,
        val_actual, held_actual, drift_set)
    # rollback frente a sin_refresco en validacion
    sin_val = arm_bpb(
        parent.component_probs(translate(val_d, mapping), scale),
        weights, val_bl, val_actual, drift_set)
    rollback = cand_val >= sin_val
    arms["candidato"] = arms["sin_refresco"] if rollback else cand_held
    comps["candidato"] = comps["sin_refresco"] if rollback else cand_comp
    cand_weights = weights if rollback else np.array(cand_w)
    arms["barajado"] = shuf_held
    arms["constante"] = arm_bpb(comps["ciego"], (0, 0, 0, 1), held_bl,
                                held_actual, drift_set, divide_novel=True)
    # todo: re-elaborar entero desde la sonda, mezcla en validacion
    todo = Artefact(probe_d, V + N_DRIFT)
    _, todo_scale, todo_w = select_mixture(todo, val_d, val_bl,
                                           val_actual[2:] != UNK)
    arms["todo"] = arm_bpb(todo.component_probs(held_d, todo_scale),
                           np.array(todo_w), held_bl, held_actual, drift_set)
    # ablaciones diagnostico del candidato
    for i, name in enumerate(["sin_vectores", "sin_copia", "sin_simbolos"]):
        w = cand_weights.copy()
        w[i] = 0.0
        arms[name] = (arm_bpb(comps["candidato"], w / w.sum(), held_bl,
                              held_actual, drift_set)
                      if w.sum() > 0 else float("nan"))
    return {"seed": seed, "arms_bpb": arms, "matching_exact": exact,
            "matching_exact_initial": exact0, "rollback": bool(rollback),
            "stale_rungs": stale, "stale_rungs_shuffled": stale_shuf,
            "candidate_mixture": cand_w, "candidate_scale": cand_sc,
            "shuffled_mixture": shuf_w, "todo_mixture": list(todo_w),
            "cand_val_bpb": cand_val, "sin_refresco_val_bpb": sin_val,
            "diagnostic": diag}


t0 = time.time()
results = [run_seed(s) for s in range(5)]
repeat0 = run_seed(0)
deterministic = (repeat0["arms_bpb"]["candidato"]
                 == results[0]["arms_bpb"]["candidato"])
names = list(results[0]["arms_bpb"])
means = {k: float(np.mean([r["arms_bpb"][k] for r in results]))
         for k in names}
exact_mean = float(np.mean([r["matching_exact"] for r in results]))
stale_mean = float(np.mean([len(r["stale_rungs"]) for r in results]))

allowed = set(range(V + N_DRIFT))
def interrogate(seq):
    return "RECHAZADO" if any(t not in allowed for t in seq) else "OK"
oov_tests = [[9999, 3, 4], [1, 2, 12345], [V + N_DRIFT, 0, 1],
             [7, 8888, 9], [0, 1, 7777]]
reject = float(np.mean([interrogate(s) == "RECHAZADO" for s in oov_tests]))
in_world_ok = interrogate([3, 40, V + 2, 17]) == "OK"

clauses = {
    "1_gana_todo_ciego_oraculo": bool(
        means["candidato"] <= means["todo"] - 0.03
        and means["candidato"] <= means["ciego"] - 0.10
        and means["candidato"] <= means["oraculo"] - 0.03),
    "2_refresco_paga_y_mapa_importa": bool(
        means["candidato"] <= means["sin_refresco"] - 0.05
        and means["candidato"] <= means["barajado"] - 0.03),
    "3_bytes_y_solo_rancio": bool(
        bytes_travelling <= 10240 and stale_mean <= 2.5),
    "4_rechazo_y_constante": bool(
        reject == 1.0 and in_world_ok
        and means["constante"] >= means["candidato"] + 0.10),
}
if all(clauses.values()):
    verdict = "POSITIVO"
elif (means["candidato"] <= means["todo"] - 0.01
      and means["candidato"] <= means["ciego"] - 0.05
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
    "map_bytes_local": N_DRIFT * 2, "stale_eps": STALE_EPS,
    "per_seed": results, "means_bpb": means,
    "matching_exact_mean": exact_mean, "stale_rungs_mean": stale_mean,
    "reject_oov": reject, "in_world_ok": in_world_ok,
    "deterministic_seed0": deterministic,
    "clauses": clauses, "verdict": verdict,
    "cpu_seconds": round(time.time() - t0, 2),
}
with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(json.dumps({k: out[k] for k in
                  ("means_bpb", "matching_exact_mean", "stale_rungs_mean",
                   "clauses", "verdict", "deterministic_seed0")},
                 indent=2, ensure_ascii=False))
for r in results:
    print(r["seed"], {k: round(v, 4) for k, v in r["arms_bpb"].items()},
          "exact", round(r["matching_exact"], 3),
          "stale", r["stale_rungs"], "stale_shuf", r["stale_rungs_shuffled"],
          "rollback", r["rollback"], "mix", r["candidate_mixture"])
