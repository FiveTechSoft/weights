"""Lateral anotar la duda: eje experiencias x ambiguedad, inferencia
fuerte (B5: reinicios estructurados/espectrales/aleatorios, alineacion
de etiquetas entre contextos, recocido determinista) vs suave anterior
(B4 sin cambios). Puerta en PLAN.md, declarada y validada MCP 17/17
antes de medir. Hereda mundo/niveles de lateral-alias-parciales."""
import json, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, NOISE, SEEDS, K = 48, 12, 0.05, 20, 16
HEADER = 16
LIVES = [1200, 4800, 19200]
LEVELS = [  # level_idx heredado: la vida de 1200 reproduce la lateral anterior
    {"name": "Q10", "kind": "partial", "q": 0.10, "level_idx": 1},
    {"name": "Q25", "kind": "partial", "q": 0.25, "level_idx": 2},
    {"name": "C2", "kind": "context", "poly_frac": 1.0, "level_idx": 5},
]

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

# ---------- EM en lote (misma ecuacion que B4 anterior) ----------
def counts_tensor(life, nctx):
    N = np.zeros((nctx, N_SYM, N_SYM, N_VAL))
    for x, y, z, c in life:
        N[z if nctx > 1 else 0, x, y, c] += 1
    return N

def _denom(p, T):
    R, Z = p.shape[0], p.shape[1]
    U = np.matmul(p.reshape(R, Z * N_SYM, K),
                  T.reshape(R, K, K * N_VAL)).reshape(R, Z, N_SYM, K, N_VAL)
    U_t = U.transpose(0, 1, 4, 2, 3).reshape(R * Z * N_VAL, N_SYM, K)
    p_t = np.broadcast_to(p.transpose(0, 1, 3, 2)[:, :, None],
                          (R, Z, N_VAL, K, N_SYM)).reshape(R * Z * N_VAL, K, N_SYM)
    denom = np.matmul(U_t, p_t).reshape(R, Z, N_VAL, N_SYM, N_SYM)
    return U, denom.transpose(0, 1, 3, 4, 2)

def em_batched(N, p_inits, anneal=False, iters=300, T_init=None):
    """p_inits [R,z,s,K]. Devuelve p,T,ll por reinicio (ll de vida).
    Sin recocido reproduce el EM de B4 (prior 0,05, T inicial 0,5,
    actualizaciones simultaneas desde p,T anteriores).
    Con recocido: DAEM, posterior templado con beta 0,85->1,0 en 50
    iteraciones (pu=p**beta, Tu=T**beta en el paso E), prior
    0,2->0,02, poda a 6 mejores por ll de vida tras el recocido,
    float32 y tolerancia 3e-6. Enmienda de instrumento en PLAN.md."""
    R, nctx = p_inits.shape[0], p_inits.shape[1]
    dtype = np.float32
    N = N.astype(dtype)
    p = p_inits.astype(dtype).copy()
    if T_init is not None:
        T = np.repeat(T_init[None], R, axis=0).astype(dtype).copy()
    else:
        hard = p.argmax(axis=3)
        T = np.full((R, K, K, N_VAL), 0.5, dtype=dtype)
        for r in range(R):
            for z in range(nctx):
                hx = np.repeat(hard[r, z], N_SYM)
                hy = np.tile(hard[r, z], N_SYM)
                np.add.at(T[r], (hx, hy), N[z].reshape(-1, N_VAL))
        T /= T.sum(axis=3, keepdims=True)
    ll = np.full(R, -np.inf)
    for t in range(iters):
        if anneal:
            frac = min(1.0, t / 50.0)
            beta = 0.85 + 0.15 * frac
            alpha = max(0.02, 0.2 * (0.1 ** frac))
        else:
            beta, alpha = 1.0, 0.05
        pu = p ** beta
        Tu = T ** beta
        U, denom = _denom(pu, Tu)
        denom = np.maximum(denom, 1e-300)
        if beta == 1.0:
            ll_new = np.einsum('zxyc,rzxyc->r', N, np.log(denom))
        W = np.where(N[None] > 0, N[None] / denom, 0.0)
        # V[R,z,y,a,c] = sum_b pu[R,z,y,b] Tu[R,a,b,c]
        V = np.matmul(pu.reshape(R, nctx * N_SYM, K),
                      Tu.transpose(0, 2, 1, 3).reshape(R, K, K * N_VAL)
                      ).reshape(R, nctx, N_SYM, K, N_VAL)
        px = pu * np.matmul(
            W.transpose(0, 1, 2, 4, 3).reshape(R * nctx, N_SYM, N_VAL * N_SYM),
            V.transpose(0, 1, 4, 2, 3).reshape(R * nctx, N_VAL * N_SYM, K)
            ).reshape(R, nctx, N_SYM, K)
        py = pu * np.matmul(
            W.transpose(0, 1, 3, 4, 2).reshape(R * nctx, N_SYM, N_VAL * N_SYM),
            U.transpose(0, 1, 4, 2, 3).reshape(R * nctx, N_VAL * N_SYM, K)
            ).reshape(R, nctx, N_SYM, K)
        # Q[R,z,x,b,c] = sum_y W[R,z,x,y,c] pu[R,z,y,b]
        Q_t = np.matmul(
            W.transpose(0, 1, 4, 2, 3).reshape(R * nctx * N_VAL, N_SYM, N_SYM),
            np.broadcast_to(pu[:, :, None], (R, nctx, N_VAL, N_SYM, K)
                            ).reshape(R * nctx * N_VAL, N_SYM, K))
        Q = Q_t.reshape(R, nctx, N_VAL, N_SYM, K).transpose(0, 1, 3, 4, 2)
        H = np.matmul(pu.reshape(R, nctx * N_SYM, K).transpose(0, 2, 1),
                      Q.reshape(R, nctx * N_SYM, K * N_VAL)
                      ).reshape(R, K, K, N_VAL)
        p_counts = px + py + alpha
        T_counts = Tu * H + alpha
        p = p_counts / p_counts.sum(axis=3, keepdims=True)
        T = T_counts / T_counts.sum(axis=3, keepdims=True)
        if anneal and ((t == 10 and R > 10) or (t == 25 and R > 6)):
            _, denom_std = _denom(p, T)
            ll_std = np.einsum('zxyc,rzxyc->r', N,
                               np.log(np.maximum(denom_std, 1e-300)))
            keep_n = 10 if t == 10 else 6
            keep = np.argsort(-ll_std)[:keep_n]
            p, T = p[keep], T[keep]
            R = keep_n
            ll = np.full(R, -np.inf)
            ll_new = np.full(R, -np.inf)
        if beta == 1.0:
            tol = 1e-5 if anneal else 1e-6
            converged = np.all(np.abs(ll_new - ll) < tol * (np.abs(ll_new) + 1))
            ll = ll_new
            if converged and (not anneal or t >= 52):
                break
    _, denom = _denom(p, T)
    ll = np.einsum('zxyc,rzxyc->r', N, np.log(np.maximum(denom, 1e-300)))
    return p, T, ll

def quantize(p, T):
    """Artefacto top-2 cuantizado 4 bits, identico a B4 anterior."""
    nctx = p.shape[0]
    p_q = np.zeros_like(p)
    for z in range(nctx):
        for s in range(N_SYM):
            top = np.argsort(-p[z, s])[:2]
            w = np.maximum(np.round(p[z, s][top] * 15) / 15, 1 / 15)
            p_q[z, s, top] = w / w.sum()
    T_q = np.zeros_like(T)
    for a in range(K):
        for b in range(K):
            top = np.argsort(-T[a, b])[:2]
            w = np.round(T[a, b][top] * 15) / 15
            if w.sum() > 1:
                w = w / w.sum()
            rest = max(0.0, 1 - w.sum())
            T_q[a, b, :] = rest / (N_VAL - 2)
            T_q[a, b, top] = w
    return p_q, T_q, HEADER + nctx * N_SYM * 2 + K * K * 2

def make_predictor(p, T, use_context):
    p_q, T_q, nbytes = quantize(p, T)
    def pred(x, y, z):
        zz = z if use_context else 0
        score = np.einsum('a,b,abc->c', p_q[zz, x], p_q[zz, y], T_q)
        return int(np.argmax(score))
    return pred, nbytes

# ---------- inicializaciones ----------
def rows_by_context(N, nctx):
    rows_list = []
    for z in range(nctx):
        tot = N[z].sum(axis=2)
        maj = N[z].argmax(axis=2)
        rows_list.append({x: {y: int(maj[x, y]) for y in range(N_SYM) if tot[x, y] > 0}
                          for x in range(N_SYM) if tot[x].sum() > 0})
    return rows_list

def grouping_init(rows_list, nctx, threshold):
    p = np.full((nctx, N_SYM, K), 0.1 / K)
    for z in range(nctx):
        rows = rows_list[z]
        def agree(x, xp):
            shared = set(rows.get(x, {})) & set(rows.get(xp, {}))
            if len(shared) < 3:
                return None
            return sum(rows[x][y] == rows[xp][y] for y in shared) / len(shared)
        parent = list(range(N_SYM))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for x in range(N_SYM):
            for xp in range(x + 1, N_SYM):
                a = agree(x, xp)
                if a is not None and a >= threshold:
                    parent[find(x)] = find(xp)
        groups = defaultdict(list)
        for s in range(N_SYM):
            groups[find(s)].append(s)
        glist = sorted(groups.values(), key=lambda m: -len(m))
        for gi, members in enumerate(glist[:K]):
            for s in members:
                p[z, s, gi] += 0.9
        for members in glist[K:]:
            for s in members:
                p[z, s, :] = 1.0 / K
    p /= p.sum(axis=2, keepdims=True)
    return p

def spectral_init(N, nctx, n_clusters, seed):
    rng = np.random.default_rng(seed)
    p = np.full((nctx, N_SYM, K), 0.15 / K)
    for z in range(nctx):
        M = N[z].reshape(N_SYM, N_SYM * N_VAL) + 0.05
        M /= M.sum(axis=1, keepdims=True)
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        Mn = M / np.maximum(norms, 1e-12)
        S = Mn @ Mn.T
        vals, vecs = np.linalg.eigh(S)
        idx = np.argsort(-vals)[:8]
        emb = vecs[:, idx] * np.sqrt(np.maximum(vals[idx], 0))
        # k-means determinista (kmeans++ con semilla declarada)
        centers = [emb[rng.integers(N_SYM)]]
        for _ in range(n_clusters - 1):
            d2 = np.min([np.sum((emb - c) ** 2, axis=1) for c in centers], axis=0)
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(N_SYM, 1 / N_SYM)
            centers.append(emb[rng.choice(N_SYM, p=probs)])
        centers = np.array(centers)
        for _ in range(50):
            dist = np.sum((emb[:, None] - centers[None]) ** 2, axis=2)
            labels = dist.argmin(axis=1)
            new = centers.copy()
            for j in range(n_clusters):
                if np.any(labels == j):
                    new[j] = emb[labels == j].mean(axis=0)
            if np.allclose(new, centers):
                centers = new; break
            centers = new
        for s in range(N_SYM):
            p[z, s, labels[s]] += 0.85
    p /= p.sum(axis=2, keepdims=True)
    return p

def align_labels(p, N):
    """Busqueda local de intercambios de etiqueta en z=1 maximizando
    verosimilitud de vida con asignaciones duras y tabla reestimada."""
    if p.shape[0] < 2:
        return p, 0
    hard = p.argmax(axis=2)
    C = np.zeros((2, K, K, N_VAL))
    for z in range(2):
        hx = np.repeat(hard[z], N_SYM); hy = np.tile(hard[z], N_SYM)
        np.add.at(C[z], (hx, hy), N[z].reshape(-1, N_VAL))
    def objective(Cm):
        T = Cm.sum(axis=0) + 0.5
        T /= T.sum(axis=2, keepdims=True)
        return float(np.sum(Cm * np.log(np.maximum(T[None], 1e-300))))
    best = objective(C)
    swaps = 0
    for _ in range(20):
        improved = None
        for i in range(K):
            for j in range(i + 1, K):
                C2 = C.copy()
                C2[1, [i, j]] = C2[1, [j, i]]
                C2[1, :, [i, j]] = C2[1, :, [j, i]]
                val = objective(C2)
                if val > best + 1e-9 and (improved is None or val > improved[0]):
                    improved = (val, i, j, C2)
        if improved is None:
            break
        best, i, j, C = improved
        p[1, :, [i, j]] = p[1, :, [j, i]]
        swaps += 1
    return p, swaps

def b4_predictor(N, use_context, seed, level_idx):
    """Suave anterior sin cambios: init filas z0 umbral 25% + 2 reinicios."""
    nctx = 2 if use_context else 1
    rows_list = rows_by_context(N, nctx)
    # anterior: filas de contexto 0 aplicadas a ambos contextos
    p0 = grouping_init([rows_list[0]] * nctx, nctx, 0.25)
    rng = np.random.default_rng(seed * 1000 + level_idx * 10 + (0 if use_context else 5))
    inits = [p0] + [rng.dirichlet(np.full(K, 0.3), size=(nctx, N_SYM))
                    for _ in range(2)]
    p, T, ll = em_batched(N, np.array(inits), anneal=False, iters=200)
    r = int(np.argmax(ll))
    pred, nbytes = make_predictor(p[r], T[r], use_context)
    return pred, nbytes, float(ll[r])

def b5_predictor(N, use_context, seed, level_idx, life_n):
    nctx = 2 if use_context else 1
    rows_list = rows_by_context(N, nctx)
    base_seed = seed * 100000 + level_idx * 1000 + life_n
    structured = []
    for thr in (0.25, 0.40, 0.55):
        structured.append(grouping_init(rows_list, nctx, thr))
    for i in range(3):
        structured.append(spectral_init(N, nctx, K, base_seed + 10 + i))
    for i in range(2):
        structured.append(spectral_init(N, nctx, 8, base_seed + 20 + i))
    aligned = []
    for p_init in structured:
        pa, _ = align_labels(p_init.copy(), N)
        aligned.append(pa)
    inits = list(aligned)
    rng = np.random.default_rng(base_seed + 99)
    for src in (aligned[1], aligned[3], aligned[0], aligned[4]):
        noise = rng.dirichlet(np.full(K, 0.3), size=(nctx, N_SYM))
        inits.append(0.7 * src + 0.3 * noise)
    for alpha, reps in ((0.15, 3), (0.3, 3), (0.7, 2)):
        for _ in range(reps):
            inits.append(rng.dirichlet(np.full(K, alpha), size=(nctx, N_SYM)))
    assert len(inits) == 20
    p, T, ll = em_batched(N, np.array(inits), anneal=True, iters=300)
    r = int(np.argmax(ll))
    best_p, best_T, best_ll = p[r], T[r], float(ll[r])
    if use_context:  # ciclo extra declarado: alineacion + re-EM
        pa, swaps = align_labels(best_p.copy(), N)
        if swaps > 0:
            p2, T2, ll2 = em_batched(N, pa[None], anneal=False, iters=200,
                                     T_init=best_T)
            if float(ll2[0]) > best_ll:
                best_p, best_T, best_ll = p2[0], T2[0], float(ll2[0])
    pred, nbytes = make_predictor(best_p, best_T, use_context)
    return pred, nbytes, best_ll

# ---------- una celda ----------
def run_cell(seed, level, life_n, values, held, train_pairs, life_max, v2, poly):
    kind, q = level["kind"], level.get("q", 0.0)
    life = life_max[:life_n]
    def true_value(s, z):
        return int(v2[s]) if (kind == "context" and z == 1 and poly[s]) else int(values[s])
    table = defaultdict(Counter); global_c = Counter()
    for x, y, z, c in life:
        table[(x, y)][c] += 1; global_c[c] += 1
    g = majority(global_c)
    table_pred = {p_: majority(cnt) for p_, cnt in table.items()}
    # B3 duro anterior
    rc = defaultdict(lambda: defaultdict(Counter))
    for x, y, z, c in life:
        rc[x][y][c] += 1
    rows = {x: {y: majority(rc[x][y]) for y in rc[x]} for x in rc}
    def agree(x, xp):
        shared = set(rows.get(x, {})) & set(rows.get(xp, {}))
        if len(shared) < 3:
            return None
        return sum(rows[x][y] == rows[xp][y] for y in shared) / len(shared)
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x + 1, N_SYM):
            a = agree(x, xp)
            if a is not None and a >= 0.70:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM):
        groups[find(s)].append(s)
    code_of = {}
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members:
            code_of[s] = i
    n_codes = len(groups)
    ct = defaultdict(Counter)
    for x, y, z, c in life:
        ct[(code_of[x], code_of[y])][c] += 1
    code_table = {p_: majority(cnt) for p_, cnt in ct.items()}
    # techo / estructura dada
    if kind == "partial":
        def oracle_dist(x, y):
            d = np.zeros(N_VAL)
            for vx, px in [(values[x], 1 - q), (v2[x], q)]:
                for vy, py in [(values[y], 1 - q), (v2[y], q)]:
                    d[int((vx + vy) % N_VAL)] += px * py
            return d
        ceiling = float(np.mean([oracle_dist(x, y).max() for x, y in held]))
        pred_given = lambda x, y, z: int(np.argmax(oracle_dist(x, y)))
        bytes_given = HEADER + 48 + 1
    else:
        gc = defaultdict(Counter)
        for x, y, z, c in life:
            gc[(true_value(x, z), true_value(y, z))][c] += 1
        given_table = {p_: majority(cnt) for p_, cnt in gc.items()}
        pred_given = lambda x, y, z: given_table.get((true_value(x, z), true_value(y, z)), g)
        ceiling = None
        bytes_given = HEADER + int(np.ceil(N_SYM * 2 * 4 / 8)) + int(np.ceil(N_VAL * N_VAL * 4 / 8))
    pred_A = lambda x, y, z: table_pred.get((x, y), g)
    pred_B3 = lambda x, y, z: code_table.get((code_of[x], code_of[y]), g)
    use_ctx = kind == "context"
    t0 = time.time()
    pred_B4, bytes_B4, ll_B4 = b4_predictor(counts_tensor(life, 2 if use_ctx else 1), use_ctx, seed, level["level_idx"])
    cpu_B4 = time.time() - t0
    t0 = time.time()
    pred_B5, bytes_B5, ll_B5 = b5_predictor(counts_tensor(life, 2 if use_ctx else 1), use_ctx, seed, level["level_idx"], life_n)
    cpu_B5 = time.time() - t0
    arms = {"A_tabla": pred_A, "B3_simbolo_duro": pred_B3,
            "B4_suave_base": pred_B4, "B5_anotar_duda": pred_B5,
            "constante": lambda x, y, z: g, "estructura_dada": pred_given,
            "pieza_apagada": pred_A}
    if (level["name"], life_n) in (("Q10", 4800), ("C2", 1200)):
        rng_s = np.random.default_rng(seed * 77 + level["level_idx"])
        cs = [c for _, _, _, c in life]; rng_s.shuffle(cs)
        life_sh = [(x, y, z, cs[i]) for i, (x, y, z, _) in enumerate(life)]
        pred_rev, _, _ = b5_predictor(counts_tensor(life_sh, 2 if use_ctx else 1), use_ctx, seed, level["level_idx"], life_n)
        arms["revuelto_B5"] = pred_rev
    out = {}
    contexts = [0, 1] if kind == "context" else [0]
    for name, fn in arms.items():
        if kind == "partial":
            acc = float(np.mean([oracle_dist(x, y)[fn(x, y, 0)] for x, y in held]))
        else:
            correct = sum(fn(x, y, z) == (true_value(x, z) + true_value(y, z)) % N_VAL
                          for x, y in held for z in contexts)
            acc = correct / (len(held) * len(contexts))
        out[name] = {"accuracy": acc, "pains_per100": 100 * (1 - acc)}
    bits_code = max(1, int(np.ceil(np.log2(max(n_codes, 2)))))
    out["_meta"] = {
        "bytes_A": HEADER + 2 * len(table_pred),
        "bytes_B3": HEADER + int(np.ceil(N_SYM * bits_code / 8)) + int(np.ceil(n_codes * n_codes * 4 / 8)),
        "bytes_B4": bytes_B4, "bytes_B5": bytes_B5,
        "bytes_estructura_dada": bytes_given, "n_codes_B3": n_codes,
        "ceiling_oracle": ceiling, "experiences": life_n,
        "held_out_pairs": len(held), "ll_B4": ll_B4, "ll_B5": ll_B5,
        "cpu_B4_s": cpu_B4, "cpu_B5_s": cpu_B5}
    return out

def gen_level(seed, level, values, train_pairs):
    kind, q = level["kind"], level.get("q", 0.0)
    rng = np.random.default_rng(seed * 100 + level["level_idx"])
    v2 = np.array([(values[s] + 1 + rng.integers(N_VAL - 1)) % N_VAL
                   for s in range(N_SYM)])
    if kind == "context":
        n_poly = int(level["poly_frac"] * N_SYM)
        poly = np.zeros(N_SYM, bool)
        poly[rng.permutation(N_SYM)[:n_poly]] = True
    else:
        poly = np.ones(N_SYM, bool)
    life = []
    for _ in range(max(LIVES)):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        x, y = int(x), int(y)
        z = int(rng.integers(2)) if kind == "context" else 0
        if kind == "partial":
            vx = v2[x] if rng.random() < q else values[x]
            vy = v2[y] if rng.random() < q else values[y]
        else:
            vx = v2[x] if (z == 1 and poly[x]) else values[x]
            vy = v2[y] if (z == 1 and poly[y]) else values[y]
        c = int((vx + vy) % N_VAL)
        if rng.random() < NOISE:
            c = int(rng.integers(N_VAL))
        life.append((x, y, z, c))
    return life, v2, poly

def main():
    t0 = time.time()
    cells = {}
    for level in LEVELS:
        for life_n in LIVES:
            cells[f"{level['name']}_{life_n}"] = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL)
        rng.shuffle(values)
        pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
        idx = rng.permutation(len(pairs))
        held = [pairs[i] for i in idx[:len(pairs) // 4]]
        train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
        for level in LEVELS:
            life_max, v2, poly = gen_level(seed, level, values, train_pairs)
            for life_n in LIVES:
                cells[f"{level['name']}_{life_n}"].append(
                    run_cell(seed, level, life_n, values, held, train_pairs,
                             life_max, v2, poly))
        print(f"seed {seed} done {time.time()-t0:.1f}s", flush=True)
    agg = {}
    for name, runs in cells.items():
        arm_names = [k for k in runs[0] if not k.startswith("_")]
        agg[name] = {"arms": {}, "meta_mean": {}}
        for a in arm_names:
            acc = [r[a]["accuracy"] for r in runs]
            agg[name]["arms"][a] = {
                "accuracy_mean": float(np.mean(acc)),
                "accuracy_min": float(np.min(acc)),
                "pains_per100": float(np.mean([r[a]["pains_per100"] for r in runs]))}
        for k in runs[0]["_meta"]:
            vals = [r["_meta"][k] for r in runs if r["_meta"][k] is not None]
            agg[name]["meta_mean"][k] = float(np.mean(vals)) if vals else None
    def acc(cell, arm):
        return agg[cell]["arms"][arm]["accuracy_mean"]
    def ceil(cell):
        return agg[cell]["meta_mean"]["ceiling_oracle"]
    gate = {
        "1_Q10_4800_B5>=techo-0.05":
            acc("Q10_4800", "B5_anotar_duda") >= ceil("Q10_4800") - 0.05,
        "2_Q25_19200_B5>=techo-0.07_y_B4+0.10":
            acc("Q25_19200", "B5_anotar_duda") >= ceil("Q25_19200") - 0.07 and
            acc("Q25_19200", "B5_anotar_duda") >= acc("Q25_19200", "B4_suave_base") + 0.10,
        "3_C2_1200_B5>=0.90_min>=0.70_dolores<=10":
            acc("C2_1200", "B5_anotar_duda") >= 0.90 and
            agg["C2_1200"]["arms"]["B5_anotar_duda"]["accuracy_min"] >= 0.70 and
            agg["C2_1200"]["arms"]["B5_anotar_duda"]["pains_per100"] <= 10,
        "4_inferencia_igual_vida":
            acc("Q10_1200", "B5_anotar_duda") >= acc("Q10_1200", "B4_suave_base") + 0.08 or
            acc("C2_1200", "B5_anotar_duda") >= acc("C2_1200", "B4_suave_base") + 0.05,
        "5_bytes_y_dolores":
            all(agg[c]["meta_mean"]["bytes_B5"] <= 4096 and
                agg[c]["meta_mean"]["bytes_B5"] <= agg[c]["meta_mean"]["bytes_A"] / 2
                for c in agg) and
            agg["Q10_4800"]["arms"]["B5_anotar_duda"]["pains_per100"] <= 100 * (1 - ceil("Q10_4800")) + 7 and
            agg["Q25_19200"]["arms"]["B5_anotar_duda"]["pains_per100"] <= 100 * (1 - ceil("Q25_19200")) + 7,
        "6_controles":
            all(acc(c, "constante") <= 0.25 for c in agg) and
            acc("Q10_4800", "revuelto_B5") <= 0.25 and
            acc("C2_1200", "revuelto_B5") <= 0.25 and
            all(r["pieza_apagada"]["accuracy"] == r["A_tabla"]["accuracy"]
                for runs in cells.values() for r in runs) and
            all(acc(f"C2_{n}", "estructura_dada") >= 0.90 for n in LIVES),
    }
    if all(gate.values()):
        verdict = "POSITIVO"
    elif gate["6_controles"] and (
            acc("C2_1200", "B5_anotar_duda") >= 0.90 or
            acc("Q10_4800", "B5_anotar_duda") >= ceil("Q10_4800") - 0.10 or
            acc("Q25_19200", "B5_anotar_duda") >= ceil("Q25_19200") - 0.15):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "cells": agg, "gate": gate, "verdict": verdict,
               "cpu_seconds": time.time() - t0}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
