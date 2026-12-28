"""Intento 3 vectores + tres puertas: fase circular descubierta (intento 2),
lectura coseno con prototipos de clase y un offset aprendido por contexto
z heredados congelados, tabla de composicion nivel 2 de la tercera puerta,
re-etiquetado de filas con rollback. Puerta en PLAN.md, validada MCP
validate_plan 17/17 antes de medir; intentos 1-2 NEGATIVO en
lateral-vectores-tres-puertas-20261228/. Autocontenido: descubrimiento de
fase copiado de experiment2.py y elaborate/remap de la tercera puerta sin
cambiar el algoritmo."""
import json, math, re, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, HEADER, SEEDS, LAM = 48, 12, 16, 20, 1.0
STEP = 2 * np.pi / N_VAL


def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default


def quantize(M):
    """int8 con una escala por matriz; devuelve des-cuantizado y bytes."""
    scale = max(np.abs(M).max() / 127.0, 1e-12)
    q = np.clip(np.round(M / scale), -127, 127).astype(np.int8)
    return q.astype(np.float64) * scale, q.nbytes + 4


def ridge(X, Y, lam=LAM):
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ Y)


def onehot(c, n=N_VAL):
    Y = np.zeros((len(c), n)); Y[np.arange(len(c)), c] = 1.0; return Y


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    e = np.exp(S); return e / e.sum(axis=1, keepdims=True)


def phase_theta(life):
    """Fase circular desde diferencias de clase ante contextos
    compartidos + sincronizacion de fase. Sin ley, sin backprop.
    Algoritmo identico al embedding() de experiment2.py (intento 2);
    devuelve theta en vez del embedding armonico dim8."""
    as_x = defaultdict(dict); as_y = defaultdict(dict)
    cx = defaultdict(lambda: defaultdict(Counter))
    cy = defaultdict(lambda: defaultdict(Counter))
    for x, y, z, c in life:
        cx[x][(y, z)][c] += 1
        if z == 0:
            cy[y][(x, z)][c] += 1
    for s_, d in cx.items(): as_x[s_] = {k: majority(v) for k, v in d.items()}
    for s_, d in cy.items(): as_y[s_] = {k: majority(v) for k, v in d.items()}
    diff = {}; weight = {}
    for i in range(N_SYM):
        for j in range(N_SYM):
            if i == j: continue
            ds = []
            for table in (as_x, as_y):
                shared = set(table.get(i, {})) & set(table.get(j, {}))
                ds += [(table[i][k] - table[j][k]) % N_VAL for k in shared]
            if len(ds) >= 3:
                cnt = Counter(ds); d, n = cnt.most_common(1)[0]
                diff[(i, j)] = d * STEP; weight[(i, j)] = n
    theta = np.zeros(N_SYM)
    seen = {0}; frontier = [0]
    while frontier:
        nxt = []
        for i in frontier:
            cand = sorted((j for j in range(N_SYM)
                           if j not in seen and (i, j) in diff),
                          key=lambda j: -weight[(i, j)])
            for j in cand:
                if j not in seen:
                    theta[j] = theta[i] - diff[(i, j)]
                    seen.add(j); nxt.append(j)
        frontier = nxt
    for _ in range(20):
        new = theta.copy()
        for i in range(N_SYM):
            js = [j for j in range(N_SYM) if (i, j) in diff]
            if js:
                v = sum(weight[(i, j)] * np.exp(1j * (theta[j] + diff[(i, j)]))
                        for j in js)
                new[i] = np.angle(v)
        theta = new
    return theta


def elaborate(life):
    """Codigos por intercambiabilidad + tabla codigo x codigo x z
    (tercera puerta, sin cambiar)."""
    row_counts = defaultdict(lambda: defaultdict(Counter))
    global_c = Counter()
    for x, y, z, c in life:
        row_counts[x][(y, z)][c] += 1
        global_c[c] += 1
    rows = {x: {k: majority(v) for k, v in d.items()} for x, d in row_counts.items()}
    g = majority(global_c)
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x + 1, N_SYM):
            shared = set(rows.get(x, {})) & set(rows.get(xp, {}))
            if len(shared) >= 3 and \
               sum(rows[x][k] == rows[xp][k] for k in shared) / len(shared) >= 0.70:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM):
        groups[find(s)].append(s)
    code_of = {}
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members:
            code_of[s] = i
    code_counts = defaultdict(Counter)
    for x, y, z, c in life:
        code_counts[(code_of[x], code_of[y], z)][c] += 1
    code_table = {p: majority(cnt) for p, cnt in code_counts.items()}
    return code_of, len(groups), code_table, g


def remap(assign_life, init_code, n_codes, frozen_table, g):
    """Reasigna solo el mapa simbolo->codigo; las tablas no se tocan."""
    code = dict(init_code)
    by_sym = defaultdict(list)
    for (x, y, z, c) in assign_life:
        by_sym[x].append((y, z, c, True))
        by_sym[y].append((x, z, c, False))
    for _ in range(5):
        changed = False
        for s in range(N_SYM):
            scores = [0] * n_codes
            for (other, z, c, is_x) in by_sym[s]:
                oc = code[other]
                for cand in range(n_codes):
                    pred = frozen_table.get((cand, oc, z) if is_x else (oc, cand, z), g)
                    if pred == c:
                        scores[cand] += 1
            best = max(scores)
            if scores[init_code[s]] == best:
                chosen = init_code[s]
            else:
                chosen = min(cand for cand in range(n_codes) if scores[cand] == best)
            if chosen != code[s]:
                code[s] = chosen
                changed = True
        if not changed:
            break
    return code


def unit_rows(M):
    n = np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    return M / n


class Artifact:
    """Lo que viaja: E dim2 int8 + prototipos int8 + offsets int8 +
    tabla nivel 2 4 bits. Interrogable. Prototipos, offsets y tabla
    heredados congelados; el heredero solo re-etiqueta filas."""
    def __init__(self, E, proto, offsets, table, fallback, rows=None):
        self.E, self.proto, self.offsets = E, proto, offsets
        self.table, self.fallback = table, fallback
        self.rows = np.arange(N_SYM) if rows is None else rows

    def scores1(self, xs, ys, zs):
        xs, ys, zs = np.asarray(xs), np.asarray(ys), np.asarray(zs)
        Er = unit_rows(self.E[self.rows])
        ux = Er[xs, 0] + 1j * Er[xs, 1]
        uy = Er[ys, 0] + 1j * Er[ys, 1]
        phi = ux * np.where(zs == 1, uy * uy, uy)
        off = unit_rows(self.offsets)
        off_c = off[:, 0] + 1j * off[:, 1]
        phi_rot = phi * np.conj(off_c[zs])
        pr = unit_rows(self.proto)
        proto_c = pr[:, 0] + 1j * pr[:, 1]
        return (phi_rot[:, None] * np.conj(proto_c)[None, :]).real

    def nivel1(self, xs, ys, zs):
        return self.scores1(xs, ys, zs).argmax(axis=1)

    def nivel2(self, xs, ys, z1, us, ws, z2):
        a = self.nivel1(xs, ys, z1)
        b = self.nivel1(us, ws, z2)
        return np.array([self.table.get((int(ai), int(bi)), self.fallback)
                         for ai, bi in zip(a, b)])

    def ask(self, prompt):
        m = re.fullmatch(r"\(\(s(\d+),s(\d+),z=([01])\),\(s(\d+),s(\d+),z=([01])\)\) -> \?", prompt)
        if m:
            x, y, z1, u, w, z2 = map(int, m.groups())
            if max(x, y, u, w) >= N_SYM:
                return "RECHAZADO: símbolo fuera de mi mundo"
            return f"clase {self.nivel2([x], [y], [z1], [u], [w], [z2])[0]}"
        m = re.fullmatch(r"\(s(\d+),s(\d+),z=([01])\) -> \?", prompt)
        if m:
            x, y, z = map(int, m.groups())
            if max(x, y) >= N_SYM:
                return "RECHAZADO: símbolo fuera de mi mundo"
            return f"clase {self.nivel1([x], [y], [z])[0]}"
        return "RECHAZADO: fuera de mi mundo (solo s0..s47 con contexto z)"


def build(parent1, parent2):
    theta = phase_theta(parent1)
    E, bE = quantize(np.column_stack([np.cos(theta), np.sin(theta)]))
    proto_raw = np.column_stack([np.cos(np.arange(N_VAL) * STEP),
                                 np.sin(np.arange(N_VAL) * STEP)])
    proto, bP = quantize(proto_raw)
    # offset por z: media circular de phi - angulo de clase (vida padre),
    # con phi desde el E des-cuantizado que viaja.
    Er = unit_rows(E)
    u = Er[:, 0] + 1j * Er[:, 1]
    off_raw = []
    for z in (0, 1):
        phis = np.array([u[x] * (u[y] * u[y] if zz == 1 else u[y])
                         for x, y, zz, c in parent1 if zz == z])
        cs = np.array([c for x, y, zz, c in parent1 if zz == z])
        m = np.mean(phis * np.exp(-1j * cs * STEP))
        off_raw.append([m.real, m.imag])
    offsets, bO = quantize(np.array(off_raw))
    art = Artifact(E, proto, offsets, {}, 0)
    # tabla de composicion nivel 2 sobre clases nivel 1 predichas
    counts = defaultdict(Counter); global_c = Counter()
    a = art.nivel1([r[0] for r in parent2], [r[1] for r in parent2],
                   [r[2] for r in parent2])
    b = art.nivel1([r[3] for r in parent2], [r[4] for r in parent2],
                   [r[5] for r in parent2])
    for ai, bi, r in zip(a, b, parent2):
        counts[(int(ai), int(bi))][r[6]] += 1
        global_c[r[6]] += 1
    table = {p: majority(cnt) for p, cnt in counts.items()}
    fallback = majority(global_c)
    art = Artifact(E, proto, offsets, table, fallback)
    nbytes = HEADER + bE + bP + bO + math.ceil(N_VAL * N_VAL * 4 / 8) + 1
    return art, nbytes, len(table)


def relabel_rows(art, assign):
    """Heredero: cada nombre elige fila de embedding; lectura congelada."""
    rows = np.arange(N_SYM)
    by_sym = defaultdict(list)
    for (x, y, z, c) in assign:
        by_sym[x].append((y, z, c, True)); by_sym[y].append((x, z, c, False))
    for _ in range(5):
        changed = False
        for s in range(N_SYM):
            obs = by_sym[s]
            if not obs:
                continue
            scores = np.zeros(N_SYM)
            for cand in range(N_SYM):
                trial = rows.copy(); trial[s] = cand
                t = Artifact(art.E, art.proto, art.offsets, art.table,
                             art.fallback, trial)
                xs = np.array([s if o[3] else o[0] for o in obs])
                ys = np.array([o[0] if o[3] else s for o in obs])
                zs = np.array([o[1] for o in obs]); cs = np.array([o[2] for o in obs])
                scores[cand] = (t.nivel1(xs, ys, zs) == cs).sum()
            best = scores.max()
            chosen = rows[s] if scores[rows[s]] == best else int(np.argmax(scores))
            if chosen != rows[s]:
                rows[s] = chosen; changed = True
        if not changed:
            break
    return rows


def run_seed(seed):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held_pairs = [pairs[i] for i in idx[:len(pairs) // 4]]
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
    train_set = set(train_pairs)
    def cls1(vals, x, y, z): return int((vals[x] + (1 + z) * vals[y]) % N_VAL)
    def life1(vals, n):
        out = []
        for _ in range(n):
            x, y = train_pairs[rng.integers(len(train_pairs))]
            z = int(rng.integers(2)); c = cls1(vals, x, y, z)
            if rng.random() < 0.05: c = int(rng.integers(N_VAL))
            out.append((int(x), int(y), z, c))
        return out
    def life2(vals, n):
        out = []
        for _ in range(n):
            x, y = train_pairs[rng.integers(len(train_pairs))]
            u, w = train_pairs[rng.integers(len(train_pairs))]
            z1, z2 = int(rng.integers(2)), int(rng.integers(2))
            c = int((cls1(vals, x, y, z1) + 2 * cls1(vals, u, w, z2)) % N_VAL)
            if rng.random() < 0.05: c = int(rng.integers(N_VAL))
            out.append((int(x), int(y), z1, int(u), int(w), z2, c))
        return out
    parent1, parent2 = life1(values, 1200), life2(values, 1200)
    heir_values = values.copy()
    drift = rng.choice(N_SYM, size=16, replace=False)
    perm = rng.permutation(16); heir_values[drift] = values[drift[perm]]
    probe = life1(heir_values, 600); assign, val = probe[:450], probe[450:]

    art, nbytes, table_seen = build(parent1, parent2)
    rows = relabel_rows(art, assign)
    def val_acc(r):
        xs = np.array([o[0] for o in val]); ys = np.array([o[1] for o in val])
        zs = np.array([o[2] for o in val]); cs = np.array([o[3] for o in val])
        return (Artifact(art.E, art.proto, art.offsets, art.table,
                         art.fallback, r).nivel1(xs, ys, zs) == cs).mean()
    rollback = val_acc(rows) <= val_acc(np.arange(N_SYM))
    heir_rows = np.arange(N_SYM) if rollback else rows
    heir = Artifact(art.E, art.proto, art.offsets, art.table, art.fallback, heir_rows)
    blind = Artifact(art.E, art.proto, art.offsets, art.table, art.fallback)
    off = Artifact(np.zeros_like(art.E), art.proto, art.offsets, art.table,
                   art.fallback, heir_rows)
    shuf_rng = np.random.default_rng(50_000 + seed)
    shuffled = Artifact(art.E, art.proto, art.offsets, art.table, art.fallback,
                        heir_rows[shuf_rng.permutation(N_SYM)])

    # Brazo diagnostico secundario (no viaja, no puerta): nivel 2 aditivo
    # ridge sobre softmax de puntuaciones coseno, como el intento 2.
    pa = softmax(art.scores1([r[0] for r in parent2], [r[1] for r in parent2],
                             [r[2] for r in parent2]))
    pb = softmax(art.scores1([r[3] for r in parent2], [r[4] for r in parent2],
                             [r[5] for r in parent2]))
    X2 = np.hstack([pa, pb, np.ones((len(parent2), 1))])
    W2, _ = quantize(ridge(X2, onehot(np.array([r[6] for r in parent2]))))
    def diag_nivel2(xs, ys, z1, us, ws, z2):
        X = np.hstack([softmax(heir.scores1(xs, ys, z1)),
                       softmax(heir.scores1(us, ws, z2)),
                       np.ones((len(xs), 1))])
        return (X @ W2).argmax(axis=1)

    # Comparador codigos solos (tercera puerta)
    code_of, n_codes, code_table, g = elaborate(parent1)
    def pred1p(x, y, z): return code_table.get((code_of[x], code_of[y], z), g)
    l2c, g2c = defaultdict(Counter), Counter()
    for (x, y, z1, u, w, z2, c) in parent2:
        l2c[(pred1p(x, y, z1), pred1p(u, w, z2))][c] += 1; g2c[c] += 1
    l2_table = {p: majority(v) for p, v in l2c.items()}; g2 = majority(g2c)
    remapped = remap(assign, code_of, n_codes, code_table, g)
    def code_nivel2(xs, ys, z1s, us, ws, z2s):
        return np.array([l2_table.get((code_table.get((remapped[x], remapped[y], z1), g),
                                        code_table.get((remapped[u], remapped[w], z2), g)), g2)
                         for x, y, z1, u, w, z2 in zip(xs, ys, z1s, us, ws, z2s)])
    n_classes = len(set(a for a, _ in l2_table) | set(b for _, b in l2_table))
    code_bytes = HEADER + math.ceil(N_SYM * 4 / 8) \
        + math.ceil(n_codes ** 2 * 2 * 4 / 8) + math.ceil(n_classes ** 2 * 4 / 8)

    held1 = [(x, y, z) for (x, y) in held_pairs for z in (0, 1)]
    hx = np.array([k[0] for k in held1]); hy = np.array([k[1] for k in held1])
    hz = np.array([k[2] for k in held1])
    truth1 = np.array([cls1(heir_values, *k) for k in held1])
    acc1 = (heir.nivel1(hx, hy, hz) == truth1).mean()

    rng_h = np.random.default_rng(30_000 + seed); held2, seen = [], set()
    lived2 = {(r[0], r[1], r[2], r[3], r[4], r[5]) for r in parent2}
    while len(held2) < 2000:
        x, y = pairs[rng_h.integers(len(pairs))]
        u, w = pairs[rng_h.integers(len(pairs))]
        z1, z2 = int(rng_h.integers(2)), int(rng_h.integers(2))
        k = (x, y, z1, u, w, z2)
        if k in seen or k in lived2: continue
        seen.add(k); held2.append(k)
    K = np.array(held2)
    truth2 = np.array([int((cls1(heir_values, k[0], k[1], k[2])
                             + 2 * cls1(heir_values, k[3], k[4], k[5])) % N_VAL)
                       for k in held2])
    arms = {"candidato": heir.nivel2(K[:, 0], K[:, 1], K[:, 2], K[:, 3], K[:, 4], K[:, 5]),
            "ciega": blind.nivel2(K[:, 0], K[:, 1], K[:, 2], K[:, 3], K[:, 4], K[:, 5]),
            "apagados": off.nivel2(K[:, 0], K[:, 1], K[:, 2], K[:, 3], K[:, 4], K[:, 5]),
            "barajados": shuffled.nivel2(K[:, 0], K[:, 1], K[:, 2], K[:, 3], K[:, 4], K[:, 5]),
            "codigos": code_nivel2(K[:, 0], K[:, 1], K[:, 2], K[:, 3], K[:, 4], K[:, 5]),
            "constante": np.full(len(K), g2),
            "diag_aditivo": diag_nivel2(K[:, 0], K[:, 1], K[:, 2], K[:, 3], K[:, 4], K[:, 5])}
    out = {}
    for name, pred in arms.items():
        correct = pred == truth2
        energy, alive = 20, True
        for ok in correct:
            energy += 1 if ok else -3
            if energy <= 0: alive = False; break
        out[name] = {"accuracy": float(correct.mean()), "alive": alive}
    out["_meta"] = {"acc_nivel1": float(acc1), "bytes": nbytes,
                    "bytes_codigos": code_bytes, "rollback": bool(rollback),
                    "filas_reetiquetadas": int((heir_rows != np.arange(N_SYM)).sum()),
                    "tabla_parejas_vistas": table_seen}
    if seed == 7:
        out["_heir"] = heir; out["_blind"] = blind
        out["_held1"] = held1; out["_held2"] = held2
        out["_truth1"] = truth1; out["_truth2"] = truth2
        out["_train_set"] = train_set; out["_heir_values"] = heir_values
        out["_cls1"] = cls1
    return out


def main():
    t0 = time.time()
    runs = [run_seed(s) for s in range(SEEDS)]
    names = ["candidato", "ciega", "apagados", "barajados", "codigos",
             "constante", "diag_aditivo"]
    agg = {n: {"accuracy_mean": float(np.mean([r[n]["accuracy"] for r in runs])),
               "accuracy_min": float(np.min([r[n]["accuracy"] for r in runs])),
               "survival_pct": 100.0 * float(np.mean([r[n]["alive"] for r in runs]))}
           for n in names}
    meta = {k: float(np.mean([r["_meta"][k] for r in runs])) for k in runs[0]["_meta"]}
    r7 = runs[7]; heir, blind = r7["_heir"], r7["_blind"]
    transcript = []
    ood1 = [k for k in r7["_held1"] if (k[0], k[1]) not in r7["_train_set"]][:3]
    for x, y, z in ood1:
        p = f"(s{x},s{y},z={z}) -> ?"
        transcript.append({"tipo": "nivel1 OOD", "prompt": p, "respuesta": heir.ask(p),
                           "verdad": f"clase {r7['_cls1'](r7['_heir_values'], x, y, z)}"})
    ood2 = [k for k in r7["_held2"]
            if (k[0], k[1]) not in r7["_train_set"] or (k[3], k[4]) not in r7["_train_set"]][:3]
    for k in ood2:
        p = f"((s{k[0]},s{k[1]},z={k[2]}),(s{k[3]},s{k[4]},z={k[5]})) -> ?"
        i = r7["_held2"].index(k)
        transcript.append({"tipo": "nivel2 OOD compuesto", "prompt": p,
                           "respuesta": heir.ask(p),
                           "verdad": f"clase {r7['_truth2'][i]}"})
    diff = [k for k in r7["_held2"]
            if blind.ask(f"((s{k[0]},s{k[1]},z={k[2]}),(s{k[3]},s{k[4]},z={k[5]})) -> ?")
            != heir.ask(f"((s{k[0]},s{k[1]},z={k[2]}),(s{k[3]},s{k[4]},z={k[5]})) -> ?")][:2]
    for k in diff:
        p = f"((s{k[0]},s{k[1]},z={k[2]}),(s{k[3]},s{k[4]},z={k[5]})) -> ?"
        i = r7["_held2"].index(k)
        transcript.append({"tipo": "deriva: ciega vs heredero", "prompt": p,
                           "respuesta_ciega": blind.ask(p), "respuesta": heir.ask(p),
                           "verdad": f"clase {r7['_truth2'][i]}"})
    fuera = ["¿Cuál es la capital de España?", "2+2 -> ?", "(s99,s1,z=0) -> ?",
             "Escribe un poema sobre el mar", "¿Quién eres?"]
    for p in fuera:
        transcript.append({"tipo": "fuera de su mundo", "prompt": p,
                           "respuesta": heir.ask(p)})
    rechazo = np.mean([t["respuesta"].startswith("RECHAZADO")
                       for t in transcript if t["tipo"] == "fuera de su mundo"])
    cand = agg["candidato"]["accuracy_mean"]
    gate = {"1_nivel2>=85_nivel1>=90": cand >= 0.85 and meta["acc_nivel1"] >= 0.90,
            "2_heredero>=ciega+20_dolores<=15_supervivencia>=90":
                cand >= agg["ciega"]["accuracy_mean"] + 0.20
                and 100 * (1 - cand) <= 15 and agg["candidato"]["survival_pct"] >= 90,
            "3_vectores_pagan": agg["barajados"]["accuracy_mean"] <= 0.25
                and agg["apagados"]["accuracy_mean"] <= 0.25
                and cand >= agg["codigos"]["accuracy_mean"] - 0.05,
            "4_bytes_constante_rechazo": meta["bytes"] <= 1536
                and agg["constante"]["accuracy_mean"] <= 0.25 and rechazo == 1.0}
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if cand >= 0.70 and rechazo == 1.0
        and agg["barajados"]["accuracy_mean"] <= 0.25 else "NEGATIVO")
    res = {"seeds": SEEDS, "agg": agg, "meta": meta, "rechazo_fuera": float(rechazo),
           "gate": {k: bool(v) for k, v in gate.items()}, "verdict": verdict,
           "transcript": transcript, "cpu_seconds": time.time() - t0}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
