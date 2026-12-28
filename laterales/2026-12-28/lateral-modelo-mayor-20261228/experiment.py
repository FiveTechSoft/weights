"""Modelo algo mayor: tres puertas + vectores offset escalados.
Principal 96 simbolos / 4 contextos / nivel 3, vida 4800/nivel;
curva de vida 2400 y 1200; estiramiento 192 simbolos vida
14400/nivel. Metodo identico generalizado del intento 3
(lateral-vectores-offset-20261228): fase descubierta sin
backprop, E dim2 int8, coseno + offset por contexto, tablas de
composicion heredadas congeladas, re-etiquetado con rollback
(puntuacion vectorizada, mismo algoritmo y desempate).
Puerta en PLAN.md validada MCP validate_plan 17/17 antes de
medir. Fuera de cadena, ronda 187 intacta, sin commit/push."""
import json, math, re, time
from collections import Counter, defaultdict
import numpy as np

N_VAL, HEADER, SEEDS = 12, 16, 10
STEP = 2 * np.pi / N_VAL
ARMS = {
    "principal_96": dict(n_sym=96, n_ctx=4, life=4800, probe=2400, drift=32),
    "vida_media_96": dict(n_sym=96, n_ctx=4, life=2400, probe=1200, drift=32),
    "vida_misma_96": dict(n_sym=96, n_ctx=4, life=1200, probe=600, drift=32),
    "estiramiento_192": dict(n_sym=192, n_ctx=4, life=14400, probe=4800, drift=64),
}


def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default


def quantize(M):
    scale = max(np.abs(M).max() / 127.0, 1e-12)
    q = np.clip(np.round(M / scale), -127, 127).astype(np.int8)
    return q.astype(np.float64) * scale, q.nbytes + 4


def unit_rows(M):
    n = np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    return M / n


def phase_theta(life, n_sym):
    """Identico al intento 3 generalizado: diferencias ante
    contextos compartidos + sincronizacion. Devuelve theta y
    diagnostico del grafo (alcanzados, aristas)."""
    cx = defaultdict(lambda: defaultdict(Counter))
    cy = defaultdict(lambda: defaultdict(Counter))
    for x, y, z, c in life:
        cx[x][(y, z)][c] += 1
        if z == 0:
            cy[y][(x, z)][c] += 1
    as_x = {s: {k: majority(v) for k, v in d.items()} for s, d in cx.items()}
    as_y = {s: {k: majority(v) for k, v in d.items()} for s, d in cy.items()}
    diff, weight = {}, {}
    for i in range(n_sym):
        for j in range(n_sym):
            if i == j:
                continue
            ds = []
            for table in (as_x, as_y):
                ti, tj = table.get(i, {}), table.get(j, {})
                if len(ti) > len(tj):
                    ti, tj = tj, ti
                    sign = -1
                else:
                    sign = 1
                for k, v in ti.items():
                    if k in tj:
                        ds.append((sign * (v - tj[k])) % N_VAL)
            if len(ds) >= 3:
                cnt = Counter(ds)
                d, n = cnt.most_common(1)[0]
                diff[(i, j)] = d * STEP
                weight[(i, j)] = n
    theta = np.zeros(n_sym)
    seen = {0}
    frontier = [0]
    while frontier:
        nxt = []
        for i in frontier:
            cand = sorted((j for j in range(n_sym)
                           if j not in seen and (i, j) in diff),
                          key=lambda j: -weight[(i, j)])
            for j in cand:
                if j not in seen:
                    theta[j] = theta[i] - diff[(i, j)]
                    seen.add(j)
                    nxt.append(j)
        frontier = nxt
    neighbors = defaultdict(list)
    for (i, j) in diff:
        neighbors[i].append(j)
    for _ in range(20):
        new = theta.copy()
        for i in range(n_sym):
            js = neighbors.get(i, [])
            if js:
                v = sum(weight[(i, j)] * np.exp(1j * (theta[j] + diff[(i, j)]))
                        for j in js)
                new[i] = np.angle(v)
        theta = new
    return theta, len(seen), len(diff)


class Artifact:
    def __init__(self, E, proto, offsets, table2, table3, fb2, fb3,
                 n_sym, n_ctx, rows=None):
        self.E, self.proto, self.offsets = E, proto, offsets
        self.table2, self.table3 = table2, table3
        self.fb2, self.fb3 = fb2, fb3
        self.n_sym, self.n_ctx = n_sym, n_ctx
        self.rows = np.arange(n_sym) if rows is None else rows

    def nivel1(self, xs, ys, zs):
        xs, ys, zs = np.asarray(xs), np.asarray(ys), np.asarray(zs)
        Er = unit_rows(self.E[self.rows])
        u = Er[:, 0] + 1j * Er[:, 1]
        phi = u[xs] * u[ys] ** (1 + zs)
        off = unit_rows(self.offsets)
        off_c = off[:, 0] + 1j * off[:, 1]
        phi_rot = phi * np.conj(off_c[zs])
        pr = unit_rows(self.proto)
        proto_c = pr[:, 0] + 1j * pr[:, 1]
        scores = (phi_rot[:, None] * np.conj(proto_c)[None, :]).real
        return scores.argmax(axis=1)

    def nivel2(self, p, q):
        a = self.nivel1(p[:, 0], p[:, 1], p[:, 2])
        b = self.nivel1(q[:, 0], q[:, 1], q[:, 2])
        return np.array([self.table2.get((int(ai), int(bi)), self.fb2)
                         for ai, bi in zip(a, b)])

    def nivel3(self, p, q, r, s):
        c = self.nivel2(p, q)
        d = self.nivel2(r, s)
        return np.array([self.table3.get((int(ci), int(di)), self.fb3)
                         for ci, di in zip(c, d)])

    def ask(self, prompt):
        leaf = r"\(s(\d+),s(\d+),z=(\d+)\)"
        m = re.fullmatch(rf"\(\({leaf},{leaf}\),\({leaf},{leaf}\)\) -> \?", prompt)
        if m:
            v = list(map(int, m.groups()))
            prompts = [v[i:i + 3] for i in range(0, 12, 3)]
            if any(max(p[0], p[1]) >= self.n_sym or p[2] >= self.n_ctx
                   for p in prompts):
                return "RECHAZADO: símbolo o contexto fuera de mi mundo"
            arr = [np.array([p]) for p in prompts]
            return f"clase {self.nivel3(*arr)[0]}"
        m = re.fullmatch(rf"\({leaf},{leaf}\) -> \?", prompt)
        if m:
            v = list(map(int, m.groups()))
            prompts = [v[i:i + 3] for i in range(0, 6, 3)]
            if any(max(p[0], p[1]) >= self.n_sym or p[2] >= self.n_ctx
                   for p in prompts):
                return "RECHAZADO: símbolo o contexto fuera de mi mundo"
            arr = [np.array([p]) for p in prompts]
            return f"clase {self.nivel2(*arr)[0]}"
        m = re.fullmatch(rf"{leaf} -> \?", prompt)
        if m:
            x, y, z = map(int, m.groups())
            if max(x, y) >= self.n_sym or z >= self.n_ctx:
                return "RECHAZADO: símbolo o contexto fuera de mi mundo"
            return f"clase {self.nivel1([x], [y], [z])[0]}"
        return (f"RECHAZADO: fuera de mi mundo (solo s0..s{self.n_sym - 1} "
                f"con contexto z=0..{self.n_ctx - 1})")


def build(parent1, parent2, parent3, cfg):
    n_sym, n_ctx = cfg["n_sym"], cfg["n_ctx"]
    theta, reached, edges = phase_theta(parent1, n_sym)
    E, bE = quantize(np.column_stack([np.cos(theta), np.sin(theta)]))
    proto, bP = quantize(np.column_stack(
        [np.cos(np.arange(N_VAL) * STEP), np.sin(np.arange(N_VAL) * STEP)]))
    Er = unit_rows(E)
    u = Er[:, 0] + 1j * Er[:, 1]
    off_raw = []
    for z in range(n_ctx):
        sel = [(x, y, c) for x, y, zz, c in parent1 if zz == z]
        phis = np.array([u[x] * u[y] ** (1 + z) for x, y, c in sel])
        cs = np.array([c for x, y, c in sel])
        m = np.mean(phis * np.exp(-1j * cs * STEP))
        off_raw.append([m.real, m.imag])
    offsets, bO = quantize(np.array(off_raw))
    art = Artifact(E, proto, offsets, {}, {}, 0, 0, n_sym, n_ctx)
    counts, global_c = defaultdict(Counter), Counter()
    P = np.array([r[0] for r in parent2])
    Q = np.array([r[1] for r in parent2])
    a = art.nivel1(P[:, 0], P[:, 1], P[:, 2])
    b = art.nivel1(Q[:, 0], Q[:, 1], Q[:, 2])
    for ai, bi, r in zip(a, b, parent2):
        counts[(int(ai), int(bi))][r[2]] += 1
        global_c[r[2]] += 1
    table2 = {p: majority(cnt) for p, cnt in counts.items()}
    fb2 = majority(global_c)
    art = Artifact(E, proto, offsets, table2, {}, fb2, 0, n_sym, n_ctx)
    counts3, global3 = defaultdict(Counter), Counter()
    c = art.nivel2(np.array([r[0] for r in parent3]),
                   np.array([r[1] for r in parent3]))
    d = art.nivel2(np.array([r[2] for r in parent3]),
                   np.array([r[3] for r in parent3]))
    for ci, di, r in zip(c, d, parent3):
        counts3[(int(ci), int(di))][r[4]] += 1
        global3[r[4]] += 1
    table3 = {p: majority(cnt) for p, cnt in counts3.items()}
    fb3 = majority(global3)
    art = Artifact(E, proto, offsets, table2, table3, fb2, fb3, n_sym, n_ctx)
    nbytes = HEADER + bE + bP + bO + 72 + 72 + 2
    return art, nbytes, reached, edges, len(table2), len(table3)


def relabel_rows(art, assign):
    """Mismo algoritmo que el intento 3, puntuacion vectorizada."""
    n_sym = art.n_sym
    rows = np.arange(n_sym)
    by_sym = defaultdict(list)
    for (x, y, z, c) in assign:
        by_sym[x].append((y, z, c, True))
        by_sym[y].append((x, z, c, False))
    Er = unit_rows(art.E)
    u_all = Er[:, 0] + 1j * Er[:, 1]
    off = unit_rows(art.offsets)
    off_c = off[:, 0] + 1j * off[:, 1]
    pr = unit_rows(art.proto)
    proto_c = pr[:, 0] + 1j * pr[:, 1]
    for _ in range(5):
        changed = False
        u_rows = u_all[rows]
        for s in range(n_sym):
            obs = by_sym.get(s, [])
            if not obs:
                continue
            other = np.array([o[0] for o in obs])
            zs = np.array([o[1] for o in obs])
            cs = np.array([o[2] for o in obs])
            is_x = np.array([o[3] for o in obs])
            e = 1 + zs
            u_other = u_rows[other]
            cand = u_all[:, None]
            phi_x = cand * u_other[None, :] ** e[None, :]
            phi_y = u_other[None, :] * cand ** e[None, :]
            phi = np.where(is_x[None, :], phi_x, phi_y)
            self_mask = other == s
            if self_mask.any():
                phi[:, self_mask] = cand ** (1 + e[None, self_mask])
            phi_rot = phi * np.conj(off_c[zs])[None, :]
            scores_cos = (phi_rot[:, :, None]
                          * np.conj(proto_c)[None, None, :]).real
            pred = scores_cos.argmax(axis=2)
            scores = (pred == cs[None, :]).sum(axis=1)
            best = scores.max()
            chosen = rows[s] if scores[rows[s]] == best else int(np.argmax(scores))
            if chosen != rows[s]:
                rows[s] = chosen
                u_rows = u_all[rows]
                changed = True
        if not changed:
            break
    return rows


def elaborate(life, n_sym, n_ctx):
    """Codigos por intercambiabilidad, generalizado a n_ctx."""
    row_counts = defaultdict(lambda: defaultdict(Counter))
    global_c = Counter()
    for x, y, z, c in life:
        row_counts[x][(y, z)][c] += 1
        global_c[c] += 1
    rows = {x: {k: majority(v) for k, v in d.items()}
            for x, d in row_counts.items()}
    g = majority(global_c)
    parent = list(range(n_sym))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for x in range(n_sym):
        rx = rows.get(x, {})
        for xp in range(x + 1, n_sym):
            rxp = rows.get(xp, {})
            shared = set(rx) & set(rxp)
            if len(shared) >= 3 and \
               sum(rx[k] == rxp[k] for k in shared) / len(shared) >= 0.70:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(n_sym):
        groups[find(s)].append(s)
    code_of = np.zeros(n_sym, dtype=int)
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members:
            code_of[s] = i
    n_codes = len(groups)
    table = np.full((n_codes, n_codes, n_ctx), g, dtype=int)
    counts = defaultdict(Counter)
    for x, y, z, c in life:
        counts[(code_of[x], code_of[y], z)][c] += 1
    for (a, b, z), cnt in counts.items():
        table[a, b, z] = majority(cnt)
    return code_of, n_codes, table, g


def remap_codes(assign, init_code, n_codes, table, n_sym):
    code = init_code.copy()
    by_sym = defaultdict(list)
    for (x, y, z, c) in assign:
        by_sym[x].append((y, z, c, True))
        by_sym[y].append((x, z, c, False))
    for _ in range(5):
        changed = False
        for s in range(n_sym):
            obs = by_sym.get(s, [])
            if not obs:
                continue
            other = np.array([o[0] for o in obs])
            zs = np.array([o[1] for o in obs])
            cs = np.array([o[2] for o in obs])
            is_x = np.array([o[3] for o in obs])
            oc = code[other]
            cand = np.arange(n_codes)[:, None]
            pred_x = table[cand, oc[None, :], zs[None, :]]
            pred_y = table[oc[None, :], cand, zs[None, :]]
            pred = np.where(is_x[None, :], pred_x, pred_y)
            self_mask = other == s
            if self_mask.any():
                pred[:, self_mask] = table[cand, cand, zs[None, self_mask]]
            scores = (pred == cs[None, :]).sum(axis=1)
            best = scores.max()
            chosen = init_code[s] if scores[init_code[s]] == best \
                else int(np.argmax(scores))
            if chosen != code[s]:
                code[s] = chosen
                changed = True
        if not changed:
            break
    return code


def run_seed(seed, cfg, keep=False):
    n_sym, n_ctx = cfg["n_sym"], cfg["n_ctx"]
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), n_sym // N_VAL)
    rng.shuffle(values)
    pairs = [(x, y) for x in range(n_sym) for y in range(n_sym)]
    idx = rng.permutation(len(pairs))
    held_pairs = [pairs[i] for i in idx[:len(pairs) // 4]]
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
    train_set = set(train_pairs)

    def cls1(vals, x, y, z):
        return int((vals[x] + (1 + z) * vals[y]) % N_VAL)

    def noisy(c):
        return int(rng.integers(N_VAL)) if rng.random() < 0.05 else c

    def rand_prompt():
        x, y = train_pairs[rng.integers(len(train_pairs))]
        return (int(x), int(y), int(rng.integers(n_ctx)))

    def life1(vals, n):
        out = []
        for _ in range(n):
            x, y, z = rand_prompt()
            out.append((x, y, z, noisy(cls1(vals, x, y, z))))
        return out

    def life2(vals, n):
        out = []
        for _ in range(n):
            p, q = rand_prompt(), rand_prompt()
            c = int((cls1(vals, *p) + 2 * cls1(vals, *q)) % N_VAL)
            out.append((p, q, noisy(c)))
        return out

    def life3(vals, n):
        out = []
        for _ in range(n):
            ps = [rand_prompt() for _ in range(4)]
            a = (cls1(vals, *ps[0]) + 2 * cls1(vals, *ps[1])) % N_VAL
            b = (cls1(vals, *ps[2]) + 2 * cls1(vals, *ps[3])) % N_VAL
            out.append((*ps, noisy(int((a + 2 * b) % N_VAL))))
        return out

    parent1 = life1(values, cfg["life"])
    parent2 = life2(values, cfg["life"])
    parent3 = life3(values, cfg["life"])
    heir_values = values.copy()
    drift = rng.choice(n_sym, size=cfg["drift"], replace=False)
    perm = rng.permutation(cfg["drift"])
    heir_values[drift] = values[drift[perm]]
    probe = life1(heir_values, cfg["probe"])
    n_assign = cfg["probe"] * 3 // 4
    assign, val = probe[:n_assign], probe[n_assign:]

    art, nbytes, reached, edges, t2_seen, t3_seen = build(
        parent1, parent2, parent3, cfg)
    rows = relabel_rows(art, assign)

    def val_acc(r):
        xs = np.array([o[0] for o in val])
        ys = np.array([o[1] for o in val])
        zs = np.array([o[2] for o in val])
        cs = np.array([o[3] for o in val])
        return (Artifact(art.E, art.proto, art.offsets, art.table2,
                         art.table3, art.fb2, art.fb3, n_sym, n_ctx,
                         r).nivel1(xs, ys, zs) == cs).mean()

    rollback = val_acc(rows) <= val_acc(np.arange(n_sym))
    heir_rows = np.arange(n_sym) if rollback else rows

    def variant(E=None, r=None):
        return Artifact(art.E if E is None else E, art.proto, art.offsets,
                        art.table2, art.table3, art.fb2, art.fb3,
                        n_sym, n_ctx, heir_rows if r is None else r)

    heir = variant()
    blind = variant(r=np.arange(n_sym))
    off = variant(E=np.zeros_like(art.E))
    shuf_rng = np.random.default_rng(50_000 + seed)
    shuffled = variant(r=heir_rows[shuf_rng.permutation(n_sym)])

    # Codigos solos comparador
    code_of, n_codes, code_table, g = elaborate(parent1, n_sym, n_ctx)

    def code_pred1(code, P):
        return code_table[code[P[:, 0]], code[P[:, 1]], P[:, 2]]

    def comp_table(life, pred_fn):
        counts, global_c = defaultdict(Counter), Counter()
        for r in life:
            a, b = pred_fn(r)
            counts[(int(a), int(b))][r[-1]] += 1
            global_c[r[-1]] += 1
        table = np.full((N_VAL, N_VAL), majority(global_c), dtype=int)
        for (a, b), cnt in counts.items():
            table[a, b] = majority(cnt)
        return table, majority(global_c)

    code_t2, code_g2 = comp_table(
        parent2, lambda r: (code_pred1(code_of, np.array([r[0]]))[0],
                            code_pred1(code_of, np.array([r[1]]))[0]))

    def code_nivel2(code, P, Q):
        return code_t2[code_pred1(code, P), code_pred1(code, Q)]

    code_t3, code_g3 = comp_table(
        parent3, lambda r: (code_nivel2(code_of, np.array([r[0]]),
                                        np.array([r[1]]))[0],
                            code_nivel2(code_of, np.array([r[2]]),
                                        np.array([r[3]]))[0]))
    remapped = remap_codes(assign, code_of, n_codes, code_table, n_sym)
    bits = max(1, math.ceil(math.log2(max(n_codes, 2))))
    code_bytes = HEADER + math.ceil(n_sym * bits / 8) \
        + math.ceil(n_codes ** 2 * n_ctx * 4 / 8) + 72 + 72

    # Retenido OOD
    held1 = [(x, y, z) for (x, y) in held_pairs for z in range(n_ctx)]
    H1 = np.array(held1)
    truth1 = np.array([cls1(heir_values, *k) for k in held1])
    rng_h = np.random.default_rng(30_000 + seed)

    def held_prompts(n_prompts, lived):
        out, seen = [], set()
        while len(out) < 2000:
            ps = []
            for _ in range(n_prompts):
                x, y = pairs[rng_h.integers(len(pairs))]
                ps.append((int(x), int(y), int(rng_h.integers(n_ctx))))
            k = tuple(ps)
            if k in seen or k in lived:
                continue
            seen.add(k)
            out.append(ps)
        return out

    lived2 = {(r[0], r[1]) for r in parent2}
    lived3 = {(r[0], r[1], r[2], r[3]) for r in parent3}
    held2 = held_prompts(2, lived2)
    held3 = held_prompts(4, lived3)

    def truth2_of(ps):
        return int((cls1(heir_values, *ps[0])
                    + 2 * cls1(heir_values, *ps[1])) % N_VAL)

    def truth3_of(ps):
        return int((truth2_of(ps[:2]) + 2 * truth2_of(ps[2:])) % N_VAL)

    truth2 = np.array([truth2_of(ps) for ps in held2])
    truth3 = np.array([truth3_of(ps) for ps in held3])
    P2 = [np.array([ps[i] for ps in held2]) for i in range(2)]
    P3 = [np.array([ps[i] for ps in held3]) for i in range(4)]

    arms_art = {"candidato": heir, "ciega": blind, "apagados": off,
                "barajados": shuffled}
    out = {}
    for name, a in arms_art.items():
        acc1 = float((a.nivel1(H1[:, 0], H1[:, 1], H1[:, 2]) == truth1).mean())
        acc2 = float((a.nivel2(*P2) == truth2).mean())
        pred3 = a.nivel3(*P3)
        acc3 = float((pred3 == truth3).mean())
        energy, alive = 20, True
        for ok in pred3 == truth3:
            energy += 1 if ok else -3
            if energy <= 0:
                alive = False
                break
        out[name] = {"acc1": acc1, "acc2": acc2, "acc3": acc3, "alive": alive}
    code_acc1 = float((code_pred1(remapped, H1) == truth1).mean())
    code_acc2 = float((code_nivel2(remapped, *P2) == truth2).mean())
    code_pred3 = code_t3[code_nivel2(remapped, P3[0], P3[1]),
                         code_nivel2(remapped, P3[2], P3[3])]
    out["codigos"] = {"acc1": code_acc1, "acc2": code_acc2,
                      "acc3": float((code_pred3 == truth3).mean()),
                      "alive": False}
    out["constante"] = {"acc1": float((np.full(len(H1), g) == truth1).mean()),
                        "acc2": float((np.full(2000, code_g2) == truth2).mean()),
                        "acc3": float((np.full(2000, art.fb3) == truth3).mean()),
                        "alive": False}
    out["_meta"] = {"bytes": nbytes, "bytes_codigos": code_bytes,
                    "n_codigos": n_codes, "rollback": bool(rollback),
                    "filas_reetiquetadas": int((heir_rows != np.arange(n_sym)).sum()),
                    "fase_alcanzados_frac": reached / n_sym,
                    "fase_aristas": edges,
                    "tabla2_parejas": t2_seen, "tabla3_parejas": t3_seen}
    if keep:
        out["_heir"], out["_blind"] = heir, blind
        out["_held1"], out["_held2"], out["_held3"] = held1, held2, held3
        out["_truth1"], out["_truth2"], out["_truth3"] = truth1, truth2, truth3
        out["_heir_values"], out["_cls1"] = heir_values, cls1
        out["_truth2_of"], out["_truth3_of"] = truth2_of, truth3_of
    return out


def aggregate(runs):
    names = ["candidato", "ciega", "apagados", "barajados", "codigos",
             "constante"]
    agg = {}
    for n in names:
        agg[n] = {f"acc{k}_mean": float(np.mean([r[n][f"acc{k}"] for r in runs]))
                  for k in (1, 2, 3)}
        agg[n]["acc3_min"] = float(np.min([r[n]["acc3"] for r in runs]))
        agg[n]["survival_pct"] = 100.0 * float(
            np.mean([r[n]["alive"] for r in runs]))
    meta = {k: float(np.mean([r["_meta"][k] for r in runs]))
            for k in runs[0]["_meta"]}
    return agg, meta


def gate_of(agg, meta, rechazo):
    cand = agg["candidato"]
    return {
        "1_nivel3>=85_nivel2>=85_nivel1>=90":
            cand["acc3_mean"] >= 0.85 and cand["acc2_mean"] >= 0.85
            and cand["acc1_mean"] >= 0.90,
        "2_heredero>=ciega+20_dolores<=15_supervivencia>=90":
            cand["acc3_mean"] >= agg["ciega"]["acc3_mean"] + 0.20
            and 100 * (1 - cand["acc3_mean"]) <= 15
            and cand["survival_pct"] >= 90,
        "3_vectores_pagan":
            agg["barajados"]["acc3_mean"] <= 0.25
            and agg["apagados"]["acc3_mean"] <= 0.25
            and cand["acc3_mean"] >= agg["codigos"]["acc3_mean"] - 0.05,
        "4_bytes_constante_rechazo":
            meta["bytes"] <= 1536
            and agg["constante"]["acc3_mean"] <= 0.25 and rechazo == 1.0}


def main():
    t0 = time.time()
    results = {"seeds": SEEDS, "arms": {}}
    keep_run = None
    for arm_name, cfg in ARMS.items():
        runs = []
        for s in range(SEEDS):
            r = run_seed(s, cfg, keep=(arm_name == "principal_96" and s == 7))
            if "_heir" in r:
                keep_run = r
            runs.append(r)
        agg, meta = aggregate(runs)
        results["arms"][arm_name] = {"cfg": cfg, "agg": agg, "meta": meta}
        print(arm_name, json.dumps({"agg": agg, "meta": meta},
                                   ensure_ascii=False))
    # Determinismo: repetir brazo principal
    cfg = ARMS["principal_96"]
    runs2 = [run_seed(s, cfg) for s in range(SEEDS)]
    agg2, meta2 = aggregate(runs2)
    det_ok = agg2 == results["arms"]["principal_96"]["agg"] \
        and meta2 == results["arms"]["principal_96"]["meta"]
    results["determinismo_principal_ok"] = bool(det_ok)

    heir, blind = keep_run["_heir"], keep_run["_blind"]
    transcript = []
    for x, y, z in keep_run["_held1"][:3]:
        p = f"(s{x},s{y},z={z}) -> ?"
        transcript.append({"tipo": "nivel1 OOD", "prompt": p,
                           "respuesta": heir.ask(p),
                           "verdad": f"clase {keep_run['_cls1'](keep_run['_heir_values'], x, y, z)}"})
    for ps in keep_run["_held2"][:2]:
        p = f"((s{ps[0][0]},s{ps[0][1]},z={ps[0][2]}),(s{ps[1][0]},s{ps[1][1]},z={ps[1][2]})) -> ?"
        transcript.append({"tipo": "nivel2 OOD compuesto", "prompt": p,
                           "respuesta": heir.ask(p),
                           "verdad": f"clase {keep_run['_truth2_of'](ps)}"})
    for ps in keep_run["_held3"][:3]:
        inner = ",".join(
            f"((s{ps[i][0]},s{ps[i][1]},z={ps[i][2]}),"
            f"(s{ps[i + 1][0]},s{ps[i + 1][1]},z={ps[i + 1][2]}))"
            for i in (0, 2))
        p = f"({inner}) -> ?"
        transcript.append({"tipo": "nivel3 OOD compuesto", "prompt": p,
                           "respuesta": heir.ask(p),
                           "verdad": f"clase {keep_run['_truth3_of'](ps)}"})
    diff = []
    for ps in keep_run["_held3"]:
        inner = ",".join(
            f"((s{ps[i][0]},s{ps[i][1]},z={ps[i][2]}),"
            f"(s{ps[i + 1][0]},s{ps[i + 1][1]},z={ps[i + 1][2]}))"
            for i in (0, 2))
        p = f"({inner}) -> ?"
        if blind.ask(p) != heir.ask(p):
            diff.append((p, ps))
        if len(diff) >= 2:
            break
    for p, ps in diff:
        transcript.append({"tipo": "deriva nivel3: ciega vs heredero",
                           "prompt": p, "respuesta_ciega": blind.ask(p),
                           "respuesta": heir.ask(p),
                           "verdad": f"clase {keep_run['_truth3_of'](ps)}"})
    fuera = ["¿Cuál es la capital de España?", "2+2 -> ?", "(s999,s1,z=0) -> ?",
             "(s1,s2,z=9) -> ?", "Escribe un poema sobre el mar"]
    for p in fuera:
        transcript.append({"tipo": "fuera de su mundo", "prompt": p,
                           "respuesta": heir.ask(p)})
    rechazo = float(np.mean([t["respuesta"].startswith("RECHAZADO")
                             for t in transcript
                             if t["tipo"] == "fuera de su mundo"]))
    results["transcript"] = transcript
    results["rechazo_fuera"] = rechazo
    for arm_name in ARMS:
        a = results["arms"][arm_name]
        a["gate"] = {k: bool(v) for k, v in
                     gate_of(a["agg"], a["meta"], rechazo).items()}
    main_agg = results["arms"]["principal_96"]["agg"]
    gate = results["arms"]["principal_96"]["gate"]
    cand3 = main_agg["candidato"]["acc3_mean"]
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if cand3 >= 0.70 and rechazo == 1.0
        and main_agg["barajados"]["acc3_mean"] <= 0.25 else "NEGATIVO")
    results["gate_principal"] = gate
    results["verdict"] = verdict
    results["cpu_seconds"] = time.time() - t0
    print(json.dumps({"verdict": verdict, "gate": gate,
                      "determinismo": det_ok, "rechazo": rechazo,
                      "cpu_seconds": results["cpu_seconds"]},
                     ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w",
              encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
