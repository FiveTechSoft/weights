"""Ley en peldano alto sin sonda, desde ultimo positivo
niveles4-5 sin sonda 100% (main 7216115). Padre A+2B; heredero
deriva nombres 32 + offset [0,3,3,6], sondas solo niveles1-3,
pero coeficiente nivel4 (principal) o nivel5 (secundario)
pasa 2->3. Candidato/nada cero sonda alta; todo con sonda alta
600 asignar; barajado/constante; correccion declarada si
negativo: 48 etiquetas elegir coeficiente + 48 validar con
rollback, reescribir solo tabla afectada. Puerta PLAN.md MCP
17/17. Fuera de cadena, ronda187 intacta, sin commit/push."""
import json, re, sys, time
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, "/home/hatch/workspace/weights-improvement/"
                   "lateral-modelo-mayor-20261228")
from experiment import (Artifact, build, majority, relabel_rows, N_VAL,
                        STEP, quantize, unit_rows)

CFG = dict(n_sym=96, n_ctx=4, life=4800, probe=2400, drift=32)
SEEDS = 10
ARMS = {
    "principal_ley4": dict(delta=[0, 3, 3, 6],
                           coeff={4: 3, 5: 2}, affected=4),
    "secundario_ley5": dict(delta=[2, 5, 1, 4],
                            coeff={4: 2, 5: 3}, affected=5),
}
DETECT = 0.85
MAX_ROUNDS = 6
CEILING = 0.93
TABLE_BYTES = 73  # 72 tabla densa 12x12 nibbles + 1 reserva


def relabel_from(art, assign, init_rows):
    """Identico a offset iterado: puntuacion de relabel_rows
    arrancando de las filas actuales."""
    n_sym = art.n_sym
    rows = init_rows.copy()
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
            chosen = rows[s] if scores[rows[s]] == best \
                else int(np.argmax(scores))
            if chosen != rows[s]:
                rows[s] = chosen
                u_rows = u_all[rows]
                changed = True
        if not changed:
            break
    return rows


class Ladder:
    """Artefacto base (niveles 1-3) + tablas congeladas 4/5."""

    def __init__(self, base, tables):
        self.base = base
        self.tables = tables  # {nivel: (tabla dict, reserva)}
        self.n_sym, self.n_ctx = base.n_sym, base.n_ctx

    def nivel(self, k, leaves):
        """leaves: lista de arrays (n,3), 2^(k-1) hojas."""
        if k == 1:
            p = leaves[0]
            return self.base.nivel1(p[:, 0], p[:, 1], p[:, 2])
        if k == 2:
            return self.base.nivel2(leaves[0], leaves[1])
        if k == 3:
            return self.base.nivel3(*leaves)
        half = len(leaves) // 2
        a = self.nivel(k - 1, leaves[:half])
        b = self.nivel(k - 1, leaves[half:])
        table, fb = self.tables[k]
        return np.array([table.get((int(ai), int(bi)), fb)
                         for ai, bi in zip(a, b)])

    def ask(self, prompt):
        leaf = r"\(s(\d+),s(\d+),z=(\d+)\)"
        if not prompt.endswith(" -> ?"):
            return (f"RECHAZADO: fuera de mi mundo (solo "
                    f"s0..s{self.n_sym - 1} con contexto "
                    f"z=0..{self.n_ctx - 1})")
        body = prompt[:-5]
        found = re.findall(leaf, body)
        rest = re.sub(leaf, "", body)
        if not found or set(rest) - set("(),"):
            return (f"RECHAZADO: fuera de mi mundo (solo "
                    f"s0..s{self.n_sym - 1} con contexto "
                    f"z=0..{self.n_ctx - 1})")
        leaves = [tuple(map(int, f)) for f in found]
        if any(max(x, y) >= self.n_sym or z >= self.n_ctx
               for x, y, z in leaves):
            return "RECHAZADO: símbolo o contexto fuera de mi mundo"
        n = len(leaves)
        if n not in (1, 2, 4, 8, 16):
            return "RECHAZADO: fuera de mi mundo (hojas no potencia de 2)"
        k = n.bit_length()
        if k >= 4 and k not in self.tables:
            return "RECHAZADO: fuera de mi mundo (sin ese peldaño)"
        arr = [np.array([p]) for p in leaves]
        return f"clase {self.nivel(k, arr)[0]}"


def make_table(ladder, k, life):
    """Tabla nivel k por mayoria desde vida del padre (o sonda
    escasa de todo_con_sonda4), como table2/table3 en build."""
    counts, global_c = defaultdict(Counter), Counter()
    n_leaves = 2 ** (k - 1)
    half = n_leaves // 2
    arrs = [np.array([r[i] for r in life]) for i in range(n_leaves)]
    a = ladder.nivel(k - 1, arrs[:half])
    b = ladder.nivel(k - 1, arrs[half:])
    for ai, bi, r in zip(a, b, life):
        counts[(int(ai), int(bi))][r[n_leaves]] += 1
        global_c[r[n_leaves]] += 1
    return {p: majority(c) for p, c in counts.items()}, majority(global_c)


def run_seed(seed, law, keep=False):
    n_sym, n_ctx = CFG["n_sym"], CFG["n_ctx"]
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), n_sym // N_VAL)
    rng.shuffle(values)
    pairs = [(x, y) for x in range(n_sym) for y in range(n_sym)]
    idx = rng.permutation(len(pairs))
    held_pairs = [pairs[i] for i in idx[:len(pairs) // 4]]
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]

    def cls1(vals, x, y, z, heir=False):
        d = law["delta"][z] if heir else 0
        return int((vals[x] + (1 + z) * vals[y] + d) % N_VAL)

    def truth(vals, leaves, heir=False):
        if len(leaves) == 1:
            return cls1(vals, *leaves[0], heir=heir)
        half = len(leaves) // 2
        k = len(leaves).bit_length()
        c = law["coeff"].get(k, 2) if heir else 2
        return int((truth(vals, leaves[:half], heir)
                    + c * truth(vals, leaves[half:], heir)) % N_VAL)

    def noisy(c):
        return int(rng.integers(N_VAL)) if rng.random() < 0.05 else c

    def rand_prompt():
        x, y = train_pairs[rng.integers(len(train_pairs))]
        return (int(x), int(y), int(rng.integers(n_ctx)))

    def life_k(vals, k, n, heir=False):
        out = []
        for _ in range(n):
            leaves = [rand_prompt() for _ in range(2 ** (k - 1))]
            c = noisy(truth(vals, leaves, heir))
            out.append((*leaves[0], c) if k == 1 else (*leaves, c))
        return out

    parent = {k: life_k(values, k, CFG["life"]) for k in (1, 2, 3, 4, 5)}
    heir_values = values.copy()
    drift = rng.choice(n_sym, size=CFG["drift"], replace=False)
    perm = rng.permutation(CFG["drift"])
    heir_values[drift] = values[drift[perm]]
    probe1 = life_k(heir_values, 1, 2400, heir=True)
    assign1, val1 = probe1[:1800], probe1[1800:]
    probe2 = life_k(heir_values, 2, 900, heir=True)
    assign2, val2 = probe2[:600], probe2[600:]
    probe3 = life_k(heir_values, 3, 900, heir=True)
    assign3, val3 = probe3[:600], probe3[600:]
    # Solo para todo_con_sonda4; el candidato nunca la ve.
    probe4_todo = life_k(heir_values, 4, 900, heir=True)
    assign4_todo = probe4_todo[:600]
    probe5_todo = life_k(heir_values, 5, 900, heir=True)
    assign5_todo = probe5_todo[:600]
    # Solo correccion declarada: 48 elegir + 48 validar.
    feedback = life_k(heir_values, law["affected"], 96, heir=True)

    art, nbytes3, reached, edges, t2_seen, t3_seen = build(
        parent[1], parent[2], parent[3], CFG)
    ladder0 = Ladder(art, {})
    table4, fb4 = make_table(ladder0, 4, parent[4])
    ladder4 = Ladder(art, {4: (table4, fb4)})
    table5, fb5 = make_table(ladder4, 5, parent[5])
    tables45 = {4: (table4, fb4), 5: (table5, fb5)}
    nbytes = nbytes3 + 2 * TABLE_BYTES

    def variant(rows=None, table2=None, table3=None,
                fb2=None, fb3=None, offsets=None):
        return Artifact(art.E, art.proto,
                        art.offsets if offsets is None else offsets,
                        art.table2 if table2 is None else table2,
                        art.table3 if table3 is None else table3,
                        art.fb2 if fb2 is None else fb2,
                        art.fb3 if fb3 is None else fb3,
                        n_sym, n_ctx,
                        np.arange(n_sym) if rows is None else rows)

    def acc1_of(a, data):
        P = np.array([r[:3] for r in data])
        cs = np.array([r[3] for r in data])
        return float((a.nivel1(P[:, 0], P[:, 1], P[:, 2]) == cs).mean())

    def acc2_of(a, data):
        P = np.array([r[0] for r in data])
        Q = np.array([r[1] for r in data])
        cs = np.array([r[2] for r in data])
        return float((a.nivel2(P, Q) == cs).mean())

    def acc3_of(a, data):
        arrs = [np.array([r[i] for r in data]) for i in range(4)]
        cs = np.array([r[4] for r in data])
        return float((a.nivel3(*arrs) == cs).mean())

    def estimate_offsets(rows):
        Er = unit_rows(art.E[rows])
        u = Er[:, 0] + 1j * Er[:, 1]
        off_raw = []
        for z in range(n_ctx):
            sel = [(x, y, c) for x, y, zz, c in assign1 if zz == z]
            phis = np.array([u[x] * u[y] ** (1 + z) for x, y, c in sel])
            cs = np.array([c for x, y, c in sel])
            m = np.mean(phis * np.exp(-1j * cs * STEP))
            off_raw.append([m.real, m.imag])
        new_offsets, _ = quantize(np.array(off_raw))
        return new_offsets

    def finish(rows, offsets):
        """Peldanos 2/3 de abajo arriba con rollback; 4/5 jamas."""
        table2, fb2 = art.table2, art.fb2
        table3, fb3 = art.table3, art.fb3
        reworked, rollbacks = [], []
        base = variant(rows=rows, offsets=offsets)
        val2_before = acc2_of(base, val2)
        if val2_before < DETECT:
            counts, global_c = defaultdict(Counter), Counter()
            P = np.array([r[0] for r in assign2])
            Q = np.array([r[1] for r in assign2])
            a_ = base.nivel1(P[:, 0], P[:, 1], P[:, 2])
            b_ = base.nivel1(Q[:, 0], Q[:, 1], Q[:, 2])
            for ai, bi, r in zip(a_, b_, assign2):
                counts[(int(ai), int(bi))][r[2]] += 1
                global_c[r[2]] += 1
            new_t2 = {p: majority(c) for p, c in counts.items()}
            new_fb2 = majority(global_c)
            cand2 = variant(rows=rows, offsets=offsets,
                            table2=new_t2, fb2=new_fb2)
            if acc2_of(cand2, val2) > val2_before:
                table2, fb2 = new_t2, new_fb2
                reworked.append(2)
            else:
                rollbacks.append(2)
        mid = variant(rows=rows, offsets=offsets, table2=table2, fb2=fb2)
        val3_before = acc3_of(mid, val3)
        if val3_before < DETECT:
            counts, global_c = defaultdict(Counter), Counter()
            c_ = mid.nivel2(np.array([r[0] for r in assign3]),
                            np.array([r[1] for r in assign3]))
            d_ = mid.nivel2(np.array([r[2] for r in assign3]),
                            np.array([r[3] for r in assign3]))
            for ci, di, r in zip(c_, d_, assign3):
                counts[(int(ci), int(di))][r[4]] += 1
                global_c[r[4]] += 1
            new_t3 = {p: majority(c) for p, c in counts.items()}
            new_fb3 = majority(global_c)
            cand3 = variant(rows=rows, offsets=offsets,
                            table2=table2, fb2=fb2,
                            table3=new_t3, fb3=new_fb3)
            if acc3_of(cand3, val3) > val3_before:
                table3, fb3 = new_t3, new_fb3
                reworked.append(3)
            else:
                rollbacks.append(3)
        done = variant(rows=rows, offsets=offsets, table2=table2, fb2=fb2,
                       table3=table3, fb3=fb3)
        return done, reworked, rollbacks, val2_before, val3_before

    # Punto de partida comun: nombres con offsets heredados
    rows0 = relabel_rows(art, assign1)
    rollback_names = acc1_of(variant(rows=rows0), val1) \
        <= acc1_of(variant(), val1)
    start_rows = np.arange(n_sym) if rollback_names else rows0
    val1_start = acc1_of(variant(rows=start_rows), val1)

    # ciego: herencia ciega
    ciego = Ladder(variant(), tables45)

    # una_pasada: metodo anterior al positivo
    up_offsets = art.offsets
    if val1_start < DETECT:
        cand_off = estimate_offsets(start_rows)
        if acc1_of(variant(rows=start_rows, offsets=cand_off), val1) \
                > val1_start:
            up_offsets = cand_off
    una_base, up_reworked, up_rollbacks, _, _ = finish(
        start_rows, up_offsets)
    una_pasada = Ladder(una_base, tables45)

    # candidato: iterar nombres<->offset con rollback de ronda
    rows, offsets = start_rows, art.offsets
    val1_cur = val1_start
    rondas, rollback_iter = 0, 0
    for _ in range(MAX_ROUNDS):
        if val1_cur >= CEILING:
            break
        new_offsets = estimate_offsets(rows)
        new_rows = relabel_from(variant(offsets=new_offsets),
                                assign1, rows)
        val1_new = acc1_of(variant(rows=new_rows, offsets=new_offsets),
                           val1)
        if val1_new > val1_cur:
            rows, offsets, val1_cur = new_rows, new_offsets, val1_new
            rondas += 1
        else:
            rollback_iter += 1
            break
    cand_base, reworked, rollbacks, val2_before, val3_before = finish(
        rows, offsets)
    candidato = Ladder(cand_base, tables45)

    # barajado: offsets del candidato rotados un contexto
    bar_base = Artifact(art.E, art.proto, offsets[[1, 2, 3, 0]],
                        cand_base.table2, cand_base.table3,
                        cand_base.fb2, cand_base.fb3,
                        n_sym, n_ctx, rows)
    barajado = Ladder(bar_base, tables45)

    # todo_con_sonda4: re-elaborar desde vida escasa + sonda 4
    todo_base, todo_bytes3, todo_reached, todo_edges, _, _ = build(
        assign1, assign2, assign3, CFG)
    todo_ladder0 = Ladder(todo_base, {})
    todo_t4, todo_fb4 = make_table(todo_ladder0, 4, assign4_todo)
    if law["affected"] == 5:
        todo_l4 = Ladder(todo_base, {4: (todo_t4, todo_fb4)})
        todo_t5, todo_fb5 = make_table(todo_l4, 5, assign5_todo)
        todo = Ladder(todo_base, {4: (todo_t4, todo_fb4),
                                  5: (todo_t5, todo_fb5)})
    else:
        todo = Ladder(todo_base, {4: (todo_t4, todo_fb4)})

    # Correccion: elegir coeficiente con 48 etiquetas, validar
    # con 48, rollback si no mejora; solo tabla afectada.
    aff = law["affected"]
    n_leaves_aff = 2 ** (aff - 1)
    def halves(data):
        arrs = [np.array([r[i] for r in data])
                for i in range(n_leaves_aff)]
        h = n_leaves_aff // 2
        return (candidato.nivel(aff - 1, arrs[:h]),
                candidato.nivel(aff - 1, arrs[h:]),
                np.array([r[n_leaves_aff] for r in data]))
    a_tr, b_tr, y_tr = halves(feedback[:48])
    scores = [int((((a_tr + c * b_tr) % N_VAL) == y_tr).sum())
              for c in range(N_VAL)]
    chosen = 2 if scores[2] == max(scores) else int(np.argmax(scores))
    a_va, b_va, y_va = halves(feedback[48:])
    acc_inh = float((((a_va + 2 * b_va) % N_VAL) == y_va).mean())
    acc_cor = float((((a_va + chosen * b_va) % N_VAL) == y_va).mean())
    accepted = bool(acc_cor > acc_inh)
    corr_tables = dict(tables45)
    if accepted:
        corr_tables[aff] = ({(a, b): (a + chosen * b) % N_VAL
                             for a in range(N_VAL)
                             for b in range(N_VAL)},
                            tables45[aff][1])
    correccion = Ladder(cand_base, corr_tables)

    # Retenido OOD bajo ley y nombres del heredero
    held1 = [(x, y, z) for (x, y) in held_pairs for z in range(n_ctx)]
    H1 = np.array(held1)
    truth1 = np.array([cls1(heir_values, *k, heir=True) for k in held1])
    rng_h = np.random.default_rng(30_000 + seed)
    pairs_all = [(x, y) for x in range(n_sym) for y in range(n_sym)]

    def held_prompts(k):
        n_leaves = 2 ** (k - 1)
        out, seen = [], set()
        while len(out) < 2000:
            leaves = []
            for _ in range(n_leaves):
                x, y = pairs_all[rng_h.integers(len(pairs_all))]
                leaves.append((int(x), int(y),
                               int(rng_h.integers(n_ctx))))
            if tuple(leaves) in seen:
                continue
            seen.add(tuple(leaves))
            out.append(leaves)
        return out

    held = {k: held_prompts(k) for k in (2, 3, 4, 5)}
    truths = {k: np.array([truth(heir_values, lv, heir=True)
                            for lv in held[k]]) for k in held}
    arrs = {k: [np.array([lv[i] for lv in held[k]])
                for i in range(2 ** (k - 1))] for k in held}

    out = {}
    for name, lad in {"candidato": candidato, "una_pasada": una_pasada,
                      "ciego": ciego, "todo_con_sonda": todo,
                      "correccion": correccion,
                      "barajado": barajado}.items():
        acc1 = float((lad.nivel(1, [H1]) == truth1).mean())
        entry = {"acc1": acc1}
        for k in (2, 3, 4, 5):
            if k >= 4 and k not in lad.tables:
                entry[f"acc{k}"] = None
                continue
            pred = lad.nivel(k, arrs[k])
            entry[f"acc{k}"] = float((pred == truths[k]).mean())
            if k == 4:
                energy, alive = 20, True
                for ok in pred == truths[4]:
                    energy += 1 if ok else -3
                    if energy <= 0:
                        alive = False
                        break
                entry["alive"] = alive
        out[name] = entry
    out["constante"] = {
        "acc1": float((np.full(len(H1), art.fb2) == truth1).mean()),
        "acc2": float((np.full(2000, art.fb2) == truths[2]).mean()),
        "acc3": float((np.full(2000, art.fb3) == truths[3]).mean()),
        "acc4": float((np.full(2000, fb4) == truths[4]).mean()),
        "acc5": float((np.full(2000, fb5) == truths[5]).mean()),
        "alive": False}
    out["_meta"] = {
        "bytes": nbytes, "bytes_hasta_nivel4": nbytes3 + TABLE_BYTES,
        "bytes_todo": todo_bytes3 + TABLE_BYTES,
        "sonda4_candidato": 0, "sonda_todo": 600,
        "coeff_elegido": chosen,
        "coeff_exacto": int(chosen == law["coeff"][aff]),
        "correccion_aceptada": int(accepted),
        "etiquetas_correccion": 96,
        "peldanos_reescritos_correccion": int(accepted),
        "rollback_nombres": bool(rollback_names),
        "val1_inicio": val1_start, "val1_iterado": val1_cur,
        "rondas_aceptadas": rondas,
        "rollbacks_iteracion": rollback_iter,
        "val2_antes": val2_before, "val3_antes": val3_before,
        "peldanos_reelaborados": len(reworked),
        "reelaboro_nivel2": int(2 in reworked),
        "reelaboro_nivel3": int(3 in reworked),
        "rollbacks_peldano": len(rollbacks),
        "una_pasada_peldanos": len(up_reworked),
        "tabla4_entradas": len(table4), "tabla5_entradas": len(table5),
        "fase_alcanzados_frac": reached / n_sym,
        "todo_fase_alcanzados_frac": todo_reached / n_sym}
    if keep:
        out["_candidato"], out["_una_pasada"] = candidato, una_pasada
        out["_correccion"] = correccion
        out["_held"] = held
        out["_truth"] = lambda lv: truth(heir_values, lv, heir=True)
    return out


def aggregate(runs):
    names = ["candidato", "una_pasada", "ciego", "todo_con_sonda",
             "correccion", "barajado", "constante"]
    agg = {}
    for n in names:
        agg[n] = {}
        for k in (1, 2, 3, 4, 5):
            vals = [r[n][f"acc{k}"] for r in runs
                    if r[n][f"acc{k}"] is not None]
            agg[n][f"acc{k}_mean"] = float(np.mean(vals)) if vals else None
        agg[n]["acc4_min"] = float(np.min([r[n]["acc4"] for r in runs]))
        agg[n]["survival_pct"] = 100.0 * float(
            np.mean([r[n]["alive"] for r in runs]))
    meta = {k: float(np.mean([r["_meta"][k] for r in runs]))
            for k in runs[0]["_meta"]}
    return agg, meta


def gate_of(agg, meta, rechazo):
    cand = agg["candidato"]
    return {
        "1_nivel4>=85_sin_sonda_nivel3>=85_nivel1>=90":
            cand["acc4_mean"] >= 0.85 and cand["acc3_mean"] >= 0.85
            and cand["acc1_mean"] >= 0.90
            and meta["sonda4_candidato"] == 0,
        "2_dolores<=15_supervivencia>=90":
            100 * (1 - cand["acc4_mean"]) <= 15
            and cand["survival_pct"] >= 90,
        "3_barajado<=25_candidato>=todo-5":
            agg["barajado"]["acc4_mean"] <= 0.25
            and cand["acc4_mean"] \
            >= agg["todo_con_sonda"]["acc4_mean"] - 0.05,
        "4_bytes_constante_rechazo":
            meta["bytes"] <= 1536
            and agg["constante"]["acc4_mean"] <= 0.25 and rechazo == 1.0}


def correction_gate_of(agg, meta, rechazo, affected):
    cor = agg["correccion"][f"acc{affected}_mean"]
    nada = agg["candidato"][f"acc{affected}_mean"]
    return {
        "1_nivel_afectado>=85": cor >= 0.85,
        "2_correccion>=nada+20": cor >= nada + 0.20,
        "3_coeff_exacto>=90%": meta["coeff_exacto"] >= 0.90,
        "4_etiquetas<=96_un_peldano":
            meta["etiquetas_correccion"] <= 96
            and meta["peldanos_reescritos_correccion"] <= 1.0,
        "5_barajado_bytes_rechazo":
            agg["barajado"][f"acc{affected}_mean"] <= 0.25
            and meta["bytes"] <= 1536 and rechazo == 1.0}

def prompt_str(leaves):
    if len(leaves) == 1:
        x, y, z = leaves[0]
        return f"(s{x},s{y},z={z})"
    half = len(leaves) // 2
    return (f"({prompt_str(leaves[:half])},"
            f"{prompt_str(leaves[half:])})")


def main():
    t0 = time.time()
    results = {"seeds": SEEDS, "arms": {}}
    keep_run = None
    for arm_name, law in ARMS.items():
        runs = []
        for s in range(SEEDS):
            r = run_seed(s, law, keep=(arm_name.startswith("principal")
                                       and s == 7))
            if "_candidato" in r:
                keep_run = r
            runs.append(r)
        agg, meta = aggregate(runs)
        results["arms"][arm_name] = {"law": law, "agg": agg, "meta": meta}
        print(arm_name, json.dumps({"agg": agg, "meta": meta},
                                   ensure_ascii=False))
    runs2 = [run_seed(s, ARMS["principal_ley4"])
             for s in range(SEEDS)]
    agg2, meta2 = aggregate(runs2)
    det_ok = agg2 == results["arms"]["principal_ley4"]["agg"] \
        and meta2 == results["arms"]["principal_ley4"]["meta"]
    results["determinismo_principal_ok"] = bool(det_ok)

    cand, una = keep_run["_candidato"], keep_run["_una_pasada"]
    corr = keep_run["_correccion"]
    transcript = []
    for k, n in ((4, 3), (5, 2)):
        for lv in keep_run["_held"][k][:n]:
            p = prompt_str(lv) + " -> ?"
            transcript.append({
                "tipo": f"nivel{k} OOD sin sonda propia",
                "prompt": p, "respuesta": cand.ask(p),
                "respuesta_una_pasada": una.ask(p),
                "respuesta_correccion": corr.ask(p),
                "verdad": f"clase {keep_run['_truth'](lv)}"})
    fuera = ["¿Cuál es la capital de España?", "2+2 -> ?",
             "(s999,s1,z=0) -> ?", "(s1,s2,z=9) -> ?",
             "Escribe un poema sobre el mar"]
    for p in fuera:
        transcript.append({"tipo": "fuera de su mundo", "prompt": p,
                           "respuesta": cand.ask(p)})
    rechazo = float(np.mean([t["respuesta"].startswith("RECHAZADO")
                             for t in transcript
                             if t["tipo"] == "fuera de su mundo"]))
    results["transcript"] = transcript
    results["rechazo_fuera"] = rechazo
    for arm_name in ARMS:
        a = results["arms"][arm_name]
        a["gate"] = {k: bool(v) for k, v in
                     gate_of(a["agg"], a["meta"], rechazo).items()}
        a["correction_gate"] = {k: bool(v) for k, v in
            correction_gate_of(a["agg"], a["meta"], rechazo,
                               ARMS[arm_name]["affected"]).items()}
    main_agg = results["arms"]["principal_ley4"]["agg"]
    gate = results["arms"]["principal_ley4"]["gate"]
    cand4 = main_agg["candidato"]["acc4_mean"]
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if cand4 >= 0.70 and rechazo == 1.0
        and main_agg["barajado"]["acc4_mean"] <= 0.25 else "NEGATIVO")
    results["gate_principal"] = gate
    results["verdict"] = verdict
    cg = results["arms"]["principal_ley4"]["correction_gate"]
    results["correction_gate_principal"] = cg
    results["correction_verdict"] = (
        "POSITIVO" if verdict == "NEGATIVO" and all(cg.values())
        else "NO_APLICA" if verdict != "NEGATIVO" else "NEGATIVO")
    results["cpu_seconds"] = time.time() - t0
    print(json.dumps({"verdict": verdict, "gate": gate,
                      "correction_verdict":
                          results["correction_verdict"],
                      "correction_gate": cg,
                      "determinismo": det_ok, "rechazo": rechazo,
                      "cpu_seconds": results["cpu_seconds"]},
                     ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w",
              encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
