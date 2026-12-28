"""Offset paciencia/reinicios: nombres<->offset.
96 simbolos / 4 contextos / nivel 3; heredero deriva nombres 32
MAS offset principal [0,3,3,6] (iterado POSITIVO 92,50%, min
25,0%) y secundario [2,5,1,4] (PARCIAL 73,24%). Candidato:
4 reinicios offsets rotados por contexto, paciencia 2 rondas
sin mejora antes de revertir a mejor foto, max 8 rondas,
seleccion solo validacion nivel 1; luego peldanos rollback.
Comparadores iterado_anterior/paciencia_sola/reinicios_sola/
sin_rollback/una_pasada/todo/barajado/constante.
Puerta PLAN.md validada MCP 17/17. Fuera cadena, 187 intacta,
sin commit/push. Reutiliza modelo mayor."""
import json, sys, time
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, "/home/hatch/workspace/weights-improvement/"
                   "lateral-modelo-mayor-20261228")
from experiment import (Artifact, build, majority, relabel_rows, N_VAL,
                        STEP, quantize, unit_rows)

CFG = dict(n_sym=96, n_ctx=4, life=4800, probe=2400, drift=32)
SEEDS = 10
ARMS = {
    "principal_offset_0336": dict(delta=[0, 3, 3, 6]),
    "secundario_offset_2514": dict(delta=[2, 5, 1, 4]),
}
DETECT = 0.85
MAX_ROUNDS = 6
MAX_ROUNDS_PATIENCE = 8
PATIENCE = 2
RESTARTS = 4
CEILING = 0.93


def relabel_from(art, assign, init_rows):
    """Mismo algoritmo de puntuacion que relabel_rows del modelo
    mayor, arrancando de las filas actuales en vez de identidad."""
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

    def noisy(c):
        return int(rng.integers(N_VAL)) if rng.random() < 0.05 else c

    def rand_prompt():
        x, y = train_pairs[rng.integers(len(train_pairs))]
        return (int(x), int(y), int(rng.integers(n_ctx)))

    def life1(vals, n, heir=False):
        return [(lambda p: (*p, noisy(cls1(vals, *p, heir=heir))))(rand_prompt())
                for _ in range(n)]

    def life2(vals, n, heir=False):
        out = []
        for _ in range(n):
            p, q = rand_prompt(), rand_prompt()
            out.append((p, q, noisy(int((cls1(vals, *p, heir=heir)
                                         + 2 * cls1(vals, *q, heir=heir)) % N_VAL))))
        return out

    def life3(vals, n, heir=False):
        out = []
        for _ in range(n):
            ps = [rand_prompt() for _ in range(4)]
            a = (cls1(vals, *ps[0], heir=heir) + 2 * cls1(vals, *ps[1], heir=heir)) % N_VAL
            b = (cls1(vals, *ps[2], heir=heir) + 2 * cls1(vals, *ps[3], heir=heir)) % N_VAL
            out.append((*ps, noisy(int((a + 2 * b) % N_VAL))))
        return out

    parent1 = life1(values, CFG["life"])
    parent2 = life2(values, CFG["life"])
    parent3 = life3(values, CFG["life"])
    heir_values = values.copy()
    drift = rng.choice(n_sym, size=CFG["drift"], replace=False)
    perm = rng.permutation(CFG["drift"])
    heir_values[drift] = values[drift[perm]]
    probe1 = life1(heir_values, 2400, heir=True)
    assign1, val1 = probe1[:1800], probe1[1800:]
    probe2 = life2(heir_values, 900, heir=True)
    assign2, val2 = probe2[:600], probe2[600:]
    probe3 = life3(heir_values, 900, heir=True)
    assign3, val3 = probe3[:600], probe3[600:]

    art, nbytes, reached, edges, t2_seen, t3_seen = build(
        parent1, parent2, parent3, CFG)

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
        """Peldanos de abajo arriba con rollback, como deriva doble."""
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

    # una_pasada: metodo anterior exacto (offset una vez)
    up_offsets = art.offsets
    if val1_start < DETECT:
        cand_off = estimate_offsets(start_rows)
        if acc1_of(variant(rows=start_rows, offsets=cand_off), val1) \
                > val1_start:
            up_offsets = cand_off
    una_pasada, up_reworked, up_rollbacks, _, _ = finish(
        start_rows, up_offsets)

    # iterado_anterior: guarda estricta, reproduce offset iterado
    def strict_traj(init_rows, init_offsets):
        rows_t, offsets_t = init_rows, init_offsets
        val_cur = acc1_of(variant(rows=rows_t, offsets=offsets_t), val1)
        rounds_t, roll_t = 0, 0
        for _ in range(MAX_ROUNDS):
            if val_cur >= CEILING:
                break
            new_offsets = estimate_offsets(rows_t)
            new_rows = relabel_from(variant(offsets=new_offsets),
                                    assign1, rows_t)
            val_new = acc1_of(variant(rows=new_rows,
                                      offsets=new_offsets), val1)
            if val_new > val_cur:
                rows_t, offsets_t, val_cur = new_rows, new_offsets, val_new
                rounds_t += 1
            else:
                roll_t += 1
                break
        return rows_t, offsets_t, val_cur, rounds_t, roll_t, 0

    def patience_traj(init_rows, init_offsets):
        rows_t, offsets_t = init_rows, init_offsets
        val_cur = acc1_of(variant(rows=rows_t, offsets=offsets_t), val1)
        best_rows, best_offsets, best_val = rows_t, offsets_t, val_cur
        rounds_t, explor, stale = 0, 0, 0
        for _ in range(MAX_ROUNDS_PATIENCE):
            if best_val >= CEILING:
                break
            new_offsets = estimate_offsets(rows_t)
            new_rows = relabel_from(variant(offsets=new_offsets),
                                    assign1, rows_t)
            val_new = acc1_of(variant(rows=new_rows,
                                      offsets=new_offsets), val1)
            rounds_t += 1
            rows_t, offsets_t, val_cur = new_rows, new_offsets, val_new
            if val_new > best_val:
                best_rows, best_offsets, best_val = rows_t, offsets_t, val_new
                stale = 0
            else:
                explor += 1
                stale += 1
                if stale > PATIENCE:
                    break
        reverted = int(not (np.array_equal(rows_t, best_rows)
                            and np.array_equal(offsets_t, best_offsets)))
        return best_rows, best_offsets, best_val, rounds_t, reverted, explor

    def restart_init(r):
        if r == 0:
            return start_rows, art.offsets
        rot = art.offsets[[(z + r) % n_ctx for z in range(n_ctx)]]
        init_rows = relabel_from(variant(offsets=rot), assign1, start_rows)
        return init_rows, rot

    ia_rows, ia_offsets, ia_val, ia_rounds, ia_roll, _ = strict_traj(
        start_rows, art.offsets)
    iterado_anterior, ia_reworked, ia_rollbacks, _, _ = finish(
        ia_rows, ia_offsets)

    # paciencia_sola: r=0 con paciencia, sin reinicios
    ps_rows, ps_offsets, ps_val, ps_rounds, ps_rev, ps_explor = \
        patience_traj(start_rows, art.offsets)
    paciencia_sola, ps_reworked, _, _, _ = finish(ps_rows, ps_offsets)

    # reinicios_sola: 4 rotados con guarda estricta
    rs_cands = []
    for r in range(RESTARTS):
        ir, io = restart_init(r)
        rs_cands.append((r, strict_traj(ir, io)))
    rs_r, (rs_rows, rs_offsets, rs_val, rs_rounds, rs_roll, _) = max(
        rs_cands, key=lambda t: (t[1][2], -t[0]))
    reinicios_sola, rs_reworked, _, _, _ = finish(rs_rows, rs_offsets)

    # candidato: 4 reinicios rotados + paciencia 2
    cand_cands = []
    for r in range(RESTARTS):
        ir, io = restart_init(r)
        cand_cands.append((r, patience_traj(ir, io)))
    chosen_r, (rows, offsets, val1_cur, rondas, rollback_iter,
               explor_steps) = max(
        cand_cands, key=lambda t: (t[1][2], -t[0]))
    total_rounds = sum(t[1][3] for t in cand_cands)
    candidato, reworked, rollbacks, val2_before, val3_before = finish(
        rows, offsets)

    # sin_rollback: ablacion, 6 rondas fijas aceptadas siempre
    sr_rows, sr_offsets = start_rows, art.offsets
    for _ in range(MAX_ROUNDS):
        sr_offsets = estimate_offsets(sr_rows)
        sr_rows = relabel_from(variant(offsets=sr_offsets),
                               assign1, sr_rows)
    sin_rollback, sr_reworked, sr_rollbacks, _, _ = finish(
        sr_rows, sr_offsets)

    # barajado: offsets del candidato rotados un contexto
    barajado = variant(rows=rows,
                       offsets=offsets[[1, 2, 3, 0]],
                       table2=candidato.table2, fb2=candidato.fb2,
                       table3=candidato.table3, fb3=candidato.fb3)

    # todo: re-elaborar desde la vida escasa del heredero
    todo, todo_bytes, todo_reached, todo_edges, _, _ = build(
        assign1, assign2, assign3, CFG)

    # Retenido OOD bajo ley y nombres del heredero
    held1 = [(x, y, z) for (x, y) in held_pairs for z in range(n_ctx)]
    H1 = np.array(held1)
    truth1 = np.array([cls1(heir_values, *k, heir=True) for k in held1])
    rng_h = np.random.default_rng(30_000 + seed)

    def held_prompts(n_prompts):
        out, seen = [], set()
        pairs_all = [(x, y) for x in range(n_sym) for y in range(n_sym)]
        while len(out) < 2000:
            ps = []
            for _ in range(n_prompts):
                x, y = pairs_all[rng_h.integers(len(pairs_all))]
                ps.append((int(x), int(y), int(rng_h.integers(n_ctx))))
            if tuple(ps) in seen:
                continue
            seen.add(tuple(ps))
            out.append(ps)
        return out

    held2 = held_prompts(2)
    held3 = held_prompts(4)

    def truth2_of(ps):
        return int((cls1(heir_values, *ps[0], heir=True)
                    + 2 * cls1(heir_values, *ps[1], heir=True)) % N_VAL)

    def truth3_of(ps):
        return int((truth2_of(ps[:2]) + 2 * truth2_of(ps[2:])) % N_VAL)

    truth2 = np.array([truth2_of(ps) for ps in held2])
    truth3 = np.array([truth3_of(ps) for ps in held3])
    P2 = [np.array([ps[i] for ps in held2]) for i in range(2)]
    P3 = [np.array([ps[i] for ps in held3]) for i in range(4)]

    out = {}
    for name, a in {"candidato": candidato,
                    "iterado_anterior": iterado_anterior,
                    "paciencia_sola": paciencia_sola,
                    "reinicios_sola": reinicios_sola,
                    "una_pasada": una_pasada,
                    "sin_rollback": sin_rollback, "todo": todo,
                    "barajado": barajado}.items():
        acc1 = float((a.nivel1(H1[:, 0], H1[:, 1], H1[:, 2])
                      == truth1).mean())
        acc2 = float((a.nivel2(*P2) == truth2).mean())
        pred3 = a.nivel3(*P3)
        acc3 = float((pred3 == truth3).mean())
        energy, alive = 20, True
        for ok in pred3 == truth3:
            energy += 1 if ok else -3
            if energy <= 0:
                alive = False
                break
        out[name] = {"acc1": acc1, "acc2": acc2, "acc3": acc3,
                     "alive": alive}
    out["constante"] = {
        "acc1": float((np.full(len(H1), art.fb2) == truth1).mean()),
        "acc2": float((np.full(2000, art.fb2) == truth2).mean()),
        "acc3": float((np.full(2000, art.fb3) == truth3).mean()),
        "alive": False}
    out["_meta"] = {
        "bytes": nbytes, "bytes_todo": todo_bytes,
        "rollback_nombres": bool(rollback_names),
        "val1_inicio": val1_start, "val1_iterado": val1_cur,
        "rondas_aceptadas": rondas,
        "rollbacks_iteracion": rollback_iter,
        "reinicio_elegido": chosen_r,
        "rondas_totales_candidato": total_rounds,
        "pasos_exploratorios": explor_steps,
        "val1_paciencia_sola": ps_val,
        "val1_reinicios_sola": rs_val,
        "reinicio_sola_elegido": rs_r,
        "rondas_iterado_anterior": ia_rounds,
        "val2_antes": val2_before, "val3_antes": val3_before,
        "peldanos_reelaborados": len(reworked),
        "reelaboro_nivel2": int(2 in reworked),
        "reelaboro_nivel3": int(3 in reworked),
        "rollbacks_peldano": len(rollbacks),
        "una_pasada_peldanos": len(up_reworked),
        "sin_rollback_peldanos": len(sr_reworked),
        "iterado_anterior_peldanos": len(ia_reworked),
        "paciencia_sola_peldanos": len(ps_reworked),
        "reinicios_sola_peldanos": len(rs_reworked),
        "fase_alcanzados_frac": reached / n_sym,
        "todo_fase_alcanzados_frac": todo_reached / n_sym}
    if keep:
        out["_candidato"], out["_una_pasada"] = candidato, una_pasada
        out["_held2"], out["_held3"] = held2, held3
        out["_truth2_of"], out["_truth3_of"] = truth2_of, truth3_of
    return out


def aggregate(runs):
    names = ["candidato", "iterado_anterior", "paciencia_sola",
             "reinicios_sola", "una_pasada", "sin_rollback", "todo",
             "barajado", "constante"]
    agg = {}
    for n in names:
        agg[n] = {f"acc{k}_mean": float(np.mean([r[n][f"acc{k}"]
                                                 for r in runs]))
                  for k in (1, 2, 3)}
        agg[n]["acc3_min"] = float(np.min([r[n]["acc3"] for r in runs]))
        agg[n]["survival_pct"] = 100.0 * float(
            np.mean([r[n]["alive"] for r in runs]))
    meta = {k: float(np.mean([r["_meta"][k] for r in runs]))
            for k in runs[0]["_meta"]}
    return agg, meta


def gate_of(arms, rechazo):
    P = arms["principal_offset_0336"]
    S = arms["secundario_offset_2514"]
    pc, sc = P["agg"]["candidato"], S["agg"]["candidato"]
    return {
        "1_principal>=90/90/92_min>=50_sup>=90":
            pc["acc3_mean"] >= 0.90 and pc["acc2_mean"] >= 0.90
            and pc["acc1_mean"] >= 0.92 and pc["acc3_min"] >= 0.50
            and pc["survival_pct"] >= 90,
        "2_secundario>=85/85/88_min>=50_sup>=90":
            sc["acc3_mean"] >= 0.85 and sc["acc2_mean"] >= 0.85
            and sc["acc1_mean"] >= 0.88 and sc["acc3_min"] >= 0.50
            and sc["survival_pct"] >= 90,
        "3_paga_y_especifico":
            sc["acc3_mean"] >= S["agg"]["iterado_anterior"]["acc3_mean"] + 0.05
            and pc["acc3_mean"] >= P["agg"]["iterado_anterior"]["acc3_mean"] - 0.02
            and all(arms[a]["agg"]["candidato"]["acc3_mean"]
                    >= arms[a]["agg"][b]["acc3_mean"] - 0.02
                    for a in arms for b in ("paciencia_sola", "reinicios_sola"))
            and all(arms[a]["agg"]["barajado"]["acc3_mean"] <= 0.25
                    for a in arms)
            and all(arms[a]["agg"]["candidato"]["acc3_mean"]
                    >= arms[a]["agg"]["todo"]["acc3_mean"] - 0.05
                    for a in arms)
            and all(arms[a]["meta"]["peldanos_reelaborados"] <= 1.0
                    for a in arms),
        "4_bytes_constante_rechazo":
            all(arms[a]["meta"]["bytes"] <= 1536 for a in arms)
            and all(arms[a]["agg"]["constante"]["acc3_mean"] <= 0.25
                    for a in arms)
            and rechazo == 1.0}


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
    runs2 = [run_seed(s, ARMS["principal_offset_0336"])
             for s in range(SEEDS)]
    agg2, meta2 = aggregate(runs2)
    det_ok = agg2 == results["arms"]["principal_offset_0336"]["agg"] \
        and meta2 == results["arms"]["principal_offset_0336"]["meta"]
    results["determinismo_principal_ok"] = bool(det_ok)

    cand, una = keep_run["_candidato"], keep_run["_una_pasada"]
    transcript = []
    for ps in keep_run["_held2"][:2]:
        p = (f"((s{ps[0][0]},s{ps[0][1]},z={ps[0][2]}),"
             f"(s{ps[1][0]},s{ps[1][1]},z={ps[1][2]})) -> ?")
        transcript.append({"tipo": "nivel2 OOD offset nuevo",
                           "prompt": p, "respuesta": cand.ask(p),
                           "respuesta_una_pasada": una.ask(p),
                           "verdad": f"clase {keep_run['_truth2_of'](ps)}"})
    for ps in keep_run["_held3"][:3]:
        inner = ",".join(
            f"((s{ps[i][0]},s{ps[i][1]},z={ps[i][2]}),"
            f"(s{ps[i + 1][0]},s{ps[i + 1][1]},z={ps[i + 1][2]}))"
            for i in (0, 2))
        p = f"({inner}) -> ?"
        transcript.append({"tipo": "nivel3 OOD offset nuevo",
                           "prompt": p, "respuesta": cand.ask(p),
                           "respuesta_una_pasada": una.ask(p),
                           "verdad": f"clase {keep_run['_truth3_of'](ps)}"})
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
    gate = {k: bool(v) for k, v in
            gate_of(results["arms"], rechazo).items()}
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if all(results["arms"][a]["agg"]["candidato"]["acc3_mean"] >= 0.70
                         and results["arms"][a]["agg"]["barajado"]["acc3_mean"] <= 0.25
                         for a in ARMS) and rechazo == 1.0 else "NEGATIVO")
    results["gate"] = gate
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
