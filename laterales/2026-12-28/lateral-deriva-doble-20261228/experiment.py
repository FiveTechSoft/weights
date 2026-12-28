"""Deriva doble: dos peldanos a la vez y offset de contexto.
96 simbolos / 4 contextos / nivel 3, tres puertas + vectores
offset; heredero con deriva de nombres 32 MAS principal
coeficientes nivel 2 y 3: 2->3 a la vez, secundario offset
delta=[0,3,3,6]. Candidato: detectar de abajo arriba
(offset, nivel 2, nivel 3) con sonda escasa, re-elaborar
solo lo que deja de validar (<85%), congelar resto, rollback
si no mejora. Comparadores nada/todo/barajado/constante.
Puerta PLAN.md validada MCP 17/17. Fuera de cadena, ronda
187 intacta, sin commit/push. Reutiliza modelo mayor."""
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
    "principal_deriva_doble": dict(coef2=3, coef3=3,
                                   delta=[0, 0, 0, 0]),
    "secundario_deriva_offset": dict(coef2=2, coef3=2,
                                     delta=[0, 3, 3, 6]),
}
DETECT = 0.85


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

    def life2(vals, coef2, n, heir=False):
        out = []
        for _ in range(n):
            p, q = rand_prompt(), rand_prompt()
            out.append((p, q, noisy(int((cls1(vals, *p, heir=heir)
                                         + coef2 * cls1(vals, *q, heir=heir)) % N_VAL))))
        return out

    def life3(vals, coef2, coef3, n, heir=False):
        out = []
        for _ in range(n):
            ps = [rand_prompt() for _ in range(4)]
            a = (cls1(vals, *ps[0], heir=heir) + coef2 * cls1(vals, *ps[1], heir=heir)) % N_VAL
            b = (cls1(vals, *ps[2], heir=heir) + coef2 * cls1(vals, *ps[3], heir=heir)) % N_VAL
            out.append((*ps, noisy(int((a + coef3 * b) % N_VAL))))
        return out

    parent1 = life1(values, CFG["life"])
    parent2 = life2(values, 2, CFG["life"])
    parent3 = life3(values, 2, 2, CFG["life"])
    heir_values = values.copy()
    drift = rng.choice(n_sym, size=CFG["drift"], replace=False)
    perm = rng.permutation(CFG["drift"])
    heir_values[drift] = values[drift[perm]]
    probe1 = life1(heir_values, 2400, heir=True)
    assign1, val1 = probe1[:1800], probe1[1800:]
    probe2 = life2(heir_values, law["coef2"], 900, heir=True)
    assign2, val2 = probe2[:600], probe2[600:]
    probe3 = life3(heir_values, law["coef2"], law["coef3"], 900, heir=True)
    assign3, val3 = probe3[:600], probe3[600:]

    art, nbytes, reached, edges, t2_seen, t3_seen = build(
        parent1, parent2, parent3, CFG)

    def variant(E=None, rows=None, table2=None, table3=None,
                fb2=None, fb3=None, offsets=None):
        return Artifact(art.E if E is None else E, art.proto,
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

    # 1. Nombres: re-etiquetar + rollback (metodo de hoy)
    rows = relabel_rows(art, assign1)
    rollback_names = acc1_of(variant(rows=rows), val1) \
        <= acc1_of(variant(), val1)
    heir_rows = np.arange(n_sym) if rollback_names else rows
    nada = variant(rows=heir_rows)

    # 2-4. Candidato: detectar de abajo arriba (offset, nivel2,
    # nivel3), re-elaborar solo lo que deja de validar, rollback
    table2, fb2 = art.table2, art.fb2
    table3, fb3 = art.table3, art.fb3
    offsets = art.offsets
    reworked, rollbacks = [], []
    val1_before = acc1_of(nada, val1)
    if val1_before < DETECT:
        Er = unit_rows(art.E[heir_rows])
        u = Er[:, 0] + 1j * Er[:, 1]
        off_raw = []
        for z in range(n_ctx):
            sel = [(x, y, c) for x, y, zz, c in assign1 if zz == z]
            phis = np.array([u[x] * u[y] ** (1 + z) for x, y, c in sel])
            cs = np.array([c for x, y, c in sel])
            m = np.mean(phis * np.exp(-1j * cs * STEP))
            off_raw.append([m.real, m.imag])
        new_offsets, _ = quantize(np.array(off_raw))
        cand_off = variant(rows=heir_rows, offsets=new_offsets)
        if acc1_of(cand_off, val1) > val1_before:
            offsets = new_offsets
            reworked.append(1)
        else:
            rollbacks.append(1)
    base = variant(rows=heir_rows, offsets=offsets)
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
        cand2 = variant(rows=heir_rows, offsets=offsets, table2=new_t2, fb2=new_fb2)
        if acc2_of(cand2, val2) > val2_before:
            table2, fb2 = new_t2, new_fb2
            reworked.append(2)
        else:
            rollbacks.append(2)
    mid = variant(rows=heir_rows, offsets=offsets, table2=table2, fb2=fb2)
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
        cand3 = variant(rows=heir_rows, offsets=offsets,
                        table2=table2, fb2=fb2,
                        table3=new_t3, fb3=new_fb3)
        if acc3_of(cand3, val3) > val3_before:
            table3, fb3 = new_t3, new_fb3
            reworked.append(3)
        else:
            rollbacks.append(3)
    candidato = variant(rows=heir_rows, offsets=offsets,
                        table2=table2, fb2=fb2,
                        table3=table3, fb3=fb3)

    # Barajado: entradas de la tabla re-elaborada permutadas
    shuf_rng = np.random.default_rng(60_000 + seed)
    if 2 in reworked:
        keys = [(a, b) for a in range(N_VAL) for b in range(N_VAL)]
        vals = [table2.get(k, fb2) for k in keys]
        shuf_t2 = dict(zip(keys, shuf_rng.permutation(vals)))
        barajado = variant(rows=heir_rows, offsets=offsets,
                           table2=shuf_t2, fb2=fb2,
                           table3=table3, fb3=fb3)
    elif 3 in reworked:
        keys = [(a, b) for a in range(N_VAL) for b in range(N_VAL)]
        vals = [table3.get(k, fb3) for k in keys]
        shuf_t3 = dict(zip(keys, shuf_rng.permutation(vals)))
        barajado = variant(rows=heir_rows, offsets=offsets,
                           table2=table2, fb2=fb2,
                           table3=shuf_t3, fb3=fb3)
    elif 1 in reworked:
        shuf_off = offsets[shuf_rng.permutation(n_ctx)]
        barajado = variant(rows=heir_rows, offsets=shuf_off,
                           table2=table2, fb2=fb2,
                           table3=table3, fb3=fb3)
    else:
        barajado = candidato

    # Todo: re-elaborar desde la vida escasa del heredero
    todo_art, todo_bytes, todo_reached, todo_edges, _, _ = build(
        assign1, assign2, assign3, CFG)
    todo = todo_art  # filas identidad: E ya en espacio del heredero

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
                    + law["coef2"] * cls1(heir_values, *ps[1], heir=True)) % N_VAL)

    def truth3_of(ps):
        return int((truth2_of(ps[:2])
                    + law["coef3"] * truth2_of(ps[2:])) % N_VAL)

    truth2 = np.array([truth2_of(ps) for ps in held2])
    truth3 = np.array([truth3_of(ps) for ps in held3])
    P2 = [np.array([ps[i] for ps in held2]) for i in range(2)]
    P3 = [np.array([ps[i] for ps in held3]) for i in range(4)]

    out = {}
    for name, a in {"candidato": candidato, "nada": nada,
                    "todo": todo, "barajado": barajado}.items():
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
        "val1_antes": val1_before, "val2_antes": val2_before,
        "val3_antes": val3_before,
        "peldanos_reelaborados": len(reworked),
        "reelaboro_offset": int(1 in reworked),
        "reelaboro_nivel2": int(2 in reworked),
        "reelaboro_nivel3": int(3 in reworked),
        "rollbacks_peldano": len(rollbacks),
        "tabla2_celdas_reelaborada": len(table2),
        "tabla3_celdas_reelaborada": len(table3),
        "fase_alcanzados_frac": reached / n_sym,
        "todo_fase_alcanzados_frac": todo_reached / n_sym,
        "todo_fase_aristas": todo_edges}
    if keep:
        out["_candidato"], out["_nada"] = candidato, nada
        out["_held2"], out["_held3"] = held2, held3
        out["_truth2_of"], out["_truth3_of"] = truth2_of, truth3_of
    return out


def aggregate(runs):
    names = ["candidato", "nada", "todo", "barajado", "constante"]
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


def gate_of(agg, meta, rechazo):
    cand = agg["candidato"]
    return {
        "1_nivel3>=85_nivel2>=85_nivel1>=90":
            cand["acc3_mean"] >= 0.85 and cand["acc2_mean"] >= 0.85
            and cand["acc1_mean"] >= 0.90,
        "2_candidato>=nada+20_dolores<=15_supervivencia>=90":
            cand["acc3_mean"] >= agg["nada"]["acc3_mean"] + 0.20
            and 100 * (1 - cand["acc3_mean"]) <= 15
            and cand["survival_pct"] >= 90,
        "3_solo_peldanos_que_fallan":
            agg["barajado"]["acc3_mean"] <= 0.25
            and cand["acc3_mean"] >= agg["todo"]["acc3_mean"] - 0.05
            and meta["peldanos_reelaborados"] <= 2.5
            and meta["reelaboro_nivel2"] >= 0.90
            and meta["reelaboro_nivel3"] >= 0.90,
        "4_bytes_constante_rechazo":
            meta["bytes"] <= 1536
            and agg["constante"]["acc3_mean"] <= 0.25 and rechazo == 1.0}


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
    runs2 = [run_seed(s, ARMS["principal_deriva_doble"])
             for s in range(SEEDS)]
    agg2, meta2 = aggregate(runs2)
    det_ok = agg2 == results["arms"]["principal_deriva_doble"]["agg"] \
        and meta2 == results["arms"]["principal_deriva_doble"]["meta"]
    results["determinismo_principal_ok"] = bool(det_ok)

    cand, nada = keep_run["_candidato"], keep_run["_nada"]
    transcript = []
    for ps in keep_run["_held2"][:2]:
        p = (f"((s{ps[0][0]},s{ps[0][1]},z={ps[0][2]}),"
             f"(s{ps[1][0]},s{ps[1][1]},z={ps[1][2]})) -> ?")
        transcript.append({"tipo": "nivel2 OOD ley nueva",
                           "prompt": p, "respuesta": cand.ask(p),
                           "respuesta_nada": nada.ask(p),
                           "verdad": f"clase {keep_run['_truth2_of'](ps)}"})
    for ps in keep_run["_held3"][:3]:
        inner = ",".join(
            f"((s{ps[i][0]},s{ps[i][1]},z={ps[i][2]}),"
            f"(s{ps[i + 1][0]},s{ps[i + 1][1]},z={ps[i + 1][2]}))"
            for i in (0, 2))
        p = f"({inner}) -> ?"
        transcript.append({"tipo": "nivel3 OOD ley nueva",
                           "prompt": p, "respuesta": cand.ask(p),
                           "respuesta_nada": nada.ask(p),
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
    for arm_name in ARMS:
        a = results["arms"][arm_name]
        a["gate"] = {k: bool(v) for k, v in
                     gate_of(a["agg"], a["meta"], rechazo).items()}
    main_agg = results["arms"]["principal_deriva_doble"]["agg"]
    gate = results["arms"]["principal_deriva_doble"]["gate"]
    cand3 = main_agg["candidato"]["acc3_mean"]
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if cand3 >= 0.70 and rechazo == 1.0
        and main_agg["barajado"]["acc3_mean"] <= 0.25 else "NEGATIVO")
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
