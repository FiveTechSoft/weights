"""Lateral Falcon: escritura alineada phi(k_{t-1})->v_t vs mismo paso
phi(k_t)->v_t en matriz de pesos rapidos fija. Reimplementacion propia
de la idea; sin codigo de terceros. Puerta en PLAN.md, validada con
MCP antes de medir."""
import json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NS, NZ, HARM = 48, 4, 6
DV, DK = 2 * HARM, NZ * 2 * HARM
ETA, LAM = 0.3, 0.0005
BYTES = DV * DK  # int8


def codes(perm):
    """v(s): armonicos 1..6 del angulo de posicion, normalizado."""
    ang = 2 * np.pi * perm / NS
    cols = []
    for f in range(1, HARM + 1):
        cols += [np.cos(f * ang), np.sin(f * ang)]
    V = np.stack(cols, axis=1)
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def phi(V, s, z, coord_perm=None):
    k = np.zeros(DK)
    k[z * DV:(z + 1) * DV] = V[s]
    if coord_perm is not None:
        k = k[coord_perm]
    return k


def predict(W, V, s, z, coord_perm=None):
    if not (0 <= s < NS and 0 <= z < NZ):
        return -1  # rechazo fuera de mundo
    out = W @ phi(V, s, z, coord_perm)
    return int(np.argmax(V @ out))


def successor(inv_perm, perm, s, z, steps):
    return int(inv_perm[(perm[s] + steps[z]) % NS])


def probe(W, V, inv_perm, perm, symbols, contexts, steps, coord_perm=None):
    Wq = np.round(np.clip(W * 32, -127, 127)) / 32  # int8 escala 1/32
    ok = tot = 0
    for s in symbols:
        for z in contexts:
            tot += 1
            ok += predict(Wq, V, s, z, coord_perm) == successor(
                inv_perm, perm, s, z, steps)
    return 100.0 * ok / tot


def run_arm(rng, V, inv_perm, perm, train, held, arm, read_perm=None):
    W = np.zeros((DV, DK))
    steps = [2, 3, 4, 5]
    table = {}
    succ_count = np.zeros(NS, dtype=int)

    def life(n, steps, count_pain=False):
        errors = 0
        blocks = []
        block_ok = block_n = 0
        for _ in range(n):
            s = int(train[rng.integers(len(train))])
            z = int(rng.integers(NZ))
            nxt = successor(inv_perm, perm, s, z, steps)
            if count_pain:
                hit = predict(W, V, s, z, read_perm) == nxt
                errors += 0 if hit else 1
                block_ok += hit
                block_n += 1
                if block_n == 500:
                    blocks.append(100.0 * block_ok / block_n)
                    block_ok = block_n = 0
            table[(s, z)] = nxt
            succ_count[nxt] += 1
            k = phi(V, s, z)
            v = V[nxt] if arm == "falcon" else V[s]
            W[:] = (1 - LAM) * W + ETA * np.outer(v - W @ k, k)
        return errors, blocks

    life(6000, steps)
    res = {
        "ood_a": probe(W, V, inv_perm, perm, held, range(NZ), steps, read_perm),
        "ret_a": probe(W, V, inv_perm, perm, train, range(NZ), steps, read_perm),
    }
    steps_b = [2, 3, 4, 9]
    life(6000, steps_b)
    res["ret_b"] = probe(W, V, inv_perm, perm, train, range(3), steps_b, read_perm)
    res["adapt_b_train"] = probe(W, V, inv_perm, perm, train, [3], steps_b, read_perm)
    res["adapt_b_held"] = probe(W, V, inv_perm, perm, held, [3], steps_b, read_perm)
    res["adapt_b"] = 0.5 * (res["adapt_b_train"] + res["adapt_b_held"])
    errors = 0
    blocks = []
    steps_c = list(steps_b)
    for chunk in range(4):
        steps_c = [(x + 1) % NS for x in steps_c]
        e, b = life(5000, steps_c, count_pain=True)
        errors += e
        blocks += b
    res["dolores_c"] = 100.0 * errors / 20000
    res["supervivencia_c"] = 100.0 * float(np.mean([b >= 75 for b in blocks]))
    res["sonda_final_c"] = probe(W, V, inv_perm, perm, held, range(NZ),
                                  steps_c, read_perm)
    res["tabla_ood_a"] = None  # se rellena fuera con la vida falcon
    res["_table"] = table
    res["_succ_count"] = succ_count
    return res


def main():
    t0 = time.time()
    per_seed = []
    for seed in range(10):
        rng0 = np.random.default_rng(1000 + seed)
        perm = rng0.permutation(NS)          # posicion de cada simbolo
        inv_perm = np.empty(NS, dtype=int)
        inv_perm[perm] = np.arange(NS)
        order = rng0.permutation(NS)
        train, held = order[:36], order[36:]
        V = codes(perm)
        coord_perm = rng0.permutation(DK)
        arms = {}
        for arm, cp in [("falcon", None), ("mismo_paso", None),
                        ("revuelto", coord_perm)]:
            rng = np.random.default_rng(5000 + seed)  # misma vida
            arms[arm] = run_arm(rng, V, inv_perm, perm, train, held,
                                "falcon" if arm != "mismo_paso" else "mismo",
                                cp)
        # constante y tabla desde la vida falcon fase A aprox: conteos
        # acumulados de todo el recorrido (declarado en informe).
        const = int(np.argmax(arms["falcon"]["_succ_count"]))
        steps = [2, 3, 4, 5]
        const_ood = 100.0 * np.mean([
            const == successor(inv_perm, perm, int(s), z, steps)
            for s in held for z in range(NZ)])
        table = arms["falcon"]["_table"]
        tabla_ood = 100.0 * np.mean([
            table.get((int(s), z), const) ==
            successor(inv_perm, perm, int(s), z, steps)
            for s in held for z in range(NZ)])
        rejection = 100.0 * np.mean([
            predict(np.zeros((DV, DK)), V, s, z) == -1
            for s, z in [(-1, 0), (48, 0), (0, -1), (0, 4), (99, 99)]])
        for a in arms.values():
            a.pop("_table"); a.pop("_succ_count"); a.pop("tabla_ood_a")
        per_seed.append({"seed": seed, "arms": arms,
                         "constante_ood": float(const_ood),
                         "tabla_ood": float(tabla_ood),
                         "tabla_bytes": 36 * NZ * 2,
                         "rechazo": float(rejection)})
    keys = ["ood_a", "ret_a", "ret_b", "adapt_b", "adapt_b_train",
            "adapt_b_held", "dolores_c", "supervivencia_c", "sonda_final_c"]
    mean = {arm: {k: float(np.mean([p["arms"][arm][k] for p in per_seed]))
                  for k in keys}
            for arm in ["falcon", "mismo_paso", "revuelto"]}
    f, m, r = mean["falcon"], mean["mismo_paso"], mean["revuelto"]
    const_ood = float(np.mean([p["constante_ood"] for p in per_seed]))
    tabla_ood = float(np.mean([p["tabla_ood"] for p in per_seed]))
    rechazo = float(np.mean([p["rechazo"] for p in per_seed]))
    I = (f["ood_a"] - r["ood_a"]) / BYTES * 1000
    gate = {
        "1_ood": bool(f["ood_a"] >= 90 and f["ood_a"] >= m["ood_a"] + 30),
        "2_retencion_adaptacion": bool(f["ret_b"] >= 90 and f["adapt_b"] >= 85),
        "3_dolores_supervivencia": bool(
            f["dolores_c"] <= 10 and f["supervivencia_c"] >= 90
            and f["supervivencia_c"] >= m["supervivencia_c"]),
        "4_controles_I": bool(r["ood_a"] <= 65 and const_ood <= 65 and I > 0),
        "5_rechazo": bool(rechazo >= 95),
    }
    verdict = ("POSITIVO" if all(gate.values())
               else "PARCIAL" if gate["1_ood"] else "NEGATIVO")
    out = {"bytes_que_viajan": BYTES, "medias": mean,
           "constante_ood": const_ood, "tabla_ood": tabla_ood,
           "tabla_bytes": 36 * NZ * 2, "rechazo": rechazo, "I": I,
           "puerta": gate, "veredicto": verdict, "per_seed": per_seed,
           "cpu_seconds": time.time() - t0}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in
                      ["bytes_que_viajan", "medias", "constante_ood",
                       "tabla_ood", "rechazo", "I", "puerta", "veredicto",
                       "cpu_seconds"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
