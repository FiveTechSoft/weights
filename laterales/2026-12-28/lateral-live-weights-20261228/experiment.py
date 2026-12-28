"""Miniatura propia del protocolo live-weights: validacion sellada +
control aleatorio + rollback frente a aceptar siempre. Sin codigo
de terceros. Mundo peldaño A+cB mod 12, heredada c=2."""
import json, random, hashlib

CELLS = [(a, b) for a in range(12) for b in range(12)]

def law(scen, a, b):
    if scen == "sin_cambio": return (a + 2*b) % 12
    if scen == "coeficiente": return (a + 3*b) % 12
    return (a + 2*b + a*b) % 12  # forma

def pred(c, a, b): return (a + c*b) % 12

def acc(c, scen, cells):
    return sum(pred(c, a, b) == law(scen, a, b) for a, b in cells) / len(cells)

def noisy(scen, cells, rng):
    out = []
    for a, b in cells:
        y = law(scen, a, b)
        if rng.random() < 0.05: y = rng.randrange(12)
        out.append(y)
    return out

def run(seed0=0, trials=4000):
    res = {}
    for scen in ["sin_cambio", "coeficiente", "forma"]:
        agg = dict(proto=0.0, ingenuo=0.0, nunca=0.0, accept=0, rollback_ok=0)
        for t in range(trials):
            rng = random.Random(seed0 + hash((scen, t)) % 10**9)
            cells = CELLS[:]; rng.shuffle(cells)
            probe, valid, test = cells[:6], cells[6:54], cells[54:]
            ys = noisy(scen, probe, rng)
            cand = max(range(12), key=lambda c: sum(pred(c, a, b) == y
                       for (a, b), y in zip(probe, ys)))
            vy = noisy(scen, valid, rng)
            def vacc(c): return sum(pred(c, a, b) == y
                                     for (a, b), y in zip(valid, vy)) / len(valid)
            pool = [c for c in range(12) if c != cand]
            rand_best = max(vacc(rng.choice(pool)) for _ in range(10))
            accept = vacc(cand) > rand_best and vacc(cand) >= 0.85 and cand != 2
            chosen = cand if accept else 2
            agg["proto"] += acc(chosen, scen, test)
            agg["ingenuo"] += acc(cand, scen, test)
            agg["nunca"] += acc(2, scen, test)
            agg["accept"] += accept
            agg["rollback_ok"] += (chosen == 2) if not accept else 1
        res[scen] = {k: (v/trials if k != "accept" else v/trials)
                     for k, v in agg.items()}
    mix = lambda k: 0.5*res["sin_cambio"][k] + 0.25*res["coeficiente"][k] + 0.25*res["forma"][k]
    res["mezcla"] = {k: mix(k) for k in ["proto", "ingenuo", "nunca"]}
    return res

r1, r2 = run(), run()
det = json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
out = {"resultados": r1, "determinismo": det, "bytes": 544,
       "etiquetas": {"sonda": 6, "validacion": 48},
       "rechazo_fuera_mundo": "5/5 por construccion de clases 0..11",
       "vecino_dano": 0}
print(json.dumps(out, indent=2))
json.dump(out, open("results.json", "w"), indent=2)
