"""Correccion 2: ley con interaccion fuera de la familia lineal.
y = (xa + 2*xb + 3*xa*xb + z) mod 13. Familia lineal d=0 contra
ampliada busca d en 0..12. Ajuste por componente probando raiz."""
import json, os, random
from collections import defaultdict, deque
M = 13; D_TRUE = 3
here = os.path.dirname(os.path.abspath(__file__))


def fit(S, exps, d):
    adj = defaultdict(list)
    for a, b, z, y in exps:
        adj[a].append((b, z, y, True))
        adj[b].append((a, z, y, False))
    assign = [None]*S; seen = [False]*S
    for s in range(S):
        if seen[s]:
            continue
        # componente
        comp = []; dq = deque([s]); seen[s] = True
        while dq:
            u = dq.popleft(); comp.append(u)
            for v, *_ in adj[u]:
                if not seen[v]:
                    seen[v] = True; dq.append(v)
        best = None
        for root in range(M):
            val = {s: root}; dq = deque([s]); bad = 0
            while dq:
                u = dq.popleft()
                for v, z, y, u_is_a in adj[u]:
                    r = (y - z) % M
                    if u_is_a:  # xa=val[u], solve xb: xb*(2+d*xa)=r-xa
                        den = (2 + d*val[u]) % M; rhs = (r - val[u]) % M
                    else:       # xb=val[u], solve xa: xa*(1+d*xb)=r-2*xb
                        den = (1 + d*val[u]) % M; rhs = (r - 2*val[u]) % M
                    if den == 0:
                        if rhs != 0:
                            bad += 1
                        continue
                    xv = rhs * pow(den, -1, M) % M
                    if v in val:
                        if val[v] != xv:
                            bad += 1
                    else:
                        val[v] = xv; dq.append(v)
            score = (len(val), -bad)
            if best is None or score > best[0]:
                best = (score, val)
        for k, v in best[1].items():
            assign[k] = v
    return assign


def accuracy(assign, tests, d):
    ok = 0
    for a, b, z, y in tests:
        if assign[a] is None or assign[b] is None:
            p = 0
        else:
            p = (assign[a] + 2*assign[b] + d*assign[a]*assign[b] + z) % M
        ok += (p == y)
    return 100.0*ok/len(tests)


def main():
    S, life = 96, 3.12
    lin, amp, hits, const = [], [], 0, []
    for seed in range(10):
        rng = random.Random(7000+seed)
        codes = [rng.randrange(M) for _ in range(S)]
        def sample(k):
            out = []
            for _ in range(k):
                a, b, z = rng.randrange(S), rng.randrange(S), rng.randrange(2)
                y = (codes[a] + 2*codes[b] + D_TRUE*codes[a]*codes[b] + z) % M
                out.append((a, b, z, y))
            return out
        exps, valid, tests = sample(round(life*S)), sample(200), sample(2000)
        lin.append(accuracy(fit(S, exps, 0), tests, 0))
        best_d, best_s, best_m = None, -1, None
        for d in range(13):
            m = fit(S, exps, d)
            sc = accuracy(m, valid, d)
            if sc > best_s:
                best_d, best_s, best_m = d, sc, m
        hits += (best_d == D_TRUE)
        amp.append(accuracy(best_m, tests, best_d))
        const.append(100.0*sum(1 for *_, y in tests if y == 0)/len(tests))
    res = {
        "S": S, "vida_por_simbolo": life, "experiencias": round(life*S),
        "familia_lineal_retenido_ood": round(sum(lin)/10, 2),
        "familia_ampliada_retenido_ood": round(sum(amp)/10, 2),
        "d_verdadero_pct_semillas": hits*10,
        "constante": round(sum(const)/10, 2),
        "coste_busqueda_lineal": 200, "coste_busqueda_ampliada": 13*200,
    }
    gate = {
        "1_lineal<=60": res["familia_lineal_retenido_ood"] <= 60,
        "2_ampliada_d>=80_y_ood>=90": hits*10 >= 80 and res["familia_ampliada_retenido_ood"] >= 90,
        "3_coste>=10x": res["coste_busqueda_ampliada"] >= 10*res["coste_busqueda_lineal"],
    }
    res["puerta"] = gate
    res["veredicto"] = "POSITIVO" if all(gate.values()) else "PARCIAL" if gate["2_ampliada_d>=80_y_ood>=90"] else "NEGATIVO"
    print(json.dumps(res, indent=2))
    with open(os.path.join(here, "results-correccion2.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
