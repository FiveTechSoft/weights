"""Hacia el tamano de C: escalar mundo/vocabulario/gramatica/semantica.

Ley: clase = (codigo[a] + 2*codigo[b] + contexto) mod 13.
Aprendiz forma dada descubre codigos por propagacion de ecuaciones
(x = p*raiz + q mod 13 por componente; ciclos fijan la raiz).
Forma descubierta: busca (coef_a, coef_b) en 1..12 x 1..12.
"""
import json, os, random
from collections import defaultdict, deque

M = 13
TRUE = (1, 2)
here = os.path.dirname(os.path.abspath(__file__))


def gen(rng, S, n, coef=TRUE):
    codes = [rng.randrange(M) for _ in range(S)]
    def sample(k):
        out = []
        for _ in range(k):
            a, b, z = rng.randrange(S), rng.randrange(S), rng.randrange(2)
            y = (coef[0]*codes[a] + coef[1]*codes[b] + z) % M
            out.append((a, b, z, y))
        return out
    return codes, sample


def fit(S, exps, coef):
    """Devuelve (comp, p, q, root_value_or_None) por simbolo."""
    adj = defaultdict(list)
    for a, b, z, y in exps:
        # coef0*xa + coef1*xb = y-z ; despejar cada uno
        inv0 = pow(coef[0], -1, M); inv1 = pow(coef[1], -1, M)
        # arista u->v expresa xv desde xu (correccion: antes al reves)
        adj[a].append((b, (-coef[0]*inv1) % M, ((y-z)*inv1) % M))
        adj[b].append((a, (-coef[1]*inv0) % M, ((y-z)*inv0) % M))
    comp = [-1]*S; P = [0]*S; Q = [0]*S; rootval = {}
    cid = 0
    for s in range(S):
        if comp[s] >= 0:
            continue
        comp[s] = cid; P[s] = 1; Q[s] = 0
        dq = deque([s]); members = [s]; constraints = []
        while dq:
            u = dq.popleft()
            for v, alpha, beta in adj[u]:
                # xv = alpha*xu + beta = alpha*(P[u]*r+Q[u])+beta
                pv, qv = alpha*P[u] % M, (alpha*Q[u]+beta) % M
                if comp[v] < 0:
                    comp[v] = cid; P[v] = pv; Q[v] = qv
                    dq.append(v); members.append(v)
                elif comp[v] == cid:
                    constraints.append((pv, qv, P[v], Q[v]))
        val = None
        for pv, qv, p2, q2 in constraints:
            d = (pv - p2) % M
            if d:
                val = ((q2 - qv) * pow(d, -1, M)) % M
                break
        rootval[cid] = val
        cid += 1
    return comp, P, Q, rootval


def predict(model, a, b, z, coef=TRUE):
    comp, P, Q, rootval = model
    # coef0*xa + coef1*xb + z ; xa = P[a]*ra+Q[a]
    terms = []
    base = (coef[0]*Q[a] + coef[1]*Q[b] + z) % M
    for s, c in ((a, coef[0]), (b, coef[1])):
        v = rootval[comp[s]]
        if v is not None:
            base = (base + c*P[s]*v) % M
        else:
            terms.append((comp[s], c*P[s] % M))
    if not terms:
        return base
    if len(terms) == 2 and terms[0][0] == terms[1][0] and (terms[0][1]+terms[1][1]) % M == 0:
        return base
    return None  # indeterminado


def accuracy(model, tests, coef=TRUE):
    ok = 0
    for a, b, z, y in tests:
        p = predict(model, a, b, z, coef)
        if p is not None and p == y:
            ok += 1
        elif p is None and y == 0:
            ok += 1  # adivinanza constante 0
    return 100.0*ok/len(tests)


def main():
    results = {"escalas": {}, "forma_descubierta": {}}
    for S in (24, 96, 384, 1536):
        for life in (0.78, 1.56, 3.12, 6.25):
            accs, revs, consts = [], [], []
            for seed in range(10):
                rng = random.Random(1000*seed + S)
                codes, sample = gen(rng, S, 0)
                exps = sample(round(life*S))
                tests = sample(2000)
                model = fit(S, exps, TRUE)
                accs.append(accuracy(model, tests))
                # revuelto: permutar codigos aprendidos = predecir con
                # modelo de otro mundo (codigos permutados)
                rng2 = random.Random(999+seed)
                perm = list(range(S)); rng2.shuffle(perm)
                rev_tests = [(perm[a], perm[b], z, y) for a, b, z, y in tests]
                revs.append(accuracy(model, rev_tests))
                consts.append(100.0*sum(1 for *_, y in tests if y == 0)/len(tests))
            artefact = 6 + (S*4+7)//8
            reach = S*S*2
            acc = sum(accs)/len(accs); rev = sum(revs)/len(revs)
            results["escalas"][f"S{S}_vida{life}"] = {
                "S": S, "vida_por_simbolo": life,
                "experiencias": round(life*S),
                "retenido_ood": round(acc, 2),
                "control_revuelto": round(rev, 2),
                "constante": round(sum(consts)/len(consts), 2),
                "bytes_artefacto": artefact,
                "alcance_nivel1": reach,
                "alcance_por_byte": round(reach/artefact, 1),
                "I": round((acc-rev)/artefact*1000, 1),
            }
            print(S, life, results["escalas"][f"S{S}_vida{life}"])
    # Forma descubierta en S=96
    for life in (0.78, 1.56, 3.12, 6.25):
        true_hits, accs = 0, []
        for seed in range(10):
            rng = random.Random(5000+seed)
            S = 96
            codes, sample = gen(rng, S, 0)
            exps = sample(round(life*S))
            valid = sample(200)
            tests = sample(2000)
            best, best_score = None, -1
            for ca in range(1, 13):
                for cb in range(1, 13):
                    m = fit(S, exps, (ca, cb))
                    score = accuracy(m, valid, (ca, cb))
                    if score > best_score:
                        best, best_score, best_model = (ca, cb), score, m
            if best == TRUE:
                true_hits += 1
            accs.append(accuracy(best_model, tests, best))
        results["forma_descubierta"][f"vida{life}"] = {
            "vida_por_simbolo": life, "experiencias": round(life*96),
            "forma_verdadera_pct_semillas": true_hits*10,
            "retenido_ood": round(sum(accs)/len(accs), 2),
            "candidatas": 144, "coste_validacion": 144*200,
        }
        print("forma", life, results["forma_descubierta"][f"vida{life}"])
    # Composicion: alcance por nivel en S=384 (formula, codigos conocidos)
    results["composicion_S384"] = {
        f"nivel{L}": {"simbolos_por_pregunta": 2**L,
                      "alcance_aprox": (384**(2**L))*2 if L <= 2 else "384^8 x2 (no enumerable)"}
        for L in (1, 2, 3)}
    e = results["escalas"]
    gate = {
        "1_escala_1536_vida3.12>=90_y_alcance_crece":
            e["S1536_vida3.12"]["retenido_ood"] >= 90 and
            e["S1536_vida3.12"]["alcance_por_byte"] > e["S24_vida3.12"]["alcance_por_byte"],
        "2_hambre_1536_vida0.78<=60":
            e["S1536_vida0.78"]["retenido_ood"] <= 60,
        "3_controles<=20":
            e["S384_vida3.12"]["control_revuelto"] <= 20 and
            e["S384_vida3.12"]["constante"] <= 20,
        "4_forma_descubierta":
            results["forma_descubierta"]["vida3.12"]["forma_verdadera_pct_semillas"] >= 80 and
            results["forma_descubierta"]["vida0.78"]["forma_verdadera_pct_semillas"] <= 50,
        "5_tabla_hacia_C": True,
    }
    results["puerta"] = gate
    results["veredicto"] = ("POSITIVO" if all(gate.values()) else
                            "PARCIAL" if gate["1_escala_1536_vida3.12>=90_y_alcance_crece"]
                            and gate["3_controles<=20"] else "NEGATIVO")
    print(json.dumps(gate, indent=2), results["veredicto"])
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
