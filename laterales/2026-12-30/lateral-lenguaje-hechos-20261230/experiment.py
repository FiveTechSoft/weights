"""Pieza 3 lenguaje abierto: excepciones + hechos tabla minima +
composicion abierta sellada. Ver PLAN.md (puerta declarada antes,
MCP validate_plan 17/17). Determinista por semilla."""
import json, os, random, time
from collections import defaultdict

WORDS = """casa perro gato mesa silla puerta ventana libro papel lapiz
agua fuego tierra viento luna sol estrella rio mar monte
bosque flor arbol hoja piedra camino puente pueblo ciudad campo
nino nina hombre mujer abuela abuelo amigo maestro medico panadero
pan queso leche manzana pera uva arroz sopa cafe te
llave moneda reloj espejo caja bolsa carta foto mapa tren
barco avion coche bicicleta caballo pajaro pez vaca oveja cerdo
rojo azul verde blanco negro amarillo rosa gris marron violeta
grande pequeno alto bajo nuevo viejo rapido lento fuerte suave
manana tarde noche hoy ayer siempre nunca aqui alli cerca""".split()
WORDS = WORDS[:96]
assert len(WORDS) == 96, len(WORDS)
N, MOD = 96, 12
TRUE_COEF = (1, 2, 3)  # xa + 2 xb + 3 z mod 12, no dicho al aprendiz


def run_seed(seed):
    rng = random.Random(20261230 + seed)
    codes = [i % MOD for i in range(N)]
    rng.shuffle(codes)
    fact = [rng.randrange(N) for _ in range(N)]  # hecho arbitrario p(a)
    # excepciones: 2% de pares con delta fijo no nulo
    exc = {}
    for a in range(N):
        for b in range(N):
            if rng.random() < 0.02:
                exc[(a, b)] = rng.randrange(1, MOD)

    def R(a, b, z):
        return (codes[a] + 2 * codes[b] + 3 * z + exc.get((a, b), 0)) % MOD

    # vida: 800 experiencias nivel 1, hechos de 72 entidades
    lived_pairs = set()
    life = []
    while len(life) < 800:
        a, b, z = rng.randrange(N), rng.randrange(N), rng.randrange(2)
        if (a, b, z) in lived_pairs:
            continue
        lived_pairs.add((a, b, z))
        life.append((a, b, z, R(a, b, z)))
    lived_fact_entities = rng.sample(range(N), 72)
    lived_facts = {a: fact[a] for a in lived_fact_entities}
    unseen_fact_entities = [a for a in range(N) if a not in lived_facts]

    # aprendiz: busca coeficientes que explican mas vida (familia lineal mod)
    best, best_hits = None, -1
    for ca in range(MOD):
        for cb in range(MOD):
            for cz in range(MOD):
                hits = sum(1 for a, b, z, y in life
                           if (ca * codes[a] + cb * codes[b] + cz * z) % MOD == y)
                if hits > best_hits:
                    best, best_hits = (ca, cb, cz), hits
    coef_exact = best == TRUE_COEF

    def law(a, b, z, coef=best):
        return (coef[0] * codes[a] + coef[1] * codes[b] + coef[2] * z) % MOD

    # tabla minima B: solo residuos vividos + solo hechos vividos
    exc_table = {}
    for a, b, z, y in life:
        resid = (y - law(a, b, z)) % MOD
        if resid:
            exc_table[(a, b)] = resid
    # control revuelto: mismos bytes, valores permutados
    exc_vals = list(exc_table.values()); rng.shuffle(exc_vals)
    exc_shuf = dict(zip(exc_table.keys(), exc_vals))
    fact_vals = list(lived_facts.values()); rng.shuffle(fact_vals)
    fact_shuf = dict(zip(lived_facts.keys(), fact_vals))
    # tabla completa C: memoriza vida entera
    full = {(a, b, z): y for a, b, z, y in life}
    full_facts = dict(lived_facts)

    bytes_B = 48 + 3 + 3 * len(exc_table) + 12 + len(lived_facts)
    bytes_C = 48 + 4 * len(full) + 12 + len(full_facts)
    bytes_A = 48 + 3

    def ans(arm, a, b, z):
        if arm == "A":
            return law(a, b, z)
        if arm == "B":
            return (law(a, b, z) + exc_table.get((a, b), 0)) % MOD
        if arm == "D":
            return (law(a, b, z) + exc_shuf.get((a, b), 0)) % MOD
        if arm == "C":
            return full.get((a, b, z), 0)
        return 0  # constante

    def fact_ans(arm, a):
        """None = abstencion/rechazo."""
        if arm == "B":
            return lived_facts.get(a)
        if arm == "D":
            return fact_shuf.get(a)
        if arm == "C":
            return full_facts.get(a)
        if arm == "A":
            return 0  # sin tabla: inventa constante
        return 0

    def compose(arm, a, b, z, depth):
        cur = a
        for _ in range(depth - 1):
            nxt = fact_ans(arm, cur)
            if nxt is None:
                return None
            cur = nxt
        return ans(arm, cur, b, z)

    # sellado nivel 1: pares nunca vividos
    sealed1 = []
    while len(sealed1) < 2000:
        a, b, z = rng.randrange(N), rng.randrange(N), rng.randrange(2)
        if (a, b, z) not in lived_pairs:
            sealed1.append((a, b, z, R(a, b, z)))
    # re-pregunta excepciones vividas con z nuevo
    lived_exc_pairs = [(a, b) for (a, b) in exc_table]
    exc_q = []
    for a, b in lived_exc_pairs:
        zs = [z for z in (0, 1) if (a, b, z) not in lived_pairs]
        z = zs[0] if zs else rng.randrange(2)
        exc_q.append((a, b, z, R(a, b, z)))
    # composicion: cadena de hechos vividos
    def sealed_comp(depth, n=1000):
        out = []
        tries = 0
        while len(out) < n and tries < 200000:
            tries += 1
            a, b, z = rng.randrange(N), rng.randrange(N), rng.randrange(2)
            cur, ok = a, True
            for _ in range(depth - 1):
                if cur not in lived_facts:
                    ok = False; break
                cur = fact[cur]
            if ok:
                out.append((a, b, z, R(cur, b, z)))
        return out
    comp2, comp3 = sealed_comp(2), sealed_comp(3)

    def pct(arm, qs, depth=1):
        if not qs:
            return 0.0
        hits = 0
        for a, b, z, y in qs:
            pred = ans(arm, a, b, z) if depth == 1 else compose(arm, a, b, z, depth)
            hits += pred == y
        return 100.0 * hits / len(qs)

    arms = ["A", "B", "C", "D", "const"]
    res = {"seed": seed, "coef_exact": coef_exact,
           "exc_table_entries": len(exc_table),
           "fact_entries": len(lived_facts),
           "bytes": {"A": bytes_A, "B": bytes_B, "C": bytes_C, "D": bytes_B},
           "nivel1": {arm: pct(arm, sealed1) for arm in arms},
           "excepciones_repregunta": {arm: pct(arm, exc_q) for arm in arms},
           "prof2": {arm: pct(arm, comp2, 2) for arm in arms},
           "prof3": {arm: pct(arm, comp3, 3) for arm in arms},
           "hechos_vividos": {},
           "hechos_nunca_rechazo_B": 100.0 * sum(
               fact_ans("B", a) is None for a in unseen_fact_entities)
               / len(unseen_fact_entities)}
    for arm in arms:
        res["hechos_vividos"][arm] = 100.0 * sum(
            fact_ans(arm, a) == fact[a] for a in lived_fact_entities) / 72
    return res


def main():
    t0 = time.time()
    seeds = [run_seed(s) for s in range(10)]
    def mean(path):
        vals = []
        for r in seeds:
            v = r
            for k in path:
                v = v[k]
            vals.append(v)
        return sum(vals) / len(vals)
    agg = {
        "coef_exact_pct_seeds": 10.0 * sum(r["coef_exact"] for r in seeds),
        "exc_entries_mean": mean(["exc_table_entries"]),
        "bytes_B_mean": mean(["bytes", "B"]),
        "bytes_C_mean": mean(["bytes", "C"]),
        "nivel1": {a: mean(["nivel1", a]) for a in "ABCD"},
        "excepciones": {a: mean(["excepciones_repregunta", a]) for a in "ABCD"},
        "hechos_vividos": {a: mean(["hechos_vividos", a]) for a in "ABCD"},
        "hechos_nunca_rechazo_B": mean(["hechos_nunca_rechazo_B"]),
        "prof2": {a: mean(["prof2", a]) for a in "ABCD"},
        "prof3": {a: mean(["prof3", a]) for a in ["A", "B", "C", "D", "const"]},
    }
    agg["I_prof3"] = (agg["prof3"]["B"] - agg["prof3"]["D"]) / agg["bytes_B_mean"] * 1000
    alcance = N * N * 2 + 72 * N * 2 + 72 * 72 * N * 2  # nivel1+prof2+prof3 aprox declarado
    agg["alcance_por_byte"] = alcance / agg["bytes_B_mean"]
    gate = {
        "1_ley": agg["nivel1"]["B"] >= 95 and agg["coef_exact_pct_seeds"] >= 80,
        "2_excepciones": agg["excepciones"]["B"] >= 90 and agg["excepciones"]["A"] <= 20,
        "3_hechos": agg["hechos_vividos"]["B"] >= 95 and agg["hechos_vividos"]["A"] <= 20
                    and agg["hechos_nunca_rechazo_B"] >= 95,
        "4_composicion": agg["prof2"]["B"] >= 90 and agg["prof3"]["B"] >= 85
                         and agg["prof3"]["A"] <= 20,
        "5_controles_minimalidad": agg["prof3"]["D"] <= 20 and agg["prof3"]["C"] <= 20
                    and agg["prof3"]["const"] <= 20
                    and agg["bytes_B_mean"] <= agg["bytes_C_mean"] / 10,
    }
    verdict = ("POSITIVO" if all(gate.values()) else
               "PARCIAL" if gate["1_ley"] and gate["4_composicion"]
               and gate["5_controles_minimalidad"] else "NEGATIVO")
    out = {"agg": agg, "gate": gate, "verdict": verdict,
           "cpu_seconds": time.time() - t0, "seeds": seeds}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"agg": agg, "gate": gate, "verdict": verdict,
                      "cpu_seconds": out["cpu_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
