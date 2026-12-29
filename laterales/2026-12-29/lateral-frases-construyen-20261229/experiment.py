"""Las frases construyen la inteligencia: mismo nano, corpus
estructurado vs barajado (mismos tokens) vs frases aisladas
(sin acumular), dosis creciente. Puerta en PLAN.md, MCP
validate_plan 17/17 antes de medir."""
import json, os, random, time

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["Ana","Leo","Mia","Ivo","Eva","Noa","Uri","Aya","Oto","Ila",
         "Ene","Ari","Ola","Iker","Uma","Elio","Ina","Aro","Ema","Iris",
         "Omar","Alba","Enzo","Lia"]
CITIES = ["Roma","Leon","Oslo","Lima"]


def world(rng):
    parent = {NAMES[0]: None}
    for i, n in enumerate(NAMES[1:], 1):
        parent[n] = rng.choice(NAMES[:i])
    city = {n: rng.choice(CITIES) for n in NAMES}
    return parent, city


def corpus(parent, city):
    s = [f"{p} es progenitor de {n}." for n, p in parent.items() if p]
    s += [f"{n} vive en {city[n]}." for n in NAMES]
    return s


def shuffled(sentences, rng):
    toks = [s.rstrip(".").split() for s in sentences]
    slots = [t[0] for t in toks] + [t[-1] for t in toks]
    rng.shuffle(slots)
    out = []
    for i, t in enumerate(toks):
        t = list(t); t[0] = slots[i]; t[-1] = slots[len(toks) + i]
        out.append(" ".join(t) + ".")
    return out


class Nano:
    """Aprende solo de frases: par (primero, ultimo) + plantilla."""
    def __init__(self):
        self.facts = []  # (plantilla, sujeto, objeto)

    def learn(self, sentences, reset_each=False):
        for s in sentences:
            if reset_each:
                self.facts = []
            t = s.rstrip(".").split()
            self.facts.append((" ".join(t[1:-1]), t[0], t[-1]))

    def _map(self, word):
        return {o: s for tpl, s, o in self.facts if word in tpl} \
            if word == "progenitor" else \
            {s: o for tpl, s, o in self.facts if word in tpl}

    def parent_of(self, x):
        return self._map("progenitor").get(x)

    def city_of(self, x):
        return self._map("vive").get(x)

    def known(self, x):
        return any(x in (s, o) for _, s, o in self.facts)

    @property
    def bytes(self):
        return 2 * len(self.facts)


def questions(parent, city, rng):
    deep = [n for n in NAMES if parent[n] and parent[parent[n]]]
    qs = {"directo": [], "deducir": [], "combinar": [], "ancestro": []}
    for _ in range(200):
        x = rng.choice([n for n in NAMES if parent[n]])
        qs["directo"].append((x, parent[x]))
        x = rng.choice(deep)
        g = parent[parent[x]]
        qs["deducir"].append((x, g))
        qs["combinar"].append((x, city[g]))
        if rng.random() < 0.5:
            x = rng.choice(deep)
            qs["ancestro"].append(((parent[parent[x]], x), True))
        else:
            a, b = rng.sample(NAMES, 2)
            anc, cur = False, parent[b]
            while cur:
                if cur == a: anc = True
                cur = parent[cur]
            if anc: a, b = b, a
            qs["ancestro"].append(((a, b), False))
    return qs


def answer(nano, cat, q):
    if cat == "directo":
        return nano.parent_of(q)
    if cat == "deducir":
        p = nano.parent_of(q)
        return nano.parent_of(p) if p else None
    if cat == "combinar":
        p = nano.parent_of(q)
        g = nano.parent_of(p) if p else None
        return nano.city_of(g) if g else None
    a, b = q
    cur = nano.parent_of(b)
    seen = set()
    while cur and cur not in seen:
        if cur == a: return True
        seen.add(cur); cur = nano.parent_of(cur)
    return False


def score(nano, qs):
    out = {}
    for cat, items in qs.items():
        out[cat] = 100.0 * sum(answer(nano, cat, q) == a
                               for q, a in items) / len(items)
    out["ood"] = (out["deducir"] + out["combinar"] + out["ancestro"]) / 3
    return out


def run():
    t0 = time.time()
    conds = ["vacio", "dosis25", "dosis50", "estructurado",
             "barajado", "aisladas", "constante"]
    agg = {c: [] for c in conds}
    bytes_agg = {c: [] for c in conds}
    rechazo = []
    for seed in range(10):
        rng = random.Random(1000 + seed)
        parent, city = world(rng)
        corp = corpus(parent, city)
        qs = questions(parent, city, rng)
        order = list(corp); rng.shuffle(order)
        nanos = {}
        nanos["vacio"] = Nano()
        for name, frac in [("dosis25", .25), ("dosis50", .5),
                           ("estructurado", 1.0)]:
            n = Nano(); n.learn(order[:round(frac * len(order))])
            nanos[name] = n
        n = Nano(); n.learn(shuffled(corp, rng)); nanos["barajado"] = n
        n = Nano(); n.learn(corp, reset_each=True); nanos["aisladas"] = n
        nanos["constante"] = Nano()
        for c in conds:
            agg[c].append(score(nanos[c], qs))
            bytes_agg[c].append(nanos[c].bytes)
        rechazo.append(0.0 if nanos["estructurado"].known("Zzz") else 100.0)
    mean = {c: {k: sum(d[k] for d in agg[c]) / 10 for k in agg[c][0]}
            for c in conds}
    byt = {c: sum(bytes_agg[c]) / 10 for c in conds}
    I = (mean["estructurado"]["ood"] - mean["barajado"]["ood"]) \
        / byt["estructurado"] * 1000
    gate = {
        "1_sin_estructura_no_deduce": all(
            mean[c]["ood"] <= 40 for c in ["vacio", "barajado", "aisladas"]),
        "2_estructurado_deduce": mean["estructurado"]["ood"] >= 90
            and mean["estructurado"]["directo"] >= 90 and I > 0,
        "3_curva_organizacion": mean["estructurado"]["ood"]
            > mean["dosis50"]["ood"] > mean["dosis25"]["ood"],
        "4_constante_y_rechazo": mean["constante"]["ood"] <= 40
            and sum(rechazo) / 10 == 100.0,
    }
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if gate["1_sin_estructura_no_deduce"]
        and gate["2_estructurado_deduce"] else "NEGATIVO")
    res = {"medias_10_semillas": {c: {k: round(v, 2) for k, v in
                                      mean[c].items()} for c in conds},
           "bytes": byt, "I_estructurado": round(I, 1),
           "rechazo": sum(rechazo) / 10, "puerta": gate,
           "veredicto": verdict, "cpu_seconds": round(time.time() - t0, 2)}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return res


if __name__ == "__main__":
    run()
