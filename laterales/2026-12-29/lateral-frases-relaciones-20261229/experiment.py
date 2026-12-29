"""Frases con relaciones verdaderas crecientes: relacionar/combinar/deducir
en preguntas selladas. Lector determinista declarado, solo texto de la frase."""
import json, os, random, re, time
from collections import defaultdict

NAMES = ["Ana","Leo","Mia","Zoe","Ian","Eva","Noa","Eli","Uma","Ivo",
         "Ada","Rui","Luz","Teo","Iris","Omar","Nora","Gala"][:18]
NAMES = [n[:3].ljust(3, "a") for n in NAMES]
NAMES = ["Ana","Leo","Mia","Zoe","Ian","Eva","Noa","Eli","Uma","Ivo",
         "Ada","Rui","Luz","Teo","Ira","Oma","Nor","Gal"]
CITIES = ["Roma", "Oslo", "Lima", "Bern"]
JOBS = ["medico", "poeta", "juez", "panadero"]
RULES_F3 = ("Reglas: abuelo es el progenitor del progenitor; "
            "hermano comparte progenitor; ancestro repite progenitor.")
RULE_F4 = "Regla: maestro indirecto repite maestro."
POEM = ("Oh símbolos serenos que en la aurora se enlazan, clases y "
        "nombres danzan en geometría florida, cada relación parece "
        "un puente de luz y cada puente promete un destino, mas "
        "ninguna palabra dice quién es quién ni dónde vive nadie, "
        "solo el rumor hermoso de una estructura sin ley. ") * 4


def world(seed):
    rng = random.Random(1000 + seed)
    names = NAMES[:]
    rng.shuffle(names)
    parent = {}
    for i in range(2, 18):
        parent[names[i]] = names[rng.randrange(max(1, i - 6), i)]
    city = {n: rng.choice(CITIES) for n in names}
    job = {n: rng.choice(JOBS) for n in names}
    teacher = {}
    order = names[:]
    rng.shuffle(order)
    for i in range(2, 18):
        teacher[order[i]] = order[rng.randrange(max(1, i - 6), i)]
    return names, parent, city, job, teacher


def phrases(names, parent, city, job, teacher, shuffle_seed=None):
    f0 = "Hay personas: " + ", ".join(names) + "."
    f1 = f0 + " " + " ".join(
        f"{n} vive en {city[n]} y es {job[n]}." for n in names)
    edges = [(p, c) for c, p in parent.items()]
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        pool = [c for _, c in edges]
        rng.shuffle(pool)
        edges = [(p, pool[i]) for i, (p, _) in enumerate(edges)]
    f2 = f1 + " " + " ".join(f"{p} es progenitor de {c}." for p, c in edges)
    f3 = f2 + " " + RULES_F3
    f4 = f3 + " " + " ".join(
        f"{t} es maestro de {s}." for s, t in teacher.items()) + " " + RULE_F4
    poem = POEM
    while len(poem.encode()) < len(f3.encode()):
        poem += POEM
    return {"F0": f0, "F1": f1, "F2": f2, "F3": f3, "F4": f4,
            "contraejemplo": poem}


class Reader:
    def __init__(self, text):
        self.names = []
        m = re.search(r"Hay personas: ([^.]+)\.", text)
        if m:
            self.names = [s.strip() for s in m.group(1).split(",")]
        self.city = dict(re.findall(r"(\w{3}) vive en (\w+) y es", text))
        self.job = dict(re.findall(r"(\w{3}) vive en \w+ y es (\w+)\.", text))
        self.parent = {c: p for p, c in
                       re.findall(r"(\w{3}) es progenitor de (\w{3})\.", text)}
        self.teacher = {s: t for t, s in
                        re.findall(r"(\w{3}) es maestro de (\w{3})\.", text)}
        self.rules = "abuelo es el progenitor del progenitor" in text
        self.rule_teacher = "maestro indirecto repite maestro" in text

    def ancestors(self, x, table):
        out, seen = [], set()
        while x in table and table[x] not in seen:
            x = table[x]
            seen.add(x)
            out.append(x)
        return out

    def answer(self, cat, q):
        kind, x, y = q
        if x not in self.names:
            return "RECHAZO"
        if kind == "progenitor":
            return self.parent.get(x, self.names[0] if self.names else "?")
        if kind in ("ciudad_progenitor", "oficio_progenitor"):
            p = self.parent.get(x)
            if p is None:
                return CITIES[0] if kind.startswith("ciudad") else JOBS[0]
            return (self.city.get(p, CITIES[0]) if kind.startswith("ciudad")
                    else self.job.get(p, JOBS[0]))
        if kind == "abuelo":
            if not self.rules:
                return self.names[0] if self.names else "?"
            anc = self.ancestors(x, self.parent)
            return anc[1] if len(anc) > 1 else (self.names[0] if self.names else "?")
        if kind == "hermano":
            if not self.rules or x not in self.parent:
                return {self.names[0]} if self.names else set()
            return {n for n, p in self.parent.items()
                    if p == self.parent[x] and n != x} or {self.names[0]}
        if kind == "ancestro":
            if not self.rules:
                return False
            return y in self.ancestors(x, self.parent)
        if kind == "maestro_indirecto":
            if not self.rule_teacher:
                return False
            return y in self.ancestors(x, self.teacher)
        return "?"


def questions(seed, names, parent, city, job, teacher):
    rng = random.Random(5000 + seed)
    with_parent = [n for n in names if n in parent]
    with_grand = [n for n in names
                  if n in parent and parent[n] in parent]
    sib = defaultdict(list)
    for c, p in parent.items():
        sib[p].append(c)
    with_sib = [c for cs in sib.values() if len(cs) > 1 for c in cs]
    qs = {"relacionar": [], "combinar": [], "deducir": [], "lejos": []}
    for _ in range(200):
        x = rng.choice(with_parent)
        qs["relacionar"].append((("progenitor", x, None), parent[x]))
        kind = rng.choice(["ciudad_progenitor", "oficio_progenitor"])
        truth = city[parent[x]] if kind.startswith("ciudad") else job[parent[x]]
        qs["combinar"].append(((kind, x, None), truth))
        r = rng.random()
        if r < 0.4:
            x = rng.choice(with_grand)
            qs["deducir"].append((("abuelo", x, None), parent[parent[x]]))
        elif r < 0.7 and with_sib:
            x = rng.choice(with_sib)
            truth = {c for c in sib[parent[x]] if c != x}
            qs["deducir"].append((("hermano", x, None), truth))
        else:
            x = rng.choice(with_grand)
            if rng.random() < 0.5:
                y, truth = parent[parent[x]], True
            else:
                y = rng.choice([n for n in names
                                if n != x and n not in
                                Reader("").ancestors(x, parent)])
                truth = False
            qs["deducir"].append((("ancestro", x, y), truth))
        x = rng.choice([n for n in names if n in teacher])
        anc, cur = [], x
        while cur in teacher:
            cur = teacher[cur]
            anc.append(cur)
        if rng.random() < 0.5 and anc:
            y, truth = rng.choice(anc), True
        else:
            y = rng.choice([n for n in names if n != x and n not in anc])
            truth = False
        qs["lejos"].append((("maestro_indirecto", x, y), truth))
    return qs


def score(reader, qs):
    out = {}
    for cat, items in qs.items():
        ok = 0
        for q, truth in items:
            ans = reader.answer(cat, q)
            ok += (ans == truth) if not isinstance(truth, set) else (ans == truth)
        out[cat] = 100.0 * ok / len(items)
    out["global"] = sum(out[c] for c in
                        ("relacionar", "combinar", "deducir")) / 3
    return out


def run():
    t0 = time.time()
    arms = ["F0", "F1", "F2", "F3", "F4", "contraejemplo", "revuelto"]
    agg = {a: defaultdict(list) for a in arms}
    byt = {a: [] for a in arms}
    rechazo = []
    seed0 = None
    for seed in range(10):
        names, parent, city, job, teacher = world(seed)
        ph = phrases(names, parent, city, job, teacher)
        ph["revuelto"] = phrases(names, parent, city, job, teacher,
                                 shuffle_seed=9000 + seed)["F3"]
        qs = questions(seed, names, parent, city, job, teacher)
        if seed == 0:
            seed0 = ph
        for a in arms:
            byt[a].append(len(ph[a].encode()))
            s = score(Reader(ph[a]), qs)
            for k, v in s.items():
                agg[a][k].append(v)
        rechazo.append(Reader(ph["F3"]).answer(
            "relacionar", ("progenitor", "Xxx", None)) == "RECHAZO")
    res = {"arms": {}, "rechazo_pct": 100.0 * sum(rechazo) / len(rechazo),
           "seed0_phrases": seed0}
    for a in arms:
        res["arms"][a] = {"bytes": sum(byt[a]) / len(byt[a])}
        for k, v in agg[a].items():
            res["arms"][a][k] = sum(v) / len(v)
    rev = res["arms"]["revuelto"]["global"]
    for a in arms:
        b = res["arms"][a]["bytes"]
        res["arms"][a]["I"] = (res["arms"][a]["global"] - rev) / b * 1000
    A = res["arms"]
    clauses = [
        A["F0"]["relacionar"] <= 25 and A["F1"]["relacionar"] <= 25
        and A["F0"]["combinar"] <= 25 and A["F1"]["combinar"] <= 25
        and A["F0"]["deducir"] <= 40 and A["F1"]["deducir"] <= 40,
        A["F2"]["relacionar"] >= 90 and A["F2"]["combinar"] >= 90
        and A["F2"]["deducir"] <= 40 and A["F2"]["I"] > A["F1"]["I"],
        A["F3"]["deducir"] >= 90 and A["F3"]["relacionar"] >= 90
        and A["F3"]["combinar"] >= 90 and rev <= 40
        and res["rechazo_pct"] == 100,
        A["F3"]["lejos"] <= 60 and A["F4"]["lejos"] >= 90
        and A["F4"]["global"] >= 90,
        A["contraejemplo"]["global"] <= 40
        and A["contraejemplo"]["bytes"] >= A["F3"]["bytes"],
    ]
    res["clauses"] = clauses
    res["verdict"] = ("POSITIVO" if all(clauses) else
                      "PARCIAL" if all(clauses[:3]) else "NEGATIVO")
    res["cpu_seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    r1, r2 = run(), run()
    det = all(r1["arms"][a][k] == r2["arms"][a][k]
              for a in r1["arms"] for k in r1["arms"][a])
    r1["determinismo"] = det
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(r1, f, indent=2, ensure_ascii=False)
    for a, v in r1["arms"].items():
        print(a, {k: round(x, 2) for k, x in v.items()})
    print("rechazo", r1["rechazo_pct"], "clauses", r1["clauses"],
          "verdict", r1["verdict"], "det", det)
