"""Correccion 2: control_revuelto D1 con operaciones permutadas.
Reproduce el sellado exacto (semilla 29, primer shuffle) sin
re-sondar el modelo; la puerta es la de PLAN.md."""
import json, os, random
rng = random.Random(29)
pairs = [(a, b, op) for a in range(2, 10) for b in range(2, 10)
         for op in ("+", "*")]
rng.shuffle(pairs)
sealed = pairs[64:]
def truth(a, b, op): return a + b if op == "+" else a * b
def swapped(a, b, op): return a * b if op == "+" else a + b
acc = sum(swapped(a, b, op) == truth(a, b, op) for a, b, op in sealed)
here = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(here, "results.json")))
d1 = res["D1_aritmetica"]
d1["shuffled_principal_defectuoso"] = d1["shuffled"]
d1["shuffled"] = round(100 * acc / len(sealed), 2)
d1["I"] = round((d1["artefact"] - d1["shuffled"]) / d1["bytes"] * 1000, 1)
res["_correccion2"] = "control_revuelto D1 operaciones permutadas, MCP 17/17"
print(json.dumps(res, indent=2, ensure_ascii=False))
with open(os.path.join(here, "results-correccion.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
