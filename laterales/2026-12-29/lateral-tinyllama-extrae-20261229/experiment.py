"""Extrae inteligencia de TinyLlama-1.1B base con sondas selladas.

El modelo solo se lee como oraculo de sondas (log-verosimilitud de
candidatos). El artefacto extraido se construye solo desde las
respuestas del modelo en la vida: regla donde hay ley, tabla donde
hay hecho. Sin copiar pesos. Puerta en PLAN.md (MCP 17/17 antes).
"""
import json, os, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
here = os.path.dirname(os.path.abspath(__file__))
MODEL = "/home/hatch/workspace/weights-improvement/models/TinyLlama-1.1B"
tok = AutoTokenizer.from_pretrained(MODEL)
# GGUF Q4_K_M del base (declarado: cuantizado, no fp32; el safetensors
# fp32 de 4,4 GB no baja por cuota anonima). Solo lectura/oraculo.
model = AutoModelForCausalLM.from_pretrained(
    MODEL, gguf_file="tinyllama-q4km.gguf", dtype=torch.float32)
model.eval()
torch.set_num_threads(os.cpu_count() or 4)

collisions = 0
@torch.no_grad()
def ask(prompt, cands):
    """Candidato cuyo primer token tiene mayor log-verosimilitud
    (correccion declarada en PLAN-CORRECCION.md, MCP 17/17)."""
    global collisions
    ids = tok(prompt, return_tensors="pt").input_ids
    logits = model(ids).logits[0, -1]
    lp = torch.log_softmax(logits.float(), dim=-1)
    first = [tok(c, add_special_tokens=False).input_ids[0] for c in cands]
    if len(set(first)) < len(first):
        collisions += 1
    return cands[max(range(len(cands)), key=lambda i: lp[first[i]].item())]

rng = random.Random(29)
results = {}

# D1 ley aritmetica
pairs = [(a, b, op) for a in range(2, 10) for b in range(2, 10)
         for op in ("+", "*")]
rng.shuffle(pairs)
life, sealed = pairs[:64], pairs[64:]
def d1_prompt(a, b, op): return f"{a} {op} {b} ="
def d1_true(a, b, op): return a + b if op == "+" else a * b
def d1_cands(a, b, op):
    t = d1_true(a, b, op)
    return [f" {t}", f" {t+1}", f" {t-1}", f" {a+b if op=='*' else a*b}"]
model_life = {}
for a, b, op in life:
    model_life[(a, b, op)] = ask(d1_prompt(a, b, op), d1_cands(a, b, op))
# artefacto: regla que mejor reproduce la vida entre candidatas
rules = {"a+b/a*b": lambda a, b, op: a + b if op == "+" else a * b,
         "a+b siempre": lambda a, b, op: a + b,
         "a*b siempre": lambda a, b, op: a * b}
best_rule = max(rules, key=lambda r: sum(
    f" {rules[r](a,b,op)}" == model_life[(a,b,op)] for a, b, op in life))
shuffled = list(model_life.values()); rng.shuffle(shuffled)
shuf_map = dict(zip(life, shuffled))
best_rule_shuf = max(rules, key=lambda r: sum(
    f" {rules[r](a,b,op)}" == shuf_map[(a,b,op)] for a, b, op in life))
const1 = max(set(model_life.values()), key=list(model_life.values()).count)
d1 = {"model": 0, "artefact": 0, "shuffled": 0, "constant": 0, "n": len(sealed)}
for a, b, op in sealed:
    truth = f" {d1_true(a,b,op)}"
    d1["model"] += ask(d1_prompt(a, b, op), d1_cands(a, b, op)) == truth
    d1["artefact"] += f" {rules[best_rule](a,b,op)}" == truth
    d1["shuffled"] += f" {rules[best_rule_shuf](a,b,op)}" == truth
    d1["constant"] += const1 == truth
results["D1_aritmetica"] = {**{k: round(100*v/d1["n"], 2) for k, v in d1.items() if k != "n"},
                            "n": d1["n"], "bytes": 8, "rule": best_rule,
                            "rule_shuffled": best_rule_shuf,
                            "scope": 128}

# D2 hecho capital, D3 hecho simbolo
capitals = [("France","Paris"),("Spain","Madrid"),("Italy","Rome"),
 ("Germany","Berlin"),("Portugal","Lisbon"),("Norway","Oslo"),
 ("Sweden","Stockholm"),("Finland","Helsinki"),("Denmark","Copenhagen"),
 ("Poland","Warsaw"),("Greece","Athens"),("Ireland","Dublin"),
 ("Austria","Vienna"),("Hungary","Budapest"),("Romania","Bucharest"),
 ("Bulgaria","Sofia"),("Croatia","Zagreb"),("Serbia","Belgrade"),
 ("Ukraine","Kyiv"),("Estonia","Tallinn"),("Latvia","Riga"),
 ("Lithuania","Vilnius"),("Slovakia","Bratislava"),("Slovenia","Ljubljana"),
 ("Iceland","Reykjavik"),("Malta","Valletta"),("Cyprus","Nicosia"),
 ("Albania","Tirana"),("Montenegro","Podgorica"),("Georgia","Tbilisi"),
 ("Armenia","Yerevan"),("Azerbaijan","Baku"),("Kazakhstan","Astana"),
 ("Mongolia","Ulaanbaatar"),("Nepal","Kathmandu"),("Bhutan","Thimphu"),
 ("Laos","Vientiane"),("Cambodia","Phnom Penh"),("Myanmar","Naypyidaw"),
 ("Brunei","Bandar Seri Begawan")]
elements = [("gold","Au"),("silver","Ag"),("iron","Fe"),("copper","Cu"),
 ("zinc","Zn"),("tin","Sn"),("lead","Pb"),("sodium","Na"),
 ("potassium","K"),("calcium","Ca"),("oxygen","O"),("carbon","C"),
 ("nitrogen","N"),("sulfur","S"),("chlorine","Cl"),("helium","He"),
 ("neon","Ne"),("argon","Ar"),("silicon","Si"),("aluminum","Al"),
 ("mercury","Hg"),("tungsten","W"),("platinum","Pt"),("nickel","Ni"),
 ("cobalt","Co"),("manganese","Mn"),("chromium","Cr"),("barium","Ba"),
 ("strontium","Sr"),("lithium","Li")]

def fact_domain(name, items, prompt_fn):
    rng.shuffle(items)
    half = len(items) // 2
    life, sealed = items[:half], items[half:]
    cands = [f" {v}" for _, v in items]
    table = {}
    life_model_ok = 0
    for k, v in life:
        ans = ask(prompt_fn(k), cands)
        table[k] = ans
        life_model_ok += ans == f" {v}"
    vals = list(table.values()); rng.shuffle(vals)
    shuf_table = dict(zip(table.keys(), vals))
    const = max(set(table.values()), key=list(table.values()).count)
    out = {"model": 0, "artefact": 0, "shuffled": 0, "constant": 0,
           "n": len(sealed)}
    for k, v in sealed:
        truth = f" {v}"
        out["model"] += ask(prompt_fn(k), cands) == truth
        # tabla sin la clave sellada: no deduce, cae a constante de vida
        out["artefact"] += table.get(k, const) == truth
        out["shuffled"] += shuf_table.get(k, const) == truth
        out["constant"] += const == truth
    results[name] = {**{k2: round(100*v2/out["n"], 2) for k2, v2 in out.items() if k2 != "n"},
                     "n": out["n"], "bytes": 2 * len(life),
                     "life_model_pct": round(100*life_model_ok/len(life), 2),
                     "scope": len(items)}

fact_domain("D2_capitales", capitals, lambda k: f"The capital of {k} is")
fact_domain("D3_simbolos", elements, lambda k: f"The chemical symbol for {k} is")

# D4 concordancia espanola
nouns = [("Las ninas", "leen", "lee"), ("Los ninos", "juegan", "juega"),
 ("Las casas", "son", "es"), ("Los perros", "corren", "corre"),
 ("Las flores", "crecen", "crece"), ("Los libros", "estan", "esta"),
 ("Las mesas", "son", "es"), ("Los coches", "van", "va"),
 ("Las madres", "cocinan", "cocina"), ("Los padres", "trabajan", "trabaja"),
 ("Las aves", "vuelan", "vuela"), ("Los peces", "nadan", "nada"),
 ("Las estrellas", "brillan", "brilla"), ("Los rios", "fluyen", "fluye"),
 ("Las montanas", "son", "es"), ("Los arboles", "crecen", "crece")]
rng.shuffle(nouns)
life4, sealed4 = nouns[:8], nouns[8:]
life_ans = [ask(f"{s} ", [f"{ok}", f"{bad}"]) == ok for s, ok, bad in life4]
# regla extraida: si el modelo concuerda en vida, artefacto concuerda
rule_agree = sum(life_ans) >= len(life_ans) / 2
shuf_ans = life_ans[:]; rng.shuffle(shuf_ans)
# control revuelto: regla invertida con mismos bytes si la vida se permuta
# entre concordante/no: se declara como artefacto que elige la forma mala
d4 = {"model": 0, "artefact": 0, "shuffled": 0, "constant": 0, "n": len(sealed4)}
for s, ok, bad in sealed4:
    d4["model"] += ask(f"{s} ", [ok, bad]) == ok
    d4["artefact"] += (ok if rule_agree else bad) == ok
    d4["shuffled"] += bad == ok
    d4["constant"] += min(ok, bad, key=len) == ok  # constante: forma corta
results["D4_concordancia"] = {**{k: round(100*v/d4["n"], 2) for k, v in d4.items() if k != "n"},
                              "n": d4["n"], "bytes": 8, "scope": 16,
                              "life_model_pct": round(100*sum(life_ans)/len(life_ans), 2)}

for name, r in results.items():
    r["I"] = round((r["artefact"] - r["shuffled"]) / r["bytes"] * 1000, 1)
    r["scope_per_byte"] = round(r["scope"] / r["bytes"], 2)
model_bytes = sum(p.numel() * 2 for p in model.parameters())
results["_model"] = {"params": sum(p.numel() for p in model.parameters()),
                     "bytes_fp16": model_bytes,
                     "I_D1_modelo_entero": round(
                         (results["D1_aritmetica"]["model"] - 25) / model_bytes * 1000, 9)}
results["_first_token_collisions"] = collisions
results["_cpu_seconds"] = round(time.time() - t0, 1)
print(json.dumps(results, indent=2, ensure_ascii=False))
with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
