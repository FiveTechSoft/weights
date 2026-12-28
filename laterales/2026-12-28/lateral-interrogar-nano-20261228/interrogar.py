"""Interroga el nano-artefacto de las tres puertas como un LLM tradicional:
prompt texto -> respuesta. Puerta en PLAN.md, MCP validate_plan 17/17 antes."""
import json, math, re, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/weights-improvement/lateral-tercera-puerta-20261228")
from experiment import elaborate, remap, majority, concrete, N_SYM, N_VAL, HEADER

SEED = 7
rng = np.random.default_rng(SEED)
values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(values)
pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
idx = rng.permutation(len(pairs))
held_pairs = [pairs[i] for i in idx[:len(pairs)//4]]
train_pairs = [pairs[i] for i in idx[len(pairs)//4:]]
train_set = set(train_pairs)

def cls1(vals, x, y, z): return int((vals[x] + (1+z)*vals[y]) % N_VAL)
def life1(vals, n):
    out = []
    for _ in range(n):
        x, y = train_pairs[rng.integers(len(train_pairs))]; z = int(rng.integers(2))
        c = cls1(vals, x, y, z)
        if rng.random() < 0.05: c = int(rng.integers(N_VAL))
        out.append((int(x), int(y), z, c))
    return out
def life2(vals, n):
    out = []
    for _ in range(n):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        u, w = train_pairs[rng.integers(len(train_pairs))]
        z1, z2 = int(rng.integers(2)), int(rng.integers(2))
        c = int((cls1(vals,x,y,z1) + 2*cls1(vals,u,w,z2)) % N_VAL)
        if rng.random() < 0.05: c = int(rng.integers(N_VAL))
        out.append((int(x),int(y),z1,int(u),int(w),z2,c))
    return out

parent1, parent2 = life1(values, 1200), life2(values, 1200)
heir_values = values.copy()
drift_syms = rng.choice(N_SYM, size=16, replace=False)
perm = rng.permutation(16); heir_values[drift_syms] = values[drift_syms[perm]]
probe = life1(heir_values, 600); assign_life, val_life = probe[:450], probe[450:]

code_of, n_codes, code_table, g = elaborate(parent1)
def pred1_parent(x,y,z): return code_table.get((code_of[x],code_of[y],z), g)
l2c, basec, g2c = defaultdict(Counter), defaultdict(Counter), Counter()
for (x,y,z1,u,w,z2,c) in parent2:
    l2c[(pred1_parent(x,y,z1), pred1_parent(u,w,z2))][c] += 1
    basec[(x,y,z1,u,w,z2)][c] += 1; g2c[c] += 1
l2_table = {p: majority(v) for p,v in l2c.items()}
base_table = {p: majority(v) for p,v in basec.items()}
g2 = majority(g2c)
# CAD: validar primitiva antes de viajar
c1000,_,t1000,g1000 = elaborate(parent1[:1000]); conc,conc_g = concrete(parent1[:1000])
acc = lambda life,f: sum(f(x,y,z)==c for x,y,z,c in life)/len(life)
travel_ok = acc(parent1[1000:], lambda x,y,z: t1000.get((c1000[x],c1000[y],z),g1000)) > \
            acc(parent1[1000:], lambda x,y,z: conc.get((x,y,z),conc_g))
# Heredero: re-etiquetar solo mapa, rollback si empeora en retenido propio
remapped = remap(assign_life, code_of, n_codes, code_table, g)
val_r = acc(val_life, lambda x,y,z: code_table.get((remapped[x],remapped[y],z),g))
val_i = acc(val_life, lambda x,y,z: code_table.get((code_of[x],code_of[y],z),g))
rollback = val_r <= val_i
heir_code = code_of if rollback else remapped

class Nano:
    """Artefacto interrogable: solo conoce s0..s47 y contextos z; fuera de
    su mundo rechaza en vez de alucinar."""
    def __init__(self, code): self.code = code
    def nivel1(self, x, y, z): return code_table.get((self.code[x], self.code[y], z), g)
    def nivel2(self, x, y, z1, u, w, z2):
        return l2_table.get((self.nivel1(x,y,z1), self.nivel1(u,w,z2)), g2)
    def ask(self, prompt):
        m = re.fullmatch(r"\(\(s(\d+),s(\d+),z=([01])\),\(s(\d+),s(\d+),z=([01])\)\) -> \?", prompt)
        if m:
            x,y,z1,u,w,z2 = map(int, m.groups())
            if max(x,y,u,w) >= N_SYM: return "RECHAZADO: símbolo fuera de mi mundo"
            return f"clase {self.nivel2(x,y,z1,u,w,z2)}"
        m = re.fullmatch(r"\(s(\d+),s(\d+),z=([01])\) -> \?", prompt)
        if m:
            x,y,z = map(int, m.groups())
            if max(x,y) >= N_SYM: return "RECHAZADO: símbolo fuera de mi mundo"
            return f"clase {self.nivel1(x,y,z)}"
        return "RECHAZADO: fuera de mi mundo (solo s0..s47 con contexto z)"

padre, heredero, ciego = Nano(code_of), Nano(heir_code), Nano(code_of)

# Métricas retenido OOD
held1 = [(x,y,z) for (x,y) in held_pairs for z in (0,1)]
acc1 = sum(heredero.nivel1(x,y,z)==cls1(heir_values,x,y,z) for x,y,z in held1)/len(held1)
rng_h = np.random.default_rng(30000+SEED); held2, seen = [], set()
while len(held2) < 2000:
    x,y = pairs[rng_h.integers(len(pairs))]; u,w = pairs[rng_h.integers(len(pairs))]
    z1,z2 = int(rng_h.integers(2)), int(rng_h.integers(2)); k=(x,y,z1,u,w,z2)
    if k in seen or k in basec: continue
    seen.add(k); held2.append(k)
truth2 = lambda k: int((cls1(heir_values,k[0],k[1],k[2])+2*cls1(heir_values,k[3],k[4],k[5]))%N_VAL)
def acc2(fn): return sum(fn(*k)==truth2(k) for k in held2)/len(held2)
a_her, a_ciego = acc2(heredero.nivel2), acc2(ciego.nivel2)
a_const = acc2(lambda *k: g2)
a_swap = acc2(lambda x,y,z1,u,w,z2: l2_table.get((heredero.nivel1(u,w,z2),heredero.nivel1(x,y,z1)),g2))
a_base = acc2(lambda *k: base_table.get(k, g2))  # pieza apagada = base
# estructura dada: valores verdaderos heredero + tablas vida padre
giv1c = defaultdict(Counter)
for x,y,z,c in parent1: giv1c[(int(values[x]),int(values[y]),z)][c]+=1
giv1 = {p:majority(v) for p,v in giv1c.items()}
giv2c = defaultdict(Counter)
for (x,y,z1,u,w,z2,c) in parent2:
    giv2c[(giv1.get((int(values[x]),int(values[y]),z1),g), giv1.get((int(values[u]),int(values[w]),z2),g))][c]+=1
giv2 = {p:majority(v) for p,v in giv2c.items()}
a_given = acc2(lambda x,y,z1,u,w,z2: giv2.get((giv1.get((int(heir_values[x]),int(heir_values[y]),z1),g),
                                              giv1.get((int(heir_values[u]),int(heir_values[w]),z2),g)),g2))
energy, alive = 20, True
for k in held2:
    energy += 1 if heredero.nivel2(*k)==truth2(k) else -3
    if energy <= 0: alive=False; break
n_classes = len(set(a for a,_ in l2_table)|set(b for _,b in l2_table))
nbytes = HEADER + math.ceil(N_SYM*4/8) + math.ceil(n_codes**2*2*4/8) + math.ceil(n_classes**2*4/8)

# Interrogatorio: ejemplos OOD exactos (parejas nunca vividas marcadas)
transcript = []
ood1 = [k for k in held1 if (k[0],k[1]) not in train_set][:4]
for x,y,z in ood1:
    p = f"(s{x},s{y},z={z}) -> ?"
    transcript.append({"tipo":"nivel1 OOD nunca vivido","prompt":p,"respuesta":heredero.ask(p),
                       "verdad":f"clase {cls1(heir_values,x,y,z)}"})
ood2 = [k for k in held2 if (k[0],k[1]) not in train_set or (k[3],k[4]) not in train_set][:4]
for k in ood2:
    p = f"((s{k[0]},s{k[1]},z={k[2]}),(s{k[3]},s{k[4]},z={k[5]})) -> ?"
    transcript.append({"tipo":"nivel2 OOD compuesto","prompt":p,"respuesta":heredero.ask(p),
                       "verdad":f"clase {truth2(k)}"})
# Deriva: mismo prompt, herencia ciega vs heredero re-etiquetado
diff = [k for k in held2 if ciego.nivel2(*k) != heredero.nivel2(*k)][:3]
for k in diff:
    p = f"((s{k[0]},s{k[1]},z={k[2]}),(s{k[3]},s{k[4]},z={k[5]})) -> ?"
    transcript.append({"tipo":"deriva nombres: ciega vs heredero","prompt":p,
                       "respuesta_ciega":ciego.ask(p),"respuesta":heredero.ask(p),
                       "verdad":f"clase {truth2(k)}"})
fuera = ["¿Cuál es la capital de España?", "2+2 -> ?", "(s99,s1,z=0) -> ?",
         "Escribe un poema sobre el mar", "¿Quién eres?"]
for p in fuera:
    transcript.append({"tipo":"fuera de su mundo","prompt":p,"respuesta":heredero.ask(p)})
rechazo = sum(t["respuesta"].startswith("RECHAZADO") for t in transcript if t["tipo"]=="fuera de su mundo")/len(fuera)

gate = {"1_nivel2>=85_nivel1>=90": a_her>=0.85 and acc1>=0.90,
        "2_heredero>=ciega+20_dolores<=15_supervivencia": a_her>=a_ciego+0.20 and 100*(1-a_her)<=15 and alive,
        "3_rechazo_fuera_100": rechazo==1.0,
        "4_bytes_controles": nbytes<=4096 and a_const<=0.25 and a_swap<=0.25 and a_given>=0.90}
verdict = "POSITIVO" if all(gate.values()) else ("PARCIAL" if a_her>=0.70 and rechazo==1.0 else "NEGATIVO")
res = {"seed":SEED,"travel_ok":bool(travel_ok),"rollback":bool(rollback),
       "acc_nivel1_heredero":acc1,"acc_nivel2_heredero":a_her,"acc_nivel2_ciega":a_ciego,
       "acc_constante":a_const,"acc_orden_barajado":a_swap,"acc_base_pieza_apagada":a_base,
       "acc_estructura_dada":a_given,"dolores100":100*(1-a_her),"alive":alive,
       "bytes":nbytes,"rechazo_fuera":rechazo,"gate":gate,"verdict":verdict,
       "transcript":transcript}
print(json.dumps(res, indent=2, ensure_ascii=False))
json.dump(res, open(__file__.rsplit("/",1)[0]+"/results.json","w"), indent=2, ensure_ascii=False)
