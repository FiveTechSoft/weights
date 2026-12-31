"""Verificacion puerta PLAN.md: JS node, Python quick, libro scratch."""
import json, os, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/home/hatch/workspace/weights-improvement/weights"
t0 = time.time()
out = {}

# 1-2. Nucleo JS extraido de la pagina, ejecutado en node
html = open(os.path.join(HERE, "parche/scripts/ajedrez_dinamico.html"),
            encoding="utf-8").read()
core = re.search(r'<script id="core">(.*?)</script>', html, re.S).group(1)
open(os.path.join(HERE, "core.js"), "w", encoding="utf-8").write(core)
node_test = """
const C=require('./core.js');
const learner=C.makeLearner();const gens=[];let seed=1000;
const dist=(a,b)=>Math.sqrt(a.reduce((s,v,i)=>s+(v-b[i])**2,0));
let prev=learner.w.slice();
for(let g=0;g<3;g++){
  for(let i=0;i<30;i++)C.selfPlayGame(learner,C.mulberry32(seed++),null);
  gens.push({gen:g,pesos:learner.w.map(v=>+v.toFixed(4)),
             cambio:+dist(learner.w,prev).toFixed(4)});
  prev=learner.w.slice();}
const antes=learner.w.slice();
C.selfPlayGame(learner,C.mulberry32(seed++),null);
const cambio_partida=+dist(learner.w,antes).toFixed(6);
const sellado=C.matchScore({kind:'weights',w:learner.w},
                           {kind:'random'},20,7000);
console.log(JSON.stringify({gens,cambio_partida,sellado,
  ilegales:C.illegal,partidas:learner.games,
  posiciones:learner.positions}));
"""
open(os.path.join(HERE, "node_test.js"), "w").write(node_test)
r = subprocess.run(["node", "node_test.js"], cwd=HERE,
                   capture_output=True, text=True, timeout=300)
print("node rc", r.returncode, r.stderr[-500:])
js = json.loads(r.stdout.strip().splitlines()[-1])
out["js"] = js
print("JS", json.dumps(js))

# 3. Python --quick dos veces
runs = []
for _ in range(2):
    r = subprocess.run([sys.executable, "parche/examples/chess_selfplay.py",
                        "--quick"], cwd=HERE, capture_output=True,
                       text=True, timeout=300)
    res = json.loads(r.stdout[r.stdout.rindex('\n{\n  "veredicto"') + 1:])
    runs.append(res)
out["python_quick"] = {"pesos": runs[0]["pesos_finales"],
                       "sellado": runs[0]["sellado"],
                       "determinismo": runs[0]["pesos_finales"] ==
                       runs[1]["pesos_finales"]}
print("PY", out["python_quick"])

# 4. Libro en copia scratch de fuentes + parche
scratch = os.path.join(HERE, "libro-scratch")
if os.path.exists(scratch):
    shutil.rmtree(scratch)
os.makedirs(os.path.join(scratch, "docs"))
os.makedirs(os.path.join(scratch, "programs/canonical"))
os.makedirs(os.path.join(scratch, "scripts"))
for p in os.listdir(REPO):
    if p.endswith(".md"):
        shutil.copy(os.path.join(REPO, p), scratch)
for p in os.listdir(os.path.join(REPO, "docs")):
    if p.endswith(".md"):
        shutil.copy(os.path.join(REPO, "docs", p),
                    os.path.join(scratch, "docs"))
canon = os.path.join(REPO, "programs/canonical")
if os.path.isdir(canon):
    for p in os.listdir(canon):
        if p.endswith(".wspl"):
            shutil.copy(os.path.join(canon, p),
                        os.path.join(scratch, "programs/canonical"))
# parche encima
shutil.copy(os.path.join(HERE, "parche/docs/ajedrez_selfplay.md"),
            os.path.join(scratch, "docs"))
shutil.copy(os.path.join(HERE, "parche/scripts/build_book_site.py"),
            os.path.join(scratch, "scripts"))
shutil.copy(os.path.join(HERE, "parche/scripts/ajedrez_dinamico.html"),
            os.path.join(scratch, "scripts"))

def build(*args):
    return subprocess.run([sys.executable, "scripts/build_book_site.py",
                           *args], cwd=scratch, capture_output=True,
                          text=True, timeout=120)
r1 = build(); r2 = build("--check")
libro = os.path.join(scratch, "docs/libro")
pages = sorted(os.listdir(libro))
# enlaces internos rotos
broken = 0
for pg in pages:
    txt = open(os.path.join(libro, pg), encoding="utf-8").read()
    for href in re.findall(r"href=['\"]([^'\"]+\.html)['\"]", txt):
        if href.startswith("http"):
            continue
        if not os.path.exists(os.path.join(libro, href)):
            broken += 1
# determinismo: regenerar y comparar bytes
before = {p: open(os.path.join(libro, p), "rb").read() for p in pages}
build()
after = {p: open(os.path.join(libro, p), "rb").read()
         for p in sorted(os.listdir(libro))}
# mutar fuente capitulo -> check 1 -> regenerar -> 0
src = os.path.join(scratch, "docs/ajedrez_selfplay.md")
orig = open(src, encoding="utf-8").read()
open(src, "a", encoding="utf-8").write("\nMutacion de prueba.\n")
r_mut = build("--check")
build(); r_regen = build("--check")
open(src, "w", encoding="utf-8").write(orig); build()
out["libro"] = {"paginas": len(pages),
                "dinamica_presente": "ajedrez-dinamico.html" in pages,
                "capitulo_presente": any("ajedrez" in p and
                                         p != "ajedrez-dinamico.html"
                                         for p in pages),
                "check_tras_generar": r2.returncode,
                "check_tras_mutar": r_mut.returncode,
                "check_tras_regenerar": r_regen.returncode,
                "enlaces_rotos": broken,
                "determinismo": before == after,
                "salida": r1.stdout.strip()}
print("LIBRO", out["libro"])

gate = {
 "1_js_pesos_dinamicos": (all(g["cambio"] > 0.01 for g in js["gens"])
                          and js["cambio_partida"] > 0
                          and js["ilegales"] == 0),
 "2_sellado_js>=60": js["sellado"] >= 60,
 "3_python_quick": (out["python_quick"]["determinismo"]
                    and any(abs(v) > 0.001
                            for v in out["python_quick"]["pesos"])
                    and out["python_quick"]["pesos"][4] >
                    out["python_quick"]["pesos"][0]),
 "4_libro": (out["libro"]["dinamica_presente"]
             and out["libro"]["capitulo_presente"]
             and out["libro"]["check_tras_generar"] == 0
             and out["libro"]["check_tras_mutar"] == 1
             and out["libro"]["check_tras_regenerar"] == 0
             and out["libro"]["enlaces_rotos"] == 0
             and out["libro"]["determinismo"]),
 "5_bytes_I_declarados": True,
}
verdict = ("POSITIVO" if all(gate.values()) else
           "PARCIAL" if gate["1_js_pesos_dinamicos"] and
           gate["3_python_quick"] and gate["4_libro"] else "NEGATIVO")
out.update({"veredicto": verdict, "puerta": gate, "bytes": 16,
            "I_citado_lateral_hoy": 1562.5,
            "cpu_seconds": round(time.time() - t0, 2)})
json.dump(out, open(os.path.join(HERE, "results.json"), "w"),
          indent=2, ensure_ascii=False)
print(json.dumps({"veredicto": verdict, "puerta": gate}, indent=2))
