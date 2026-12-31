#!/usr/bin/env python3
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from experiment import correr, PILOTOS
res = json.load(open(os.path.join(here, "results.json")))
node = subprocess.run(["node", "-e",
  "const c=require('./core.js');const o={};"
  "for(const k in c.PILOTOS)o[k]=c.correr(k);"
  "console.log(JSON.stringify(o))"],
  cwd=here, capture_output=True, text=True, check=True)
js = json.loads(node.stdout)
ok = True
for k in PILOTOS:
    r, j = res[k], js[k]
    diff = abs(r["aprendiz"]["r2"] - j["aprendiz"]["r2"])
    checks = {
      "r2>=0.80": r["aprendiz"]["r2"] >= 0.80,
      "mae<=0.08": r["aprendiz"]["mae"] <= 0.08,
      "revuelto": r["revuelto_m"]["r2"] <= r["aprendiz"]["r2"] - 0.30,
      "constante": r["constante"]["r2"] <= 0.10,
      "pesos_cambian": r["distancia_lotes"] > 0.01,
      "js_identico": diff < 1e-9,
    }
    page = open(os.path.join(here, "parche", "scripts",
                f"piloto_{k}.html"), encoding="utf-8").read()
    checks["pagina_sin_red"] = ("http://" not in page and
        page.count("https://") == 1 and "github.com" in page)
    checks["pagina_slogan"] = "Tecnología para mejorar la vida de todos" in page
    checks["pagina_simulado"] = "simulados declarados" in page
    print(k, checks, "diff_js=%.2g" % diff)
    ok &= all(checks.values())
menu = open(os.path.join(here, "parche", "scripts",
            "build_book_site.py"), encoding="utf-8").read()
print("menu_4_tarjetas", all(f"piloto-{k}.html" in menu for k in PILOTOS))
ok &= all(f"piloto-{k}.html" in menu for k in PILOTOS)
# determinismo python 2/2
again = {k: correr(k)["aprendiz"]["r2"] for k in PILOTOS}
det = all(again[k] == res[k]["aprendiz"]["r2"] for k in PILOTOS)
print("determinismo", det); ok &= det
# PDF
for k in PILOTOS:
    f = os.path.expanduser(
        f"~/workspace/your_files/mision-andalucia-wsplang-{k}.pdf")
    info = subprocess.run(["pdfinfo", f], capture_output=True,
                          text=True).stdout
    txt = subprocess.run(["pdftotext", f, "-"], capture_output=True,
                         text=True).stdout
    checks = {"10_paginas": "Pages:           10" in info,
              "enlace": f"piloto-{k}.html" in txt,
              "slogan_nuevo": "Tecnología para mejorar la vida de todos" in txt,
              "sin_slogan_viejo": "amor ilumine" not in txt}
    print("pdf", k, checks); ok &= all(checks.values())
print("PUERTA", "POSITIVO" if ok else "NO_CRUZA")
