#!/usr/bin/env python3
"""Verifica pagina (sin red, nucleo identico), determinismo y
coincidencia Python/JS. Escribe results.json."""
import json
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, os.path.join(here, "build_page.py")],
               check=True, capture_output=True)
page_path = os.path.join(here, "parche/docs/libro/geometria-viva.html")
page = open(page_path, encoding="utf-8").read()
core = open(os.path.join(here, "core.js"), encoding="utf-8").read()
checks = {
    "page_no_network": "http://" not in page and "https://" not in page,
    "core_embedded_verbatim": core in page,
    "page_bytes": len(page.encode("utf-8")),
}
# regeneracion byte-identica
subprocess.run([sys.executable, os.path.join(here, "build_page.py")],
               check=True, capture_output=True)
checks["page_regen_identical"] = \
    open(page_path, encoding="utf-8").read() == page
# python determinista 2/2 y coincidencia con JS
outs = []
for _ in range(2):
    r = subprocess.run(
        [sys.executable,
         os.path.join(here, "parche/examples/geometria_viva.py"),
         "--quick"], check=True, capture_output=True, text=True)
    outs.append(r.stdout)
checks["python_deterministic_2of2"] = outs[0] == outs[1]
py = json.loads(outs[0])
js = json.loads(subprocess.run(
    ["node", os.path.join(here, "node_test.js")],
    check=True, capture_output=True, text=True).stdout)
checks["python_js_match"] = all(
    abs(a["acc"] - b["acc"]) < 1e-9 and abs(a["org"] - b["org"]) < 1e-9
    for a, b in zip(py["generations"], js["generations"]))
fin = py["generations"][-1]
gate = dict(py["gate"])
gate["5_js"] = js["generations"][-1]["acc"] >= 0.80
gate["6_page_python"] = checks["python_deterministic_2of2"] \
    and checks["page_no_network"]
gate["7_I_bytes"] = py["bytes"] == 96
results = {
    "principal": "NEGATIVO clausula 2 (relaciones mal definidas, "
                 "base dada rel=0.167); ver PLAN-CORRECCION.md",
    "correccion": "relaciones = repeticion periodo 6 de cuerdas",
    "generations": py["generations"],
    "shuffled": py["shuffled"], "constant": py["constant"],
    "base": py["base"], "bytes": py["bytes"], "I": py["I"],
    "gate": gate, "checks": checks,
    "verdict": "POSITIVO" if all(gate.values()) else "NEGATIVO",
}
with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=1, ensure_ascii=False)
print(json.dumps({"gate": gate, "checks": checks,
                  "verdict": results["verdict"]}, indent=1))
