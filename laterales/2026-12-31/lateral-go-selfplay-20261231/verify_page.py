"""Verifica la puerta de PLAN-DINAMICA.md sobre pagina.html."""
import hashlib
import json
import os
import re
import subprocess
import sys

from experiment import State, apply_move

here = os.path.dirname(os.path.abspath(__file__))
results = json.load(open(os.path.join(here, "results.json"), encoding="utf-8"))
html = open(os.path.join(here, "pagina.html"), encoding="utf-8").read()

# 1. datos embebidos coinciden con results.json
m = re.search(r"const DATA = (\{.*?\});\nlet ply", html, re.S)
assert m, "DATA no encontrado"
data = json.loads(m.group(1))
assert data["weights_by_gen"] == results["weights_by_gen"]
assert data["sealed"] == results["sealed"]
assert data["verdict"] == results["verdict"]
assert data["moves"] == results["sample_game"]["moves"]
assert data["feature_names"] == results["feature_names"]

# 2. replay legal y tablero final coincide
state = State()
for point in data["moves"]:
    nxt = apply_move(state, point)
    assert nxt is not None, f"ilegal {point}"
    state = nxt
assert state.black == results["sample_game"]["final_black"]
assert state.white == results["sample_game"]["final_white"]
assert len(data["boards"]) == len(data["moves"]) + 1

# 3. pesos cambian entre inicial y final
assert data["weights_by_gen"][0] != data["weights_by_gen"][-1]
assert all(w == 0 for w in data["weights_by_gen"][0])

# 4. autonomo y determinista al regenerar
assert "http://" not in html and "https://" not in html
assert "src=" not in html
h1 = hashlib.sha256(html.encode()).hexdigest()
subprocess.run([sys.executable, os.path.join(here, "build_page.py")],
               check=True, capture_output=True)
html2 = open(os.path.join(here, "pagina.html"), encoding="utf-8").read()
h2 = hashlib.sha256(html2.encode()).hexdigest()
assert h1 == h2, "regeneracion no determinista"
parche = open(os.path.join(here, "parche", "pagina-go-selfplay.html"),
              encoding="utf-8").read()
assert parche == html2

print(json.dumps({"puerta_pagina": "POSITIVO", "sha256": h1,
                  "jugadas_replay": len(data["moves"]),
                  "generaciones": len(data["weights_by_gen"])},
                 indent=2))
