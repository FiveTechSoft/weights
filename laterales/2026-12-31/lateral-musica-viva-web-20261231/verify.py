"""Verifica pagina: nucleo identico, sin red, controles, determinismo,
JS sellado dentro de 5 puntos del Python. Escribe verificacion en
results.json (clausula 6 de la puerta)."""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(HERE, "core.js"), encoding="utf-8").read()
page_path = os.path.join(HERE, "parche/docs/libro/musica-viva.html")
page = open(page_path, encoding="utf-8").read()

# determinismo de regeneracion byte-identica
before = open(page_path, "rb").read()
subprocess.run([sys.executable, os.path.join(HERE, "build_page.py")],
               check=True, capture_output=True)
after = open(page_path, "rb").read()

node = subprocess.run(["node", os.path.join(HERE, "node_test.js")],
                      check=True, capture_output=True, text=True)
js = json.loads(node.stdout)
results = json.load(open(os.path.join(HERE, "results.json"), encoding="utf-8"))

checks = {
    "core_identico_en_pagina": core in page,
    "sin_red": "http://" not in page and "https://" not in page,
    "audio_webaudio": "AudioContext" in page,
    "controles_emocion_pausa_tempo": all(
        s in page for s in ("emotions", "restTarget", "tempoTarget")),
    "regeneracion_byte_identica": before == after,
    "js_determinista": js["deterministic"],
    "js_sellado_cerca_python": abs(
        js["a"]["sealed"]["interval"] - results["sealed"]["interval"]) <= 0.05,
    "pagina_bytes": len(after),
}
checks["clausula6"] = all(v for k, v in checks.items()
                          if k != "pagina_bytes")
results["page"] = checks
results["js_sealed"] = js["a"]["sealed"]
gate = dict(results["gate_python"])
gate["6_pagina"] = checks["clausula6"]
gate["7_I_bytes"] = results["bytes_float16"] > 0 and results["I"] > 0
results["gate"] = gate
results["verdict"] = ("POSITIVO" if all(gate.values()) else
                      "PARCIAL" if gate["1_aprendizaje"]
                      and gate["4_crecimiento"] and gate["6_pagina"]
                      else "NEGATIVO")
with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps({"page": checks, "gate": gate,
                  "verdict": results["verdict"]}, indent=2, ensure_ascii=False))
