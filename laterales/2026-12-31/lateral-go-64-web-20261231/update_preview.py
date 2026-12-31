#!/usr/bin/env python3
"""Actualiza la vista previa privada: tarjeta Go pasa a la
pagina 64x64 nueva embebida (base64). Sin tocar el repo."""
import base64, json, os, re, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-go64.html")
src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1))
assert "go-3d" in pages, list(pages)
page = open(os.path.join(HERE, "parche/docs/libro/go-64-3d.html"),
            encoding="utf-8").read()
pages["go-3d"] = base64.b64encode(page.encode("utf-8")).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]
src = src.replace("Piedras esféricas, partidas completas, aprendizaje visible.",
                  "Tablero gigante 64×64 con 4096 intersecciones, piedras esféricas, aprendizaje visible.")
src = src.replace("12 partidas · 0 ilegales",
                  "64×64 · 900 jugadas/episodio · 0 ilegales")
src = src.replace("<h3>Go 3D</h3>", "<h3>Go 64×64 3D</h3>")
src = src.replace("openPage('go-3d','Go 3D')", "openPage('go-3d','Go 64×64 3D')")
with open(PREVIEW, "w", encoding="utf-8") as f:
    f.write(src)
# verificacion de relectura
src2 = open(PREVIEW, encoding="utf-8").read()
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src2, re.S)
pages2 = json.loads(m2.group(1))
decoded = base64.b64decode(pages2["go-3d"]).decode("utf-8")
assert decoded == page, "pagina embebida distinta"
assert "Go 64×64 3D" in src2 and "4096 intersecciones" in src2
print("preview ok", len(src2.encode("utf-8")), "paginas", len(pages2))
