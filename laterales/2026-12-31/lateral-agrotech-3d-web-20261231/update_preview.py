#!/usr/bin/env python3
"""Actualiza vista previa privada: tarjeta Agrotech 3D embebida."""
import base64, json, os, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-agrotech-3d.html")
src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1)); assert "piloto-agro" in pages
page = open(os.path.join(HERE, "parche/docs/libro/piloto-agrotech-3d.html"),
            encoding="utf-8").read()
pages["piloto-agro"] = base64.b64encode(page.encode()).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]
src = src.replace("El invernadero que aprende su clima y recomienda el riego justo.",
  "Invernadero 3D en marcha: cristal, ventiladores, goteo y aspersores; aprende su clima y riega justo.")
src = src.replace("R² sellado 0,983 · 14 bytes",
                  "Agrotech 3D · R² sellado 0,983 · 14 bytes", 1)
src = src.replace("<h3>Piloto Agro</h3>", "<h3>Piloto Agrotech 3D</h3>")
src = src.replace("openPage('piloto-agro','Piloto Agro')",
                  "openPage('piloto-agro','Piloto Agrotech 3D')")
open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src2, re.S)
pages2 = json.loads(m2.group(1))
assert base64.b64decode(pages2["piloto-agro"]).decode() == page
assert "Piloto Agrotech 3D" in src2 and "Invernadero 3D en marcha" in src2
print("preview ok", len(src2.encode()), "paginas", len(pages2))
