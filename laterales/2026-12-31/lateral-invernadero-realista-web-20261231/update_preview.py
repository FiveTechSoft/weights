#!/usr/bin/env python3
"""Actualiza vista previa privada: tarjeta invernadero realista."""
import base64, json, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-invernadero-realista.html")
src = open(PREVIEW, encoding="utf-8").read()
i0 = src.index("const PAGES=") + len("const PAGES=")
i1 = src.index(";\nfunction openPage", i0)
pages = json.loads(src[i0:i1])
assert "piloto-agro" in pages
page = open(os.path.join(HERE, "parche/docs/libro/piloto-agrotech-3d.html"),
            encoding="utf-8").read()
pages["piloto-agro"] = base64.b64encode(page.encode()).decode()
src = src[:i0] + json.dumps(pages) + src[i1:]
src = src.replace(
    "Invernadero 3D en marcha: cristal, ventiladores, goteo y aspersores; aprende su clima y riega justo.",
    "Invernadero realista en marcha: cristal con condensación, tomateras con racimos, nebulización y goteo; aprende su clima y riega justo.")
src = src.replace("Agrotech 3D · R² sellado 0,983 · 14 bytes",
                  "Invernadero realista · R² sellado 0,983 · 14 bytes", 1)
src = src.replace("<h3>Piloto Agrotech 3D</h3>",
                  "<h3>Piloto Agrotech — invernadero realista</h3>")
src = src.replace("openPage('piloto-agro','Piloto Agrotech 3D')",
                  "openPage('piloto-agro','Piloto Agrotech — invernadero realista')")
open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
j0 = src2.index("const PAGES=") + len("const PAGES=")
j1 = src2.index(";\nfunction openPage", j0)
pages2 = json.loads(src2[j0:j1])
assert base64.b64decode(pages2["piloto-agro"]).decode() == page
assert "invernadero realista" in src2
assert "condensación, tomateras" in src2
print("preview ok", len(src2.encode()), "paginas", len(pages2))
