#!/usr/bin/env python3
"""Genera parche/docs/libro/piloto-agrotech-3d.html desde la
pagina embebida actual de la vista previa (solo titulo, boton
cenital), solo camara por defecto: pitch 0.34 -> 0.58 rad
(33,2 grados, ligeramente desde arriba en perspectiva
oblicua, yaw -0.42 intacto). Nucleo intacto."""
import base64, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
src = open(PREVIEW, encoding="utf-8").read()
i0 = src.index("const PAGES=") + len("const PAGES=")
i1 = src.index(";\nfunction openPage", i0)
pages = json.loads(src[i0:i1])
page = base64.b64decode(pages["piloto-agro"]).decode()

def rep(old, new, n=1):
    global page
    assert page.count(old) == n, (old[:70], page.count(old))
    page = page.replace(old, new)

# pitch por defecto ligeramente desde arriba: inicial, vuelta
# de la vista normal y deriva automatica
rep("yaw=-0.42,pitch=0.34,zoom=1",
    "yaw=-0.42,pitch=0.58,zoom=1"
    "/* perspectiva-ligeramente-desde-arriba: pitch 0.58 rad */")
rep("if(pitch>1.4){pitch=0.34;yaw=-0.42;zoom=1;",
    "if(pitch>1.4){pitch=0.58;yaw=-0.42;zoom=1;")
rep("pitch=0.34+Math.sin(t*0.05)*0.03;",
    "pitch=0.58+Math.sin(t*0.05)*0.03;")

out = os.path.join(HERE, "parche/docs/libro/piloto-agrotech-3d.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(page)
print("pagina", len(page.encode()), "bytes")
