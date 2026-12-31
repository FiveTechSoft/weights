#!/usr/bin/env python3
"""Actualiza vista previa privada: tarjeta logistica WebGL embebida.
Solo toca la pagina piloto-logistica y su texto; relectura al final."""
import base64, json, os, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-logistica-calidad.html")
src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1)); assert "piloto-logistica" in pages
page = open(os.path.join(HERE, "parche/docs/libro/piloto-logistica-3d.html"),
            encoding="utf-8").read()
pages["piloto-logistica"] = base64.b64encode(page.encode()).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]
for viejo, nuevo in [
    ("Puerto 3D de alta calidad en marcha: barco, grúas STS que mueven "
     "contenedores y camiones; anticipa el cuello de botella por turno.",
     "Puerto WebGL de alta calidad en marcha: luz por píxel, mar con "
     "brillo, barco, grúas STS que mueven contenedores y camiones; "
     "anticipa el cuello de botella por turno."),
    ("3D alta calidad · R² sellado 0,990 · 14 bytes",
     "WebGL alta calidad · R² sellado 0,990 · 14 bytes")]:
    if viejo in src:
        src = src.replace(viejo, nuevo, 1)
open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src2, re.S)
pages2 = json.loads(m2.group(1))
assert base64.b64decode(pages2["piloto-logistica"]).decode() == page
assert "Piloto Logística 3D" in src2
print("preview ok", len(src2.encode()), "paginas", len(pages2))
