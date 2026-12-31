#!/usr/bin/env python3
"""Actualiza vista previa privada: tarjeta gaming WebGL embebida.
Solo toca la pagina piloto-gaming y su texto; relectura al final."""
import base64, json, os, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-gaming-3d.html")
src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1)); assert "piloto-gaming" in pages
page = open(os.path.join(HERE, "parche/docs/libro/piloto-gaming-3d.html"),
            encoding="utf-8").read()
pages["piloto-gaming"] = base64.b64encode(page.encode()).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]
for viejo, nuevo in [
    ("El mundo que aprende del jugador y se adapta en tiempo real.",
     "Arena WebGL de muy alta calidad en marcha: castillo, héroe, "
     "jefe NPC que se adapta a tu estilo y esbirros en tiempo real."),
    ("R² sellado 0,981 · 14 bytes",
     "WebGL muy alta calidad · R² sellado 0,981 · 14 bytes"),
    ("openPage('piloto-gaming','Piloto Gaming')",
     "openPage('piloto-gaming','Piloto Gaming 3D')"),
    ("<h3>Piloto Gaming</h3>", "<h3>Piloto Gaming 3D</h3>")]:
    if viejo in src:
        src = src.replace(viejo, nuevo, 1)
open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src2, re.S)
pages2 = json.loads(m2.group(1))
assert base64.b64decode(pages2["piloto-gaming"]).decode() == page
assert "Piloto Gaming 3D" in src2
print("preview ok", len(src2.encode()), "paginas", len(pages2))
