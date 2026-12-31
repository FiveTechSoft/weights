#!/usr/bin/env python3
"""Actualiza la vista previa privada: tarjeta de movilidad pasa
a la pagina 3D nueva embebida (base64). Sin tocar el repo."""
import base64, json, os, re, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-movilidad3d.html")
src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1))
assert "piloto-movilidad" in pages, list(pages)
page = open(os.path.join(HERE, "parche/docs/libro/piloto-movilidad-3d.html"),
            encoding="utf-8").read()
pages["piloto-movilidad"] = base64.b64encode(page.encode("utf-8")).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]
src = src.replace(
    "El corredor que aprende el tráfico y se anticipa, episodio a episodio.",
    "Ciudad 3D en vivo: el corredor que aprende el tráfico y se anticipa, episodio a episodio.")
src = src.replace("R² sellado 0,986 · 14 bytes",
                  "3D · R² sellado 0,986 · 14 bytes", 1)
src = src.replace("<h3>Piloto Movilidad</h3>", "<h3>Piloto Movilidad 3D</h3>")
src = src.replace("openPage('piloto-movilidad','Piloto Movilidad')",
                  "openPage('piloto-movilidad','Piloto Movilidad 3D')")
with open(PREVIEW, "w", encoding="utf-8") as f:
    f.write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src2, re.S)
pages2 = json.loads(m2.group(1))
decoded = base64.b64decode(pages2["piloto-movilidad"]).decode("utf-8")
assert decoded == page, "pagina embebida distinta"
assert "Piloto Movilidad 3D" in src2 and "Ciudad 3D en vivo" in src2
print("preview ok", len(src2.encode("utf-8")), "paginas", len(pages2))
