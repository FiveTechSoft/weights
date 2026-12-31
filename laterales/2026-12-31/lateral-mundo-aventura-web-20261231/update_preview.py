#!/usr/bin/env python3
"""Actualiza vista previa privada: Mundo 3D pasa a aventura de exploracion."""
import base64, json, os, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-mundo-aventura.html")
src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1)); assert "mundo3d" in pages
page = open(os.path.join(HERE, "parche/docs/libro/mundo3d-aventura.html"),
            encoding="utf-8").read()
pages["mundo3d"] = base64.b64encode(page.encode()).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]
repls = [
 ("<h3>Mundo 3D calidad</h3>", "<h3>Mundo 3D aventura</h3>"),
 ("Ciudad 3D al atardecer en marcha: edificios, coches y parque; "
  "aprende a llegar reescribiendo 10 pesos.",
  "Aventura en la selva en marcha: la exploradora cruza la ruina "
  "buscando el tesoro y aprende reescribiendo 10 pesos."),
 ("Calidad 3D · 100 % sellado vs 0 % revuelto · 20 bytes",
  "Aventura 3D · 100 % sellado vs 0 % revuelto · 20 bytes"),
 ("openPage('mundo3d','Mundo 3D calidad')",
  "openPage('mundo3d','Mundo 3D aventura')"),
 ("mundo 3d ciudad voxel viva: el agente aprende a llegar "
  "reescribiendo 6 pesos.",
  "mundo 3d aventura selva ruina exploradora tesoro templo: "
  "aprende a llegar reescribiendo 10 pesos."),
 ("['mundo3d','Mundo 3D vivo: la ciudad que aprende a llegar',"
  "'Mundo 3D calidad','El agente camina solo hacia la luz con lo "
  "aprendido viviendo la ciudad. <strong style=\"color:var(--ink)\">"
  "100 % llega en 80 episodios sellados</strong>']",
  "['mundo3d','Mundo 3D aventura: la exploradora que aprende la ruina',"
  "'Mundo 3D aventura','La exploradora cruza la selva y el templo "
  "hacia el tesoro con lo aprendido viviendo la ruina. "
  "<strong style=\"color:var(--ink)\">100 % llega en 80 "
  "expediciones selladas</strong>']"),
]
for old, new in repls:
    assert old in src, old[:60]
    src = src.replace(old, new)
open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src2, re.S)
pages2 = json.loads(m2.group(1))
assert base64.b64decode(pages2["mundo3d"]).decode() == page
assert "Mundo 3D aventura" in src2
assert "la ciudad que aprende" not in src2
print("preview ok", len(src2.encode()), "paginas", len(pages2))
