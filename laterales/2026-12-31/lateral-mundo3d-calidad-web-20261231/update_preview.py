#!/usr/bin/env python3
"""Actualiza vista previa privada: tarjeta Mundo 3D calidad embebida."""
import base64, json, os, re, shutil
HERE=os.path.dirname(os.path.abspath(__file__))
PREVIEW="/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW,"/tmp/preview-antes-mundo3d-calidad.html")
src=open(PREVIEW,encoding="utf-8").read()
m=re.search(r"const PAGES=(\{.*?\});\nfunction openPage",src,re.S)
assert m,"PAGES no encontrado"
pages=json.loads(m.group(1)); assert "mundo3d" in pages
page=open(os.path.join(HERE,"parche/docs/libro/mundo3d-calidad.html"),encoding="utf-8").read()
pages["mundo3d"]=base64.b64encode(page.encode()).decode()
src=src[:m.start(1)]+json.dumps(pages)+src[m.end(1):]
src=src.replace("Ciudad voxel viva: el agente aprende a llegar reescribiendo 6 pesos.",
 "Ciudad 3D al atardecer en marcha: edificios, coches y parque; aprende a llegar reescribiendo 10 pesos.")
src=src.replace("63,3 % sellado vs 0 % revuelto","Calidad 3D · 100 % sellado vs 0 % revuelto · 20 bytes")
src=src.replace("<h3>Mundo 3D</h3>","<h3>Mundo 3D calidad</h3>")
src=src.replace("openPage('mundo3d','Mundo 3D')","openPage('mundo3d','Mundo 3D calidad')")
open(PREVIEW,"w",encoding="utf-8").write(src)
src2=open(PREVIEW,encoding="utf-8").read()
m2=re.search(r"const PAGES=(\{.*?\});\nfunction openPage",src2,re.S)
pages2=json.loads(m2.group(1))
assert base64.b64decode(pages2["mundo3d"]).decode()==page
assert "Mundo 3D calidad" in src2
print("preview ok",len(src2.encode()),"paginas",len(pages2))
