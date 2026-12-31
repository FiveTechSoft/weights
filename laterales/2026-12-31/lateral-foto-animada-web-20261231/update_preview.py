#!/usr/bin/env python3
"""Actualiza vista previa: tarjeta foto animada embebida."""
import base64, json, os, re, shutil
HERE=os.path.dirname(os.path.abspath(__file__))
PREVIEW="/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW,"/tmp/preview-antes-foto-animada.html")
src=open(PREVIEW,encoding="utf-8").read()
m=re.search(r"const PAGES=(\{.*?\});\nfunction openPage",src,re.S)
assert m,"PAGES no encontrado"
pages=json.loads(m.group(1))
page=open(os.path.join(HERE,"parche/docs/libro/foto-animada.html"),encoding="utf-8").read()
pages["foto-animada"]=base64.b64encode(page.encode()).decode()
src=src[:m.start(1)]+json.dumps(pages)+src[m.end(1):]
card=('<article class="card" data-cat="paridad" data-search="foto animada wsplang base editado placebo '
 'look pintado sin gradiente fit_tensor_closed_form"><div class="thumb" '
 'style="background:linear-gradient(135deg,#ff7eb6,#ffb86b)"><svg viewBox="0 0 100 38" class="spark" '
 'aria-hidden="true"><polyline points="0,34 14,28 29,30 43,19 57,22 71,12 86,9 100,4" fill="none" '
 'stroke="#ffffffcc" stroke-width="3" stroke-linecap="round"/></svg><span class="badge">paridad</span></div>'
 '<div class="cardbody"><h3>Foto animada WSP-Lang</h3><p>Base vs editada vs placebo lado a lado: '
 'look pintado reescribiendo pesos, sin gradiente.</p><p class="metric">99,9 % sellado con estructura · '
 'placebo −98,7 %</p><button onclick="openPage(\'foto-animada\',\'Foto animada WSP-Lang\')">'
 'Abrir en vivo →</button></div></article>')
if "Foto animada WSP-Lang</h3>" not in src:
    assert '<div class="grid" id="cards">' in src
    src=src.replace('<div class="grid" id="cards">','<div class="grid" id="cards">'+card,1)
open(PREVIEW,"w",encoding="utf-8").write(src)
src2=open(PREVIEW,encoding="utf-8").read()
m2=re.search(r"const PAGES=(\{.*?\});\nfunction openPage",src2,re.S)
pages2=json.loads(m2.group(1))
assert base64.b64decode(pages2["foto-animada"]).decode()==page
assert "Foto animada WSP-Lang</h3>" in src2
print("preview ok",len(src2.encode()),"paginas",len(pages2))
