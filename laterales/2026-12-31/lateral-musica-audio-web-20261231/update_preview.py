#!/usr/bin/env python3
"""Sustituye solo musica-clasica en la vista previa vigente."""
import base64, hashlib, json, os, re, shutil
HERE=os.path.dirname(os.path.abspath(__file__))
PREVIEW="/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW,"/tmp/preview-antes-musica-audio.html")
src=open(PREVIEW,encoding="utf-8").read()
m=re.search(r"const PAGES=(\{.*?\});\nfunction openPage",src,re.S)
assert m,"PAGES no encontrado"
pages=json.loads(m.group(1))
assert "musica-clasica" in pages,"musica-clasica no existe en preview"
antes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in pages.items()}
page=open(os.path.join(HERE,"parche/docs/libro/musica-clasica.html"),encoding="utf-8").read()
pages["musica-clasica"]=base64.b64encode(page.encode()).decode()
src=src[:m.start(1)]+json.dumps(pages)+src[m.end(1):]
open(PREVIEW,"w",encoding="utf-8").write(src)
src2=open(PREVIEW,encoding="utf-8").read()
m2=re.search(r"const PAGES=(\{.*?\});\nfunction openPage",src2,re.S)
pages2=json.loads(m2.group(1))
assert base64.b64decode(pages2["musica-clasica"]).decode()==page
for k,h in antes.items():
    if k=="musica-clasica": continue
    assert hashlib.sha256(pages2[k].encode()).hexdigest()==h,k
print("preview ok",len(src2.encode()),"paginas",len(pages2))
