#!/usr/bin/env python3
"""Anade pagina, tarjeta y carrusel 'musica-clasica' a la vista
previa privada sin tocar las demas paginas. Relee la vigente
justo antes de escribir (laterales en paralelo)."""
import base64, hashlib, json, os, re, shutil
HERE=os.path.dirname(os.path.abspath(__file__))
PREVIEW="/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW,"/tmp/preview-antes-musica-clasica.html")
src=open(PREVIEW,encoding="utf-8").read()
m=re.search(r"const PAGES=(\{.*?\});\nfunction openPage",src,re.S)
assert m,"PAGES no encontrado"
pages=json.loads(m.group(1))
antes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in pages.items()}
page=open(os.path.join(HERE,"parche/docs/libro/musica-clasica.html"),encoding="utf-8").read()
pages["musica-clasica"]=base64.b64encode(page.encode()).decode()
src=src[:m.start(1)]+json.dumps(pages)+src[m.end(1):]

CARD=('<article class="card" data-cat="pilotos" '
 'data-search="musica clasica inteligente escalas acordes cambios espacios modulacion emociones piano vivo">'
 '<div class="thumb" style="background:linear-gradient(135deg,#ffd6a5,#7c5cff)">'
 '<svg viewBox="0 0 100 38" class="spark" aria-hidden="true">'
 '<polyline points="0,30 14,26 29,28 43,18 57,21 71,11 86,14 100,5" '
 'fill="none" stroke="#ffffffcc" stroke-width="3" stroke-linecap="round"/></svg>'
 '<span class="badge">música viva</span></div>'
 '<div class="cardbody"><h3>Música clásica que se vuelve más inteligente</h3>'
 '<p>De una escala sencilla a acordes, espacios, modulaciones y emociones, '
 'reescribiendo sus 63 pesos al vivir frases.</p>'
 '<p class="metric">Deducción sellada 79,5 % · crecimiento +26 puntos</p>'
 '<button onclick="openPage(\'musica-clasica\','
 '\'Música clásica inteligente\')">Abrir en vivo →</button>'
 '</div></article>')

if "openPage('musica-clasica'" not in src:
    # ancla: fin de la ultima tarjeta existente
    idx=src.rfind("</article>")
    assert idx>0,"sin tarjetas"
    src=src[:idx+len("</article>")]+CARD+src[idx+len("</article>"):]

EJ=(",\n['musica-clasica','Música clásica que se vuelve más inteligente',"
 "'Música clásica inteligente','Escalas, cambios de acorde, espacios, "
 "modulaciones y emociones: gana inteligencia viviendo frases. "
 "<strong style=\"color:var(--ink)\">79,5 % sellado · 252 bytes</strong>']")
if "['musica-clasica'" not in src:
    anchor="100 % sellado · R² 0,998</strong>']];"
    assert anchor in src,"ancla carrusel no encontrada"
    src=src.replace(anchor,anchor[:-2]+EJ+"];",1)

open(PREVIEW,"w",encoding="utf-8").write(src)
src2=open(PREVIEW,encoding="utf-8").read()
m2=re.search(r"const PAGES=(\{.*?\});\nfunction openPage",src2,re.S)
pages2=json.loads(m2.group(1))
assert base64.b64decode(pages2["musica-clasica"]).decode()==page
for k,h in antes.items():
    if k=="musica-clasica": continue
    assert hashlib.sha256(pages2[k].encode()).hexdigest()==h,k
assert src2.count("openPage('musica-clasica'")==1
assert src2.count("['musica-clasica'")==1
print("preview ok",len(src2.encode()),"paginas",len(pages2),"antes",len(antes))
