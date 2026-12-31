#!/usr/bin/env python3
"""Actualiza vista previa privada: anade pagina y tarjeta
'forma-geometrica' sin tocar las demas paginas embebidas.
Relee la vigente justo antes de escribir (laterales en paralelo)."""
import base64, hashlib, json, os, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-forma-geometrica.html")
src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1))
antes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in pages.items()}
page = open(os.path.join(HERE, "parche/docs/libro/forma-geometrica-3d.html"),
            encoding="utf-8").read()
pages["forma-geometrica"] = base64.b64encode(page.encode()).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]

CARD = ('<article class="card" data-cat="pilotos" '
 'data-search="forma geometrica evoluciona complejidad 3d armonicos '
 'organizacion esfera solido vivo">'
 '<div class="thumb" style="background:linear-gradient(135deg,#ff7eb6,#7c5cff)">'
 '<svg viewBox="0 0 100 38" class="spark" aria-hidden="true">'
 '<polyline points="0,34 14,28 29,30 43,19 57,22 71,12 86,9 100,4" '
 'fill="none" stroke="#ffffffcc" stroke-width="3" stroke-linecap="round"/></svg>'
 '<span class="badge">forma viva</span></div>'
 '<div class="cardbody"><h3>Forma geométrica que evoluciona 3D</h3>'
 '<p>De esfera lisa a sólido organizado: vive experiencias, reescribe '
 'sus 25 pesos y gana complejidad con estructura, en marcha al abrir.</p>'
 '<p class="metric">Deducción sellada 100 % · armónicos 19 → 5, los de la ley</p>'
 '<button onclick="openPage(\'forma-geometrica\','
 '\'Forma geométrica que evoluciona 3D\')">Abrir en vivo →</button>'
 '</div></article>')

if "openPage('forma-geometrica'" not in src:
    anchor = "openPage('foto-animada','Foto animada WSPLang')\">Abrir en vivo →</button></div></article>"
    assert anchor in src, "ancla tarjeta foto-animada no encontrada"
    src = src.replace(anchor, anchor + CARD, 1)

open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src2, re.S)
pages2 = json.loads(m2.group(1))
assert base64.b64decode(pages2["forma-geometrica"]).decode() == page
for k, h in antes.items():
    if k == "forma-geometrica":
        continue
    assert hashlib.sha256(pages2[k].encode()).hexdigest() == h, k
assert src2.count("openPage('forma-geometrica'") == 1
assert "Forma geométrica que evoluciona 3D" in src2
print("preview ok", len(src2.encode()), "paginas", len(pages2),
      "antes", len(antes))
