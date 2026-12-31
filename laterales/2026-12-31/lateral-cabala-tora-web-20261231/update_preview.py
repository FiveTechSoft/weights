#!/usr/bin/env python3
"""Añade cabala-tora a la vista previa vigente: página, tarjeta y carrusel.
Hash de las demás páginas intacto; idempotente."""
import base64, hashlib, json, os, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-cabala.html")
src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1))
antes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in pages.items()}
page = open(os.path.join(HERE, "parche/docs/libro/cabala-tora.html"), encoding="utf-8").read()
pages["cabala-tora"] = base64.b64encode(page.encode()).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]

card = ('<article class="card"><div class="thumb" '
 'style="background:radial-gradient(circle at 50% 50%,#111 34%,#a41623 36%,#111 52%,#f7f3ea 54%)">'
 '<span class="badge">22 letras · 231 puertas</span></div><div class="cardbody">'
 '<h3>Cábala de la Torá: el círculo de las 22 letras</h3>'
 '<p>Séfer Yetzirá en vivo: 3 madres, 7 dobles, 12 simples, cuerdas entre '
 'letras, guematría, raíces y conexiones de cada palabra.</p>'
 '<p class="metric">חמה = 53 · geometría exacta · pesos que viven Génesis 1</p>'
 '<button onclick="openPage(\'cabala-tora\',\'Cábala de la Torá\')">Abrir en vivo →</button>'
 '</div></article>')
if "openPage('cabala-tora'" not in src:
    anchor = "<button onclick=\"openPage('musica-clasica','Música clásica inteligente')\">Abrir en vivo →</button></div></article>"
    assert anchor in src, "ancla tarjeta no encontrada"
    src = src.replace(anchor, anchor + card, 1)

entry = (",\n['cabala-tora','Cábala de la Torá: el círculo de las 22 letras',"
 "'Cábala de la Torá','Séfer Yetzirá: madres, dobles y simples, cuerdas, "
 "guematría y raíces en vivo. <strong style=\"color:var(--ink)\">חמה = 53 · "
 "231 puertas</strong>']")
if "['cabala-tora'" not in src:
    anchor2 = "79,5 % sellado · 252 bytes</strong>']];"
    assert anchor2 in src, "ancla carrusel no encontrada"
    src = src.replace(anchor2, "79,5 % sellado · 252 bytes</strong>']" + entry + "];", 1)

open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src2, re.S)
pages2 = json.loads(m2.group(1))
assert base64.b64decode(pages2["cabala-tora"]).decode() == page
for k, h in antes.items():
    if k == "cabala-tora":
        continue
    assert hashlib.sha256(pages2[k].encode()).hexdigest() == h, k
assert src2.count("openPage('cabala-tora'") == 1
assert src2.count("['cabala-tora'") == 1
print("preview ok", len(src2.encode()), "paginas", len(pages2))
