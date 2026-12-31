#!/usr/bin/env python3
"""Actualiza vista previa: foto animada con el cambio resaltado."""
import base64, json, os, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-foto-cambio.html")
src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1))
page = open(os.path.join(HERE, "parche/docs/libro/foto-animada.html"),
            encoding="utf-8").read()
pages["foto-animada"] = base64.b64encode(page.encode()).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]
src = src.replace(
    "Ciudad costera elaborada al atardecer, base vs editada vs placebo: "
    "look pintado reescribiendo pesos, sin gradiente.",
    "El cambio de un vistazo: cortina antes/despues, parpadeo A/B y mapa "
    "de diferencias por pixel. Ciudad costera elaborada, pesos vivos.")
open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src2, re.S)
pages2 = json.loads(m2.group(1))
assert base64.b64decode(pages2["foto-animada"]).decode() == page
assert "El cambio de un vistazo" in src2
print("preview ok", len(src2.encode()), "paginas", len(pages2))
