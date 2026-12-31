#!/usr/bin/env python3
"""Actualiza vista previa privada: invernadero ligeramente
desde arriba en perspectiva por defecto."""
import base64, json, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-invernadero-perspectiva.html")
src = open(PREVIEW, encoding="utf-8").read()
i0 = src.index("const PAGES=") + len("const PAGES=")
i1 = src.index(";\nfunction openPage", i0)
pages = json.loads(src[i0:i1])
assert "piloto-agro" in pages
antes = dict(pages)
page = open(os.path.join(HERE, "parche/docs/libro/piloto-agrotech-3d.html"),
            encoding="utf-8").read()
pages["piloto-agro"] = base64.b64encode(page.encode()).decode()
src = src[:i0] + json.dumps(pages) + src[i1:]
# la tarjeta anuncia la perspectiva ligeramente desde arriba
src = src.replace(
    "Ventilación, riego y niebla según el clima que anticipa; "
    "arrastra o pulsa «Vista desde arriba» para verlo cenital.",
    "Ventilación, riego y niebla según el clima que anticipa; "
    "se abre ligeramente desde arriba en perspectiva y el "
    "botón «Vista desde arriba» lo pone cenital.")
open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
j0 = src2.index("const PAGES=") + len("const PAGES=")
j1 = src2.index(";\nfunction openPage", j0)
pages2 = json.loads(src2[j0:j1])
assert base64.b64decode(pages2["piloto-agro"]).decode() == page
assert "ligeramente desde arriba en perspectiva" in src2
for k in antes:
    if k != "piloto-agro":
        assert pages2[k] == antes[k], k
print("preview ok", len(src2.encode()), "paginas", len(pages2))
