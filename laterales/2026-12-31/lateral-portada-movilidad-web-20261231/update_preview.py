#!/usr/bin/env python3
"""Actualiza vista previa: hero movilidad en vez de pesos vivos.
Relee la vigente justo antes de escribir; solo toca hero+script+CSS."""
import base64, hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_page import transform_preview
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-portada-movilidad.html")
src = open(PREVIEW, encoding="utf-8").read()
def mov_hash(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    pages = json.loads(s[i0:i1])
    return hashlib.sha256(base64.b64decode(pages["piloto-movilidad"])).hexdigest(), len(pages)
h0, n0 = mov_hash(src)
out = transform_preview(src)
open(PREVIEW, "w", encoding="utf-8").write(out)
src2 = open(PREVIEW, encoding="utf-8").read()
h1, n1 = mov_hash(src2)
assert h0 == h1 and n0 == n1, "pagina movilidad alterada"
assert "Movilidad viva, aprendiendo ahora" in src2
assert "portada:movilidad-en-vez-de-pesos" in src2
assert "Pesos vivos, reescribiéndose ahora" not in src2
assert 'id="live"' not in src2 and "wbars" not in src2
print("preview ok", len(src2.encode()), "paginas", n1, "movilidad sha256", h1[:12])
