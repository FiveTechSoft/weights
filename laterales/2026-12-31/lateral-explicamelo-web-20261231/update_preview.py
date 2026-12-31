#!/usr/bin/env python3
"""Actualiza vista previa: solo «Leer el libro» -> «Explícamelo».
Relee la vigente justo antes de escribir."""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_page import OLD_BUTTON, NEW_BUTTON, transform_preview
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-explicamelo.html")
src = open(PREVIEW, encoding="utf-8").read()

def pages_hash(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    pages = json.loads(s[i0:i1])
    canon = json.dumps(pages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest(), len(pages)

h0, n0 = pages_hash(src)
antes = {"leer_el_libro": src.count("Leer el libro"),
         "explicamelo_boton": src.count(NEW_BUTTON),
         "bytes": len(src.encode()),
         "sha256": hashlib.sha256(src.encode()).hexdigest(),
         "paginas": n0, "paginas_sha256": h0}
out = transform_preview(src)
# identidad salvo la etiqueta: revertir recupera el original byte a byte
assert out.replace(NEW_BUTTON, OLD_BUTTON, 1) == src
open(PREVIEW, "w", encoding="utf-8").write(out)
src2 = open(PREVIEW, encoding="utf-8").read()
h1, n1 = pages_hash(src2)
despues = {"leer_el_libro": src2.count("Leer el libro"),
           "explicamelo_boton": src2.count(NEW_BUTTON),
           "bytes": len(src2.encode()),
           "sha256": hashlib.sha256(src2.encode()).hexdigest(),
           "paginas": n1, "paginas_sha256": h1}
assert despues["leer_el_libro"] == 0, despues
assert despues["explicamelo_boton"] == 1, despues
assert h1 == h0 and n1 == n0, "páginas embebidas alteradas"
for marca in ["Un modelo estático de IA está muerto",
              "Tecnología para mejorar la vida de todos",
              "Movilidad viva, aprendiendo ahora",
              "function openPage", "WSPLang"]:
    assert marca in src2, marca
res = {"antes": antes, "despues": despues}
json.dump(res, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("preview ok", json.dumps(res, ensure_ascii=False))
