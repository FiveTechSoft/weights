#!/usr/bin/env python3
"""Actualiza vista previa: solo «Libro» arriba -> «Explícamelo».
Relee la vigente justo antes de escribir."""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_page import OLD_LINK, NEW_LINK, transform_preview
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-libro-explicamelo.html")
src = open(PREVIEW, encoding="utf-8").read()

def pages_hash(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    pages = json.loads(s[i0:i1])
    canon = json.dumps(pages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest(), len(pages)

def portada(s):
    i0 = s.index("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    return s[:i0] + s[i1:]

h0, n0 = pages_hash(src)
antes = {"libro_menu": portada(src).count(OLD_LINK),
         "explicamelo_menu": portada(src).count(NEW_LINK),
         "bytes": len(src.encode()),
         "sha256": hashlib.sha256(src.encode()).hexdigest(),
         "paginas": n0, "paginas_sha256": h0}
out = transform_preview(src)
# identidad salvo la etiqueta: revertir recupera el original byte a byte
assert out.replace(NEW_LINK, OLD_LINK, 1) == src
open(PREVIEW, "w", encoding="utf-8").write(out)
src2 = open(PREVIEW, encoding="utf-8").read()
h1, n1 = pages_hash(src2)
despues = {"libro_menu": portada(src2).count(OLD_LINK),
           "explicamelo_menu": portada(src2).count(NEW_LINK),
           "bytes": len(src2.encode()),
           "sha256": hashlib.sha256(src2.encode()).hexdigest(),
           "paginas": n1, "paginas_sha256": h1}
assert despues["libro_menu"] == 0, despues
assert despues["explicamelo_menu"] == 1, despues
assert h1 == h0 and n1 == n0, "páginas embebidas alteradas"
for marca in ['<h1>Mejoran cuanto <span class="grad">más se usan</span></h1>',
              "Tecnología para mejorar la vida de todos",
              "Movilidad viva, aprendiendo ahora",
              "function openPage", "WSPLang",
              '<a href="#evidencia">Evidencia</a>',
              '<a href="#pilotos">Pilotos</a>']:
    assert marca in src2, marca
res = {"antes": antes, "despues": despues}
json.dump(res, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("preview ok", json.dumps(res, ensure_ascii=False))
