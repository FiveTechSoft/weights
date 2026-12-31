#!/usr/bin/env python3
"""Actualiza vista previa: flechas a cada lado del ejemplo.
Relee la vigente justo antes de escribir."""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_page import (NEW_SCRIPT, NEW_STAGE, OLD_SCRIPT, OLD_STAGE,
                        transform_preview)
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-flechas.html")
src = open(PREVIEW, encoding="utf-8").read()

def pages_hash(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    pages = json.loads(s[i0:i1])
    canon = json.dumps(pages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest(), len(pages)

def counts(s):
    h, n = pages_hash(s)
    return {"hero_prev": s.count('id="hero-prev"'),
            "hero_next": s.count('id="hero-next"'),
            "carrusel": s.count("/*carrusel-ejemplos*/"),
            "bytes": len(s.encode()),
            "sha256": hashlib.sha256(s.encode()).hexdigest(),
            "paginas": n, "paginas_sha256": h}

antes = counts(src)
out = transform_preview(src)
# identidad: deshacer el bloque nuevo recupera el original
assert out.replace(NEW_STAGE, OLD_STAGE, 1).replace(
    NEW_SCRIPT, OLD_SCRIPT, 1) == src
open(PREVIEW, "w", encoding="utf-8").write(out)
src2 = open(PREVIEW, encoding="utf-8").read()
despues = counts(src2)
assert despues["hero_prev"] == 1 and despues["hero_next"] == 1, despues
assert despues["carrusel"] == 1, despues
assert despues["paginas_sha256"] == antes["paginas_sha256"]
assert despues["paginas"] == antes["paginas"] == 12
for marca in ["Un modelo de IA está vivo si", "WSPLang",
              "function openPage", "1 / 12",
              'aria-label="Ejemplo anterior"',
              'aria-label="Ejemplo siguiente"']:
    assert marca in src2, marca
res = {"antes": antes, "despues": despues}
json.dump(res, open(os.path.join(HERE, "results.json"), "w",
                    encoding="utf-8"), indent=2, ensure_ascii=False)
print("preview ok", json.dumps(res, ensure_ascii=False))
