#!/usr/bin/env python3
"""Actualiza vista previa: flechas fuera del recuadro.
Relee la vigente justo antes de escribir."""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_page import NEW, OLD, transform_preview
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-flechas-fuera.html")
src = open(PREVIEW, encoding="utf-8").read()

def pages_hash(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    pages = json.loads(s[i0:i1])
    canon = json.dumps(pages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest(), len(pages)

def counts(s):
    h, n = pages_hash(s)
    return {"bloque_viejo": s.count(OLD),
            "bloque_nuevo": s.count(NEW),
            "hero_prev": s.count('id="hero-prev"'),
            "hero_next": s.count('id="hero-next"'),
            "hero_ejemplo": s.count('id="hero-ejemplo"'),
            "bytes": len(s.encode()),
            "sha256": hashlib.sha256(s.encode()).hexdigest(),
            "paginas": n, "paginas_sha256": h}

antes = counts(src)
out = transform_preview(src)
# identidad: deshacer el cambio recupera el original byte a byte
assert out.replace(NEW, OLD, 1) == src
open(PREVIEW, "w", encoding="utf-8").write(out)
src2 = open(PREVIEW, encoding="utf-8").read()
despues = counts(src2)
assert despues["bloque_viejo"] == 0 and despues["bloque_nuevo"] == 1, despues
assert despues["hero_prev"] == despues["hero_next"] == 1
assert despues["hero_ejemplo"] == 1
assert despues["paginas_sha256"] == antes["paginas_sha256"]
assert despues["paginas"] == antes["paginas"] == 12
# orden DOM: prev < iframe < next; flechas sin absolute ni solape
i_prev = src2.index('id="hero-prev"')
i_iframe = src2.index('id="hero-ejemplo"')
i_next = src2.index('id="hero-next"')
assert i_prev < i_iframe < i_next
bloque = src2[src2.index(NEW):src2.index(NEW) + len(NEW)]
assert "position:absolute" not in bloque
assert "left:14px" not in bloque and "right:14px" not in bloque
assert "display:flex" in bloque and "flex:1 1 auto" in bloque
for marca in ["Un modelo de IA está vivo si", "WSPLang",
              "function openPage", 'id="hero-titulo"',
              'id="hero-contador"', "1 / 12",
              ".lead{font-size:1.18rem;color:var(--mut);width:100%;max-width:none}"]:
    assert marca in src2, marca
res = {"antes": antes, "despues": despues,
       "orden_dom": [i_prev, i_iframe, i_next],
       "solapes": 0}
json.dump(res, open(os.path.join(HERE, "results.json"), "w",
                    encoding="utf-8"), indent=2, ensure_ascii=False)
print("preview ok", json.dumps(res, ensure_ascii=False))
