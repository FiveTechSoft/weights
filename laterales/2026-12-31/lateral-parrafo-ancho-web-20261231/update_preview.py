#!/usr/bin/env python3
"""Actualiza vista previa: parrafo al ancho del encabezado.
Relee la vigente justo antes de escribir."""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_page import NEW, OLD, transform_preview
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-parrafo-ancho.html")
src = open(PREVIEW, encoding="utf-8").read()

PARRAFO = ("WSPLang crea modelos que aprenden en tiempo real de su "
           "interacción, reescribiendo sus propios pesos delante de ti. "
           "Sin gradientes, sin hardware inalcanzable, con evidencia "
           "sellada y placebo.")

def pages_hash(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    pages = json.loads(s[i0:i1])
    canon = json.dumps(pages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest(), len(pages)

def counts(s):
    h, n = pages_hash(s)
    return {"regla_vieja": s.count(OLD),
            "regla_nueva": s.count(NEW),
            "parrafo": s.count(PARRAFO),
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
assert despues["regla_vieja"] == 0 and despues["regla_nueva"] == 1, despues
assert despues["parrafo"] == antes["parrafo"] == 1
assert despues["paginas_sha256"] == antes["paginas_sha256"]
assert despues["paginas"] == antes["paginas"] == 12
# h1 sin max-width y parrafo en el mismo contenedor hero
i_h1 = src2.index("<h1>")
i_lead = src2.index('<p class="lead">')
i_stage = src2.index('<div class="stage"')
assert i_h1 < i_lead < i_stage
regla_h1 = src2[src2.index("h1{"):src2.index("}", src2.index("h1{"))]
assert "max-width" not in regla_h1, regla_h1
for marca in ["Un modelo de IA está vivo si", "WSPLang",
              "function openPage", 'id="hero-prev"', 'id="hero-next"']:
    assert marca in src2, marca
res = {"antes": antes, "despues": despues,
       "regla_h1": regla_h1 + "}", "regla_lead_nueva": NEW}
json.dump(res, open(os.path.join(HERE, "results.json"), "w",
                    encoding="utf-8"), indent=2, ensure_ascii=False)
print("preview ok", json.dumps(res, ensure_ascii=False))
