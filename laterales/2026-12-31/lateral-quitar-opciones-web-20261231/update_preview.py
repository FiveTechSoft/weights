#!/usr/bin/env python3
"""Actualiza vista previa: solo quita el bloque de arriba.
Relee la vigente justo antes de escribir."""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_page import BLOCK, transform_preview
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-quitar-opciones.html")
src = open(PREVIEW, encoding="utf-8").read()

def pages_hash(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    pages = json.loads(s[i0:i1])
    canon = json.dumps(pages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest(), len(pages)

def counts(s):
    h, n = pages_hash(s)
    return {"bloque": s.count(BLOCK),
            "probar_pilotos": s.count("Probar los pilotos en vivo"),
            "explicamelo": s.count("Explícamelo"),
            "slogan_total": s.count("Tecnología para mejorar la vida de todos"),
            "bytes": len(s.encode()),
            "sha256": hashlib.sha256(s.encode()).hexdigest(),
            "paginas": n, "paginas_sha256": h}

antes = counts(src)
out = transform_preview(src)
# identidad: reinsertar el bloque tras el lead recupera el original
lead_end = '</p>'
i = out.index("con evidencia sellada y placebo.</p>") + len("con evidencia sellada y placebo.</p>")
assert out[:i] + BLOCK + out[i:] == src
open(PREVIEW, "w", encoding="utf-8").write(out)
src2 = open(PREVIEW, encoding="utf-8").read()
despues = counts(src2)
assert despues["bloque"] == 0 and despues["probar_pilotos"] == 0, despues
assert despues["explicamelo"] == 0, despues
assert despues["slogan_total"] == antes["slogan_total"] - 1, (antes, despues)
assert despues["paginas_sha256"] == antes["paginas_sha256"]
assert despues["paginas"] == antes["paginas"]
for marca in ["Un modelo de IA está vivo si",
              "Movilidad viva, aprendiendo ahora",
              "function openPage", "WSPLang"]:
    assert marca in src2, marca
# el gráfico queda inmediatamente tras el lead
j = src2.index("con evidencia sellada y placebo.</p>") + len("con evidencia sellada y placebo.</p>")
assert src2[j:j+30].startswith("\n</div>\n<div class=\"stage\""), src2[j:j+60]
res = {"antes": antes, "despues": despues}
json.dump(res, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("preview ok", json.dumps(res, ensure_ascii=False))
