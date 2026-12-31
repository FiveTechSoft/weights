#!/usr/bin/env python3
"""Actualiza vista previa: solo el h1 «Mejoran cuanto más
se usan». Relee la vigente justo antes de escribir."""
import hashlib, json, os, re, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_page import OLD_H1, NEW_H1, NEW_PHRASE, transform_preview
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-mejoran-usan.html")
src = open(PREVIEW, encoding="utf-8").read()

def pages_hash(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    pages = json.loads(s[i0:i1])
    canon = json.dumps(pages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest(), len(pages)

def visible_h1(s):
    m = re.search(r"<h1>(.*?)</h1>", s, re.S)
    return re.sub(r"<[^>]+>", "", m.group(1)) if m else None

def snapshot(s):
    h, n = pages_hash(s)
    return {"h1_anterior": s.count(OLD_H1),
            "h1_nuevo": s.count(NEW_H1),
            "frase_anterior": s.count("está vivo si cambia"),
            "esta_muerto": s.count("está muerto"),
            "estan_vivos": s.count("están vivos"),
            "h1_visible": visible_h1(s),
            "bytes": len(s.encode()),
            "sha256": hashlib.sha256(s.encode()).hexdigest(),
            "paginas": n, "paginas_sha256": h}

antes = snapshot(src)
out = transform_preview(src)
assert out.replace(NEW_H1, OLD_H1, 1) == src
open(PREVIEW, "w", encoding="utf-8").write(out)
src2 = open(PREVIEW, encoding="utf-8").read()
despues = snapshot(src2)
assert despues["h1_anterior"] == 0 and despues["h1_nuevo"] == 1, despues
assert despues["frase_anterior"] == 0, despues
assert despues["esta_muerto"] == 0 and despues["estan_vivos"] == 0, despues
assert despues["h1_visible"] == NEW_PHRASE, despues
assert despues["paginas_sha256"] == antes["paginas_sha256"]
assert despues["paginas"] == antes["paginas"]
for marca in ["Tecnología para mejorar la vida de todos",
              "Movilidad viva",
              "function openPage", "WSPLang"]:
    assert marca in src2, marca
res = {"antes": antes, "despues": despues}
json.dump(res, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("preview ok", json.dumps(res, ensure_ascii=False))
