#!/usr/bin/env python3
"""Actualiza vista previa: solo el nombre. Relee la vigente antes de escribir."""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_page import transform_preview, counts, split_pages
import base64
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-wsplang-nombre.html")
src = open(PREVIEW, encoding="utf-8").read()
antes = counts(src)
out = transform_preview(src)
# identidad salvo el nombre: revertir recupera el original byte a byte
# (la portada; en embebidas se comprueba por pagina decodificada)
head, pages, tail = split_pages(out)
ohead, opages, otail = split_pages(src)
assert (head+tail).replace("WSPLang", "WSP-Lang") == ohead+otail
for k, v in pages.items():
    t = base64.b64decode(v).decode("utf-8")
    o = base64.b64decode(opages[k]).decode("utf-8")
    assert t.replace("WSPLang", "WSP-Lang") == o, k
open(PREVIEW, "w", encoding="utf-8").write(out)
src2 = open(PREVIEW, encoding="utf-8").read()
despues = counts(src2)
assert despues["portada_old"] == 0 and despues["emb_old"] == 0, despues
assert despues["portada_new"] == antes["portada_old"] + antes["portada_new"]
assert despues["emb_new"] == antes["emb_old"] + antes["emb_new"]
assert despues["paginas"] == antes["paginas"]
for marca in ["Un modelo estático de IA está muerto", "Tecnología para mejorar la vida de todos",
              "Movilidad viva, aprendiendo ahora", "function openPage", "WSPLang"]:
    assert marca in src2, marca
res = {"antes": antes, "despues": despues, "bytes": len(src2.encode()),
       "sha256": hashlib.sha256(src2.encode()).hexdigest()}
json.dump(res, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("preview ok", json.dumps(res, ensure_ascii=False))
