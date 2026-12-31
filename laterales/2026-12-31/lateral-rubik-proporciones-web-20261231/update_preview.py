#!/usr/bin/env python3
"""Actualiza vista previa: solo la pagina rubik-3d embebida,
releyendo la vigente justo antes de escribir."""
import base64, hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_page import transform_page
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-rubik-proporciones.html")
src = open(PREVIEW, encoding="utf-8").read()
i0 = src.index("const PAGES=") + len("const PAGES=")
i1 = src.index(";\nfunction openPage", i0)
pages = json.loads(src[i0:i1])
assert len(pages) == 12 and "rubik-3d" in pages
def h(s): return hashlib.sha256(s.encode()).hexdigest()
antes = {k: h(v) for k, v in pages.items()}
rub_antes = base64.b64decode(pages["rubik-3d"]).decode("utf-8")
rub = transform_page(rub_antes)
# identidad: deshacer las constantes recupera la pagina anterior
from build_page import REPLACEMENTS
undo = rub
for old, new in REPLACEMENTS:
    undo = undo.replace(new, old, 1)
assert undo == rub_antes
pages["rubik-3d"] = base64.b64encode(rub.encode("utf-8")).decode()
out = src[:i0] + json.dumps(pages, ensure_ascii=False) + src[i1:]
open(PREVIEW, "w", encoding="utf-8").write(out)
# parche en sincronia con lo embebido
parche = os.path.join(HERE, "parche/docs/libro/rubik-3d.html")
open(parche, "w", encoding="utf-8").write(rub)
# verificacion por relectura
src2 = open(PREVIEW, encoding="utf-8").read()
j0 = src2.index("const PAGES=") + len("const PAGES=")
j1 = src2.index(";\nfunction openPage", j0)
pages2 = json.loads(src2[j0:j1])
despues = {k: h(v) for k, v in pages2.items()}
otras_intactas = sum(1 for k in antes if k != "rubik-3d"
                     and antes[k] == despues[k])
assert otras_intactas == 11, otras_intactas
assert src2[:j0] == src[:i0] and src2[j1:] == src[i1:]
rub2 = base64.b64decode(pages2["rubik-3d"]).decode("utf-8")
assert rub2 == rub
for marca in ['width="960" height="516"', "s=148/(1+r[2]*0.10)",
              "quad(it.center,it.s.n,0.285,", "WSPLang"]:
    assert marca in rub2, marca
assert 'width="640" height="520"' not in rub2
res = {"bytes_antes": len(src.encode()), "bytes_despues": len(src2.encode()),
       "sha256": h(src2), "paginas": len(pages2),
       "otras_intactas": otras_intactas,
       "rubik_bytes": len(rub.encode()), "rubik_sha256": h(rub)}
json.dump(res, open(os.path.join(HERE, "preview_checks.json"), "w",
                    encoding="utf-8"), indent=2, ensure_ascii=False)
print("preview ok", json.dumps(res, ensure_ascii=False))
