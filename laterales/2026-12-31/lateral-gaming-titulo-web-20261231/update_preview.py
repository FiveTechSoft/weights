#!/usr/bin/env python3
"""Actualiza vista previa: fuera h1 duplicado en 3 demos.

Relee la vigente justo antes de escribir y reintenta si
otro lateral la cambia durante el proceso. Toca solo
Gaming, ajedrez realista y Sudoku 3D embebidos.
"""
import hashlib
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_page import (PREVIEW, TARGETS, clean_page,
                        decode_pages, split_preview,
                        transform_preview)

shutil.copy(PREVIEW, "/tmp/preview-antes-gaming-titulo.html")


def scripts_hash(x):
    return hashlib.sha256(
        "".join(re.findall(r"<script.*?</script>", x,
                           re.S | re.I)).encode()).hexdigest()


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


for intento in range(1, 6):
    src = open(PREVIEW, encoding="utf-8").read()
    pre, pages, post = split_preview(src)
    antes = decode_pages(pages)
    out = transform_preview(src)
    pre2, pages2, post2 = split_preview(out)
    assert pre2 == pre and post2 == post, "portada tocada"
    despues = decode_pages(pages2)
    assert list(despues) == list(antes)

    detalle = {}
    total = 0
    for key, html in antes.items():
        clean = despues[key]
        if key in TARGETS:
            esperado, n = clean_page(key, html)
            assert clean == esperado, key
            assert clean_page(key, clean) == (clean, 0), key
            assert "<h1" not in clean.lower(), key
            assert f"<title>{TARGETS[key][2]}</title>" in clean, key
            assert scripts_hash(clean) == scripts_hash(html), key
            assert clean.lower().count("<canvas") == \
                html.lower().count("<canvas"), key
            total += n
            detalle[key] = {
                "fichero_parche": TARGETS[key][0],
                "h1_quitado": TARGETS[key][1].strip(),
                "h1_eliminados": n,
                "bytes_antes": len(html.encode()),
                "bytes_despues": len(clean.encode()),
                "script_sha256": scripts_hash(clean),
                "canvas": clean.lower().count("<canvas"),
                "title_documental_conservado": TARGETS[key][2],
            }
        else:
            assert clean == html, ("otra página tocada", key)
    assert total == 3, total

    # Si otro lateral escribió mientras procesábamos, releer
    # y reaplicar sobre su versión en vez de pisarla.
    vigente = open(PREVIEW, encoding="utf-8").read()
    if vigente != src:
        continue
    tmp = PREVIEW + ".tmp-gaming-titulo"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(out)
    os.replace(tmp, PREVIEW)
    break
else:
    raise SystemExit("vista previa cambió 5 veces seguidas; no se escribió")

src2 = open(PREVIEW, encoding="utf-8").read()
assert src2 == out
for marca in ["Mejoran cuanto", "function openPage", "WSPLang",
              "Gaming vivo: el NPC que se adapta a ti",
              "Ajedrez realista jugando consigo mismo",
              "Sudoku 3D paso a paso"]:
    assert marca in src2, marca

res = {
    "h1_duplicados_eliminados": total,
    "preview_bytes_antes": len(src.encode()),
    "preview_bytes_despues": len(out.encode()),
    "preview_sha256_antes": sha(src),
    "preview_sha256_despues": sha(out),
    "portada_fuera_de_pages_byte_identica": True,
    "otras_paginas_embebidas_byte_identicas": True,
    "detalle": detalle,
    "parche": sorted(v[0] for v in TARGETS.values()),
}
json.dump(res, open(os.path.join(HERE, "results.json"), "w",
                    encoding="utf-8"), indent=2, ensure_ascii=False)
print("preview ok", json.dumps(
    {k: res[k] for k in ("h1_duplicados_eliminados",
                         "preview_bytes_antes",
                         "preview_bytes_despues")},
    ensure_ascii=False))
