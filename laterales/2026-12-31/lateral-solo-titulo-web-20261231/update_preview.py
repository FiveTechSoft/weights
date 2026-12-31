#!/usr/bin/env python3
"""Actualiza vista previa: demos solo con titulo.

Relee la vigente justo antes de escribir (otros laterales
la actualizan en paralelo) y toca solo las cabeceras de
las 12 paginas embebidas; la portada queda byte-identica.
"""
import hashlib
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_page import (FILENAMES, HEADER_CLASSES, PREVIEW,
                        clean_page, decode_pages, split_preview,
                        transform_preview)

shutil.copy(PREVIEW, "/tmp/preview-antes-solo-titulo.html")
src = open(PREVIEW, encoding="utf-8").read()
pre, pages, post = split_preview(src)
antes = decode_pages(pages)

out = transform_preview(src)
pre2, pages2, post2 = split_preview(out)
assert pre2 == pre and post2 == post, "portada tocada"
despues = decode_pages(pages2)
assert list(despues) == list(antes)


def scripts_hash(x):
    return hashlib.sha256(
        "".join(re.findall(r"<script.*?</script>", x,
                           re.S | re.I)).encode()).hexdigest()


def h1_text(x):
    m = re.search(r"<h1[^>]*>(.*?)</h1>", x, re.S)
    return re.sub(r"<[^>]+>", "", m.group(1)).strip() if m else None


def header_rests(x):
    seg = x[:x.lower().find("<canvas")]
    rests = [c for c in HEADER_CLASSES
             if re.search(r'class="[^"]*\b' + c + r"\b", seg)]
    if "<nav" in seg.lower():
        rests.append("nav")
    return rests


detalle = {}
total_quitados = 0
for k in antes:
    a, d = antes[k], despues[k]
    esperado, n = clean_page(a)
    assert d == esperado, k
    assert clean_page(d) == (d, 0), ("no idempotente", k)
    assert h1_text(d) == h1_text(a) and h1_text(d), k
    assert len(re.findall(r"<h1\b", d)) == 1, k
    assert scripts_hash(d) == scripts_hash(a), k
    assert d.lower().count("<canvas") == a.lower().count("<canvas"), k
    assert header_rests(d) == [], (k, header_rests(d))
    total_quitados += n
    detalle[k] = {
        "titulo": h1_text(d),
        "cabecera_quitada": n,
        "bytes_antes": len(a.encode()),
        "bytes_despues": len(d.encode()),
        "script_sha256": scripts_hash(d),
        "canvas": d.lower().count("<canvas"),
    }

# Lo citado por Antonio: gaming y ajedrez sin el bloque.
for k in ("piloto-gaming", "ajedrez-3d"):
    assert "está muerto" not in despues[k], k
    assert "Tecnología para mejorar la vida de todos" not in despues[k], k
assert "Libro · Ejemplos en vivo · Pilotos" not in despues["piloto-gaming"]
assert "castillo, héroe, esbirros y magia" not in despues["piloto-gaming"]
assert total_quitados >= 12, total_quitados

open(PREVIEW, "w", encoding="utf-8").write(out)
src2 = open(PREVIEW, encoding="utf-8").read()
assert src2 == out
for marca in ["Mejoran cuanto", "function openPage", "WSPLang"]:
    assert marca in src2, marca

res = {
    "paginas": len(detalle),
    "cabecera_quitada_total": total_quitados,
    "preview_bytes_antes": len(src.encode()),
    "preview_bytes_despues": len(out.encode()),
    "preview_sha256": hashlib.sha256(out.encode()).hexdigest(),
    "portada_byte_identica": True,
    "detalle": detalle,
    "parche": sorted(FILENAMES.values()),
}
json.dump(res, open(os.path.join(HERE, "results.json"), "w",
                    encoding="utf-8"), indent=2, ensure_ascii=False)
print("preview ok", json.dumps(
    {k: res[k] for k in ("paginas", "cabecera_quitada_total",
                         "preview_bytes_antes",
                         "preview_bytes_despues")},
    ensure_ascii=False))
