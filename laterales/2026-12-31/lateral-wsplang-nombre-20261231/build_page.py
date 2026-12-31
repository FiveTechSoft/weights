#!/usr/bin/env python3
"""Transforma la vista previa: WSP-Lang -> WSPLang en portada y embebidas."""
import base64, json
OLD, NEW = "WSP-Lang", "WSPLang"
def split_pages(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    return s[:i0], json.loads(s[i0:i1]), s[i1:]
def transform_preview(s):
    head, pages, tail = split_pages(s)
    head, tail = head.replace(OLD, NEW), tail.replace(OLD, NEW)
    new = {}
    for k, v in pages.items():
        t = base64.b64decode(v).decode("utf-8")
        new[k] = base64.b64encode(t.replace(OLD, NEW).encode("utf-8")).decode()
    return head + json.dumps(new, ensure_ascii=False) + tail
def counts(s):
    head, pages, tail = split_pages(s)
    c = {"portada_old": (head+tail).count(OLD), "portada_new": (head+tail).count(NEW),
         "paginas": len(pages), "emb_old": 0, "emb_new": 0, "por_pagina": {}}
    for k, v in pages.items():
        t = base64.b64decode(v).decode("utf-8")
        c["emb_old"] += t.count(OLD); c["emb_new"] += t.count(NEW)
        c["por_pagina"][k] = {"old": t.count(OLD), "new": t.count(NEW)}
    return c
