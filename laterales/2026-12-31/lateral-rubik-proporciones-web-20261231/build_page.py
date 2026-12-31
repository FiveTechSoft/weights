#!/usr/bin/env python3
"""Corrige las proporciones del Rubik: lienzo 960x516 (16/8.6,
el ratio que el carrusel de portada fuerza a todo canvas; antes
640x520 se estiraba x1,51 a lo ancho), escala de proyeccion
118->148 y pegatina 82%->89% del paso entre cubies.
Transformacion exacta e idempotente sobre la pagina vigente;
el nucleo medido no se toca."""
import base64, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
REPLACEMENTS = [
    ('<canvas id="cv" width="640" height="520"',
     '<canvas id="cv" width="960" height="516"'),
    ("const r=rot(p),s=118/(1+r[2]*0.10);",
     "const r=rot(p),s=148/(1+r[2]*0.10);"),
    ("quad(base,it.s.n,0.305,", "quad(base,it.s.n,0.312,"),
    ("quad(it.center,it.s.n,0.262,", "quad(it.center,it.s.n,0.285,"),
]

def transform_page(html):
    out = html
    for old, new in REPLACEMENTS:
        if new in out and old not in out:
            continue  # ya aplicado (idempotente)
        assert out.count(old) == 1, (old, out.count(old))
        out = out.replace(old, new, 1)
    return out

def preview_rubik():
    s = open(PREVIEW, encoding="utf-8").read()
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    pages = json.loads(s[i0:i1])
    return base64.b64decode(pages["rubik-3d"]).decode("utf-8")

if __name__ == "__main__":
    page = transform_page(preview_rubik())
    out = os.path.join(HERE, "parche/docs/libro/rubik-3d.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(page)
    print(out, len(page.encode("utf-8")))
