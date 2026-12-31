#!/usr/bin/env python3
"""Actualiza la vista previa privada: frase de Antonio en el hero,
pagina rubik sustituida por la 3x3 y tarjeta Rubik 3x3.
Idempotente: regenerar da el mismo fichero byte a byte."""
import base64, hashlib, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
PAGE = os.path.join(HERE, "parche/docs/libro/rubik-3d.html")
FRASE = "Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos."

src = open(PREVIEW, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1))
assert len(pages) == 10, len(pages)
page_html = open(PAGE, encoding="utf-8").read()
pages["rubik-3d"] = base64.b64encode(page_html.encode("utf-8")).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]

# Frase exacta en el hero (sustituye la variante anterior)
src = src.replace(
    "<h1>Un modelo estático está muerto. <span class=\"grad\">Los nuestros están vivos.</span></h1>",
    "<h1>Un modelo estático de IA está muerto. <span class=\"grad\">Los modelos de IA nuestros están vivos.</span></h1>")
assert FRASE.replace(" Los", " <span class=\"grad\">Los").replace("vivos.", "vivos.</span>") in src or FRASE in src

# Tarjeta rubik 3x3
src = src.replace("<h3>Rubik 3D</h3>", "<h3>Rubik 3x3</h3>")
src = src.replace("Cubo real que gira y se resuelve desde el modelo aprendido.",
                  "Cubo 3x3 real que se mezcla, se resuelve giro a giro y aprende en vivo.")
src = src.replace("20/20 mezclas selladas</p>", "20/20 mezclas selladas de 10 giros · 54 pegatinas</p>")
src = src.replace("openPage('rubik-3d','Rubik 3D')", "openPage('rubik-3d','Rubik 3x3')")

open(PREVIEW, "w", encoding="utf-8").write(src)

# Verificacion
m2 = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
pages2 = json.loads(m2.group(1))
decoded = {k: base64.b64decode(v).decode("utf-8") for k, v in pages2.items()}
checks = {
    "previewBytes": len(src.encode("utf-8")),
    "pages": len(decoded),
    "allTitles": all("<title>" in v for v in decoded.values()),
    "rubik3x3": "Rubik 3x3 vivo" in decoded["rubik-3d"] and "54 pegatinas" in decoded["rubik-3d"],
    "rubikPageIdentical": decoded["rubik-3d"] == page_html,
    "fraseHero": "Un modelo estático de IA está muerto." in src and "Los modelos de IA nuestros están vivos." in src,
    "fraseEnRubik": FRASE in decoded["rubik-3d"],
    "slogan": "Tecnología para mejorar la vida de todos" in src,
    "card3x3": "<h3>Rubik 3x3</h3>" in src,
    "sha256": hashlib.sha256(src.encode("utf-8")).hexdigest()[:16],
}
print(json.dumps(checks, indent=2, ensure_ascii=False))
assert all(v for k, v in checks.items() if isinstance(v, bool)), checks
with open(os.path.join(HERE, "preview_checks.json"), "w", encoding="utf-8") as f:
    json.dump(checks, f, indent=2, ensure_ascii=False)
