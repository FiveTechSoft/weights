#!/usr/bin/env python3
"""Actualiza vista previa privada: tarjeta movilidad angulo aereo diagonal.

Relee la vista previa vigente justo antes de escribir y solo
toca la pagina piloto-movilidad y su tarjeta, para no pisar
laterales en paralelo (logistica, invernadero...).
"""
import base64, json, os, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-movilidad-angulo.html")
src = open(PREVIEW, encoding="utf-8").read()
i0 = src.index("const PAGES=") + len("const PAGES=")
i1 = src.index(";\nfunction openPage", i0)
pages = json.loads(src[i0:i1])
assert "piloto-movilidad" in pages
page = open(os.path.join(HERE, "parche/docs/libro/piloto-movilidad-3d.html"),
            encoding="utf-8").read()
pages["piloto-movilidad"] = base64.b64encode(page.encode()).decode()
src = src[:i0] + json.dumps(pages) + src[i1:]
# tarjeta: titulo, descripcion y boton (sea cual sea el texto previo)
src = re.sub(r"<h3>Piloto Movilidad[^<]*</h3>",
             "<h3>Piloto Movilidad ángulo aéreo diagonal 3D</h3>", src, count=1)
src = re.sub(r"openPage\('piloto-movilidad','[^']*'\)",
             "openPage('piloto-movilidad',"
             "'Piloto Movilidad ángulo aéreo diagonal 3D')", src, count=1)
src = re.sub(r"(<h3>Piloto Movilidad ángulo aéreo diagonal 3D</h3><p>)[^<]*(</p>)",
             r"\g<1>Red de calles WebGL en marcha en ángulo aéreo diagonal "
             r"por defecto, como la captura: avenida principal en diagonal "
             r"desde arriba, transversales con cruces y paralelas con "
             r"tráfico; aprende episodio a episodio.\g<2>", src, count=1)
open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
j0 = src2.index("const PAGES=") + len("const PAGES=")
j1 = src2.index(";\nfunction openPage", j0)
pages2 = json.loads(src2[j0:j1])
assert base64.b64decode(pages2["piloto-movilidad"]).decode() == page
assert "Piloto Movilidad ángulo aéreo diagonal 3D" in src2
assert "ángulo aéreo diagonal por defecto, como la captura" in src2
print("preview ok", len(src2.encode()), "paginas", len(pages2),
      list(pages2.keys()))
