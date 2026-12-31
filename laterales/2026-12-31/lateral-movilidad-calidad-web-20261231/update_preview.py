#!/usr/bin/env python3
"""Actualiza vista previa privada: tarjeta movilidad alta calidad 3D."""
import base64, json, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"
shutil.copy(PREVIEW, "/tmp/preview-antes-movilidad-calidad.html")
src = open(PREVIEW, encoding="utf-8").read()
i0 = src.index("const PAGES=") + len("const PAGES=")
i1 = src.index(";\nfunction openPage", i0)
pages = json.loads(src[i0:i1])
assert "piloto-movilidad" in pages
page = open(os.path.join(HERE, "parche/docs/libro/piloto-movilidad-3d.html"),
            encoding="utf-8").read()
pages["piloto-movilidad"] = base64.b64encode(page.encode()).decode()
src = src[:i0] + json.dumps(pages) + src[i1:]
src = src.replace(
    "Avenida realista 3D en marcha: semáforos, peatones, lluvia con reflejos; aprende el tráfico episodio a episodio.",
    "Avenida WebGL de alta calidad en marcha: iluminación por píxel, texturas procedurales, sombras y reflejos; aprende el tráfico episodio a episodio.")
src = src.replace("Realista 3D · R² sellado 0,986 · 14 bytes",
                  "WebGL alta calidad · R² sellado 0,986 · 14 bytes", 1)
src = src.replace("<h3>Piloto Movilidad realista 3D</h3>",
                  "<h3>Piloto Movilidad alta calidad 3D</h3>")
src = src.replace("openPage('piloto-movilidad','Piloto Movilidad realista 3D')",
                  "openPage('piloto-movilidad','Piloto Movilidad alta calidad 3D')")
open(PREVIEW, "w", encoding="utf-8").write(src)
src2 = open(PREVIEW, encoding="utf-8").read()
j0 = src2.index("const PAGES=") + len("const PAGES=")
j1 = src2.index(";\nfunction openPage", j0)
pages2 = json.loads(src2[j0:j1])
assert base64.b64decode(pages2["piloto-movilidad"]).decode() == page
assert "Piloto Movilidad alta calidad 3D" in src2
assert "Avenida WebGL de alta calidad en marcha" in src2
print("preview ok", len(src2.encode()), "paginas", len(pages2))
