"""Actualiza la vista previa privada: embebe ajedrez-realista.html
en la clave ajedrez-3d de PAGES y renombra la tarjeta. Idempotente,
byte-identico al regenerar. No toca el repo."""
import base64, json, os, re

here = os.path.dirname(os.path.abspath(__file__))
preview = os.path.expanduser(
    "~/workspace/your_files/web-nueva-wsplang-preview.html")
page = open(os.path.join(here, "parche/docs/libro/ajedrez-realista.html"),
            "rb").read()
src = open(preview, encoding="utf-8").read()
m = re.search(r"const PAGES=(\{.*?\});\nfunction openPage", src, re.S)
assert m, "PAGES no encontrado"
pages = json.loads(m.group(1))
assert "ajedrez-3d" in pages, list(pages)
pages["ajedrez-3d"] = base64.b64encode(page).decode()
src = src[:m.start(1)] + json.dumps(pages) + src[m.end(1):]
src = src.replace("Ajedrez 3D", "Ajedrez realista 3D")
src = src.replace("Juega solo en 3D y reescribe sus pesos tras cada partida.",
                  "Piezas Staunton realistas en 3D; juega solo y reescribe "
                  "sus pesos tras cada partida.")
open(preview, "w", encoding="utf-8").write(src)
# copia en el scratch para preservacion
open(os.path.join(here, "web-nueva-wsplang-preview.html"), "w",
     encoding="utf-8").write(src)
print("preview bytes", len(src.encode()), "pages", len(pages))
