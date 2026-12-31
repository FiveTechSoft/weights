"""Monta staging web directa sin clon ni suite; identidad SHA-256."""
import hashlib, json, os, shutil

BASE = os.path.expanduser("~/workspace/weights-improvement")
STAGE = os.path.join(BASE, "push-web-directa-20261231")
LATERAL = "laterales/2026-12-31/lateral-web-directa-20261231"

def L(name, *parts):
    return os.path.join(BASE, name, *parts)

MAP = [
    (os.path.expanduser("~/workspace/your_files/web-nueva-wsplang-preview.html"), "docs/index.html"),
    (L("lateral-pilotos-categorias-web-20261231", "parche/scripts/piloto_agro.html"), "docs/libro/piloto-agro.html"),
    (L("lateral-pilotos-categorias-web-20261231", "parche/scripts/piloto_gaming.html"), "docs/libro/piloto-gaming.html"),
    (L("lateral-pilotos-categorias-web-20261231", "parche/scripts/piloto_logistica.html"), "docs/libro/piloto-logistica.html"),
    (L("lateral-movilidad-realismo-web-20261231", "parche/docs/libro/piloto-movilidad-3d.html"), "docs/libro/piloto-movilidad.html"),
    (L("lateral-movilidad-realismo-web-20261231", "parche/docs/libro/piloto-movilidad-3d.html"), "docs/libro/piloto-movilidad-3d.html"),
    (L("lateral-juegos-3d-web-20261231", "parche/docs/libro/ajedrez-3d.html"), "docs/libro/ajedrez-3d.html"),
    (L("lateral-juegos-3d-web-20261231", "parche/docs/libro/go-3d.html"), "docs/libro/go-3d.html"),
    (L("lateral-juegos-3d-web-20261231", "parche/docs/libro/mundo3d-vistoso.html"), "docs/libro/mundo3d-vistoso.html"),
    (L("lateral-juegos-3d-web-20261231", "parche/docs/libro/sudoku-3d.html"), "docs/libro/sudoku-3d.html"),
    (L("lateral-rubik-3x3-web-20261231", "parche/docs/libro/rubik-3d.html"), "docs/libro/rubik-3d.html"),
    (L("lateral-go-64-web-20261231", "parche/docs/libro/go-64-3d.html"), "docs/libro/go-64-3d.html"),
    (L("lateral-ajedrez-realista-web-20261231", "parche/docs/libro/ajedrez-realista.html"), "docs/libro/ajedrez-realista.html"),
    (L("lateral-sudoku-web-dinamica-20261231", "parche/docs/libro/sudoku-dinamico.html"), "docs/libro/sudoku-dinamico.html"),
    (L("lateral-sudoku-web-dinamica-20261231", "parche/docs/libro/sudoku-core.js"), "docs/libro/sudoku-core.js"),
    (L("lateral-mundo3d-web-20261231", "parche/docs/libro/mundo3d-dinamico.html"), "docs/libro/mundo3d-dinamico.html"),
    (L("lateral-mundo3d-web-20261231", "parche/docs/libro/mundo3d-core.js"), "docs/libro/mundo3d-core.js"),
    (L("lateral-calidad-mundo3d-20261231", "parche/docs/libro/calidad-mundo3d.html"), "docs/libro/calidad-mundo3d.html"),
    (L("lateral-geometria-viva-web-20261231", "parche/docs/libro/geometria-viva.html"), "docs/libro/geometria-viva.html"),
    (L("lateral-musica-viva-web-20261231", "parche/docs/libro/musica-viva.html"), "docs/libro/musica-viva.html"),
    (L("lateral-paridad-wspx-20261231", "parche/docs/paridad/index.html"), "docs/paridad/index.html"),
    (L("lateral-paridad-wspx-20261231", "parche/docs/paridad/demo-data.json"), "docs/paridad/demo-data.json"),
    (L("lateral-paridad-wspx-20261231", "parche/docs/PARIDAD-WSPX.md"), "docs/PARIDAD-WSPX.md"),
    (L("lateral-pilotos-categorias-web-20261231", "parche/scripts/build_book_site.py"), "scripts/build_book_site.py"),
    (L("lateral-web-libro-20261231", "parche/.devcontainer/devcontainer.json"), ".devcontainer/devcontainer.json"),
    (L("lateral-web-libro-20261231", "parche/notebooks/probar-wsplang.ipynb"), "notebooks/probar-wsplang.ipynb"),
    (L("lateral-pilotos-categorias-web-20261231", "parche/docs/pilotos_categorias.md"), "docs/pilotos_categorias.md"),
    (L("lateral-pilotos-categorias-web-20261231", "parche/examples/pilotos_categorias.py"), "examples/pilotos_categorias.py"),
    (L("lateral-ajedrez-web-dinamica-20261231", "parche/docs/ajedrez_selfplay.md"), "docs/ajedrez_selfplay.md"),
    (L("lateral-ajedrez-web-dinamica-20261231", "parche/examples/chess_selfplay.py"), "examples/chess_selfplay.py"),
    (L("lateral-rubik-web-20261231", "parche/docs/rubik_dinamico.md"), "docs/rubik_dinamico.md"),
    (L("lateral-rubik-web-20261231", "parche/examples/rubik_selfplay.py"), "examples/rubik_selfplay.py"),
    (L("lateral-mundo3d-web-20261231", "parche/docs/mundo3d_selfplay.md"), "docs/mundo3d_selfplay.md"),
    (L("lateral-mundo3d-web-20261231", "parche/examples/mundo3d_selfplay.py"), "examples/mundo3d_selfplay.py"),
    (L("lateral-calidad-mundo3d-20261231", "parche/docs/calidad_mundo3d.md"), "docs/calidad_mundo3d.md"),
    (L("lateral-calidad-mundo3d-20261231", "parche/examples/calidad_mundo3d.py"), "examples/calidad_mundo3d.py"),
    (L("lateral-geometria-viva-web-20261231", "parche/docs/geometria_viva.md"), "docs/geometria_viva.md"),
    (L("lateral-geometria-viva-web-20261231", "parche/examples/geometria_viva.py"), "examples/geometria_viva.py"),
    (L("lateral-musica-viva-web-20261231", "parche/docs/musica_viva.md"), "docs/musica_viva.md"),
    (L("lateral-musica-viva-web-20261231", "parche/examples/musica_viva.py"), "examples/musica_viva.py"),
    (L("lateral-paridad-wspx-20261231", "parche/scripts/demo_paridad.py"), "scripts/demo_paridad.py"),
]

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

if os.path.isdir(STAGE):
    shutil.rmtree(STAGE)
os.makedirs(STAGE)
entries, total, identity = [], 0, 0
for src, dst in MAP:
    assert os.path.isfile(src), src
    out = os.path.join(STAGE, dst)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copyfile(src, out)
    assert sha(src) == sha(out), dst
    identity += 1
    total += os.path.getsize(out)
    entries.append(dst)

# Indice del libro: redireccion a la portada (generado, no copiado)
redir = ('<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">'
         '<meta http-equiv="refresh" content="0;url=../">'
         '<title>WSP-Lang — Libro y ejemplos en vivo</title></head>'
         '<body><p><a href="../">WSP-Lang: libro, pilotos y juegos en vivo</a></p>'
         '</body></html>\n')
out = os.path.join(STAGE, "docs/libro/index.html")
open(out, "w", encoding="utf-8").write(redir)
entries.append("docs/libro/index.html")
total += os.path.getsize(out)

# Evidencia del lateral
here = os.path.dirname(os.path.abspath(__file__))
for name in ["PLAN.md", "INFORME.md", "MCP-PROPUESTA.md", "results.json",
             "mcp_validate.py", "mcp_validate.json", "build_staging.py"]:
    src = os.path.join(here, name)
    if not os.path.isfile(src):
        continue
    dst = f"{LATERAL}/{name}"
    out = os.path.join(STAGE, dst)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copyfile(src, out)
    assert sha(src) == sha(out)
    identity += 1
    total += os.path.getsize(out)
    entries.append(dst)

entries = sorted(set(entries))
assert not any(e.startswith(".github/") or "nanowsp_key" in e or
               e.startswith("tests/") for e in entries)
open(os.path.join(STAGE, "paths-laterales.txt"), "w").write("\n".join(entries) + "\n")
open(os.path.join(STAGE, "paths-nul.bin"), "wb").write(
    b"\0".join(e.encode() for e in entries) + b"\0")
print(json.dumps({"files": len(entries), "bytes": total,
                  "identity_ok": identity}, indent=2))
