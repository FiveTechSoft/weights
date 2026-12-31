"""Verifica el parche menu/calidad sobre copia scratch del repo."""
import hashlib, json, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WI = HERE.parent
REPO = WI / "weights"
SITE = HERE / "sitio"
TEMPLATES = {  # destino scripts/ <- plantilla del parche hermano
    "ajedrez_dinamico.html": "lateral-ajedrez-web-dinamica-20261231/parche/scripts/ajedrez_dinamico.html",
    "go_dinamico.html": "lateral-go-selfplay-20261231/parche/pagina-go-selfplay.html",
    "rubik_dinamico.html": "lateral-rubik-web-20261231/parche/scripts/rubik_dinamico.html",
    "sudoku_dinamico.html": "lateral-sudoku-web-dinamica-20261231/parche/docs/libro/sudoku-dinamico.html",
    "mundo3d_dinamico.html": "lateral-mundo3d-web-20261231/parche/docs/libro/mundo3d-dinamico.html",
    "calidad_mundo3d.html": "lateral-calidad-mundo3d-20261231/parche/docs/libro/calidad-mundo3d.html",
}
DYNAMIC_DEST = ["ajedrez-dinamico.html", "go-dinamico.html",
                "rubik-dinamico.html", "sudoku-dinamico.html",
                "mundo3d-dinamico.html", "calidad-mundo3d.html"]

if SITE.exists():
    shutil.rmtree(SITE)
(SITE / "scripts").mkdir(parents=True)
(SITE / "docs").mkdir()
(SITE / "programs").mkdir()
for p in REPO.glob("*.md"):
    shutil.copy(p, SITE / p.name)
for p in (REPO / "docs").glob("*.md"):
    shutil.copy(p, SITE / "docs" / p.name)
shutil.copytree(REPO / "programs", SITE / "programs", dirs_exist_ok=True)
# capitulo ajedrez del parche hermano (declarado en manifiesto)
aj = WI / "lateral-ajedrez-web-dinamica-20261231/parche/docs/ajedrez_selfplay.md"
if aj.exists():
    shutil.copy(aj, SITE / "docs" / "ajedrez_selfplay.md")
for dest, src in TEMPLATES.items():
    shutil.copy(WI / src, SITE / "scripts" / dest)
shutil.copy(HERE / "parche/scripts/build_book_site.py",
            SITE / "scripts/build_book_site.py")

def run(*args):
    return subprocess.run([sys.executable, "scripts/build_book_site.py",
                           *args], cwd=SITE, capture_output=True, text=True)

t0 = time.time()
gen = run()
gen_s = time.time() - t0
out = SITE / "docs" / "libro"
pages = {p.name: p.read_text(encoding="utf-8", errors="replace")
         for p in sorted(out.glob("*.html"))}
gen_pages = {n: t for n, t in pages.items() if n not in DYNAMIC_DEST}

def hrefs(text):
    return re.findall(r"""href=['"]([^'"]+)['"]""", text)

menu_pages = [n for n, t in gen_pages.items()
              if "class='menu'" in t and "en-vivo.html" in hrefs(t)]
hub = pages.get("en-vivo.html", "")
hub_links = [d for d in DYNAMIC_DEST if d in hrefs(hub)]
# clics: toda pagina generada enlaza hub (menu) y hub enlaza ejemplo
max_clicks = 2 if len(menu_pages) == len(gen_pages) and len(hub_links) == 6 else 99

broken = []
for name, text in pages.items():
    for h in hrefs(text):
        base = h.split("#")[0].split("?")[0]
        if not base or base.startswith(("http", "mailto:", "data:")):
            continue
        if base.endswith((".html", ".js", ".css")) and base not in pages \
                and not (out / base).exists():
            broken.append((name, h))
# recursos js hermanos de plantillas (sudoku/mundo3d core)
js_refs = sorted({h for t in pages.values() for h in hrefs(t)
                  if h.endswith(".js")})

check_ok = run("--check").returncode
tpl = SITE / "scripts" / "sudoku_dinamico.html"
orig = tpl.read_bytes()
tpl.write_bytes(orig + b"<!-- mutacion sellada -->")
check_mut = run("--check").returncode
tpl.write_bytes(orig)
run()
check_regen = run("--check").returncode

# control revuelto: destinos del hub permutados -> enlaces rotos
revuelto = hub
for a, b in zip(DYNAMIC_DEST, reversed(DYNAMIC_DEST)):
    revuelto = revuelto.replace(a, "@@" + b)
revuelto = revuelto.replace("@@", "revuelto-")
rev_broken = [h for h in hrefs(revuelto)
              if h.startswith("revuelto-") and h not in pages]

# determinismo
h1 = {n: hashlib.sha256((out / n).read_bytes()).hexdigest()
      for n in pages}
run()
h2 = {n: hashlib.sha256((out / n).read_bytes()).hexdigest()
      for n in pages}

def lum(hexcolor):
    c = [int(hexcolor[i:i+2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
         for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

def contrast(a, b):
    la, lb = lum(a), lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)

contrasts = {
    "claro_texto": round(contrast("#14213d", "#f7f8fc"), 2),
    "claro_muted": round(contrast("#44506b", "#ffffff"), 2),
    "claro_accent_btn": round(contrast("#ffffff", "#b03a6b"), 2),
    "oscuro_texto": round(contrast("#eef1f8", "#0d1220"), 2),
    "oscuro_muted": round(contrast("#b8c2da", "#161e33"), 2),
    "oscuro_accent_btn": round(contrast("#1a0b13", "#e56aa0"), 2),
}
quality = {
    k: sum(1 for t in gen_pages.values() if k in t)
    for k in ["name='viewport'", "lang='es'", "class='skip'",
              "aria-current", ":focus-visible",
              "prefers-color-scheme", "aria-label='Principal'"]}
patch_text = (HERE / "parche/scripts/build_book_site.py").read_text()
forbidden = len(re.findall(r"gta", patch_text, re.I))

results = {
    "gen_exit": gen.returncode, "gen_seconds": round(gen_s, 2),
    "pages_total": len(pages), "pages_generated": len(gen_pages),
    "dynamic_pages": [d for d in DYNAMIC_DEST if d in pages],
    "menu_coverage": f"{len(menu_pages)}/{len(gen_pages)}",
    "hub_links": f"{len(hub_links)}/6", "max_clicks": max_clicks,
    "broken_links": broken[:20], "broken_count": len(broken),
    "js_refs_from_templates": js_refs,
    "check_ok": check_ok, "check_mutated": check_mut,
    "check_regen": check_regen,
    "revuelto_broken": len(rev_broken),
    "deterministic": h1 == h2,
    "contrasts": contrasts, "quality_counts": quality,
    "forbidden_word_hits_patch": forbidden,
    "patch_bytes": len(patch_text.encode()),
}
print(json.dumps(results, indent=2, ensure_ascii=False))
(HERE / "results.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
