#!/usr/bin/env python3
"""build_book_site.py — La web del repo ES el libro WSP-Lang.

Genera docs/libro/*.html desde las fuentes del repo (README,
WSPLang.md, docs/*.md, programs/canonical/*.wspl, roadmap...),
organizado de lo simple a lo complejo segun el manifiesto de
capitulos de abajo. Cada pagina lleva su fuente y el sha256
de la fuente. Sin dependencias: solo stdlib.

Uso:
  python3 scripts/build_book_site.py           # genera docs/libro/
  python3 scripts/build_book_site.py --check   # exit 1 si la web
                                               # no coincide con
                                               # las fuentes (sincronia)
El --check es la garantia de "siempre sincronizado": anadirlo
a CI (cuando haya permiso de workflows) o correrlo antes de
cada push hace imposible publicar una web desincronizada.
Determinista: misma fuente -> mismos bytes (sin fechas).
"""
import hashlib
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "libro"

# Manifiesto: (seccion, [fuentes en orden de lectura]).
# Lo no listado de docs/*.md entra solo en "Referencia completa"
# para que ninguna fuente quede sin clasificar (cobertura 100%).
CHAPTERS = [
    ("1. Empezar", ["README.md", "QUICKSTART_LINUX.md",
                    "docs/getting_started.md"]),
    ("2. El lenguaje", ["WSPLang.md", "docs/wsplang_specification.md",
                        "docs/wsplang_0.7_spec.md"]),
    ("3. Programas canonicos", ["@canonical"]),
    ("4. MCP: la IA usa el libro", ["WSP-MCP-SETUP.md",
                                    "docs/mcp_server.md"]),
    ("5. Modelos y resultados", ["docs/models.md",
                                 "docs/tinyllama_upgrade.md",
                                 "docs/verified_edits.md",
                                 "docs/pretrained_edits.md", "docs/ajedrez_selfplay.md",
                                 "results.md"]),
    ("6. Fundamentos y protocolo", ["FOUNDATIONS.md", "PROTOCOL.md",
                                    "LOGIC_BASELINE.md",
                                    "ENGINE_RECORD_SCHEMA.md"]),
    ("7. Hoja de ruta e historia", ["roadmap.md", "CHANGELOG.md",
                                    "predictions.md"]),
]
EXCLUDED = {  # fuente: motivo declarado
    "AGENTS.md": "instrucciones internas de agentes, no libro",
}


def slug(src: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", src.lower()).strip("-")


def sources():
    """[(seccion, fuente)] en orden de lectura, cobertura total."""
    seen, out = set(), []
    for section, files in CHAPTERS:
        for f in files:
            if f == "@canonical":
                for p in sorted((ROOT / "programs" / "canonical")
                                .glob("*.wspl")):
                    rel = str(p.relative_to(ROOT))
                    out.append((section, rel)); seen.add(rel)
            elif (ROOT / f).exists():
                out.append((section, f)); seen.add(f)
    for p in sorted((ROOT / "docs").glob("*.md")):
        rel = str(p.relative_to(ROOT))
        if rel not in seen:
            out.append(("8. Referencia completa", rel)); seen.add(rel)
    for p in sorted(ROOT.glob("*.md")):
        if p.name not in seen and p.name not in EXCLUDED:
            out.append(("8. Referencia completa", p.name)); seen.add(p.name)
    return out


def md_to_html(text: str, book_slugs: dict, src_dir: str = '') -> str:
    blocks, code = [], []
    text = re.sub(r"```(\w*)\n(.*?)```",
                  lambda m: code.append(m.group(2)) or
                  f"\x00{len(code)-1}\x00", text, flags=re.S)
    text = re.sub(r"(\x00\d+\x00)", r"\n\n\1\n\n", text)
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if para.startswith("\x00"):
            blocks.append("<pre><code>%s</code></pre>" %
                          html.escape(code[int(para.strip("\x00"))]))
            continue
        m = re.match(r"(#{1,4})\s+(.*)", para)
        if m:
            lvl = len(m.group(1))
            blocks.append(f"<h{lvl}>{inline(m.group(2), book_slugs, src_dir)}</h{lvl}>")
        elif para.startswith(("- ", "* ")):
            items = "".join(f"<li>{inline(l[2:], book_slugs, src_dir)}</li>"
                            for l in para.splitlines()
                            if l.startswith(("- ", "* ")))
            blocks.append(f"<ul>{items}</ul>")
        elif para.startswith("|"):
            rows = [l for l in para.splitlines()
                    if l.startswith("|") and "---" not in l]
            trs = "".join("<tr>" + "".join(
                f"<td>{inline(c.strip(), book_slugs, src_dir)}</td>"
                for c in r.strip("|").split("|")) + "</tr>" for r in rows)
            blocks.append(f"<table>{trs}</table>")
        else:
            blocks.append(f"<p>{inline(para, book_slugs, src_dir)}</p>")
    return "\n".join(blocks)


def inline(s: str, book_slugs: dict, src_dir: str = '') -> str:
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)

    def link(m):
        label, target = m.group(1), m.group(2)
        base = target.split("#")[0]
        for cand in (base, "docs/" + base):
            if cand in book_slugs:
                return f'<a href="{book_slugs[cand]}.html">{label}</a>'
        if target.startswith(("http", "#", "mailto:")):
            return f'<a href="{target}">{label}</a>'
        import posixpath
        resolved = posixpath.normpath(posixpath.join(src_dir, base))
        return (f'<a href="https://github.com/FiveTechSoft/weights'
                f'/blob/main/{resolved}">{label}</a>')
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, s)


CSS = """
:root{--bg:#f7f8fc;--surface:#fff;--ink:#14213d;--muted:#44506b;
--accent:#b03a6b;--accent-ink:#fff;--line:#d9deea;--code-bg:#0b1120;
--code-ink:#e2e8f0;--shadow:0 10px 30px rgba(20,33,61,.10)}
@media (prefers-color-scheme:dark){:root{--bg:#0d1220;--surface:#161e33;
--ink:#eef1f8;--muted:#b8c2da;--accent:#e56aa0;--accent-ink:#1a0b13;
--line:#2b3757;--shadow:0 10px 30px rgba(0,0,0,.45)}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
background:var(--bg);color:var(--ink);margin:0;line-height:1.65}
a{color:var(--accent);text-underline-offset:.15em}
a:focus-visible,button:focus-visible{outline:3px solid var(--accent);
outline-offset:2px;border-radius:.25rem}
.skip{position:absolute;left:-9999px;top:0;background:var(--accent);
color:var(--accent-ink);padding:.6rem 1rem;z-index:20}
.skip:focus{left:.5rem;top:.5rem}
.topbar{position:sticky;top:0;z-index:10;background:var(--surface);
border-bottom:1px solid var(--line);box-shadow:var(--shadow)}
.topbar-in{max-width:1100px;margin:0 auto;padding:.55rem 1rem;
display:flex;flex-wrap:wrap;gap:.4rem 1rem;align-items:center}
.brand{font-weight:800;color:var(--ink);text-decoration:none;
font-size:1.05rem;margin-right:auto}
.brand .dot{color:var(--accent)}
.menu{display:flex;flex-wrap:wrap;gap:.25rem}
.menu a{color:var(--ink);text-decoration:none;padding:.4rem .75rem;
border-radius:999px;font-weight:600}
.menu a:hover{background:var(--bg)}
.menu a[aria-current="page"]{background:var(--accent);
color:var(--accent-ink)}
main{max-width:900px;margin:0 auto;padding:1.5rem 1rem 3rem}
main.wide{max-width:1100px}
.hero{padding:2.2rem 0 1rem}
.hero h1{font-size:clamp(2rem,5vw,3.2rem);line-height:1.1;margin:.2rem 0}
.hero p{color:var(--muted);font-size:1.12rem;max-width:42rem}
.cta{display:inline-block;background:var(--accent);
color:var(--accent-ink);font-weight:700;text-decoration:none;
padding:.7rem 1.3rem;border-radius:999px;margin:.4rem .5rem 0 0}
.cta.ghost{background:transparent;color:var(--accent);
border:2px solid var(--accent)}
.cards{display:grid;gap:1rem;margin:1.2rem 0;
grid-template-columns:repeat(auto-fit,minmax(240px,1fr))}
.card{background:var(--surface);border:1px solid var(--line);
border-radius:1rem;padding:1.1rem 1.2rem;box-shadow:var(--shadow);
text-decoration:none;color:var(--ink);display:block;
transition:transform .15s ease,border-color .15s ease}
.card:hover{transform:translateY(-3px);border-color:var(--accent)}
.card h3{margin:.1rem 0 .4rem;font-size:1.15rem}
.card p{color:var(--muted);margin:.2rem 0}
.badge{display:inline-block;font-size:.78rem;font-weight:700;
letter-spacing:.04em;text-transform:uppercase;color:var(--accent);
border:1px solid var(--accent);border-radius:999px;
padding:.1rem .55rem;margin-bottom:.5rem}
pre{background:var(--code-bg);color:var(--code-ink);padding:1rem;
overflow-x:auto;border-radius:.6rem}
table{border-collapse:collapse;width:100%;background:var(--surface)}
td,th{border:1px solid var(--line);padding:.45rem .65rem;text-align:left}
.src{color:var(--muted);font-size:.85em}
.pager{display:flex;justify-content:space-between;gap:1rem;
margin:1.5rem 0;flex-wrap:wrap}
footer{border-top:1px solid var(--line);color:var(--muted);
max-width:1100px;margin:0 auto;padding:1.2rem 1rem 2.5rem;
font-size:.92rem}
@media (max-width:640px){.menu a{padding:.35rem .55rem}
.hero{padding-top:1.2rem}}
"""

# Ejemplos dinamicos en vivo: (pagina destino en docs/libro/,
# plantilla fuente en el repo, titulo, descripcion, insignia).
# La plantilla es fuente: si cambia sin regenerar, --check falla.
DYNAMIC = [
    ("ajedrez-dinamico.html", "scripts/ajedrez_dinamico.html",
     "Ajedrez contra si mismo",
     "Juega contra si mismo y reescribe sus pesos tras cada "
     "partida, en tu navegador.", "En vivo · aprende"),
    ("go-dinamico.html", "scripts/go_dinamico.html",
     "Go contra si mismo",
     "Aprende jugando contra si mismo; mira como cambian "
     "sus pesos por generacion.", "En vivo · aprende"),
    ("rubik-dinamico.html", "scripts/rubik_dinamico.html",
     "Cubo de Rubik",
     "Aprende el cubo viviendo giros y lo resuelve paso "
     "a paso ante tus ojos.", "En vivo · resuelve"),
    ("sudoku-dinamico.html", "scripts/sudoku_dinamico.html",
     "Sudoku paso a paso",
     "Deduce cada digito y cita las celdas que descartan "
     "los demas. Sin trampas.", "En vivo · deduce"),
    ("mundo3d-dinamico.html", "scripts/mundo3d_dinamico.html",
     "Mundo 3D que aprende",
     "Ciudad voxel jugable: interactua y el agente "
     "actualiza sus pesos al aprender.", "En vivo · interactua"),
    ("calidad-mundo3d.html", "scripts/calidad_mundo3d.html",
     "Calidad del mundo 3D",
     "La calidad visual y de comportamiento mejora por "
     "escalones medidos, sin humo.", "En vivo · calidad"),
    ("piloto-movilidad.html", "scripts/piloto_movilidad.html",
     "Piloto Movilidad",
     "El corredor que aprende: vive episodios y reescribe sus pesos.",
     "Piloto · aprende"),
    ("piloto-logistica.html", "scripts/piloto_logistica.html",
     "Piloto Logistica Portuaria",
     "El puerto que anticipa su cuello de botella turno a turno.",
     "Piloto · aprende"),
    ("piloto-agro.html", "scripts/piloto_agro.html",
     "Piloto Agrotech",
     "El invernadero que aprende su clima y recomienda el riego.",
     "Piloto · aprende"),
    ("piloto-gaming.html", "scripts/piloto_gaming.html",
     "Piloto Gaming",
     "El NPC que se adapta al jugador reescribiendo sus pesos.",
     "Piloto · aprende"),
    ("geometria-viva.html", "scripts/geometria_viva.html",
     "Geometria viva",
     "Una masa sin forma se organiza en geometria mientras "
     "reescribe sus pesos.", "En vivo · aprende"),
    ("musica-viva.html", "scripts/musica_viva.html",
     "Musica viva",
     "Compone, aprende de sus frases y crece nota a nota "
     "delante de ti.", "En vivo · crea"),
    ("ajedrez-3d.html", "scripts/ajedrez_3d.html",
     "Ajedrez 3D contra si mismo",
     "Piezas con altura segun su valor; juega solo y aprende.",
     "3D · aprende"),
    ("go-3d.html", "scripts/go_3d.html",
     "Go 3D contra si mismo",
     "Piedras esfericas y pesos que cambian por generacion.",
     "3D · aprende"),
    ("rubik-3d.html", "scripts/rubik_3d.html",
     "Rubik 3D",
     "El cubo real gira y se resuelve paso a paso.",
     "3D · resuelve"),
    ("sudoku-3d.html", "scripts/sudoku_3d.html",
     "Sudoku 3D",
     "Las celdas se elevan al deducir cada digito.",
     "3D · deduce"),
    ("mundo3d-vistoso.html", "scripts/mundo3d_vistoso.html",
     "Mundo 3D vistoso",
     "Ciudad voxel con edificios y trafico que aprende.",
     "3D · interactua"),
    ("ajedrez-realista.html", "scripts/ajedrez_realista.html",
     "Ajedrez realista 3D",
     "Tablero y piezas realistas; juega solo y aprende.",
     "3D · aprende"),
    ("go-64-3d.html", "scripts/go_64_3d.html",
     "Go 64 en 3D",
     "Go completo en 3D aprendiendo contra si mismo.",
     "3D · aprende"),
    ("piloto-movilidad-3d.html", "scripts/piloto_movilidad_3d.html",
     "Piloto Movilidad 3D",
     "El corredor en 3D que aprende y se anticipa.",
     "Piloto 3D · aprende"),
]

MENU = [("index.html", "Libro"), ("en-vivo.html", "Ejemplos en vivo"),
        ("ejemplos.html", "Probar online"),
        ("https://github.com/FiveTechSoft/weights", "GitHub")]


def shell(title, body, current, wide=False):
    links = "".join(
        f'<a href="{href}"'
        + (' aria-current="page"' if href == current else "")
        + f">{label}</a>" for href, label in MENU)
    return ("<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,"
            "initial-scale=1'>"
            f"<title>{html.escape(title)} · Libro WSP-Lang</title>"
            f"<style>{CSS}</style></head><body>"
            "<a class='skip' href='#contenido'>Saltar al contenido</a>"
            "<header class='topbar'><div class='topbar-in'>"
            "<a class='brand' href='index.html'>WSP-Lang"
            "<span class='dot'>.</span></a>"
            f"<nav class='menu' aria-label='Principal'>{links}</nav>"
            "</div></header>"
            f"<main id='contenido'{' class=wide' if wide else ''}>"
            f"{body}</main>"
            "<footer>Libro generado desde las fuentes del repo por "
            "<code>scripts/build_book_site.py</code>; "
            "<code>--check</code> garantiza la sincronia. "
            "FiveTechSoft · weights</footer>"
            "</body></html>\n").encode()


def live_page():
    cards = "".join(
        f"<a class='card' href='{dest}'><span class='badge'>"
        f"{html.escape(badge)}</span><h3>{html.escape(t)}</h3>"
        f"<p>{html.escape(d)}</p></a>"
        for dest, _src, t, d, badge in DYNAMIC)
    body = ("<section class='hero'><h1>Ejemplos en vivo</h1>"
            "<p>Todo esto corre en tu navegador, sin servidor. "
            "Cada ejemplo aprende o deduce delante de ti y "
            "muestra sus pesos cambiando.</p></section>"
            f"<div class='cards'>{cards}</div>"
            "<p>¿Prefieres el codigo? Cada ejemplo tiene su "
            "capitulo en el <a href='index.html'>libro</a> y su "
            "programa en el repo.</p>")
    return shell("Ejemplos en vivo", body, "en-vivo.html", wide=True)


CODESPACES = "https://codespaces.new/FiveTechSoft/weights"
COLAB = ("https://colab.research.google.com/github/FiveTechSoft/"
         "weights/blob/main/notebooks/probar-wsplang.ipynb")


def classify_example(rel: str, text: str):
    """Nivel online honesto. Pages es estatico y NanoWSP usa
    torch: nada se ejecuta en el navegador sin backend."""
    low = "\n".join(l for l in text.lower().splitlines()
                    if not l.strip().startswith("#"))
    if ".gguf" in low or "hf:" in low or "hf_cache" in low:
        return ("C", "requiere backend/modelo grande (GGUF/HF): "
                "no ejecutable online; comando y salida esperada")
    if "nanowsp" in low:
        return ("A", "nube CPU 1 clic (Codespaces/Colab): "
                "crea y programa NanoWSP sin descargar modelos")
    return ("B", "verificable online en nube CPU: --check/--plan "
            "sin modelo; --run puede pedir artefactos locales")


def try_panel(rel: str, text: str) -> str:
    tier, why = classify_example(rel, text)
    why = ("--check verificable online sin modelo (nivel B); "
           "--run nivel " + tier + ": " + why)
    cmd = f"python3 engine/wsplang.py --check {rel}"
    links = (f'<a href="{CODESPACES}">Probar en Codespaces</a> · '
             f'<a href="{COLAB}">Probar en Colab</a>'
             if tier in "AB" else
             "Sin boton online: seria falso prometerlo.")
    return (f"<aside><h3>Probar este ejemplo online "
            f"(nivel {tier})</h3><p>{html.escape(why)}</p>"
            f"<p>{links}</p><pre><code>{html.escape(cmd)}\n"
            f"python3 engine/wsplang.py --run {rel}</code></pre>"
            f"</aside>")


def examples_page():
    rows = []
    progs = sorted((ROOT / "programs").rglob("*.wspl"))
    for path in progs:
        rel = str(path.relative_to(ROOT))
        tier, why = classify_example(
            rel, path.read_text(encoding="utf-8", errors="replace"))
        rows.append(f"<tr><td><code>{html.escape(rel)}</code></td>"
                    f"<td>{tier}</td><td>{html.escape(why)}</td></tr>")
    return shell("Probar ejemplos",
            "<h1>Probar cualquier ejemplo online</h1>"
            "<p>A: nube CPU 1 clic. B: verificable online sin "
            "modelo. C: requiere backend/modelos, no se promete "
            "online. Nada se ejecuta en el navegador: Pages es "
            "estatico y NanoWSP usa torch.</p>"
            f"<p><a href='{CODESPACES}'>Codespaces</a> · "
            f"<a href='{COLAB}'>Colab</a></p>"
            "<table><tr><th>ejemplo</th><th>nivel</th>"
            "<th>motivo</th></tr>" + "".join(rows) +
            "</table>", "ejemplos.html", wide=True)


def render():
    """{nombre_html: bytes} determinista, sin tocar disco."""
    srcs = sources()
    slugs = {f: slug(f) for _, f in srcs}
    pages = {}
    toc, last_section = [], None
    for section, f in srcs:
        if section != last_section:
            toc.append(f"<h2>{html.escape(section)}</h2><ul>")
            last_section = section
        toc.append(f'<li><a href="{slugs[f]}.html">{html.escape(f)}</a></li>')
    toc.append("</ul>")
    cards = "".join(
        f"<a class='card' href='{dest}'><span class='badge'>"
        f"{html.escape(badge)}</span><h3>{html.escape(t)}</h3>"
        f"<p>{html.escape(d)}</p></a>"
        for dest, _src, t, d, badge in DYNAMIC)
    pages["index.html"] = shell(
        "Libro WSP-Lang",
        "<section class='hero'><h1>Programar los pesos, "
        "no entrenarlos.</h1><p>El libro de WSP-Lang: de lo "
        "mas simple a lo mas complejo, generado desde las "
        "fuentes del repo y siempre sincronizado "
        "(<code>--check</code>).</p>"
        "<a class='cta' href='en-vivo.html'>Ver ejemplos en vivo</a>"
        "<a class='cta ghost' href='ejemplos.html'>"
        "Probar online</a></section>"
        "<h2>En vivo, en tu navegador</h2>"
        f"<div class='cards'>{cards}</div>"
        "<h2>El libro, capitulo a capitulo</h2>"
        + "\n".join(toc), "index.html", wide=True)
    pages["en-vivo.html"] = live_page()
    pages["ejemplos.html"] = examples_page()
    for dest, src, _t, _d, _b in DYNAMIC:
        tpl = ROOT / src
        if tpl.exists():
            pages[dest] = tpl.read_bytes()
    for i, (section, f) in enumerate(srcs):
        raw = (ROOT / f).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8", "replace")
        body = ("<pre><code>%s</code></pre>" % html.escape(text)
                + try_panel(f, text)
                if f.endswith(".wspl")
                else md_to_html(text, slugs, str(Path(f).parent)))
        prev = (f'<a href="{slugs[srcs[i-1][1]]}.html">← anterior</a>'
                if i else "<span></span>")
        nxt = (f'<a href="{slugs[srcs[i+1][1]]}.html">siguiente →</a>'
               if i + 1 < len(srcs) else "<span></span>")
        pager = (f"<nav class='pager' aria-label='Capitulos'>"
                 f"{prev}<a href='index.html'>indice</a>{nxt}</nav>")
        pages[slugs[f] + ".html"] = shell(
            f, pager
            + f"<p class='src'>{html.escape(section)} · fuente "
              f"<code>{html.escape(f)}</code> · sha256 {digest}</p>"
            + body + pager, "index.html")
    return pages


def main(argv):
    pages = render()
    if "--check" in argv:
        stale = [n for n, b in pages.items()
                 if not (OUT / n).exists() or (OUT / n).read_bytes() != b]
        extra = [p.name for p in OUT.glob("*.html")
                 if p.name not in pages] if OUT.exists() else []
        if stale or extra:
            print(f"DESINCRONIZADO: {len(stale)} paginas difieren, "
                  f"{len(extra)} sobran. Regenera el libro.")
            return 1
        print(f"OK sincronizado: {len(pages)} paginas")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in pages.items():
        (OUT / name).write_bytes(data)
    print(f"Generadas {len(pages)} paginas en docs/libro/")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
