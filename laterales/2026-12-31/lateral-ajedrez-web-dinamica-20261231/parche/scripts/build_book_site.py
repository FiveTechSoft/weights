#!/usr/bin/env python3
"""build_book_site.py — La web del repo ES el libro WSP-Lang.

Genera docs/libro/*.html desde las fuentes del repo (README,
WSP-LANG, docs/*.md, programs/canonical/*.wspl, roadmap...),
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
    ("2. El lenguaje", ["WSP-LANG.md", "docs/wsplang_specification.md",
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


CSS = ("body{font-family:system-ui,sans-serif;max-width:900px;"
       "margin:2rem auto;padding:0 1rem;line-height:1.6}"
       "pre{background:#0b1120;color:#e2e8f0;padding:1rem;"
       "overflow-x:auto;border-radius:.5rem}"
       "table{border-collapse:collapse}td{border:1px solid #ccc;"
       "padding:.4rem .6rem}.src{color:#666;font-size:.85em}"
       "nav{display:flex;justify-content:space-between}")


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
    return ("<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
            f"<title>Probar ejemplos · Libro WSP-Lang</title>"
            f"<style>{CSS}</style></head><body>"
            "<nav><a href='index.html'>indice</a></nav>"
            "<h1>Probar cualquier ejemplo online</h1>"
            "<p>A: nube CPU 1 clic. B: verificable online sin "
            "modelo. C: requiere backend/modelos, no se promete "
            "online. Nada se ejecuta en el navegador: Pages es "
            "estatico y NanoWSP usa torch.</p>"
            f"<p><a href='{CODESPACES}'>Codespaces</a> · "
            f"<a href='{COLAB}'>Colab</a></p>"
            "<table><tr><td>ejemplo</td><td>nivel</td>"
            "<td>motivo</td></tr>" + "".join(rows) +
            "</table></body></html>\n").encode()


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
    pages["index.html"] = (
        "<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
        f"<title>Libro WSP-Lang</title><style>{CSS}</style></head><body>"
        "<h1>Libro WSP-Lang</h1><p>Generado desde las fuentes del "
        "repo por <code>scripts/build_book_site.py</code>; "
        "<code>--check</code> garantiza la sincronia.</p>"
        + "\n".join(toc)
        + "<p><a href='ejemplos.html'>Probar cualquier ejemplo "
          "online</a></p>"
        + "<p><a href='ajedrez-dinamico.html'>Ajedrez contra si "
          "mismo, aprendiendo en vivo (nivel D, en tu navegador)"
          "</a></p></body></html>\n").encode()
    pages["ejemplos.html"] = examples_page()
    # Pagina dinamica ajedrez self-play (nivel D: corre en el
    # navegador). La plantilla es fuente del repo: si cambia
    # sin regenerar, --check falla igual que con un capitulo.
    tpl = ROOT / "scripts" / "ajedrez_dinamico.html"
    if tpl.exists():
        pages["ajedrez-dinamico.html"] = tpl.read_bytes()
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
        pages[slugs[f] + ".html"] = (
            "<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
            f"<title>{html.escape(f)} · Libro WSP-Lang</title>"
            f"<style>{CSS}</style></head><body>"
            f"<nav>{prev}<a href='index.html'>indice</a>{nxt}</nav>"
            f"<p class='src'>{html.escape(section)} · fuente "
            f"<code>{html.escape(f)}</code> · sha256 {digest}</p>"
            f"{body}<nav>{prev}<a href='index.html'>indice</a>{nxt}</nav>"
            "</body></html>\n").encode()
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
