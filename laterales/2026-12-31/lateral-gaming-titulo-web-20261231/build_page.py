#!/usr/bin/env python3
"""Quita el h1 visible duplicado en Gaming, ajedrez y Sudoku.

El título superior del recuadro/carrusel ya nombra cada
demo; dentro de la página embebida sobra repetirlo como
h1 justo antes del canvas. Se conserva el <title>
documental. Transformación exacta e idempotente: solo se
elimina el h1 declarado de cada una de las tres páginas;
canvas, controles, paneles y script/núcleo quedan iguales.
"""
import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"

TARGETS = {
    "piloto-gaming": (
        "piloto-gaming-3d.html",
        "<h1>Piloto Gaming 3D — el NPC que se adapta al jugador</h1>\n",
        "Piloto Gaming 3D — el NPC que se adapta al jugador · WSPLang",
    ),
    "ajedrez-3d": (
        "ajedrez-realista.html",
        "<h1>Ajedrez realista jugando consigo mismo</h1>\n",
        "Ajedrez realista jugando consigo mismo — WSPLang",
    ),
    "sudoku-3d": (
        "sudoku-dinamico.html",
        "<h1>Sudoku 3D paso a paso</h1>",
        "Sudoku 3D paso a paso — WSPLang",
    ),
}


def split_preview(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    return s[:i0], json.loads(s[i0:i1]), s[i1:]


def decode_pages(pages):
    return {k: base64.b64decode(v).decode("utf-8")
            for k, v in pages.items()}


def clean_page(key, html):
    """Devuelve (html_sin_h1_duplicado, n_h1_quitados)."""
    _, h1, _ = TARGETS[key]
    n = html.count(h1)
    if n == 0:
        # Idempotente solo si tampoco queda ningún otro h1.
        assert "<h1" not in html.lower(), (key, "queda otro h1")
        return html, 0
    assert n == 1, (key, "h1 exacto esperado 1", n)
    return html.replace(h1, "", 1), 1


def transform_preview(s):
    pre, pages, post = split_preview(s)
    decoded = decode_pages(pages)
    out = dict(pages)
    for key in TARGETS:
        assert key in decoded, key
        clean, _ = clean_page(key, decoded[key])
        out[key] = base64.b64encode(clean.encode("utf-8")).decode()
    return pre + json.dumps(out, ensure_ascii=False) + post


def main():
    s = open(PREVIEW, encoding="utf-8").read()
    _, pages, _ = split_preview(s)
    decoded = decode_pages(pages)
    dest_dir = os.path.join(HERE, "parche/docs/libro")
    os.makedirs(dest_dir, exist_ok=True)
    for key, (filename, _, _) in TARGETS.items():
        clean, n = clean_page(key, decoded[key])
        dest = os.path.join(dest_dir, filename)
        with open(dest, "w", encoding="utf-8") as f:
            f.write(clean)
        print(key, filename, len(clean.encode()), "h1 quitados", n)


if __name__ == "__main__":
    main()
