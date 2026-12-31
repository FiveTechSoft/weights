#!/usr/bin/env python3
"""Demos solo con titulo: quita la cabecera que sobra.

En cada pagina embebida se eliminan, solo en el tramo
anterior al primer <canvas> (la demo), los elementos de
cabecera: <nav>, kicker, eyebrow, frase, slogan, lead,
sub, big introductorio, badges y el <p> de slogan sin
clase de foto animada. Queda el h1 y la demo en marcha;
controles, paneles, pesos, evidencia y script/nucleo
quedan byte a byte iguales. Idempotente: limpiar una
pagina ya limpia no la cambia.
"""
import base64
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PREVIEW = "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html"

FILENAMES = {
    "piloto-movilidad": "piloto-movilidad-3d.html",
    "piloto-logistica": "piloto-logistica-3d.html",
    "piloto-agro": "piloto-agrotech-3d.html",
    "piloto-gaming": "piloto-gaming-3d.html",
    "ajedrez-3d": "ajedrez-realista.html",
    "go-3d": "go-64-3d.html",
    "rubik-3d": "rubik-3d.html",
    "sudoku-3d": "sudoku-dinamico.html",
    "mundo3d": "mundo3d-calidad.html",
    "paridad": "paridad.html",
    "foto-animada": "foto-animada.html",
    "forma-geometrica": "forma-geometrica-3d.html",
}

HEADER_CLASSES = ("kicker", "eyebrow", "frase", "slogan",
                  "lead", "sub", "big", "badges")


def clean_page(html):
    """Devuelve (html_limpio, n_elementos_cabecera_quitados)."""
    i = html.lower().find("<canvas")
    if i < 0:
        i = len(html)
    head, rest = html[:i], html[i:]
    removed = 0

    def drop(pattern, s, flags=re.S | re.I):
        nonlocal removed
        s2, n = re.subn(pattern, "", s, flags=flags)
        removed += n
        return s2

    head = drop(r"<nav\b[^>]*>.*?</nav>\s*", head)
    for cls in HEADER_CLASSES:
        head = drop(
            r"<(p|div|span)\b[^>]*class=\"[^\"]*\b" + cls +
            r"\b[^\"]*\"[^>]*>.*?</\1>\s*", head)
    # Slogan sin clase antes del titulo (foto animada).
    head = drop(r"<p>\s*TECNOLOGÍA PARA MEJORAR LA VIDA DE TODOS\s*</p>\s*",
                head)
    return head + rest, removed


def split_preview(s):
    i0 = s.index("const PAGES=") + len("const PAGES=")
    i1 = s.index(";\nfunction openPage", i0)
    return s[:i0], json.loads(s[i0:i1]), s[i1:]


def decode_pages(pages):
    return {k: base64.b64decode(v).decode("utf-8")
            for k, v in pages.items()}


def transform_preview(s):
    pre, pages, post = split_preview(s)
    out = {}
    for k, html in decode_pages(pages).items():
        clean, _ = clean_page(html)
        out[k] = base64.b64encode(clean.encode("utf-8")).decode()
    return pre + json.dumps(out, ensure_ascii=False) + post


def main():
    s = open(PREVIEW, encoding="utf-8").read()
    _, pages, _ = split_preview(s)
    dest_dir = os.path.join(HERE, "parche/docs/libro")
    os.makedirs(dest_dir, exist_ok=True)
    for k, html in decode_pages(pages).items():
        clean, n = clean_page(html)
        dest = os.path.join(dest_dir, FILENAMES[k])
        with open(dest, "w", encoding="utf-8") as f:
            f.write(clean)
        print(k, FILENAMES[k], len(clean.encode()), "quitados", n)


if __name__ == "__main__":
    main()
