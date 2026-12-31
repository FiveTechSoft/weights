#!/usr/bin/env python3
"""Menú superior: «Explícamelo» en vez de «Libro».

Genera parche/docs/index.html (fragmento de menú exacto para
el repo) y expone transform_preview() para la vista previa.
Solo cambia la etiqueta de la opción superior; destino
#libro y posición intactos. Exige exactamente un enlace viejo
para no maquillar un estado inesperado.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_LINK = '<a href="#libro">Libro</a>'
NEW_LINK = '<a href="#libro">Explícamelo</a>'

REPO_SNIPPET = """<!-- Menú superior: «Explícamelo» en vez de «Libro» (2026-12-31)
     Sustituye solo la etiqueta de la opción superior en
     docs/index.html; destino #libro intacto. -->
<nav><a href="#libro">Explícamelo</a><a href="#evidencia">Evidencia</a><a href="#pilotos">Pilotos</a><a href="#juegos">Juegos 3D</a><a href="#paridad">Paridad</a><a href="#probar">Probar online</a><a href="https://github.com/FiveTechSoft/weights">GitHub</a></nav>
"""


def transform_preview(src):
    assert src.count(OLD_LINK) == 1, (
        f"enlace viejo esperado 1, encontrado {src.count(OLD_LINK)}"
    )
    assert src.count(NEW_LINK) == 0, "enlace nuevo ya presente"
    return src.replace(OLD_LINK, NEW_LINK, 1)


if __name__ == "__main__":
    out = os.path.join(HERE, "parche/docs/index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(REPO_SNIPPET)
    print("parche", out, len(REPO_SNIPPET.encode()))
