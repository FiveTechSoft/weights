#!/usr/bin/env python3
"""Portada: «Explícamelo» en vez de «Leer el libro».

Genera parche/docs/index.html (fragmento CTA exacto para el
repo) y expone transform_preview() para la vista previa.
Solo cambia la etiqueta del botón secundario; destino
#libro, clases y posición intactos. Idempotente sobre una
vista previa ya transformada no: exige exactamente un botón
viejo para no maquillar un estado inesperado.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_BUTTON = '<a class="btn ghost" href="#libro">Leer el libro</a>'
NEW_BUTTON = '<a class="btn ghost" href="#libro">Explícamelo</a>'

REPO_SNIPPET = """<!-- Portada CTA: «Explícamelo» en vez de «Leer el libro» (2026-12-31)
     Sustituye solo la etiqueta del botón secundario del hero
     en docs/index.html; destino #libro intacto. -->
<div class="cta"><a class="btn primary" href="#pilotos">Probar los pilotos en vivo</a><a class="btn ghost" href="#libro">Explícamelo</a></div>
"""


def transform_preview(src):
    assert src.count(OLD_BUTTON) == 1, (
        f"botón viejo esperado 1, encontrado {src.count(OLD_BUTTON)}"
    )
    assert src.count(NEW_BUTTON) == 0, "botón nuevo ya presente"
    return src.replace(OLD_BUTTON, NEW_BUTTON, 1)


if __name__ == "__main__":
    out = os.path.join(HERE, "parche/docs/index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(REPO_SNIPPET)
    print("parche", out, len(REPO_SNIPPET.encode()))
