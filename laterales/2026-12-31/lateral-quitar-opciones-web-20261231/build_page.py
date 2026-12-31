#!/usr/bin/env python3
"""Portada: quitar las tres opciones de arriba del hero.

Genera parche/docs/index.html (instrucción exacta para el
repo) y expone transform_preview() para la vista previa.
Solo borra el bloque CTA + slogan del hero para que el
gráfico de movilidad suba. Exige exactamente un bloque.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK = ('\n<div class="cta"><a class="btn primary" href="#pilotos">'
         'Probar los pilotos en vivo</a>'
         '<a class="btn ghost" href="#libro">Explícamelo</a></div>'
         '\n<p class="slogan">Tecnología para mejorar la vida de todos</p>')

REPO_SNIPPET = """<!-- Portada hero: quitar opciones de arriba (2026-12-31)
     Borra en docs/index.html, solo en el hero, el bloque
     <div class="cta">...Probar los pilotos en vivo...
     Explícamelo...</div> y la línea
     <p class="slogan">Tecnología para mejorar la vida de
     todos</p> que le sigue, para que el gráfico de
     movilidad suba. El slogan del pie y de la meta
     descripción se conservan. -->
"""


def transform_preview(src):
    assert src.count(BLOCK) == 1, (
        f"bloque esperado 1, encontrado {src.count(BLOCK)}"
    )
    return src.replace(BLOCK, "", 1)


if __name__ == "__main__":
    out = os.path.join(HERE, "parche/docs/index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(REPO_SNIPPET)
    print("parche", out, len(REPO_SNIPPET.encode()))
