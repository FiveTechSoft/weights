#!/usr/bin/env python3
"""Portada: titular «Mejoran cuanto más se usan» en el h1.

Genera parche/docs/index.html (fragmento h1 exacto para el
repo) y expone transform_preview() para la vista previa.
Solo cambia el titular; degradado en la segunda mitad.
Exige exactamente un h1 anterior para no maquillar un
estado inesperado.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_H1 = '<h1>Un modelo de IA está vivo si <span class="grad">cambia y mejora por su uso en tiempo real</span></h1>'
NEW_H1 = '<h1>Mejoran cuanto <span class="grad">más se usan</span></h1>'
NEW_PHRASE = 'Mejoran cuanto más se usan'

REPO_SNIPPET = """<!-- Portada h1: Mejoran cuanto más se usan (2026-12-31)
     Sustituye solo el titular principal en docs/index.html;
     texto visible exacto: Mejoran cuanto más se usan -->
<h1>Mejoran cuanto <span class="grad">más se usan</span></h1>
"""


def transform_preview(src):
    assert src.count(OLD_H1) == 1, (
        f"h1 anterior esperado 1, encontrado {src.count(OLD_H1)}"
    )
    assert src.count(NEW_H1) == 0, "h1 nuevo ya presente"
    return src.replace(OLD_H1, NEW_H1, 1)


if __name__ == "__main__":
    out = os.path.join(HERE, "parche/docs/index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(REPO_SNIPPET)
    print("parche", out, len(REPO_SNIPPET.encode()))
