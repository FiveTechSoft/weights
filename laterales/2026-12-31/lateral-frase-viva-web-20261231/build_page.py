#!/usr/bin/env python3
"""Portada: frase IA viva nueva en el h1.

Genera parche/docs/index.html (fragmento h1 exacto para el
repo) y expone transform_preview() para la vista previa.
Solo cambia el titular; degradado en la segunda mitad.
Exige exactamente un h1 antiguo para no maquillar un estado
inesperado.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_H1 = '<h1>Un modelo estático de IA está muerto. <span class="grad">Los modelos de IA nuestros están vivos.</span></h1>'
NEW_H1 = '<h1>Un modelo de IA está vivo si <span class="grad">cambia y mejora por su uso en tiempo real</span></h1>'
NEW_PHRASE = 'Un modelo de IA está vivo si cambia y mejora por su uso en tiempo real'

REPO_SNIPPET = """<!-- Portada h1: frase IA viva (2026-12-31)
     Sustituye solo el titular principal en docs/index.html;
     texto visible exacto: Un modelo de IA está vivo si
     cambia y mejora por su uso en tiempo real -->
<h1>Un modelo de IA está vivo si <span class="grad">cambia y mejora por su uso en tiempo real</span></h1>
"""


def transform_preview(src):
    assert src.count(OLD_H1) == 1, (
        f"h1 antiguo esperado 1, encontrado {src.count(OLD_H1)}"
    )
    assert src.count(NEW_H1) == 0, "h1 nuevo ya presente"
    return src.replace(OLD_H1, NEW_H1, 1)


if __name__ == "__main__":
    out = os.path.join(HERE, "parche/docs/index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(REPO_SNIPPET)
    print("parche", out, len(REPO_SNIPPET.encode()))
