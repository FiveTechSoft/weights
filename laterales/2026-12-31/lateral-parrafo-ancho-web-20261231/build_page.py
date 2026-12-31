#!/usr/bin/env python3
"""Portada: parrafo .lead al mismo ancho que el encabezado h1.

Genera parche/docs/index.html (instruccion exacta para el
repo) y expone transform_preview() para la vista previa.
Solo toca la regla CSS .lead; las paginas embebidas no se
tocan. Exige exactamente una regla vieja.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

OLD = ".lead{font-size:1.18rem;color:var(--mut);max-width:36rem}"
NEW = (".lead{font-size:1.18rem;color:var(--mut);"
       "width:100%;max-width:none}")

PARCHE = """<!-- Portada: parrafo al ancho del encabezado (2026-12-31)
     En docs/index.html, en el CSS de la portada, cambia la
     regla del parrafo bajo el titular:
       .lead{font-size:1.18rem;color:var(--mut);max-width:36rem}
     por:
       .lead{font-size:1.18rem;color:var(--mut);width:100%;max-width:none}
     El h1 superior no tiene max-width y ambos viven en el
     mismo contenedor hero, asi parrafo y encabezado comparten
     exactamente el mismo ancho de caja en cualquier viewport.
     Texto del parrafo, titular, recuadro y tarjetas intactos.
-->
"""


def transform_preview(src):
    n = src.count(OLD)
    assert n == 1, f"regla .lead vieja: {n} (esperada 1)"
    assert src.count(NEW) == 0, "regla nueva ya presente"
    return src.replace(OLD, NEW, 1)


if __name__ == "__main__":
    destino = os.path.join(HERE, "parche", "docs", "index.html")
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    open(destino, "w", encoding="utf-8").write(PARCHE)
    print("parche ok", destino, len(PARCHE.encode()), "bytes")
