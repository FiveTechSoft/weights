# Parche menú web profesional (aplicar al cierre 187)

Sobre el parche web-libro + ajedrez dinámico. Sustituye
`scripts/build_book_site.py` por el de `parche/scripts/` y
copia las plantillas dinámicas a `scripts/` con estos
nombres (fuentes sincronizadas por `--check`):

| Plantilla en repo | Origen (lateral 2026-12-31) |
|---|---|
| `scripts/ajedrez_dinamico.html` | ajedrez-web-dinamica `parche/scripts/` |
| `scripts/go_dinamico.html` | go-selfplay `parche/pagina-go-selfplay.html` |
| `scripts/rubik_dinamico.html` | rubik-web `parche/scripts/` |
| `scripts/sudoku_dinamico.html` | sudoku-web-dinamica `parche/docs/libro/` |
| `scripts/mundo3d_dinamico.html` | mundo3d-web `parche/docs/libro/` |
| `scripts/calidad_mundo3d.html` | calidad-mundo3d `parche/docs/libro/` |

Genera `docs/libro/` con menú fijo (Libro · Ejemplos en
vivo · Probar online · GitHub), hub `en-vivo.html` con
tarjetas a los 6 ejemplos, portada con héroe y tarjetas,
tema claro/oscuro, responsive y accesibilidad básica.
Regenerar: `python3 scripts/build_book_site.py`;
sincronía: `--check`.
