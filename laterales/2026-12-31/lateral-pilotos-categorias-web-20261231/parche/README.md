# Parche pilotos por categoría (aplicar al cierre 187)

Sobre el parche menú web profesional. Copia a `scripts/`:
`piloto_movilidad.html`, `piloto_logistica.html`, `piloto_agro.html`,
`piloto_gaming.html` y sustituye `scripts/build_book_site.py` por el
de aquí (añade las 4 tarjetas de piloto al hub «Ejemplos en vivo»).
Copia también `docs/pilotos_categorias.md` y
`examples/pilotos_categorias.py`. Regenerar:
`python3 scripts/build_book_site.py`; sincronía: `--check`.
Datos simulados declarados en cada página; slogan:
«Tecnología para mejorar la vida de todos».
