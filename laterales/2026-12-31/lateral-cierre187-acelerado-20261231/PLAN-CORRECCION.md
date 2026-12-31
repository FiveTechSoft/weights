# Correccion cierre 187 (2026-12-31, retorno y correccion)
Ultimo positivo: parches integra/falso-fallo/imprint aplican
limpios sobre main d1092fc y ronda 187 trasplantada.
Un cambio: el generador web de pilotos no conoce geometria
viva, musica viva ni juegos 3D (posteriores), y la portada
docs/index.html sigue siendo la antigua; se anaden esas 7
tarjetas a DYNAMIC con plantillas en scripts/ y se redirige
docs/index.html a libro/. Puerta nueva declarada antes de
medir: build_book_site genera y --check exit 0, marcadores
libro/Codespaces/Colab/pilotos/3D presentes, enlaces
internos rotos = 0 en docs/libro. La puerta del PLAN.md
no se mueve.

## Correccion 2 (main se movio durante la suite)
Main paso de d1092fc a cc90fe4 con web directa aplicada
(landing docs/index.html nueva, piloto movilidad y rubik
3D mejorados, paginas ajedrez-realista/go-64-3d/
piloto-movilidad-3d). Retorno: no pisar esa web. Un
cambio: plantillas scripts/ de piloto-movilidad y
rubik-3d se actualizan a las versiones remotas, se
anaden las 3 paginas nuevas a DYNAMIC con plantilla, se
regenera docs/libro y docs/index.html remoto se conserva
tal cual (fuera del staging). Puerta: --check exit 0,
enlaces rotos 0, suite ya verde sin tocar codigo Python
de engine/tests (solo HTML/plantillas).
