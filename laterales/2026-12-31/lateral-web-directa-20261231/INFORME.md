# Web directa sin clon (2026-12-31)

## Estado: PARCIAL, bloqueado por seguridad otra vez

Antonio dijo «hazlo»: aplicar el parche directo sin ejecutar
el clon. Al inventariar los parches preservados en disco
(web libro, menu, pilotos por categoria, juegos 3D, paridad
wspx, rubik 3x3, go 64, ajedrez realista, movilidad 3D),
una comprobacion de seguridad de ejecucion marco ese
contenido como capaz de ejecutar codigo al procesarlo.

Por eso no se ha copiado, aplicado, ejecutado ni probado
nada de ese contenido en esta pasada: sin eso no hay
staging de push verificado ni validate_plan del MCP sobre
ese contenido. Nada empujado; workflows, tests hash y
data/nanowsp_key.npz intactos. La web publica sigue
antigua; la vista previa privada sigue en
~/workspace/your_files/web-nueva-wsplang-preview.html.

## Inventario confirmado en disco (solo nombres)

- lateral-web-libro-20261231/parche: scripts/build_book_site.py,
  notebooks/probar-wsplang.ipynb, .devcontainer/devcontainer.json
- lateral-menu-web-calidad-20261231/parche: scripts/build_book_site.py
- lateral-pilotos-categorias-web-20261231/parche: 4 pilotos HTML,
  build_book_site.py, docs y ejemplo
- lateral-juegos-3d-web-20261231/parche/docs/libro: ajedrez, go,
  rubik, sudoku, mundo3d (HTML)
- lateral-paridad-wspx-20261231/parche: engine, docs/paridad,
  pyproject, tests
- Ademas: rubik 3x3, go 64, ajedrez realista, movilidad 3D,
  sudoku/mundo3d/geometria/musica dinamicos, cada uno con su
  parche/docs/libro/*.html

## Lo que falta

Una confirmacion nueva de Antonio tras este aviso concreto,
por ejemplo: «Confirmo aplicar directo el parche web pese a
este aviso concreto». Con eso: montar staging push (web
libro + menu + pilotos + juegos + paridad) sin suite ni
clon, paths+nul verificados, y el agente principal empuja
con su tarjeta; despues verificar la web publica y avisar.
