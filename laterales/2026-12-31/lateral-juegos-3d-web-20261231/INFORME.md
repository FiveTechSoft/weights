# Juegos solos en 3D vistoso — POSITIVO, todo con MCP

Antonio el 2026-12-31: «en las paginas web del repo en donde
se ven los juegos jugando solos, usa 3D siempre que puedas,
para que se vean muy vistosos».

**Veredicto: POSITIVO segun la puerta declarada en PLAN.md**
(`validate_plan` 17/17 antes de medir, mas `server_info` y
`round_status` de solo lectura; ronda 187 intacta, nada
encolado, sin push, repo intacto).

## Facil

Las cinco paginas de juegos que juegan solos ahora se ven
en 3D de verdad: canvas con proyeccion propia (camara
arrastrable yaw/pitch, caras sombreadas, sombras, altura
por pieza), sin librerias ni red. Ajedrez con piezas-torre
de altura segun valor, go con piedras esfericas sobre
tablero con grosor, rubik como cubo real que gira, sudoku
con celdas que se elevan al deducir y mundo voxel con
edificios, ventanas, trafico y agente rosa. En todas, los
pesos se ven reescribiendose conforme aprenden.

## Medido (nucleo de la pagina == nucleo en node, por hash)

| Juego | Sellado | Ilegales | Dist. pesos | Artefacto |
|---|---|---:|---:|---:|
| Ajedrez | 87,5% vs cero (20) | 0 | 1,16 | 16 B |
| Go 7x7 | 12 partidas completas | 0 | 0,20 | 12 B |
| Rubik 2x2 | 20/20 mezclas 8 giros | — | 0,94 | 12 B |
| Sudoku | 20/20 unica solucion | — | 1,75 | 18 B |
| Mundo | 63,3% (revuelto 0%, cero 3,3%) | 0 | 6,41 | 12 B |

Sudoku: 940 pasos de deduccion frente a 11 de busqueda MRV
(arnes declarado). Mundo I=5277,5 en 12 B. Paginas de
9,0 a 13,1 KB (< 60 KB), sin red, canvas+yaw/pitch+
reproducir/pausa+pesos visibles en las 5, sintaxis y
ejecucion con DOM simulado OK en las 5, determinismo 2/2,
regeneracion byte-identica (`build_pages.py`).

## Limite honesto

Render 3D propio en canvas, sin WebGL: vistoso y ligero,
no fotorrealista. Las miniaturas son las ya declaradas en
sus laterales (ajedrez/go fuerza de patio, rubik 2x2 no
3x3, sudoku busqueda MRV arnes, mundo ciudad de juguete).
Parche en `parche/` sin aplicar hasta el cierre de la 187;
la web publica sigue antigua y la vigilancia cada 10
minutos sigue activa. Sin captura en navegador real:
verificado por estructura, sintaxis y ejecucion simulada.

## Ficheros

- `parche/docs/libro/ajedrez-3d.html` · `go-3d.html` ·
  `rubik-3d.html` · `sudoku-3d.html` · `mundo3d-vistoso.html`
- `parche/README.md` (como aplicar y enlazar desde el hub)
- `build_pages.py`, `core-go.js`, `core-rubik.js`,
  `core-sudoku.js`, `verify.js`, `results.json`
- `PLAN.md`, `mcp_validate.py`, `mcp_validate.json`,
  `MCP-PROPUESTA.md`
