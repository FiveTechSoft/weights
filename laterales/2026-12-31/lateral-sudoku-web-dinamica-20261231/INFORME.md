# Sudoku dinamico en web, paso a paso (2026-12-31)

**POSITIVO 4/4, todo con MCP** (`validate_plan` 17/17 antes
de medir; ronda 187 intacta, nada encolado, sin push).

Facil: si, se puede ver resolviendolo paso a paso en la web.
La pagina del parche pinta el tablero, reproduce la traza
con reproducir/pausa/paso a paso/reiniciar y velocidad, y en
cada paso dice el por que con las celdas citadas en azul:
«En fila 4, columna 1 solo puede ir el 4: el 1 esta en su
fila, el 2 en su fila, el 3 en su caja...». Lo que se ve es
lo que se midio: el nucleo JS va incrustado identico
(sha256 `afadd309...`) al fichero verificado en node.

| Puerta | Resultado |
|---|---:|
| Sellado 20 puzles 9x9 solucion unica, 30-36 pistas | **20/20 exactos** |
| Por que verificado, pasos de deduccion | **942/942, 100%** |
| Pasos de busqueda MRV (arnes declarado) | 16 de 958 |
| Control revuelto / constante, mismos 8 bytes | 0/20 / 0/20 |
| Pagina autocontenida, sin red, controles | si, 14.094 B |
| Determinismo | identico, I=12.500 en 8 bytes |

Oraculo Python independiente: replay de cada paso, citas
pares reales cubriendo los 8 digitos descartados, solucion
final exacta y pistas respetadas. CPU 3,2 s. JS de la
pagina comprobado con `node --check`.

Parche listo en `parche/docs/libro/`:
`sudoku-dinamico.html` (autocontenida, 20 puzles sellados
incrustados, selector de puzle) y `sudoku-core.js` (el
nucleo verificable fuera del navegador). Se aplica al
cierre de la 187 junto al parche web-libro; la web publica
aun no lo presenta.

Limite honesto: la deduccion vive en la regla de pares
(8 bytes heredados) y la busqueda MRV es arnes declarado,
no pesos ni solver dentro de `.wspl`; puzles generados por
nosotros con semillas nuevas, no de un humano; el por que
es eliminacion por pares, no cadena larga. Siguiente sin
encolar: aplicar al cierre de la 187 y verificar en la web
publica (vigilancia cada 10 minutos ya activa).
