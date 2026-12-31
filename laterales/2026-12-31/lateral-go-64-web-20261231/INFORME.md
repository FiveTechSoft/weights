# Go 64x64 web 3D — POSITIVO (2026-12-31)

Antonio: «el tablero de go, 64 x 64». Todo con MCP
(`validate_plan` kind='lateral' 17/17 antes de medir, mas
server_info y round_status de solo lectura; evidencia en
mcp_validate.json). Fuera de la cadena, ronda 187 intacta,
nada encolado, sin push, repo intacto.

## Fácil

El Go ya no es 7×7: es un tablero gigante 64×64, 4096
intersecciones (el clásico es 19×19), en 3D vistoso —tablero
de madera con grosor, piedras esféricas con sombra, cámara
arrastrable yaw/pitch y zoom—, jugando solo y reescribiendo
sus 6 pesos (24 bytes) tras cada episodio delante de ti.
Captura real por libertades, suicidio prohibido, ko simple.

## Puerta y retorno y corrección

Puerta declarada antes en PLAN.md, sin moverla. Principal
negativo en una cláusula: el episodio 3 capturó 357 piedras
de golpe y quedó en 543 piedras (<700). Corrección 1
(PLAN-CORRECCION.md, ridge λ 8→120): aún 301 capturas, 599
piedras. Corrección 2 (PLAN-CORRECCION2.md, ruido de
exploración 0,35→1,0): cruza todo.

Verificado en node con el núcleo idéntico al de la página
(hash SHA-256 igual, extracción por marcadores), 13/13:

| Episodio aprendizaje | Jugadas | Capturas | Piedras | Ilegales |
|---|---:|---:|---:|---:|
| 1 (semilla 1000) | 900 | 2 | 898 | 0 |
| 2 (semilla 1001) | 900 | 1 | 899 | 0 |
| 3 (semilla 1002) | 900 | 71 | 829 | 0 |

Pesos: distancia 0,107 desde cero (>0,01), mostrados en
página. Sellado retenido OOD, 4 episodios semillas nuevas,
3600 jugadas por brazo, 0 ilegales en los tres brazos a
igual coste (24 bytes): aprendiz marcador −36 y 1324
capturas; constante +1 y 3 capturas; control revuelto −2 y
16 capturas. Determinismo 2/2. Página 15.395 bytes (<60 KB),
sin red, regeneración byte-idéntica (sha256 409ea2e8…),
episodio node máximo 770 ms (<5 s).

## Límite honesto

64×64 no es el Go clásico 19×19: es lo pedido y se declara
en la página. Episodio de 900 jugadas, no partida completa
(~3000). Arnés de candidatos declarado: mira cerca de las
piedras más una muestra (tope 420), porque evaluar las 4096
casillas por jugada atascaría el navegador; la ley de
captura y la legalidad son exactas. El aprendiz NO supera a
los controles en margen sellado (I = −354 por KB con la
fórmula de margen): lo positivo es el tablero gigante en 3D
jugando solo con aprendizaje visible y legal, no fuerza de
juego. Parche sin aplicar hasta cierre 187; la web pública
sigue antigua. Vista previa privada actualizada (tarjeta
«Go 64×64 3D»): enlace temporal en el parte, caduca
2027-01-02.

## Ficheros

PLAN.md, PLAN-CORRECCION.md, PLAN-CORRECCION2.md,
core-go64.js, build_page.py, verify.js, results.json,
mcp_validate.py/json, update_preview.py,
parche/docs/libro/go-64-3d.html, MCP-PROPUESTA.md.
Siguiente pieza sin encolar: aplicar al cierre 187 y avisar.
