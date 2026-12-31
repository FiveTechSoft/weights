# Lateral: ajedrez casillas retorno y correccion web (2026-12-31)

Antonio el 2026-12-31: «el tablero de ajedrez sigue sin mostrar
todas sus casillas correctamente coloreadas». Retorno y
correccion desde el ultimo positivo declarado: la pasada
anterior verifico colores declarados y paridad, pero no el
color realmente pintado encima en cada casilla. Diagnostico
medido sobre la pagina actual: `board()` mete el marco entero
y las 64 casillas en la misma lista `POLYS` y `flush()` ordena
por profundidad media; el marco (profundidad 0) se pinta despues
de las 32 casillas con profundidad negativa y las tapa con su
color #4a2c17. Resultado reproducido: 32/64 centros de casilla
con el color del marco, no el suyo. Una sola correccion: pintar
por capas, primero el marco con su `flush()` y despues las 64
casillas con el suyo, sin tocar colores, paridad (a1 oscura,
h1 clara), nucleo de juego verificado ni el resto de la pagina.
Solo titulo superior, como ya estaba. Vista previa privada
actualizada; web publica aun antigua declarada, sin inventar
cifras: solo cifras ya verificadas (sellado vs cero del nucleo
en retenido ood fuera de distribucion).

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: todo propio, sin codigo ni
pesos de terceros, sin referencias externas ni red. MCP real
del repo (engine/wsplang_mcp_server.py) por stdio con
validate_plan kind='lateral' antes de medir, mas server_info y
round_status de solo lectura: mcp. Checkpoint: results.json
reanudable por bloques (diagnostico, pagina, verificacion,
vista previa). Presupuesto de bytes: artefacto <= 1048576 bytes
de pagina; igual presupuesto para controles. Riesgos: que el
marco vuelva a tapar casillas al girar la camara, contraste
insuficiente, romper el nucleo verificado, declarar publicada
la web cuando es vista previa privada. Parada declarada: si el
nucleo cambia de hash o un solo centro de casilla no sale con
su color, se declara parcial y no se maquilla. Retorno y
correccion: si una clausula no cruza, volver al ultimo
positivo, cambiar una cosa con puerta nueva declarada antes y
repetir sin mover esta puerta.

## Piezas

1. Pagina ajedrez-realista.html: `board()` pinta el marco en
   una capa y las 64 casillas en la siguiente (dos `flush()`
   separados), 32 claras #f7ead0 y 32 oscuras #8a5a33, a1
   oscura y h1 clara, rejilla, coordenadas a-h / 1-8, piezas
   Staunton, pesos en vivo, solo titulo superior.
2. Verificacion: verify.js ejecuta la pagina entera en node
   con canvas grabador que registra cada relleno en orden de
   pintado y comprueba el color superior en el centro de las
   64 casillas en la camara inicial y en camaras giradas
   (yaw/pitch variados): 64/64 con su color, 32 claras y 32
   oscuras, esquinas a1 oscura / h1 clara / a8 clara / h8
   oscura; nucleo byte-identico al verificado, 12 partidas
   selladas, 0 ilegales, pesos cambian, sellado vs cero,
   contraste claro/oscuro >= 3 y oscura/marco >= 1.8,
   regeneracion byte-identica de la vista previa.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de construir;
(b) nucleo byte-identico al verificado (mismo hash) y 0
jugadas ilegales en 12 partidas selladas con pesos que cambian;
(c) color pintado superior correcto en 64/64 centros de
casilla en camara inicial y en al menos 4 camaras giradas,
32 claras y 32 oscuras, a1 oscura, h1 clara, a8 clara, h8
oscura, contraste de luminancia claro/oscuro >= 3 y contraste
oscura/marco >= 1.8, tablero completo con margen >= 16 px en
la vista inicial; (d) sin referencias externas de red salvo
enlace GitHub, responsive y camara arrastrable; (e) solo
titulo superior y aviso honesto de vista previa; (f) tamano
<= 1048576 bytes y vista previa regenerada byte-identica;
(g) sin tocar ronda 187, tests hash ni workflows, y sin
data/nanowsp_key.npz. PARCIAL si falta una clausula de (b)-(f).
NEGATIVO si (b) y (c) fallan a la vez. Control revuelto y
constante obligatorios en la evidencia del nucleo (pesos cero
peores que aprendidos). Metrica secundaria: bytes de pagina
<= 1048576. Umbral de metrica secundaria declarado:
<= 1048576 bytes.
