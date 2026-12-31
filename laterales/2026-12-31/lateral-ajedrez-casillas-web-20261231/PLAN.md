# Lateral: ajedrez casillas bien coloreadas web (2026-12-31)

Antonio el 2026-12-31: «todas las casillas del tablero de
ajedrez no se ven bien coloreadas». Revision de la pagina actual
de la vista previa (solo titulo, tablero completo): la paridad
esta invertida, a1 sale clara cuando en ajedrez a1 es oscura y
h1 clara; ademas la casilla oscura #6e3b1e casi se funde con el
marco de madera y la sombra de las piezas (alfa .38) ensucia el
color. Este lateral corrige solo el dibujo: paridad correcta
(a1 oscura, h1 clara, a8 clara, h8 oscura), casillas claras
#f7ead0 y oscuras #8a5a33 bien separadas entre si y del marco
#4a2c17, rejilla mas marcada y sombra mas suave para que las 64
casillas se lean coloreadas. El nucleo de juego verificado
(self-play, pesos que se reescriben) se conserva byte a byte.
Solo titulo superior en la demo, como pidio Antonio. Vista
previa privada actualizada; web publica aun antigua declarada,
sin inventar cifras: solo cifras ya verificadas (sellado vs
cero del nucleo en retenido ood fuera de distribucion).

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: todo propio, sin codigo ni
pesos de terceros, sin referencias externas ni red. MCP real
del repo (engine/wsplang_mcp_server.py) por stdio con
validate_plan kind='lateral' antes de medir, mas server_info y
round_status de solo lectura: mcp. Checkpoint: results.json
reanudable por bloques (casillas, pagina, verificacion, vista
previa). Presupuesto de bytes: artefacto <= 1048576 bytes de
pagina; igual presupuesto para controles. Riesgos: paridad
invertida otra vez, contraste insuficiente, oscura fundida con
el marco, romper el nucleo verificado, declarar publicada la
web cuando es vista previa privada. Parada declarada: si el
nucleo cambia de hash o a1 no sale oscura, se declara parcial
y no se maquilla. Retorno y correccion: si una clausula no
cruza, volver al ultimo positivo, cambiar una cosa con puerta
nueva declarada antes y repetir sin mover esta puerta.

## Piezas

1. Pagina ajedrez-realista.html: paridad (r+f)%2===1 clara,
   32 claras #f7ead0 y 32 oscuras #8a5a33, marco #4a2c17
   distinto de la oscura, rejilla marcada, sombra de pieza
   alfa .22, coordenadas a-h / 1-8, piezas Staunton, pesos en
   vivo, solo titulo superior.
2. Verificacion: verify.js extrae el nucleo y lo ejecuta en
   node (12 partidas selladas, 0 ilegales, pesos cambian,
   sellado vs cero), hash del nucleo identico al verificado,
   paridad de esquinas a1 oscura / h1 clara / a8 clara / h8
   oscura leida de la propia pagina, 32 claras y 32 oscuras,
   contraste claro/oscuro >= 3 y oscura/marco >= 1.8,
   regeneracion byte-identica de la vista previa.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de construir;
(b) nucleo byte-identico al verificado (mismo hash) y 0
jugadas ilegales en 12 partidas selladas con pesos que cambian;
(c) 64 casillas, 32 claras y 32 oscuras, a1 oscura, h1 clara,
a8 clara, h8 oscura, contraste de luminancia claro/oscuro
>= 3 y contraste oscura/marco >= 1.8, tablero completo con
margen >= 16 px en la vista inicial; (d) sin referencias
externas de red salvo enlace GitHub, responsive y camara
arrastrable; (e) solo titulo superior y aviso honesto de vista
previa; (f) tamano <= 1048576 bytes y vista previa regenerada
byte-identica; (g) sin tocar ronda 187, tests hash ni
workflows, y sin data/nanowsp_key.npz. PARCIAL si falta una
clausula de (b)-(f). NEGATIVO si (b) y (c) fallan a la vez.
Control revuelto y constante obligatorios en la evidencia del
nucleo (pesos cero peores que aprendidos). Metrica secundaria:
bytes de pagina <= 1048576. Umbral de metrica secundaria
declarado: <= 1048576 bytes.
