# Lateral: ajedrez tablero completo web (2026-12-31)

Antonio el 2026-12-31: «el tablero del ajedrez no se ve completo
(casillas mas claras y oscuras)». Este lateral corrige la pagina
de ajedrez realista 3D de la web nueva: encuadre completo del
tablero entero dentro del lienzo con margen, las 64 casillas
(32 claras y 32 oscuras) con contraste fuerte claro/oscuro,
rejilla y marco visibles, sin librerias ni red. El nucleo de
juego verificado (self-play, 8 pesos que se reescriben) se
conserva byte a byte: solo cambia el dibujo del tablero y la
camara inicial. Frase de Antonio aplicada en la pagina:
«Un modelo estatico de IA esta muerto. Los modelos de IA
nuestros estan vivos.» Slogan «Tecnologia para mejorar la vida
de todos». Vista previa privada actualizada con la pagina nueva
embebida; web publica aun antigua declarada, sin inventar
cifras: solo cifras ya verificadas (sellado vs cero del nucleo
en retenido ood fuera de distribucion).

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: todo propio, sin codigo ni
pesos de terceros, sin referencias externas ni red. MCP real
del repo (engine/wsplang_mcp_server.py) por stdio con
validate_plan kind='lateral' antes de medir, mas server_info y
round_status de solo lectura: mcp. Checkpoint: results.json
reanudable por bloques (tablero, pagina, verificacion, vista
previa). Presupuesto de bytes: artefacto <= 1048576 bytes de
pagina; igual presupuesto para controles. Riesgos: tablero
recortado por el encuadre, contraste claro/oscuro insuficiente,
romper el nucleo verificado, declarar publicada la web cuando
es vista previa privada. Parada declarada: si el nucleo cambia
de hash o alguna casilla queda fuera del lienzo, se declara
parcial y no se maquilla. Retorno y correccion: si una
clausula no cruza, volver al ultimo positivo, cambiar una cosa
con puerta nueva declarada antes y repetir sin mover esta
puerta.

## Piezas

1. Pagina ajedrez-realista.html: camara inicial alejada y
   centrada para que el tablero completo (marco y 64 casillas)
   quepa con margen en el lienzo 860x560, casillas claras
   #f6e3b4 y oscuras #6e3b1e con contraste fuerte, rejilla
   oscura entre casillas, marco de madera, coordenadas,
   piezas Staunton, pesos en vivo, frase y slogan.
2. Verificacion: verify.js extrae el nucleo y lo ejecuta en
   node (12 partidas selladas, 0 ilegales, pesos cambian,
   sellado vs cero), hash del nucleo identico al verificado,
   geometria: las 64 casillas y las esquinas del marco dentro
   del lienzo con margen >= 16 px en la vista inicial,
   32 claras y 32 oscuras, contraste de luminancia >= 3,
   regeneracion byte-identica de la vista previa.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de construir;
(b) nucleo byte-identico al verificado (mismo hash) y 0
jugadas ilegales en 12 partidas selladas con pesos que cambian;
(c) tablero completo: 64 casillas, 32 claras y 32 oscuras,
todas las esquinas del marco y de las casillas dentro del
lienzo con margen >= 16 px en la vista inicial, contraste de
luminancia claro/oscuro >= 3; (d) sin referencias externas de
red salvo enlace GitHub, responsive y camara arrastrable;
(e) frase de Antonio y slogan presentes, aviso honesto de
vista previa; (f) tamano <= 1048576 bytes y vista previa
regenerada byte-identica; (g) sin tocar ronda 187, tests hash
ni workflows, y sin data/nanowsp_key.npz. PARCIAL si falta una
clausula de (b)-(f). NEGATIVO si (b) y (c) fallan a la vez.
Control revuelto y constante obligatorios en la evidencia del
nucleo (pesos cero peores que aprendidos). Metrica secundaria:
bytes de pagina <= 1048576. Umbral de metrica secundaria
declarado: <= 1048576 bytes.
