# Ajedrez tablero completo web — POSITIVO (2026-12-31)

Antonio: «el tablero del ajedrez no se ve completo (casillas mas
claras y oscuras)». Todo con MCP real del repo
(`engine/wsplang_mcp_server.py` por stdio): `validate_plan`
kind='lateral' 17/17 antes de construir, mas `server_info` y
`round_status` (ronda 187, siguiente 188, consistente). Lateral
fuera de la cadena: ronda 187 intacta, nada encolado, sin push.

## Que se corrigio

La camara inicial recortaba el tablero por abajo (esquina a
y=541 de 560, laterales del marco a y=554) y el contraste
clara/oscura era flojo (#ecd7ae frente a #9a6544). Ahora:

- Encuadre completo: yaw=-0.5, pitch=0.95, SCALE=48, centro
  (430,300). El tablero entero (marco incluido) ocupa
  x 133.6-726.4, y 127.6-484.9 en el lienzo 860x560:
  margen minimo 75.1 px, ninguna casilla recortada.
- 64 casillas: 32 claras #f6e3b4 y 32 oscuras #6e3b1e,
  contraste de luminancia 7.18 (puerta >= 3).
- Rejilla oscura entre casillas, borde interior marcado y
  coordenadas a-h / 1-8 sobre el marco de madera.
- Piezas Staunton realistas y frase de Antonio intactas:
  «Un modelo estatico de IA esta muerto. Los modelos de IA
  nuestros estan vivos.» Slogan «Tecnologia para mejorar la
  vida de todos».

## Verificacion (verify.js en node)

- Nucleo byte-identico al verificado (hash 3bdf9ddc523e):
  solo cambio el dibujo.
- 12 partidas selladas, 905 jugadas, 0 ilegales, pesos se
  mueven (distancia 1.1625), sellado vs cero 87.5 %.
- Geometria: 64 casillas (32/32) y esquinas del marco dentro
  del lienzo con margen 75.1 px >= 16; contraste 7.18 >= 3.
- Pagina 18.524 bytes, sin red, sintaxis ok.
- Vista previa privada regenerada byte-identica (sha256
  1bea6004..., 339.740 bytes, 11 paginas) con la tarjeta
  «Ajedrez realista 3D» actualizada.

## Limite honesto

Vista previa privada actualizada; la web publica del repo aun
no incluye esta correccion (parche en
`parche/docs/libro/ajedrez-realista.html`, sin aplicar ni
empujar). Fuerza de patio, sin enroque ni al paso, como ya
declara la pagina. Sin captura en navegador real: la
completitud del tablero se verifico geometricamente sobre la
proyeccion declarada en la pagina.
