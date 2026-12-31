# Ajedrez casillas bien coloreadas web — POSITIVO (2026-12-31)

Antonio: «todas las casillas del tablero de ajedrez no se ven
bien coloreadas». Todo con MCP real del repo
(`engine/wsplang_mcp_server.py` por stdio): `validate_plan`
kind='lateral' 17/17 antes de construir, mas `server_info` y
`round_status` (ronda 187, siguiente 188, consistente). Lateral
fuera de la cadena: ronda 187 intacta, nada encolado, sin push.

## Que se corrigio

Tenias razon y habia un fallo concreto: la paridad estaba
invertida, a1 salia clara cuando en ajedrez a1 es oscura (h1
clara). Ademas la oscura #6e3b1e casi se fundia con el marco de
madera y la sombra de las piezas ensuciaba el color. Ahora:

- Paridad correcta: a1 oscura, h1 clara, a8 clara, h8 oscura,
  leida de la propia pagina en la verificacion.
- 64 casillas: 32 claras #f7ead0 y 32 oscuras #8a5a33,
  contraste de luminancia 4.91 (puerta >= 3); oscura frente a
  marco #4a2c17 contraste 2.16 (puerta >= 1.8): ya no se funden.
- Rejilla mas marcada y sombra de pieza alfa .38 -> .22 para
  que cada casilla se lea coloreada tambien bajo las piezas.
- Solo titulo superior, coordenadas a-h / 1-8 y tablero
  completo con margen 75.1 px, como ya estaba.

## Verificacion (verify.js en node)

- Nucleo byte-identico al verificado (hash 3bdf9ddc523e):
  solo cambio el dibujo.
- 12 partidas selladas, 905 jugadas, 0 ilegales, pesos se
  mueven (distancia 1.1625), sellado vs cero 87.5 %.
- Esquinas a1 oscura / h1 clara / a8 clara / h8 oscura,
  32 claras y 32 oscuras, contraste 4.91, oscura/marco 2.16.
- Pagina 18.204 bytes, sin red, sintaxis ok.
- Vista previa privada regenerada byte-identica (sha256
  b8e7e0eb..., 480.957 bytes, 12 paginas) con la tarjeta de
  ajedrez actualizada y el invernadero en perspectiva intacto.

## Limite honesto

Vista previa privada actualizada; la web publica del repo aun
no incluye esta correccion (parche en
`parche/docs/libro/ajedrez-realista.html`, sin aplicar ni
empujar). Fuerza de patio, sin enroque ni al paso, como ya
declara la pagina. Sin captura en navegador real: paridad y
contraste se verificaron sobre los colores y la proyeccion
declarados en la pagina.
