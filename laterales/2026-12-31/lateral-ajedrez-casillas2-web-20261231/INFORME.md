# Ajedrez casillas retorno y correccion web — POSITIVO (2026-12-31)

Antonio: «el tablero de ajedrez sigue sin mostrar todas sus
casillas correctamente coloreadas». Tenias razon otra vez, y
esta vez el fallo era de pintado, no de colores: la pasada
anterior verifico los colores declarados, pero no el color que
quedaba encima al pintar. Todo con MCP real del repo
(`engine/wsplang_mcp_server.py` por stdio): `validate_plan`
kind='lateral' 17/17 antes de construir, mas `server_info` y
`round_status` (ronda 187, siguiente 188, consistente).
Lateral fuera de la cadena: ronda 187 intacta, nada encolado,
sin push.

## Diagnostico medido y correccion

- `board()` metia el marco entero y las 64 casillas en la
  misma lista y `flush()` ordenaba por profundidad: el marco
  se pintaba despues de las 32 casillas con profundidad
  negativa y las tapaba con su color #4a2c17. Reproducido:
  32/64 centros de casilla con color de marco.
- Correccion de una linea: pintar por capas, primero el marco
  con su `flush()` y despues las 64 casillas con el suyo.
  Colores, paridad (a1 oscura, h1 clara), nucleo y resto de la
  pagina intactos (diff de una sola linea).

## Verificacion (verify.js en node, canvas grabador)

- Color superior muestreado en el centro de cada casilla
  ejecutando la pagina entera: 64/64 correctos en la camara
  inicial y en 4 camaras giradas arrastrando (yaw/pitch
  variados), 32 claras #f7ead0 y 32 oscuras #8a5a33,
  contraste 4.91, oscura/marco 2.16, margen 75.1 px.
- Nucleo byte-identico al verificado (hash 3bdf9ddc523e):
  12 partidas selladas, 905 jugadas, 0 ilegales, pesos se
  mueven (distancia 1.1625), sellado vs cero 87.5 %.
- Pagina 18.209 bytes, sin red, solo titulo superior.
- Vista previa privada regenerada byte-identica (sha256
  eecbc2b0..., 498.464 bytes, 13 paginas) y subida:
  https://muse.ai/files/1206987052509189/1723723692670197/sb8mm8pmibaiadkyhzum6gvo/web-nueva-wsplang-preview.html
  — caduca el 2027-01-02; cualquiera con el enlace puede
  abrirlo, no compartir; puede descargarse en vez de abrirse:
  abrirlo desde Descargas.

## Limite honesto

Vista previa privada actualizada; la web publica del repo aun
no incluye esta correccion (parche en
`parche/docs/libro/ajedrez-realista.html`, sin aplicar ni
empujar). Fuerza de patio, sin enroque ni al paso. Sin captura
en navegador real: el color se verifico ejecutando el propio
codigo de pintado de la pagina y muestreando el relleno
superior en los 64 centros, que es lo que el navegador pinta.
