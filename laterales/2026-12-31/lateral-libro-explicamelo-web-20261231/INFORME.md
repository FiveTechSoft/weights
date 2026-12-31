# «Libro» arriba por «Explícamelo» web — POSITIVO (2026-12-31)

Antonio: «cambia la opcion "Libro" arriba por "Explicamelo"».
Todo con MCP real del repo (`engine/wsplang_mcp_server.py`
por stdio): `validate_plan` kind='lateral' 17/17 antes de
construir, mas `server_info` y `round_status` (ronda 187,
siguiente 188, consistente). Lateral fuera de la cadena:
ronda 187 intacta, nada encolado, sin push.

## Qué cambió

Solo la etiqueta de la opción superior del menú de la
portada: `<a href="#libro">Libro</a>` →
`<a href="#libro">Explícamelo</a>`, mismo destino `#libro`,
misma posición y resto del menú intacto (Evidencia, Pilotos,
Juegos 3D, Paridad, Probar online, GitHub). Parche con el
fragmento de menú exacto en `parche/docs/index.html`.

## Verificación (puerta 12/12, verify.js en node)

- Menú nuevo exactamente 1 vez; «Libro» en el menú 0 veces.
- Identidad byte a byte salvo la etiqueta: revirtiendo solo
  ese enlace se recupera la vista previa anterior exacta.
- 13 páginas embebidas intactas (mismo hash antes/después);
  titular «Mejoran cuanto más se usan», slogan, hero de
  movilidad y WSPLang sin guion presentes.
- Parche regenerable byte-idéntico.
- Vista previa privada actualizada: 498.580 bytes,
  sha256 `1baddc6e…`, verificada por relectura y subida tal
  cual (hash idéntico antes y después de subir).

**Vista previa privada actualizada:**
https://muse.ai/files/1206987052509189/1724445869069115/3m0omxpw9omfuom62v324xer/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de abrirse:
abrirlo desde Descargas.

## Límite honesto

Parche sin aplicar a la web pública, que sigue diciendo
«Libro» arriba hasta aplicarlo sobre el main vigente y
empujar. Verificado por relectura y conteo exacto, sin
captura en navegador real en esta VM.
